"""tt/generator.py whole: prefill, head, sampler, decode as the adapter calls them. The first tokens after prefill are checked
against the fp32 reference's top-1 where it is confident; prints first-token time and text."""
import json, os, sys, time
import numpy as np, torch, ttnn
from safetensors import safe_open
from transformers import AutoTokenizer
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import DecodeStep, PrefillRow, SamplingRows

WORK = os.path.expanduser("~/bringup-muse-opus56/work/")

if __name__ == "__main__":
    ref = WORK + "ref/short/"; texts = json.load(open(ref + "texts.json"))
    mesh = open_mesh(); ok = True
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20)
        g.allocate_kv(1024, 128, 8192)
        for tr in (False, True):
            t0 = time.time(); g.warmup_prefill(tr); g.warmup_decode(tr); print("OUT warmup", tr, f"{time.time() - t0:.1f} s", flush=True)
        tk = AutoTokenizer.from_pretrained(g.ck.path)
        table = np.zeros((16, 8192), np.int32); table[:, :60] = 1 + np.arange(960).reshape(16, 60)
        greedy = (0.0, 1, 1.0); hit = tot = 0; first, lens = [], []
        for i, t in enumerate((texts * 2)[:16]):
            with safe_open(f"{ref}{t['name']}.safetensors", "pt") as f:
                pos = f.get_tensor("pos"); r = (3 * i + 40) % len(pos); n = int(pos[r]) + 1; lp = f.get_slice("logprobs")[r].float()
            t0 = time.time()
            for a in range(0, n, 1024):  # chunks as the scheduler cuts them
                b = min(n, a + 1024)
                out = g.prefill([PrefillRow(np.array(t["ids"][:b], np.int32), a, b, table[i, : -(-b // 128)], b == n, greedy, 0, i)], True)
            ms = (time.time() - t0) * 1e3
            top = lp.topk(2); sure = (top.values[0] - top.values[1]).item() > 0.3
            hit += sure and out[0] == int(top.indices[0]); tot += sure
            first.append(out[0]); lens.append(n); print(f"OUT prefill {n} tokens {ms:.1f} ms, token {out[0]} reference {int(top.indices[0])}", flush=True)
        ok &= hit == tot; print(f"OUT first tokens equal to the reference's where it is sure: {hit} of {tot}")
        sm = SamplingRows(np.zeros(16, np.float32), np.ones(16, np.int32), np.ones(16, np.float32), np.zeros(16, np.uint64))
        o = [g.decode(DecodeStep(16, (np.array(first), np.array(lens)), table, [(r, 0, 8) for r in range(16)], sm, True))]
        for _ in range(60):
            o.append(g.decode(DecodeStep(16, None, table, [], None, True)))
        toks = np.stack([g.read_finish(x) for x in o]).T
        for r in (0, 5, 8, 12):
            print(f"OUT row {r}: {tk.decode([first[r], *toks[r]])!r}", flush=True)
        # logits path of prefill
        x = g.prefill([PrefillRow(np.array(texts[0]["ids"][: lens[0]], np.int32), 0, lens[0], table[0, :8], True, None, 0, 0)], False)
        ok &= int(x[0].argmax()) == first[0]; print("OUT host logits", int(x[0].argmax()), first[0], x[0].shape)
        # 128 tokens in: time to first token
        for _ in range(3):
            t0 = time.time(); g.prefill([PrefillRow(np.array(texts[0]["ids"][:128], np.int32), 0, 128, table[0, :1], True, (1.0, 64, 0.95), 7, 0)], True); print(f"OUT 128 tokens to first token {(time.time() - t0) * 1e3:.1f} ms", flush=True)
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
