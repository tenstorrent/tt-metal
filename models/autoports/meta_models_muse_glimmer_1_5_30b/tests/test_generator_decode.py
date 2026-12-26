"""tt/generator.py's decode lanes without prefill: prompts are fed through decode steps. Greedy and seeded text of 16 rows must
equal the same requests alone in the 1-row lane; the sampled token must equal the argmax of the exported logits. ms per step."""
import json, os, sys, time
import numpy as np, torch, ttnn
from transformers import AutoTokenizer
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import DecodeStep, SamplingRows

WORK = os.path.expanduser("~/bringup-muse-opus56/work/")
NEW = 48

if __name__ == "__main__":
    texts = json.load(open(WORK + "ref/short/texts.json"))
    prompts = [t["ids"][: 100 + 7 * i] for i, t in enumerate((texts * 2)[:16])]
    mesh = open_mesh(); ok = True

    class NoPrefill:
        traces = {}
        def __init__(self, *a, **k): pass
        def warmup(self, trace): pass
        def release(self): pass

    G.Prefill = NoPrefill
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20)
        g.allocate_kv(256, 128, 8192)
        for tr in (False, True):
            t0 = time.time(); g.warmup_prefill(tr); g.warmup_decode(tr); print("OUT warmup", tr, f"{time.time() - t0:.1f} s", flush=True)
        table = np.zeros((16, 8192), np.int32)
        table[:, :4] = 1 + np.arange(64).reshape(16, 4)

        def generate(batch, which, sampling):
            """feeds each row's prompt, then lets the device run on; -> new tokens per row"""
            n = max(len(prompts[i]) for i in which); out = [[] for _ in which]
            tab = np.zeros_like(table); tab[: len(which)] = table[which]
            for s in range(n):  # rows end their prompts together
                pos = np.full(batch, -1); tok = np.zeros(batch, np.int64)
                for r, i in enumerate(which):
                    q = s - (n - len(prompts[i]))
                    if q >= 0:
                        pos[r], tok[r] = q, prompts[i][q]
                o = g.decode(DecodeStep(batch, (tok, pos), tab, [(0, 0, 1)] if s == 0 else [], sampling if s == 0 else None, True))
            hs = [o]; g.read_finish(o); t0 = time.time()
            for _ in range(NEW - 1):
                hs.append(g.decode(DecodeStep(batch, None, tab, [], None, True)))
            toks = np.stack([g.read_finish(h) for h in hs]); ms = (time.time() - t0) / (NEW - 1) * 1e3
            return toks.T[: len(which)], ms

        tk = AutoTokenizer.from_pretrained(g.ck.path)
        for name, (T, k, p) in {"greedy": (0.0, 1, 1.0), "seeded": (1.0, 64, 0.95)}.items():
            sm = lambda rows: SamplingRows(np.full(len(rows), T, np.float32), np.full(len(rows), k, np.int32), np.full(len(rows), p, np.float32),
                                           np.array([(1 << 40) + i for i in rows], np.uint64))
            a, ms = generate(16, list(range(16)), sm(range(16)))
            print(f"OUT {name} 16 rows {ms:.2f} ms/step; row 0: {tk.decode(a[0])!r}", flush=True)
            for n in (8, 4):
                b, ms = generate(n, list(range(n)), sm(range(n))); same = np.array_equal(b, a[:n]); ok &= same
                print(f"OUT {name} {n} rows {ms:.2f} ms/step, equal {same}", flush=True)
            for i in (0, 5, 15):
                b, ms = generate(1, [i], sm([i])); same = np.array_equal(b[0], a[i]); ok &= same
                print(f"OUT {name} row {i} alone {ms:.2f} ms/step, equal {same}", "" if same else (b[0][:12], a[i][:12]), flush=True)
        # host path: final logits of the same step
        tab = np.zeros_like(table); tab[0] = table[0]
        o = g.decode(DecodeStep(1, (np.array([prompts[0][-1]]), np.array([len(prompts[0]) - 1])), tab, [(0, 0, 1)], None, False))
        x = g.read_finish(o); b, _ = generate(1, [0], SamplingRows(np.zeros(1, np.float32), np.ones(1, np.int32), np.ones(1, np.float32), np.zeros(1, np.uint64)))
        ok &= int(x[0].argmax()) == int(b[0][0]); print("OUT host logits argmax", int(x[0].argmax()), "device", int(b[0][0]), flush=True)
        # one step's logits, bit for bit, at every batch size (the KV before it is the same)
        ref = None
        for n in (1, 4, 8, 16):
            pos, tok = np.full(n, -1), np.zeros(n, np.int64); pos[0], tok[0] = len(prompts[0]) + 3, 1234
            y = g.read_finish(g.decode(DecodeStep(n, (tok, pos), tab, [(0, 0, 1)], None, False)))[0]
            ref = y if ref is None else ref; same = np.array_equal(y, ref); ok &= same
            print(f"OUT logits at batch {n} equal those at batch 1: {same}, max difference {np.abs(y - ref).max():.2e}", flush=True)
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
