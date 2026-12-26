"""Accuracy of the served path at short positions: prefill (in scheduler-sized chunks) up to `cut` of each reference text, then
teacher-forced decode of the rest, 16 rows at once, through tt/generator.py; KL and top-1 against fp32.
args: [cut fraction, or tokens to prefill when above 1] [set in work/ref = short] [save = file for the logits]"""
import json, os, sys, time
import numpy as np, torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.reference import compare as C
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import DecodeStep, PrefillRow

REF = os.path.expanduser(f"~/bringup-muse-opus56/work/ref/{sys.argv[2] if len(sys.argv) > 2 else 'short'}/")

if __name__ == "__main__":
    cut = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
    texts = json.load(open(REF + "texts.json")); mesh = open_mesh()
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20)
        g.allocate_kv(1024, 128, 8192)
        for tr in (False, True):
            g.warmup_prefill(tr); g.warmup_decode(tr)
        table = np.zeros((16, 8192), np.int32); table[:, :60] = 1 + np.random.default_rng(0).permutation(960).reshape(16, 60)
        got = {}; at = np.full(16, -1); want = []
        for i, t in enumerate(texts):
            with safe_open(f"{REF}{t['name']}.safetensors", "pt") as f:
                pos = f.get_tensor("pos").tolist()
            want.append(set(pos)); n = int(cut) if cut > 1 else max(1, int(len(t["ids"]) * cut)); got[t["name"]] = ([], []); at[i] = n
            for a in range(0, n, 1024):
                b = min(n, a + 1024)
                out = g.prefill([PrefillRow(np.array(t["ids"][:b], np.int32), a, b, table[i, : -(-b // 128)], b == n, None, 0, i)], False)
            if n - 1 in want[i]:
                got[t["name"]][0].append(n - 1); got[t["name"]][1].append(torch.from_numpy(out[0]).half())
        first = True
        while True:
            live = [i for i, t in enumerate(texts) if at[i] >= 0 and at[i] < len(t["ids"])]
            if not live:
                break
            tok = np.zeros(16, np.int64); pos = np.full(16, -1)
            for i in live:
                tok[i], pos[i] = texts[i]["ids"][at[i]], at[i]
            x = g.read_finish(g.decode(DecodeStep(16, (tok, pos), table, [(0, 0, 1)] if first else [], None, False))); first = False
            for i in live:
                if at[i] in want[i]:
                    p, l = got[texts[i]["name"]]; p.append(int(at[i])); l.append(torch.from_numpy(x[i]).half())
                at[i] += 1
        if len(sys.argv) > 3:
            torch.save({n: (torch.tensor(p), torch.stack(x)) for n, (p, x) in got.items() if p}, sys.argv[3])
        C.report({n: C.compare_text(REF, n, torch.stack(x).float(), torch.tensor(p)) for n, (p, x) in got.items() if p})
    finally:
        close_mesh(mesh)
