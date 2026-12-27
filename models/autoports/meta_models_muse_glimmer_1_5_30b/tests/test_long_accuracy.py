"""Accuracy at long positions on the served path: for every scored stretch of a long reference text, a row of its own prefills the
text up to the stretch in scheduler chunks, behind the whole blocks that the row before it has prefilled (a prefix hit: same bits), then all rows decode their stretch teacher-forced; KL and top-1 against fp32.
args: DIR of work/ref (default long32k) [chunk = 4096]"""
import json, os, sys, time
import numpy as np, torch
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.reference import compare as C
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import DecodeStep, PrefillRow

if __name__ == "__main__":
    REF = os.path.expanduser(f"~/bringup-muse-opus56/work/ref/{sys.argv[1] if len(sys.argv) > 1 else 'long32k'}/")
    CH = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    t = json.load(open(REF + "texts.json"))[0]; ids = np.array(t["ids"], np.int32)
    with safe_open(f"{REF}{t['name']}.safetensors", "pt") as f:
        pos = np.array(f.get_tensor("pos"))
    cuts = [0, *(np.where(np.diff(pos) > 256)[0] + 1), len(pos)]
    parts = [(int(pos[a]), int(pos[b - 1])) for a, b in zip(cuts, cuts[1:])]
    print("OUT text", t["name"], len(ids), "tokens; scored", parts, flush=True)
    mesh = open_mesh()
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20)
        g.allocate_kv(8192, 128, 8192)
        for tr in (False, True):
            g.warmup_prefill(tr); g.warmup_decode(tr)
        table = np.zeros((16, 8192), np.int32); free = 1 + np.random.default_rng(0).permutation(8191); lp, lx = [], []
        for i, (a, b) in enumerate(parts):
            hit = (parts[i - 1][0] + 1) // 128 if i else 0; table[i, :hit] = table[i - 1, :hit]
            n = -(-(b + 2) // 128) - hit; table[i, hit : hit + n], free = free[:n], free[n:]; t0 = time.time()
            for s in range(128 * hit, a + 1, CH):
                e = min(a + 1, s + CH)
                out = g.prefill([PrefillRow(ids[:e], s, e, table[i, : -(-e // 128)], e == a + 1, None, 0, i)], False)
            lp.append(a); lx.append(torch.from_numpy(out[0]).half())
            print(f"OUT prefill {a + 1} tokens from {128 * hit} on {time.time() - t0:.2f} s", flush=True)
        first = True
        for k in range(1, max(b - a for a, b in parts) + 1):
            tok = np.zeros(16, np.int64); at = np.full(16, -1); live = [i for i, (a, b) in enumerate(parts) if a + k <= b]
            for i in live:
                at[i] = parts[i][0] + k; tok[i] = ids[at[i]]
            x = g.read_finish(g.decode(DecodeStep(16, (tok, at), table, [(0, 0, 1)] if first else [], None, False))); first = False
            for i in live:
                lp.append(int(at[i])); lx.append(torch.from_numpy(x[i]).half())
        ok = set(pos.tolist()); o = [i for i in np.argsort(lp, kind="stable") if lp[i] in ok]  # the stretches have a few unscored tokens
        x = torch.stack([lx[i] for i in o])
        if os.environ.get("SAVE"):  # the logits, for a paired comparison of two builds
            torch.save((torch.tensor([lp[i] for i in o]), x), os.environ["SAVE"])
        C.report({t["name"]: C.compare_text(REF, t["name"], x, torch.tensor([lp[i] for i in o]))})
        g.close()
    finally:
        close_mesh(mesh)
