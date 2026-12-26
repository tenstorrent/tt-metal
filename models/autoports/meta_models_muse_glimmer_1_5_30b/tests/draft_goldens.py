"""fp32 goldens for tests/test_draft.py (CPU only, no ttnn): python draft_goldens.py. One file per case in work/ref/draft/tt_goldens: every
block-level tensor of reference/drafter.py for a launch's layout of groups, and once per text the context K, V."""
import os, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
sys.path.insert(0, str(Path(__file__).parents[1] / "reference"))
import drafter as R
import model as ref

OUT = R.WORK / "tt_goldens"
# name: (text, rows per group, [(anchor position, rows the verify before it committed, first valid context position)])
CASES = {"a16": ("agent_requests", 16, [(1903, 16, 0)]), "b16": ("agent_requests", 16, [(2060, 5, 0)]),
         "c8": ("agent_requests", 8, [(700, 3, 0), (1540, 8, 0)]), "d4": ("agent_requests", 4, [(130, 4, 0), (514, 3, 0), (1000, 1, 0), (2050, 2, 0)]),
         "e8": ("agent_requests", 8, [(640, 2, 640), (900, 8, 830)])}  # fmt: skip


@torch.no_grad()
def main():
    torch.set_num_threads(int(os.environ.get("REF_THREADS", 4)))
    OUT.mkdir(parents=True, exist_ok=True)
    dr, ctxs = R.Drafter(ref.Weights()), {}
    for name, (text, n, groups) in CASES.items():
        if text not in ctxs:
            f = safe_open(f"{R.WORK}/fp32/{text}.safetensors", "pt")
            feats, ids = f.get_tensor("feats").float(), f.get_tensor("ids").long()
            tap = {}
            ctx = dr.context(feats, tap)
            save_file({"ids": ids.int(), "ctx": tap["ctx"].contiguous(), **{f"k{i}": k.contiguous() for i, (k, v) in enumerate(ctx)},
                       **{f"v{i}": v.contiguous() for i, (k, v) in enumerate(ctx)}}, str(OUT / f"ctx_{text}.safetensors"))  # fmt: skip
            ctxs[text] = (ids, ctx)
        ids, ctx = ctxs[text]
        tap, parts = {}, []
        for s, acc, first in groups:  # one group at a time: a group's context may start late
            t, st = {}, torch.tensor([s])
            c = [(k.clone(), v.clone()) for k, v in ctx]
            orig = dr.attend
            if first:
                def attend(q, k, v, cc, starts, first=first, s=s):
                    # drop the positions below `first`: shift the window's lower end
                    save, R.WINDOW = R.WINDOW, min(R.WINDOW, s - first + 1)
                    lo = s - R.WINDOW + 1
                    try:
                        K = torch.cat((cc[0][:, lo:s], k[0].transpose(0, 1)), 1); V = torch.cat((cc[1][:, lo:s], v[0].transpose(0, 1)), 1)
                    finally:
                        R.WINDOW = save
                    r, m = R.HEADS // R.KV, q.shape[1]
                    Q = q[0].transpose(0, 1).reshape(R.KV, r * m, R.HD)
                    return ((Q @ K.transpose(1, 2) * R.HD**-0.5).softmax(-1) @ V).view(R.HEADS, m, R.HD).transpose(0, 1)[None]
                dr.attend = attend
            h = dr.block(ids[st], st, n, c, t)
            dr.attend = orig
            cid, raw, sc = dr.select(h, ids[st], scaled=False, tap=t)
            t["draft"] = R.walk(cid, sc).int()
            t["actual"] = ids[s + 1 : s + n][None].int() if s + n <= len(ids) else torch.zeros(1, n - 1, dtype=torch.int32)
            parts.append(t)
        tap = {k: torch.cat([p[k] for p in parts]).contiguous().clone() for k in parts[0]}
        tap["groups"] = torch.tensor(groups).int()
        save_file(tap, str(OUT / f"{name}.safetensors"))
        print(name, tap["draft"].tolist(), tap["actual"].tolist(), flush=True)


if __name__ == "__main__":
    main()
