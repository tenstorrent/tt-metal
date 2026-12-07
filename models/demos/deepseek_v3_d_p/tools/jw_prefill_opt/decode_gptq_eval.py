"""jw: would GPTQ-rounded BFP4 routed experts be more accurate than the decode ring's plain round-to-nearest BFP4?

For layers that the prefill GPTQ store holds (0..19), score on HELD-OUT activations (a calibration run on text the store
never saw; Hessians in HESS) the per-expert relative output error tr((W-Q)^T H (W-Q)) / tr(W^T H W) of
  RTN  : plain round-to-nearest onto the same BFP4 grid (what the device does by itself, the decode ring's experts today)
  GPTQ : the stored GPTQ codes
for the three projections, on a sample of experts. sqrt(err) = relative L2 error of that projection's output.
usage: decode_gptq_eval.py <hess dir> <store dir> <layers e.g. 0-19> [expert stride]"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/mnt/nvme0/jerrywang/jwq")
sys.path.insert(0, "/mnt/nvme0/jerrywang/cpuref")
import jw_gptq as g  # noqa: E402
import jw_gptq_store as gs  # noqa: E402
import jw_quant as q  # noqa: E402

hess, store = Path(sys.argv[1]), gs.Store(sys.argv[2])
_s = sys.argv[3]
LS = list(range(int(_s.split("-")[0]), int(_s.split("-")[1]) + 1)) if "-" in _s else [int(x) for x in _s.split(",")]
a = LS[0]
stride = int(sys.argv[4]) if len(sys.argv) > 4 else 4
torch.set_num_threads(48)
hh = torch.load(hess / "h13.pt")
print(f"held-out Hessians: layers {sorted(hh['h13'])[:3]}..{sorted(hh['h13'])[-1]}, tokens per layer (w13 rows) "
      f"{int(hh['cnt'][a].sum())}", flush=True)
tot = {p: ([], []) for p in q.PROJ}
for L in LS:
    if not store.has(L) or L not in hh["h13"] or not (hess / f"h2_L{L}.pt").exists():
        print(f"L{L}: skip (store {store.has(L)}, h13 {L in hh['h13']})")
        continue
    t = time.time()
    gam = q.ffn_gamma(L)
    h13 = hh["h13"][L].float()
    cnt = hh["cnt"][L]
    h2 = torch.load(hess / f"h2_L{L}.pt")["h2"].float()
    h2m = h2.mean(0)
    es = [e for e in range(0, 384, stride) if int(cnt[e]) > 0]  # experts that saw held-out tokens
    line = []
    for p in q.PROJ:
        K, N = (2304, 5120) if p == "w2" else (5120, 2304)
        Wf = torch.stack([q.device_logical(q.expert_weight(L, e, p), p, gam) for e in es])
        Qg = torch.stack([store.logical(L, e, p).float() for e in es])
        if p != "w2":  # which layout is the store in: gamma folded into K rows, or not
            Wu = torch.stack([q.device_logical(q.expert_weight(L, e, p), p, None) for e in es])
            df, du = float((Qg - Wf).norm() / Wf.norm()), float((Qg - Wu).norm() / Wu.norm())
            W = Wf if df <= du else Wu
            gi = 1.0 / gam.clamp_min(1e-6)  # jw fix: h13 is over the gamma-scaled input (see jw_gptq_run.py)
            H = h13 * gi[:, None] * gi[None, :] if df <= du else h13
            lay = "folded" if df <= du else "unfolded"
        else:
            W, lay = Wf, "-"
            He = h2[es]
            tr = torch.diagonal(He, dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
            H = He + 0.05 * (tr / torch.diagonal(h2m).mean()).view(-1, 1, 1) * h2m
        fmt = torch.full((len(es), K // 32, N // 32), q.BS_BFP4, dtype=torch.int8)
        Qr = g.rtn(W, fmt)
        er, eg = g.output_error(W, Qr, H), g.output_error(W, Qg, H)
        tot[p][0].append(er)
        tot[p][1].append(eg)
        line.append(f"{p}[{lay}] rtn {er.mean():.4f} gptq {eg.mean():.4f} ({100 * (1 - eg.mean() / er.mean()):.0f}% less)")
        del Wf, Qg, Qr
    print(f"L{L} {len(es)} experts {time.time() - t:.0f}s: " + " | ".join(line), flush=True)
print("== all layers (mean per-expert relative output error; sqrt = relative L2 of the projection output)")
for p in q.PROJ:
    if tot[p][0]:
        er, eg = torch.cat(tot[p][0]), torch.cat(tot[p][1])
        print(f"   {p}: RTN {er.mean():.4f} (relL2 {er.mean().sqrt():.3f}) -> GPTQ {eg.mean():.4f} (relL2 {eg.mean().sqrt():.3f}): "
              f"{100 * (1 - eg.mean() / er.mean()):.0f}% less squared error; GPTQ better on {100 * float((eg < er).float().mean()):.0f}% of experts")
