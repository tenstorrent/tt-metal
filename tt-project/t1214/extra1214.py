"""Task 1214: reads beside the rule, from job 425's kept files. Reported, never deciding (RULE.txt decides).

  python -I extra1214.py --out <job out folder> --ref <reference folder> --dest <folder>

1. Pass B against pass F: two device runs of the same tree and file from the same noise, apart only in how the Euler
   step is rounded (bf16 on the device, float32 on the host). Their gap per step, in the rule's unit.
2. The clean picture each forward predicts (x + sigma * o) against ComfyUI's, per forward, in the rule's unit: in the
   free run (pass B, pass F) and on ComfyUI's own input (pass A). The last step lands on the last forward's clean
   picture (c_48 = sigma_48), so the final gap is the free run's last value.
3. The last step taken apart: the gap going in, the step's own term, the angle between them.
"""
import argparse
import sys

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1214")
import numpy as np
from post1214 import N_FWD, SHOW, cos, load, nrm, pcc, reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    n = N_FWD
    name = lambda arm: f"{a.out}/s3.d-ex4r-r-f{n}-{arm}-s44.fwd.npz"
    B, A, F = load(name("b")), load(name("a")), load(name("f"))
    R = reference(a.ref, B["video_index"], n)
    s, x, X, v, xnext, fin = R["s"], R["x"], R["X"], R["v"], R["xnext"], nrm(R["final"])
    c = B["coef_v"].astype(np.float64)
    f64 = lambda z, k: z[k].astype(np.float64)
    y, ob, yn = f64(B, "in_v"), f64(B, "o_v"), f64(B, "af_v")
    of, h = f64(F, "o_v"), f64(F, "h_v")
    hin = np.concatenate([f64(F, "start_v")[None], h[:-1]])
    oa = f64(A, "o_v")
    sn = s[:n, None, None]

    L = ["Task 1214: reads beside the rule (reported, never deciding). Unit: the size of the reference's final latent.", ""]
    bf = [nrm(yn[N] - h[N]) / fin for N in range(n)]
    gb = [nrm(yn[N] - xnext[N]) / fin for N in range(n)]
    gf = [nrm(h[N] - xnext[N]) / fin for N in range(n)]
    L += ["1. Pass B against pass F (same tree, file and noise; only the rounding of the step differs)",
          "   forward   B-F gap   B-ref gap (G)   F-ref gap (G^F)"]
    L += [f"   {N:7d}   {bf[N - 1]:.5f}   {gb[N - 1]:.5f}         {gf[N - 1]:.5f}" for N in SHOW]
    db, df = yn[-1] - xnext[-1], h[-1] - xnext[-1]
    L += [f"   final latents, B against F: PCC {pcc(yn[-1], h[-1]):.5f}; the two gaps to the reference: cosine {cos(db, df):.3f}",
          f"   B-F gap over the mean of the two gaps to the reference: {bf[-1] / (0.5 * (gb[-1] + gf[-1])):.3f}", ""]

    cb = [nrm(y[N] + s[N] * ob[N] - X[N]) / fin for N in range(n)]
    cf = [nrm(hin[N] + s[N] * of[N] - X[N]) / fin for N in range(n)]
    ca = [nrm(x[N] + s[N] * oa[N] - X[N]) / fin for N in range(n)]
    L += ["2. The clean picture each forward predicts against ComfyUI's (x + sigma * o against x0)",
          "   forward   sigma    free run B   free run F   on ComfyUI's input (A)"]
    rows = sorted(set(SHOW) | {35, 42, 44, 46, 47, 48})
    L += [f"   {N:7d}   {s[N - 1]:.4f}   {cb[N - 1]:.5f}      {cf[N - 1]:.5f}      {ca[N - 1]:.5f}" for N in rows]
    rise = [cb[N] / cb[N - 1] for N in range(1, n)]
    L += [f"   free run B, largest rise from one forward to the next: x{max(rise):.2f} at forward {int(np.argmax(rise)) + 2};"
          f" over the last five forwards: " + ", ".join(f"x{r:.2f}" for r in rise[-5:]), ""]

    gin, own = y[-1] - x[-1], c[-1] * (ob[-1] - v[-1])
    L += ["3. The last step taken apart (gap after = gap going in + c_48 * (o - v))",
          f"   gap going in {nrm(gin) / fin:.5f}; the step's term {nrm(own) / fin:.5f}; cosine between them {cos(gin, own):.3f};"
          f" gap after {nrm(gin + own) / fin:.5f}",
          f"   the step's term on ComfyUI's own input (pass A): {nrm(c[-1] * (oa[-1] - v[-1])) / fin:.5f}",
          f"   the step's term from the input gap alone (o in the free run minus o on ComfyUI's input):"
          f" {nrm(c[-1] * (ob[-1] - oa[-1])) / fin:.5f}; over the gap going in: {nrm(c[-1] * (ob[-1] - oa[-1])) / nrm(gin):.3f}"]
    amp = [nrm(c[N] * (ob[N] - oa[N])) / max(nrm(y[N] - x[N]), 1e-30) for N in range(n)]
    L += ["   the same ratio (a forward's answer to the gap going in, times its step, over that gap) at forwards "
          + ", ".join(f"{N}: {amp[N - 1]:.3f}" for N in (5, 10, 20, 30, 40, 45, 46, 47, 48, 49))]
    text = "\n".join(L) + "\n"
    with open(f"{a.dest}/EXTRA.txt", "w") as fh:
        fh.write(text)
    print(text)


main()
