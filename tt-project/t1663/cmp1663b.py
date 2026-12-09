"""cmp1663b.py <data dir> <reference dir>: the stage check of task 1663 in one table.
Arms (all arm lxr-fl, seed 44, 243 frames, 1344x768, the same noise): lxr-fl (the first job), lxr-fl-b (again, as it
is), lxr-fl-refenc (the CPU reference's encoder output in every prompt row before forward 1), lxr-fl-ref4 (only its
four huge rows 34, 58, 62, 64). Reads cmp1663-<arm>.json (cmp1663.py's numbers against the reference) and the dumps
themselves for ours against ours. Ends with one line `STAGE: `."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp1663 as C  # noqa: E402

ARMS = ("lxr-fl", "lxr-fl-b", "lxr-fl-refenc", "lxr-fl-ref4")
ROWS = (34, 58, 62, 64)
C.off_project_host()
D, R = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
f4 = lambda v: "n/a" if v is None or v != v else "%.4f" % v


def get(j, *path):
    for p in path:
        try:
            j = j[p]
        except (KeyError, IndexError, TypeError):
            return None
    return j


J = {}
for a in ARMS:
    p = os.path.join(D, "cmp1663-%s.json" % a)
    J[a] = json.load(open(p)) if os.path.exists(p) else None

print("against the CPU reference (the authors' code, fp32), pooled rows of latent frames 12-42: PCC of x / v / clean prediction")
for a in ARMS:
    j = J[a]
    if j is None:
        print("  %-14s no cmp1663-%s.json" % (a, a))
        continue
    cells = ["f%d %s/%s/%s" % (k + 1, f4(get(j, "forwards", k, "x", "pooled", 1)), f4(get(j, "forwards", k, "v", "pooled", 1)),
                               f4(get(j, "forwards", k, "p", "pooled", 1))) for k in range(4)]
    print("  %-14s %s | final latent %s | noise %s" % (a, "  ".join(cells), f4(get(j, "final", "pooled", 1)), get(j, "noise", "status")))
print("forward 1 v per latent frame (PCC against the reference)")
for a in ARMS:
    fr = get(J[a], "forwards", 0, "v", "frames")
    if fr:
        print("  %-14s %s" % (a, "  ".join("%d: %s" % (i, f4(fr[i])) for i in C.SHOW)))

print("\nours against ours (arm against the first job's lxr-fl): v of each forward, PCC of all target rows / of frames 12-42")
ref = []
for k in range(4):
    t = C.pick(C.load(R, "forward%02d.pt" % k), "v")
    ref.append(None if t is None else t.reshape(-1, C.W)[-C.TGT:])


def vs(arm):  # our v of each forward: the 72576 target rows, found and signed as cmp1663.py does
    out = []
    for k in range(4):
        f = C.load(os.path.join(D, arm), "v%02d.pt" % k) if os.path.exists(os.path.join(D, arm, "v%02d.pt" % k)) else None
        t = C.pick(f, "v") if isinstance(f, dict) else (None if f is None else C.tensor(f))
        out.append(C.align("%s v%02d" % (arm, k), t, ref[k], True)[0])
    return out


base = vs(ARMS[0])
S = {}
for a in ARMS[1:]:
    mine, cells = vs(a), []
    for k in range(4):
        if mine[k] is None or base[k] is None:
            cells.append("f%d n/a" % (k + 1))
            continue
        m, b = mine[k], base[k]
        S.setdefault(a, {})[k] = (C.pcc(m, b), C.pcc(C.span(m, C.MID), C.span(b, C.MID)), float((m - b).abs().max()))
        cells.append("f%d %.5f/%.5f (largest difference %.4f)" % ((k + 1,) + S[a][k]))
    print("  %-14s %s" % (a, "  ".join(cells)))

print("\nencoder output, rows 0-2287")
rE, rT = C.text_parts(C.load(R, "text-state.pt"))
E = {}
for a in ARMS:
    e, t = C.text_parts(C.load(os.path.join(D, a), "text-state.pt"))
    E[a] = None if e is None else e[: rE.shape[0]]
for a in ARMS[1:]:
    if E[a] is None or E[ARMS[0]] is None:
        print("  %-14s n/a" % a)
        continue
    d = (E[a] - E[ARMS[0]]).abs()
    print("  %-14s our own encoder output against the first job's: PCC %.6f, largest difference %.4f, rows that differ %d of %d; norms of rows 34/58/62/64: %s"
          % (a, C.pcc(E[a], E[ARMS[0]]), float(d.max()), int((d.amax(1) > 0).sum()), d.shape[0],
             ", ".join("%.0f" % float(E[a][r].norm()) for r in ROWS)))
for a in ARMS[2:]:
    p = os.path.join(D, a, "text-state-used.pt")
    if not os.path.exists(p):
        print("  %-14s no text-state-used.pt" % a)
        continue
    u, _ = C.text_parts(C.load(os.path.join(D, a), "text-state-used.pt"))
    n = rE.shape[0]
    pad = "n/a"
    full, _ = C.text_parts(C.load(os.path.join(D, a), "text-state.pt"))
    if full is not None and u.shape == full.shape and u.shape[0] > n:
        pad = "%.4f" % float((u[n:] - full[n:]).abs().max())
    print("  %-14s what forward 1 was given against the reference's: PCC %.6f, relative rms %.6f; against our own: PCC %.6f; rows 34/58/62/64 norms %s; padding rows' largest difference from ours %s; arm.json enc %s"
          % (a, C.pcc(u[:n], rE), C.relrms(u[:n], rE), C.pcc(u[:n], E[a]) if E[a] is not None else float("nan"),
             ", ".join("%.0f" % float(u[r].norm()) for r in ROWS), pad,
             json.dumps((json.load(open(os.path.join(D, a, "arm.json"))) or {}).get("enc"))[:330]))

v = {a: get(J[a], "forwards", 0, "v", "pooled", 1) for a in ARMS}
p = {a: get(J[a], "final", "pooled", 1) for a in ARMS}
r2r = S.get("lxr-fl-b", {}).get(0)
print("\nSTAGE: forward 1 v, frames 12-42, PCC against the CPU reference: as it is %s (again %s), with the reference's encoder output %s, with only its 4 huge rows %s | final latent: %s, %s, %s, %s | run to run (our v of forward 1, frames 12-42) %s"
      % (f4(v["lxr-fl"]), f4(v["lxr-fl-b"]), f4(v["lxr-fl-refenc"]), f4(v["lxr-fl-ref4"]),
         f4(p["lxr-fl"]), f4(p["lxr-fl-b"]), f4(p["lxr-fl-refenc"]), f4(p["lxr-fl-ref4"]), "n/a" if not r2r else "%.5f" % r2r[1]))
