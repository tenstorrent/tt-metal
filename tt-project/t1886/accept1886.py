"""t1886: bucket rows for ltx-rt-mac's acceptance (its note 598c0015b02746e2), from the tensors the two parity jobs saved.

Rule, fixed before these rows were read (the all-rows and last-16 summary was known):
  A = device encode in the fixed shape with the pad rows masked; B = device encode at the voice's own length, no pad;
  R = the authors' encoder on CPU fp32 at the hop-padded own length.
  buckets per stereo channel: earlier (all rows but the last 15), last15, last row; of the posterior mean and of the
  normalized packed rows. denominator: RMS of R in the same bucket. rel = RMSE(A - R) / that RMS.
  PASS: A equals B bit for bit wherever B ran (tolerance 0), and every bucket's rel is at most 5 %.
"""
import json, sys, torch
from pathlib import Path

TOL = 0.05
root = Path(sys.argv[1])


def buckets(L):
    out = {"last15": slice(max(L - 15, 0), L), "last": slice(L - 1, L)}
    if L > 15:
        out = {"earlier": slice(0, L - 15), **out}
    return out


def cmp(a, r):
    d = (a - r).double()
    den = float(r.double().pow(2).mean().sqrt())
    return {"max_abs": float(d.abs().max()), "rmse": float(d.pow(2).mean().sqrt()), "den": den,
            "rel": float(d.pow(2).mean().sqrt()) / den}


res, ok = [], True
# sides as arguments `<folder>:<F>` (task 1892: the shard-edge jobs); none: the two jobs of task 1886
SIDES = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[2:]] or [("par0", 1), ("par", 8)]
for side, F in SIDES:
    pts = torch.load(root / side / "par.pt")
    big = pts["randn483200"]
    # packed rows: an affine map per feature of the mean; find the layout and the map on the device rows
    lay = {"chan": lambda m: m.permute(0, 2, 1).reshape(-1, 32), "inter": lambda m: m.permute(2, 0, 1).reshape(-1, 32)}
    fit = {}
    for n, f in lay.items():
        m, y = f(big["a_mean"]).double(), big["rows_a"].double()
        mc, yc = m - m.mean(0), y - y.mean(0)
        s = (mc * yc).sum(0) / mc.pow(2).sum(0)
        o = y.mean(0) - s * m.mean(0)
        fit[n] = (float((m * s + o - y).abs().max()), s, o)
    name = min(fit, key=lambda n: fit[n][0])
    resid, s, o = fit[name]
    for case, t in pts.items():
        L = t["a_mean"].shape[-1]
        rows = lambda m: (lay[name](m).double() * s + o)
        chk = float((rows(t["a_mean"]) - t["rows_a"].double()).abs().max())
        ra, rr = rows(t["a_mean"]), rows(t["r_mean"])
        if name == "chan":
            ra, rr = ra.reshape(2, L, 32), rr.reshape(2, L, 32)
        else:
            ra, rr = ra.reshape(L, 2, 32).permute(1, 0, 2), rr.reshape(L, 2, 32).permute(1, 0, 2)
        has_b = "b_mean" in t
        eq = bool(torch.equal(t["a_mean"], t["b_mean"])) if has_b else None
        ok &= eq is not False
        for c in (0, 1):
            for b, sl in buckets(L).items():
                m = cmp(t["a_mean"][c][:, sl], t["r_mean"][c][:, sl])
                p = cmp(ra[c][sl], rr[c][sl])
                good = m["rel"] <= TOL and p["rel"] <= TOL
                ok &= good
                res.append({"F": F, "case": case, "L": L, "chan": c, "bucket": b, "mean": m, "packed": p,
                            "A_eq_B": eq, "pass": good, "layout": name, "map_resid": max(resid, chk)})
for r in res:
    print(f"F={r['F']} {r['case']:>12} L={r['L']:>3} ch{r['chan']} {r['bucket']:>7} | mean rel {100 * r['mean']['rel']:6.3f} % "
          f"max {r['mean']['max_abs']:.4f} den {r['mean']['den']:.4f} | packed rel {100 * r['packed']['rel']:6.3f} % "
          f"max {r['packed']['max_abs']:.4f} den {r['packed']['den']:.4f} | A==B {r['A_eq_B']} | {'pass' if r['pass'] else 'MISS'}")
print("layout", res[0]["layout"], "map residual max", max(r["map_resid"] for r in res))
print("tolerance", TOL, "VERDICT", "PASS" if ok else "MISS", "misses", sum(not r["pass"] for r in res), "of", len(res))
(root / "accept.json").write_text(json.dumps(res))
