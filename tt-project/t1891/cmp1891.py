"""t1891 job s2: set the two set-ups' forward rows and clips side by side (numpy only, no device).

cmp1891.py <out dir>   reads fwd-lazy.jsonl, fwd-first.jsonl, fwd-<setup>-f<N>.npz, clip-<setup>-{frames,sound}.npy
Prints one `CMP {json}` line per answer: the first point that differs, the program count steps that differ, the
size of the difference there and at each forward's output, the pictures' PSNR and PCC, the sound's correlation.
"""

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
A, B = "lazy", "first"


def say(kind, **row):
    print("CMP " + json.dumps({"kind": kind, **row}), flush=True)


def rows(setup):
    path = OUT / f"fwd-{setup}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def size(x, y):
    """Relative RMS of the difference, PCC and largest difference of two equal-shaped arrays."""
    x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    if x.shape != y.shape or not x.size:
        return {"shape": [list(x.shape), list(y.shape)]}
    ok = np.isfinite(x) & np.isfinite(y)
    out = {"n": int(x.size), "nonfinite": int((~ok).sum())}
    x, y = x[ok], y[ok]
    d = x - y
    ref = float(np.sqrt(np.mean(y * y)))
    out["rel_rms"] = float(np.sqrt(np.mean(d * d)) / ref) if ref else None
    out["max_abs"] = float(np.abs(d).max()) if d.size else None
    out["pcc"] = float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None
    out["differ"] = int((d != 0).sum())
    return out


def forwards():
    ra, rb = rows(A), rows(B)
    say("rows", lazy=len(ra), first=len(rb))
    if not ra or not rb:
        return
    for setup, rs in ((A, ra), (B, rb)):
        start = [r for r in rs if r["at"] == "start"]
        say(
            "start",
            setup=setup,
            traced=[r.get("traced") for r in start],
            pc=[r["pc"] for r in start],
            mem=start[0].get("mem") if start else None,
        )
    kb = {(r["f"], r["at"]): r for r in rb}
    first, per_f, addr_diff, both = None, {}, 0, 0
    for r in ra:
        o = kb.get((r["f"], r["at"]))
        if o is None or r["at"] == "start":
            continue
        both += 1
        addr_diff += int(r.get("addr") != o.get("addr"))
        if r["sha"] != o["sha"]:
            devs = [n for n, (x, y) in enumerate(zip(r.get("dev", []), o.get("dev", []))) if x != y]
            hit = {
                "f": r["f"],
                "at": r["at"],
                "lvl": r["lvl"],
                "shape": r.get("shape"),
                "ndev": r.get("ndev"),
                "devices_differ": len(devs),
                "which": devs[:32],
            }
            per_f.setdefault(r["f"], {"first": hit, "n": 0})["n"] += 1
            first = first or hit
    say("points", both=both, addr_differ=addr_diff, lazy_only=len([r for r in ra if r["at"] != "start"]) - both)
    say("first_differing", **(first or {"none": True}))
    for f in sorted({r["f"] for r in ra}):
        eq = [r["at"] for r in ra if r["f"] == f and (f, r["at"]) in kb and r["sha"] == kb[(f, r["at"])]["sha"]]
        hit = per_f.get(f)
        say(
            "forward",
            f=f,
            equal_points=len(eq) - 1,
            differing_points=hit["n"] if hit else 0,
            first=hit["first"]["at"] if hit else None,
        )
    # Program count steps: a point that adds a different number of programs in the two set-ups.
    steps = {}
    for setup, rs in ((A, ra), (B, rb)):
        last = None
        for r in rs:
            if r.get("pc") is not None and last is not None:
                steps.setdefault((r["f"], r["at"]), {})[setup] = r["pc"] - last
            last = r.get("pc", last)
    odd = [{"f": k[0], "at": k[1], **v} for k, v in steps.items() if len(v) == 2 and v[A] != v[B]]
    total = {s: sum(v.get(s, 0) for k, v in steps.items() if k[0] == 0) for s in (A, B)}
    say("program_steps", differ=len(odd), first=odd[:12], added_in_forward_0=total)
    # The size of the difference: at the first differing point, along the blocks of that forward, at each output.
    if first:
        f = first["f"]
        za, zb = np.load(OUT / f"fwd-{A}-f{f}.npz"), np.load(OUT / f"fwd-{B}-f{f}.npz")
        key = first["at"].replace("/", "_")
        if key in za.files and key in zb.files:
            say("size_first_point", f=f, at=first["at"], sample=size(za[key], zb[key]))
        walk = []
        for r in ra:
            if r["f"] == f and r["lvl"] in ("blk", "sub") and r["at"] in za.files and r["at"] in zb.files:
                s = size(za[r["at"]], zb[r["at"]])
                if s.get("differ"):
                    walk.append([r["at"], round(s["rel_rms"], 6) if s.get("rel_rms") is not None else None])
        say("size_along_blocks", f=f, n=len(walk), head=walk[:10], tail=walk[-4:])
    for f in sorted({r["f"] for r in ra}):
        pa, pb = OUT / f"fwd-{A}-f{f}.npz", OUT / f"fwd-{B}-f{f}.npz"
        if pa.exists() and pb.exists():
            za, zb = np.load(pa), np.load(pb)
            for key in [k for k in za.files if k.startswith("full.") and k in zb.files]:
                say("size_output", f=f, at=key[5:], **size(za[key], zb[key]))


def clips():
    fa, fb = OUT / f"clip-{A}-frames.npy", OUT / f"clip-{B}-frames.npy"
    if fa.exists() and fb.exists():
        x, y = np.load(fa, mmap_mode="r"), np.load(fb, mmap_mode="r")
        if x.shape != y.shape:
            say("pictures", shapes=[list(x.shape), list(y.shape)])
        else:
            peak = 255.0 if x.dtype == np.uint8 else float(max(np.abs(x).max(), np.abs(y).max()) or 1.0)
            mse, sx, sy, sxx, syy, sxy, n, differ = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
            for i in range(x.shape[0]):
                a, b = np.asarray(x[i], np.float64).ravel(), np.asarray(y[i], np.float64).ravel()
                d = a - b
                mse.append(float(np.mean(d * d)))
                differ += int((d != 0).sum())
                sx, sy, sxx, syy, sxy, n = (
                    sx + a.sum(),
                    sy + b.sum(),
                    sxx + (a * a).sum(),
                    syy + (b * b).sum(),
                    sxy + (a * b).sum(),
                    n + a.size,
                )
            psnr = [float(10 * np.log10(peak * peak / m)) if m else None for m in mse]
            alln = float(np.mean(mse))
            cov = sxy / n - (sx / n) * (sy / n)
            var = (sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2)
            worst = int(np.argmax(mse))
            say(
                "pictures",
                shape=list(x.shape),
                dtype=str(x.dtype),
                psnr_db=float(10 * np.log10(peak * peak / alln)) if alln else None,
                worst_frame=worst,
                worst_psnr_db=psnr[worst],
                first_frame_psnr_db=psnr[0],
                psnr_frames_8_24_120=[psnr[i] if i < len(psnr) else None for i in (8, 24, 120)],
                pcc=float(cov / np.sqrt(var)) if var > 0 else None,
                values_differ=differ,
                values=n,
            )
    sa, sb = OUT / f"clip-{A}-sound.npy", OUT / f"clip-{B}-sound.npy"
    if sa.exists() and sb.exists():
        x, y = np.load(sa), np.load(sb)
        say("sound", shape=list(x.shape), **size(x, y))


for part in (forwards, clips):
    try:
        part()
    except Exception as exc:  # noqa: BLE001 (one part failing still leaves the other's rows)
        say("error", part=part.__name__, error=f"{type(exc).__name__}: {str(exc)[:200]}")
