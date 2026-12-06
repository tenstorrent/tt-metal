#!/usr/bin/env python3
"""Task 1388: seam row of arm h3o (one pass, 3 forwards on nodes 0 10 21 32, decoded with the 32 px tile overlap)
against h3t's clip of the same seed (same request, the 64 px overlap the 3-forward request gets today), as RULE-2P's
addition of 01:20 PST 12-06 orders. Per seed, from the records and the lossless frames (yuv420p, 1344x768):
  - the latent hashes (they must be equal: only the decode differs),
  - PSNR and PCC of the luma over the clip, the worst frame, PSNR over all planes,
  - where the difference sits: the 8 px column and row bands with the largest mean luma difference against the
    median band (a seam shows as a few bands far over the median),
  - decode seconds of both records.
Then the rows both arms' tables already hold against the same served clips (head fur, brightness, flicker ratios,
background), side by side from verdict-h3o.json and verdict-h3t-3seeds.json (h3t on seeds 42 43 44).
Usage: seam1388.py [SEED...]   (default 42 43 44). Prints the row (the caller keeps it as SEAM-h3o.txt) and writes
rows/seam-h3o.json.
"""
import os
import json
import pathlib
import sys

import numpy as np

OUT = pathlib.Path("/home/smarton/fasth3/data/t1388/out/q7a")
G = pathlib.Path("/home/smarton/fasth3/private/blur-olderos/twopass")
W, H = 1344, 768
# SEAM_A / SEAM_B: another pair (h3c / h3co, RULE-H3C10.txt); SEAM_VA / SEAM_VB: the pair's verdict files
A, B = os.environ.get("SEAM_A", "h3t"), os.environ.get("SEAM_B", "h3o")
VA, VB = os.environ.get("SEAM_VA", "verdict-h3t-3seeds.json"), os.environ.get("SEAM_VB", "verdict-h3o.json")


def stem(arm, s):
    return f"q7a-ex4fl-10-{arm}-s{s}"


def rec(arm, s):
    p = OUT / f"{stem(arm, s)}.json"
    return json.loads(p.read_text()) if p.exists() else None


def frames(arm, s, r):
    shape = tuple(r["raw"]["shape"])
    return np.memmap(OUT / f"{stem(arm, s)}.yuv", dtype=np.uint8, mode="r", shape=shape)


def psnr(mse):
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def bands(v, n=8):
    m = v[: len(v) // n * n].reshape(-1, n).mean(1)
    med = float(np.median(m)) or 1e-9
    top = np.argsort(m)[::-1][:4]
    return ", ".join("%d-%d: %.2f (x%.1f)" % (i * n, i * n + n - 1, m[i], m[i] / med) for i in top), med


def one(s):
    ra, rb = rec(A, s), rec(B, s)
    if not ra or not rb:
        print("seed %d: no record of %s" % (s, A if not ra else B))
        return None
    same = ra.get("latent_sha256") == rb.get("latent_sha256")
    fa, fb = frames(A, s, ra), frames(B, s, rb)
    n = min(len(fa), len(fb))
    sse_y = sse_all = 0.0
    worst = (1e9, -1)
    col = np.zeros(W)
    row = np.zeros(H)
    sa = sb = saa = sbb = sab = 0.0
    for i in range(n):
        a = fa[i].astype(np.float64)
        b = fb[i].astype(np.float64)
        d = a - b
        y = d[:H]
        e = float((y**2).mean())
        sse_y += e
        sse_all += float((d**2).mean())
        p = psnr(e)
        if p < worst[0]:
            worst = (p, i)
        ay = np.abs(y)
        col += ay.mean(0)
        row += ay.mean(1)
        ya, yb = a[:H], b[:H]
        sa += ya.sum()
        sb += yb.sum()
        saa += (ya**2).sum()
        sbb += (yb**2).sum()
        sab += (ya * yb).sum()
    cnt = n * H * W
    cov = sab / cnt - sa / cnt * sb / cnt
    pcc = cov / np.sqrt((saa / cnt - (sa / cnt) ** 2) * (sbb / cnt - (sb / cnt) ** 2))
    cb, cmed = bands(col / n)
    rb_, rmed = bands(row / n)
    out = {
        "seed": s,
        "latent_equal": same,
        "psnr_y": round(psnr(sse_y / n), 2),
        "psnr_all": round(psnr(sse_all / n), 2),
        "psnr_y_worst": round(worst[0], 2),
        "worst_frame": worst[1],
        "pcc_y": round(float(pcc), 5),
        "decode_s": {A: ra.get("sections_s", {}).get("vae"), B: rb.get("sections_s", {}).get("vae")},
        "timed": {A: ra.get("timed"), B: rb.get("timed")},
    }
    print("seed %d: latent %s; luma PSNR %.2f dB (worst frame %d: %.2f dB), all planes %.2f dB, luma PCC %.5f" % (
        s, "equal" if same else "NOT EQUAL (%s / %s)" % (str(ra.get("latent_sha256"))[:16], str(rb.get("latent_sha256"))[:16]),
        out["psnr_y"], worst[1], worst[0], out["psnr_all"], pcc))
    print("    mean luma difference by 8 px column band, largest (grey levels, x median %.2f): %s" % (cmed, cb))
    print("    by 8 px row band (x median %.2f): %s" % (rmed, rb_))
    print("    decode seconds: %s %s%s, %s %s%s; request_env of %s: %s" % (
        A, ra.get("sections_s", {}).get("vae"), "" if ra.get("timed") else " (first clip of its arm, not timed)",
        B, rb.get("sections_s", {}).get("vae"), "" if rb.get("timed") else " (first clip of its arm, not timed)",
        B, json.dumps(rb.get("request_env"))[:200]))
    return out


def short(x):
    if isinstance(x, float):
        return "%.3f" % x
    if isinstance(x, list):
        return "[" + ", ".join(short(v) for v in x) + "]"
    if isinstance(x, dict):
        return "{" + ", ".join("%s: %s" % (k, short(v)) for k, v in x.items()) + "}"
    return str(x)


def tables():
    va = G / VA
    vb = G / VB
    if not va.exists() or not vb.exists():
        print("tables: %s or %s is missing" % (va.name, vb.name))
        return
    a, b = json.loads(va.read_text()), json.loads(vb.read_text())
    print("Rows of both arms against the same served clips (seeds %s / %s):" % (a.get("seeds"), b.get("seeds")))
    for key, what in (("d", "head fur raw, frames 8 / 24 / 120"), ("j", "blur line"), ("c1", "fur flicker"),
                      ("c2", "fur flicker, second window"), ("f", "leaves flicker"), ("e1_raw", "brightness raw"),
                      ("e1_as8", "brightness as served"), ("a1", "head ducks"), ("a2", "head travels further"),
                      ("b", "pose"), ("bgstab", "background against served"), ("last", "last frame dB")):
        xa = {k: v for k, v in (a.get(key) or {}).items() if k not in ("console", "line")} if isinstance(a.get(key), dict) else a.get(key)
        xb = {k: v for k, v in (b.get(key) or {}).items() if k not in ("console", "line")} if isinstance(b.get(key), dict) else b.get(key)
        print("  %s (%s):\n      %s %s\n      %s %s" % (key, what, A, short(xa)[:260], B, short(xb)[:260]))
    for name, v in ((A, a), (B, b)):
        six = v.get("six") or {}
        print("  six conditions %s: misses %s; flicker ratios %s; pose jumps %s" % (
            name, six.get("misses"), short(six.get("flicker_ratios")), six.get("pose_jumps")))
        sec = (v.get("seconds") or {}).get(name) or {}
        print("  seconds %s: clip %s, decode %s, device part %s, n %s" % (
            name, sec.get("clip"), sec.get("decode"), sec.get("dec_device"), sec.get("n")))


def main():
    seeds = [int(x) for x in sys.argv[1:]] or [42, 43, 44]
    print("Seam row: %s (32 px decode tile overlap) against %s (64 px), old Eros 10 s first+last, 3 forwards on nodes %s" % (
        B, A, "0 8 24 32" if A == "h3c" else "0 10 21 32"))
    rows = [r for r in (one(s) for s in seeds) if r]
    if rows:
        print("all seeds: latents %s; luma PSNR min %.2f mean %.2f dB; PCC min %.5f" % (
            "equal" if all(r["latent_equal"] for r in rows) else "NOT all equal",
            min(r["psnr_y"] for r in rows), sum(r["psnr_y"] for r in rows) / len(rows), min(r["pcc_y"] for r in rows)))
        (G / "rows" / ("seam-%s.json" % B)).write_text(json.dumps(rows, indent=1))
    tables()


if __name__ == "__main__":
    main()
