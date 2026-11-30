"""t1025: the numbers beside the look (NOTES.md: reported per cell, not part of the look).

first1025.py frames <cell>...  first pass of the default against dense of the same seed: PSNR and PCC over every 6th
                               frame at full size (RGB), and the cosine of the two raw waveforms (.audio.npy);
                               writes <post>/first-<cell>.json (a rerun keeps what it has)
first1025.py table             per cell: clip times of the timed clips with their reconcile (first step, the other
                               steps by kind, the stages, the residue), the first pass, VBench from <post>/vb/ (the
                               default against dense: within spread = |gap| <= dense's seed sd; lower = beyond it and
                               over 2 x the gap's standard error, t979/vbsum979.py's rule), the background rows of
                               <post>/bg/ (a pair counts when both cameras move 0.5 px a frame or more and within 3x;
                               the line is 1 + twice dense's seed-to-seed sd/mean of swim_mean; NOTES.md's per-cell
                               clause), the audio flags of t1007/audioq1007.py; writes <post>/cells.txt and cells.json
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1025/first1025.py frames <cell>...
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

OUT = Path("/home/smarton/fasth3/data/t1025/out-land-9cf21b09f31b")
POST = Path("/home/smarton/fasth3/data/t1025/post")
AUDIO = Path("/home/smarton/fasth3/data/t1007/post/audio")
CELLS = ("t2va-mystic-i2v-10s-8", "t2va-mystic-t2v-10s-8", "t2va-mystic-i2v-6s-8", "t2va-mystic-i2v-10s-4", "t2va-mystic-t2v-10s-4")
SEEDS = (4243, 4249, 4255, 4261)
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
W, H, EVERY = 1344, 768, 6


def sampled(mp4):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", str(mp4), "-an", "-vf", f"select=not(mod(n\\,{EVERY}))",
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], stdout=subprocess.PIPE)
    while len(b := p.stdout.read(W * H * 3)) == W * H * 3:
        yield np.frombuffer(b, np.uint8).astype(np.float64)
    p.wait()


def frames(cell):
    out = POST / f"first-{cell}.json"
    got = json.loads(out.read_text()) if out.exists() else {}
    for s in SEEDS:
        a, b = (OUT / cell / f"{arm}_s{s}" for arm in ("dense", "default"))
        if str(s) in got or not (a.with_suffix(".mp4").exists() and b.with_suffix(".mp4").exists()):
            continue
        n = sx = sy = sxx = syy = sxy = sse = 0.0
        for x, y in zip(sampled(a.with_suffix(".mp4")), sampled(b.with_suffix(".mp4"))):
            n, sx, sy, sxx, syy, sxy, sse = n + x.size, sx + x.sum(), sy + y.sum(), sxx + (x * x).sum(), syy + (y * y).sum(), sxy + (x * y).sum(), sse + ((x - y) ** 2).sum()
        cov, vx, vy = sxy / n - sx * sy / n**2, sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
        u, v = (np.load(str(p) + ".audio.npy").astype(np.float64).ravel() for p in (a, b))
        m = min(u.size, v.size)
        got[str(s)] = {"psnr": float(10 * np.log10(255**2 / (sse / n))), "pcc": float(cov / (vx * vy) ** 0.5),
                       "audio_cos": float(u[:m] @ v[:m] / (np.linalg.norm(u[:m]) * np.linalg.norm(v[:m])))}
        out.write_text(json.dumps(got, indent=1))
        print(cell, s, got[str(s)], flush=True)


def times(cell):
    rows = [json.loads(l) for l in (OUT / cell / "results.jsonl").read_text().splitlines()]
    res = {}
    for arm in ("dense", "default"):
        t = [r for r in rows if r["arm"] == arm and r.get("kind") == "timed"]
        if not t:
            continue
        flags = t[0]["sol_flags"] if arm == "default" else "d" * len(t[0]["step_end_s"])
        steps = {"d": [], "s": []}
        for r in t:
            for k, (p, q) in zip(flags[1:], zip(r["step_end_s"], r["step_end_s"][1:])):
                steps[k].append(q - p)
        sec = {k: mean(r["sections_s"].get(k, 0.0) for r in t) for k in ("encoder", "vae_encode", "denoising", "audio", "vae")}
        first, wall = mean(r["step_end_s"][0] for r in t), mean(r["wall_s"] for r in t)
        nd, ns = flags[1:].count("d"), flags[1:].count("s")
        d, s = mean(steps["d"]) if steps["d"] else 0.0, mean(steps["s"]) if steps["s"] else 0.0
        res[arm] = {"n": len(t), "wall": wall, "wall_min": min(r["wall_s"] for r in t), "wall_max": max(r["wall_s"] for r in t), "flags": flags,
                    "first_step_end": first, "dense_step": d, "sparse_step": s, "steps_sum": first + nd * d + ns * s, **sec,
                    "residue": wall - sum(sec.values()), "sol": t[0].get("sol")}
    return res


def vbench(cell):
    got = {arm: {} for arm in ("dense", "default")}
    for arm in got:
        for s in SEEDS:
            log = POST / "vb" / cell / f"{arm}_s{s}.log"
            vb = [l for l in log.read_text().splitlines() if l.startswith("VB ")] if log.exists() else []
            if vb:
                got[arm][s] = json.loads(vb[-1][3:])
    res = {}
    for dim in DIMS:
        both = [s for s in SEEDS if dim in got["dense"].get(s, {}) and dim in got["default"].get(s, {})]
        if len(both) < 2:
            res[dim] = {"n": len(both), "verdict": None}
            continue
        dv, gaps = [got["dense"][s][dim] for s in both], [got["default"][s][dim] - got["dense"][s][dim] for s in both]
        gap, sd, se = mean(gaps), stdev(dv), stdev(gaps) / len(gaps) ** 0.5
        verdict = "within spread" if abs(gap) <= sd else ("lower" if gap < 0 else "higher") if abs(gap) > 2 * se else "outside spread, not significant"
        res[dim] = {"n": len(both), "dense": mean(dv), "default": mean(dv) + gap, "gap": gap, "seed_sd": sd, "gap_se": se, "verdict": verdict}
    return res


def background(cell):
    f = POST / "bg" / f"{cell}.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    rows = [r for r in rows if r.get("valid")]
    if not rows:
        return None
    sw = [r["dense"]["swim_mean"] for r in rows]
    line = 1 + 2 * stdev(sw) / mean(sw) if len(sw) > 1 else None
    cnt = [r for r in rows if min(r["dense"]["cam_px"], r["arm"]["own"]["cam_px"]) >= 0.5 and max(r["dense"]["cam_px"], r["arm"]["own"]["cam_px"]) <= 3 * min(r["dense"]["cam_px"], r["arm"]["own"]["cam_px"])]
    res = {"pairs": len(rows), "counted": len(cnt), "line": line, "ratio_own_all": mean(r["ratio_own"] for r in rows),
           "per_seed": {r["label"]: {"ratio_own": r["ratio_own"], "dense_swim": r["dense"]["swim_mean"], "arm_swim": r["arm"]["own"]["swim_mean"],
                                     "dense_cam": r["dense"]["cam_px"], "arm_cam": r["arm"]["own"]["cam_px"], "static": [r["dense"]["static_frac"], r["arm"]["static_frac"]]} for r in rows}}
    if len(cnt) >= 2:
        ratio, diff = mean(r["ratio_own"] for r in cnt), mean(r["arm"]["own"]["swim_mean"] - r["dense"]["swim_mean"] for r in cnt)
        res.update(ratio_own=ratio, diff_px=diff, fails=bool(line is not None and ratio > line and diff > 0.1))
    return res


def table():
    out, lines = {}, []
    for cell in CELLS:
        if not (OUT / cell / "results.jsonl").exists():
            continue
        c = out[cell] = {"times": times(cell), "vbench": vbench(cell), "background": background(cell)}
        f, a = POST / f"first-{cell}.json", AUDIO / f"t1025-{cell}" / "audio.json"
        c["first"] = json.loads(f.read_text()) if f.exists() else {}
        c["audio_file"] = str(a.with_suffix(".txt")) if a.exists() else None
        lines.append(cell)
        for arm, t in c["times"].items():
            nd, ns = t["flags"][1:].count("d"), t["flags"][1:].count("s")
            lines.append(f"  {arm:7s} clip {t['wall']:.2f} s ({t['wall_min']:.2f}-{t['wall_max']:.2f}, {t['n']} timed clips), steps {t['flags']}: first step end {t['first_step_end']:.2f}"
                         f" + {nd} x {t['dense_step']:.3f} + {ns} x {t['sparse_step']:.3f} = {t['steps_sum']:.2f} (denoising {t['denoising']:.2f}); encoder {t['encoder']:.2f},"
                         f" vae_encode {t['vae_encode']:.2f}, audio {t['audio']:.2f}, vae {t['vae']:.2f}; residue between the stages {t['residue']:.2f} s")
        if c["first"]:
            lines.append("  first pass, default against dense (never a verdict): " + "; ".join(f"s{s} PSNR {v['psnr']:.1f} dB, PCC {v['pcc']:.3f}, audio cosine {v['audio_cos']:.3f}" for s, v in sorted(c["first"].items())))
        for dim, v in c["vbench"].items():
            lines.append(f"  VBench {dim}: " + (f"dense {v['dense']:.4f}, default {v['default']:.4f}, gap {v['gap']:+.4f} (dense's seed sd {v['seed_sd']:.4f}, gap se {v['gap_se']:.4f}): {v['verdict']}" if v["verdict"] else f"pending ({v['n']} pairs scored)"))
        b = c["background"]
        if b:
            per = "; ".join(f"{k} ratio_own {v['ratio_own']:.2f} (cameras {v['dense_cam']:.2f} / {v['arm_cam']:.2f} px)" for k, v in sorted(b["per_seed"].items()))
            rule = f"counted mean ratio_own {b['ratio_own']:.2f}, difference {b['diff_px']:+.3f} px a frame: {'FAILS' if b['fails'] else 'holds'}" if "fails" in b else "under 2 counted pairs: the rule cannot fail here"
            lines.append(f"  background: {b['counted']} of {b['pairs']} pairs count, line {b['line']:.2f}, {rule}; {per}")
        if c["audio_file"]:
            lines.append(f"  audio: {c['audio_file']}")
    (POST / "cells.json").write_text(json.dumps(out, indent=1))
    (POST / "cells.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        for c in sys.argv[2:]:
            frames(c)
