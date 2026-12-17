#!/usr/bin/env python3
"""task 2065: picture and sound rows of the sinks pair against task 2058's dense as-served clips (arm ohd).

Rows only, no verdict. Per arm (nosink = his Sol settings, sink = the same + H3_SOL_SINKS=1) and seed:
PSNR of the luma plane against the dense clip (peak 255), the still-area frame difference (h3_clip_measures'
still_flicker: mean |frame n+1 - frame n| on the pixels that stay put) of the arm and of dense, luma at frames
8 / 24 / 120 / last against dense, the sound (loudness, clipped samples, floor) and, on first + last, frame 0 and
the last frame against their pictures. The background ratio comes from bgstab.py (post2065.sh).
The still-area difference counts subject and camera motion that the mask lets through: no arm ends on it alone.

usage: measure2065.py <st|se> [--out rows.jsonl]     (run through fasth3-cpu)
"""
import json
import sys
from pathlib import Path

import numpy as np

Q = Path("/home/smarton/fasth3/data/t2065")
D58 = Path("/home/smarton/fasth3/data/t2058/out")
PIC = Path("/home/smarton/fasth3/data/exabox/stage-b03u08-1210T085607")
sys.path.insert(0, str(Q / "tree-11f4a10239ba/models/tt_dit/tests/models/ltx/tools"))
import h3_clip_measures as hm  # noqa: E402

W, H = 1344, 768
CASE = {"st": "st1-n243-t", "se": "ex4-n243-e"}
LUMA_HEAD = "luma lines are read on raw clips; the serving host corrects them for users"


def phase_dir(phase):
    c = Q / "out" / f"complete-{phase}"
    if not c.exists():
        raise SystemExit(f"measure2065: {phase} is not complete")
    return Q / "out" / f"{phase}-{c.read_text().split()[1]}"


def luma(path, frames):
    return np.fromfile(path, dtype=np.uint8).reshape(frames, H * 3 // 2, W)[:, :H].astype(np.float32)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def sound(path, rate=32000):
    a = np.load(path).astype(np.float64)
    win = rate // 20  # 50 ms
    mono = a.mean(axis=0)
    n = len(mono) // win
    r = np.sqrt((mono[: n * win].reshape(n, win) ** 2).mean(axis=1)) + 1e-9
    db = lambda v: round(float(20 * np.log10(v + 1e-9)), 2)
    return {
        "rms_dbfs": db(np.sqrt((a**2).mean())),
        "peak": round(float(np.abs(a).max()), 4),
        "clipped": int((np.abs(a) >= 0.999).sum()),
        "floor_dbfs": db(np.percentile(r, 5)),
        "seconds": round(a.shape[-1] / rate, 3),
    }


def against_picture(frame, pic):
    p = hm.picture_luma(pic, W, H, full_range=False)
    return {
        "pcc": round(float(np.corrcoef(frame.ravel(), p.ravel())[0, 1]), 4),
        "luma_minus_picture": round(float((frame - p).mean()), 2),
        "psnr": round(psnr(frame, p), 2),
    }


def main():
    phase = sys.argv[1]
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Q / "out" / f"measures-{phase}.jsonl"
    d, case, rows = phase_dir(phase), CASE[phase], []
    for seed in (42, 43, 44):
        tok = f"{case}-s{seed}"
        dj = json.loads((D58 / "ohd" / f"ohd-{tok}.json").read_text())
        yd = luma(D58 / "ohd" / "frames" / f"ohd-{tok}.yuv", dj["frames"])
        fd = hm.still_flicker(yd)
        sd = sound(D58 / "ohd" / f"ohd-{tok}.audio.npy")
        oc = json.loads((D58 / "ohc" / f"ohc-{tok}.json").read_text())
        ys = {}
        for arm in ("nosink", "sink"):
            rj = json.loads((d / f"{arm}-{tok}.json").read_text())
            y = ys[arm] = luma(d / "frames" / f"{arm}-{tok}.yuv", rj["frames"])
            idx = [8, 24, 120, len(y) - 1]
            fa = hm.still_flicker(y)
            row = {
                "phase": phase,
                "token": tok,
                "arm": arm,
                "seed": seed,
                "job": rj.get("job"),
                "frames_sha256_12": rj["frames_sha256"][:12],
                "psnr_luma_vs_dense": round(psnr(y, yd), 2),
                "psnr_luma_vs_dense_worst_frame": round(min(psnr(y[i], yd[i]) for i in range(len(y))), 2),
                "still_diff": round(fa, 4),
                "still_diff_dense": round(fd, 4),
                "still_diff_ratio": round(fa / fd, 3),
                "luma_frames": idx,
                "luma": [round(float(y[i].mean()), 2) for i in idx],
                "luma_minus_dense": [round(float(y[i].mean() - yd[i].mean()), 2) for i in idx],
                "luma_head": LUMA_HEAD,
                "sound": sound(d / f"{arm}-{tok}.audio.npy"),
                "sound_dense": sd,
            }
            if arm == "nosink":
                row["frames_equal_2058_ohc"] = rj["frames_sha256"] == oc["frames_sha256"]
            if phase == "se":
                row["frame0_vs_first_picture"] = against_picture(y[0], PIC / "ex4-first.png")
                row["last_vs_last_picture"] = against_picture(y[-1], PIC / "ex4-last.png")
                row["dense_frame0_vs_first_picture"] = against_picture(yd[0], PIC / "ex4-first.png")
                row["dense_last_vs_last_picture"] = against_picture(yd[-1], PIC / "ex4-last.png")
            rows.append(row)
        rows[-1]["psnr_luma_vs_nosink"] = round(psnr(ys["sink"], ys["nosink"]), 2)
        del ys, yd
    dflt = d / f"default-{case}-s42.json"
    if dflt.exists():
        a = json.loads(dflt.read_text())["frames_sha256"]
        b = json.loads((D58 / "ohd" / f"ohd-{case}-s42.json").read_text())["frames_sha256"]
        rows.append(
            {
                "phase": phase,
                "token": f"{case}-s42",
                "arm": "default",
                "frames_sha256_12": a[:12],
                "frames_equal_2058_dense": a == b,
            }
        )
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(LUMA_HEAD)
    for r in rows:
        if r["arm"] == "default":
            print(
                f"default {r['token']}: frames equal task 2058's dense clip: {r['frames_equal_2058_dense']} ({r['frames_sha256_12']})"
            )
            continue
        s, sd = r["sound"], r["sound_dense"]
        line = (
            f"{r['arm']} s{r['seed']}: PSNR vs dense {r['psnr_luma_vs_dense']} dB (worst frame {r['psnr_luma_vs_dense_worst_frame']}), "
            f"still diff {r['still_diff']} (dense {r['still_diff_dense']}, x{r['still_diff_ratio']}), luma minus dense at "
            f"{r['luma_frames']} {r['luma_minus_dense']}, sound {s['rms_dbfs']} dBFS clipped {s['clipped']} floor {s['floor_dbfs']} "
            f"(dense {sd['rms_dbfs']} / {sd['clipped']} / {sd['floor_dbfs']})"
        )
        if "psnr_luma_vs_nosink" in r:
            line += f", PSNR vs nosink {r['psnr_luma_vs_nosink']} dB"
        if "frames_equal_2058_ohc" in r:
            line += f", frames equal 2058's ohc: {r['frames_equal_2058_ohc']}"
        if phase == "se":
            a, b = r["frame0_vs_first_picture"], r["last_vs_last_picture"]
            line += f", frame 0 vs picture pcc {a['pcc']} luma {a['luma_minus_picture']:+}, last vs picture pcc {b['pcc']} luma {b['luma_minus_picture']:+}"
        print(line)
    print(f"rows: {out}")


if __name__ == "__main__":
    main()
