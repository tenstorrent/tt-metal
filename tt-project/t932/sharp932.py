"""t932: per-frame sharpness of each clip pair (off against a cached arm), for the look part of the verdict.

A cached clip can show a soft frame where the uncached one is sharp (f243 det_fl2v_ex2_s2, frame 30). This tells a
clip that is softer overall from one whose motion blur only falls on other frames: sharpness = variance of the
4-neighbour Laplacian of the luma at 672x384, per frame; per clip its mean, 10th percentile and minimum.

  tt-project/harness/bin/fasth3-cpu <python> -I tt-project/t932/sharp932.py <frames> [arm]   (T932_O: another out folder)
Writes <out>/sharp.json and prints one line per pair and one per mode.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

import numpy as np

W, H = 672, 384


def sharp(path):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(path), "-vf", f"scale={W}:{H}",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
    lap = 4 * y[:, 1:-1, 1:-1] - y[:, :-2, 1:-1] - y[:, 2:, 1:-1] - y[:, 1:-1, :-2] - y[:, 1:-1, 2:]
    return lap.reshape(len(y), -1).var(axis=1)


def main(frames, arm="0.06276"):
    out = Path(os.environ.get("T932_O", f"/home/smarton/fasth3/data/t932/out/f{frames}"))
    res, by_mode = {}, {}
    for off in sorted(out.glob("*_off.mp4")):
        tag = off.name[: -len("_off.mp4")]
        on = out / f"{tag}_{arm}.mp4"
        if not on.exists():
            continue
        a, b = sharp(off), sharp(on)
        row = {k: {"mean": float(v.mean()), "p10": float(np.percentile(v, 10)), "min": float(v.min()),
                   "argmin": int(v.argmin())} for k, v in (("off", a), ("on", b))}
        row["ratio_mean"] = row["on"]["mean"] / row["off"]["mean"]
        row["ratio_p10"] = row["on"]["p10"] / row["off"]["p10"]
        row["per_frame"] = {"off": [round(float(x), 1) for x in a], "on": [round(float(x), 1) for x in b]}
        res[tag] = row
        by_mode.setdefault(tag.split("_")[0], []).append(row)
        print(f"SHARP f{frames} {tag}: mean off {row['off']['mean']:.0f} on {row['on']['mean']:.0f} "
              f"(x{row['ratio_mean']:.2f}) | p10 off {row['off']['p10']:.0f} on {row['on']['p10']:.0f} "
              f"(x{row['ratio_p10']:.2f}) | min off {row['off']['min']:.0f}@{row['off']['argmin']} "
              f"on {row['on']['min']:.0f}@{row['on']['argmin']}")
    for mode, rows in sorted(by_mode.items()):
        print(f"SHARP f{frames} {mode} n={len(rows)}: mean ratio on/off {mean(r['ratio_mean'] for r in rows):.3f} "
              f"[{min(r['ratio_mean'] for r in rows):.2f}, {max(r['ratio_mean'] for r in rows):.2f}], "
              f"p10 ratio {mean(r['ratio_p10'] for r in rows):.3f} "
              f"[{min(r['ratio_p10'] for r in rows):.2f}, {max(r['ratio_p10'] for r in rows):.2f}]")
    (out / "sharp.json").write_text(json.dumps({"arm": arm, "size": [W, H], "pairs": res}))


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:3])
