#!/usr/bin/env python3
"""t924 post step (CPU, after the device jobs; run with `python -I`): Sol-H3-VAE's saved frames as yuv420p planes
(the format today's decoder exports), an mp4 of each of the 4 saved clips (2 seeds x 2 decoders, #915's encode
settings), the first-pass luma PSNR of Sol against today's decoder, and the timing medians -> summary.json.
"""
import argparse
import importlib.util
import json
import os
import statistics
import subprocess

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--solref", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
torch.set_num_threads(4)
spec = importlib.util.spec_from_file_location("solref915", args.solref)
solref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solref)
out = args.out


def encode(planes, path, h, w):
    cmd = ["/usr/bin/ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
           "-r", "24", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-threads", "4",
           "-pix_fmt", "yuv420p", "-colorspace", "smpte170m", "-color_range", "tv", "-movflags", "+faststart",
           path + ".tmp.mp4"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    proc.stdin.write(np.ascontiguousarray(planes).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit(f"ffmpeg failed for {path}")
    os.replace(path + ".tmp.mp4", path)


summary = {"clips": {}, "time": {}}
for seed in (0, 1):
    name = f"c14_s{seed}"
    frames = np.load(f"{out}/sol/{name}.npy")  # (frames, H, W, 3) uint8
    f, h, w, _ = frames.shape
    sol = solref.rgb_to_yuv420(torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255)
    np.save(f"{out}/sol/{name}.yuv.npy", sol)
    today = np.load(f"{out}/today/{name}.npy")
    clip = {"sol": list(sol.shape), "today": list(today.shape)}
    encode(sol, f"{out}/sol/{name}.mp4", h, w)
    if today.shape == sol.shape:
        encode(today, f"{out}/today/{name}.mp4", h, w)
        mse = float(np.mean((sol[:, :h].astype(np.float64) - today[:, :h]) ** 2))
        clip["luma_psnr_db_sol_vs_today"] = round(10 * float(np.log10(255.0**2 / max(mse, 1e-12))), 2)
    summary["clips"][name] = clip
    print(f"[t924] {name}: {clip}", flush=True)

rows = [json.loads(line) for line in open(f"{out}/results.jsonl")]
summary["sol_load_s"] = [r["load_s"] for r in rows if "load_s" in r]
for arm in ("sol", "today"):
    steady = [r for r in rows if r.get("arm") == arm and r.get("rep", -1) >= 2]  # the first two decodes are warm-up
    if not steady:
        continue
    med = lambda values: round(statistics.median(values), 4)
    keys = set.intersection(*(set(r["profile"]) for r in steady))
    summary["time"][arm] = {
        "clips": len(steady),
        "wall_s": med([r["wall_s"] for r in steady]),
        "profile": {k: med([r["profile"][k] for r in steady]) for k in sorted(keys)},
        "host": {k: v for k, v in steady[-1].items() if k not in ("arm", "clip", "rep", "wall_s", "profile", "job")},
    }
pcc = json.load(open(f"{out}/pcc.json"))
summary["pcc"] = {
    "crop": pcc["crop"],
    "pixels": pcc.get("pixels"),
    "pixels_psnr_db": pcc.get("pixels_psnr_db"),
    "worst_x": pcc.get("worst_x"),
    "worst_g": pcc.get("worst_g"),
    "layers_under_0.99": [e for e in pcc["layers"] if min(e["x"], e["g"]) < 0.99],
}
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
print(json.dumps(summary["time"]), json.dumps(summary["pcc"]), flush=True)
