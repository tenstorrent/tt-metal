"""cmp1227.py <device clip stem under out/lxd> <CPU reference folder>: CPU only, no model. Sets the device clip's final
latent rows (drive_t1227.py's <stem>.rows.npy: the pictures' rows, then the video's, as the VAE decode got them) beside
the final latent of the CPU run with the authors' code (ref1227.py's forward00-03.pt: input x, output v and time of each
forward). The CPU's final latent is forward 4's Euler step taken to the end. Prints one JSON line: whether the two runs
began from the same noise in the same row order, the PCC and RMS difference of the final video rows over the whole clip
and per latent frame, and the same for the pictures' own rows (the two VAE encodes). Nothing here times anything."""
import json
import sys

import numpy as np
import torch

stem, ref = sys.argv[1], sys.argv[2]
rows = np.load(stem + ".rows.npy").astype(np.float64)
noise = np.load(stem + ".noise-video.npy").astype(np.float64)
rec = json.load(open(stem + ".json"))
f = [torch.load(f"{ref}/forward{i:02d}.pt") for i in range(4)]
X = [x["x"][0].double().numpy() for x in f]
V = [x["v"][0].double().numpy() for x in f]
assert X[0].shape == rows.shape, (X[0].shape, rows.shape)
nc = rows.shape[0] - noise.shape[0]  # the pictures' rows come first
tv = [float(x["timestep"][0]) for x in f]  # the video rows' time in the authors' loop (element 0; then audio, then the pictures' 0.999): 0 noise, 1 clean
step = {s: float(np.abs(X[0][nc:] + s * (tv[1] - tv[0]) * V[0][nc:] - X[1][nc:]).max()) for s in (1.0, -1.0)}
sign = min(step, key=step.get)
final = X[3][nc:] + sign * (1.0 - tv[3]) * V[3][nc:]


def pcc(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def rms(a):
    return float(np.sqrt((a * a).mean()))


same_order = float(np.abs(X[0][nc:] - noise).max())
dev = rows[nc:]
per = 112 if dev.shape[0] % 112 == 0 else dev.shape[0]  # rows per latent frame at 448x256
frames = dev.shape[0] // per
d3, c3 = dev.reshape(frames, per, -1), final.reshape(frames, per, -1)
out = {
    "device": stem.split("/")[-1], "cpu": ref.rstrip("/").split("/")[-1], "rows": list(rows.shape), "picture_rows": nc,
    "device_video_sigmas": rec.get("request", {}).get("video_sigmas") or rec.get("video_sigmas"), "cpu_video_times": [round(t, 4) for t in tv],
    "cpu_euler_check_max_abs": {("+" if s > 0 else "-"): round(e, 6) for s, e in step.items()},
    "start_noise_max_abs_diff": round(same_order, 6),
    "video": {"pcc": round(pcc(dev, final), 4), "rms_diff": round(rms(dev - final), 4), "rms_device": round(rms(dev), 4), "rms_cpu": round(rms(final), 4),
              "mean_device": round(float(dev.mean()), 4), "mean_cpu": round(float(final.mean()), 4)},
    "video_pcc_per_latent_frame": [round(pcc(d3[i], c3[i]), 3) for i in range(frames)],
    "video_mean_diff_per_latent_frame": [round(float((d3[i] - c3[i]).mean()), 4) for i in range(frames)],
    "pictures": {"pcc": round(pcc(rows[:nc], X[3][:nc]), 4), "rms_diff": round(rms(rows[:nc] - X[3][:nc]), 4), "rms_cpu": round(rms(X[3][:nc]), 4)} if nc else None,
}
print(json.dumps(out))
