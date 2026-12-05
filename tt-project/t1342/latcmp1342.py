"""Task 1342: the CPU card clip's pass-2 latents beside the device twins' (after p1cmp1342.py's pass-1 lines).

  latcmp1342.py <the CPU run's folder> <the device clips' folder (out/)>

Two stages, each only where the CPU file exists: the upscaled latents (what pass 2 starts from, before its noise) and
the final latents (after the 3 full-size forwards, what the VAE decodes). The device rows (one row a 2x2 patch, in
t, h, w order; the last rows of NAME.lat.npy are the clip, the keyframe rows come first) are put in ComfyUI's layout
(C, T, H, W) as in p1cmp1342.py. Numbers only: PCC, the mean of the per-channel PCCs (unmoved by a per-channel scale and
offset), the mean absolute difference and the PCC of each latent frame; the two device twins against each other as the
yardstick; the pass-2 sigmas of both sides.
"""
import json
import sys
from pathlib import Path

import numpy as np

ref, out = Path(sys.argv[1]), Path(sys.argv[2])


def pcc(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def line(name, a, b):
    chan = float(np.mean([pcc(a[c], b[c]) for c in range(a.shape[0])]))
    frames = " ".join(f"{pcc(a[:, f], b[:, f]):.3f}" for f in range(a.shape[1]))
    return (f"{name}: PCC {pcc(a, b):.4f}, per-channel PCC {chan:.4f}, mean abs difference {np.abs(a - b).mean():.3f} "
            f"(std {a.std():.2f} and {b.std():.2f}), PCC by latent frame {frames}")


for title, cpu_name, suffix in (("upscaled latents (the start of pass 2, before its noise)", "p2-up-video.npy", "up"),
                                ("final latents (after the 3 full-size forwards)", "p2-latent-video.npy", "lat")):
    if not (ref / cpu_name).exists():
        print(f"{title}: the CPU file {cpu_name} is not there yet")
        continue
    cpu = np.load(ref / cpu_name, allow_pickle=False).astype(np.float64)
    if cpu.ndim != 5 or cpu.shape[0] != 1 or cpu.shape[3] % 2 or cpu.shape[4] % 2:
        print(f"{title}: not compared, the CPU latents have shape {cpu.shape}")
        continue
    cpu = cpu[0]
    C, F, H, W = cpu.shape
    twins = {}
    for label, name in (("all off", "full"), ("as served", "srv")):
        path = out / name / f"{name}-card.{suffix}.npy"
        if not path.exists():
            continue
        rows = np.load(path, allow_pickle=False).astype(np.float64)
        rows = rows.reshape(-1, rows.shape[-1])
        n = F * (H // 2) * (W // 2)
        if rows.shape[-1] != C * 4 or len(rows) < n:
            print(f"{title}: device {label} rows have shape {rows.shape}, the CPU latents {cpu.shape}: not compared")
            continue
        twins[label] = rows[-n:].reshape(F, H // 2, W // 2, C, 2, 2).transpose(3, 0, 1, 4, 2, 5).reshape(C, F, H, W)
    print(f"{title}, {W * 16}x{H * 16}, {F} latent frames, seed 44")
    for label, dev in twins.items():
        print("  " + line(f"CPU card run against device {label}", cpu, dev))
    if len(twins) == 2:
        print("  " + line("yardstick, device all off against device as served", twins["all off"], twins["as served"]))
if (ref / "p2-sigmas.npy").exists():
    print("pass-2 sigmas, CPU card run:", [round(float(v), 4) for v in np.load(ref / "p2-sigmas.npy", allow_pickle=False)])
for name in ("full", "srv"):
    path = out / name / f"{name}-card.json"
    if path.exists():
        print(f"pass-2 sigmas, device {name}-card (video, audio):", json.loads(path.read_text()).get("refine_sigmas6"))
