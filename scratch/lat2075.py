"""Latents check (task 2075): does the latent sequence itself carry a period of 5 latent frames (= 17 output frames)
on the still regions?  Per latent frame t: RMS over the region's latent cells and channels of the temporal second
difference z[t-1] - 2 z[t] + z[t+1]; then the mean at each phase t mod 5.
Use: lat2075.py <latents .npy or .pt> [more ...]"""
import sys
import numpy as np

REG = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}
for p in sys.argv[1:]:
    if p.endswith(".pt"):
        import torch

        z = torch.load(p, map_location="cpu")
        if isinstance(z, dict):
            print(p, "dict keys", list(z)[:8])
            z = next(v for v in z.values() if hasattr(v, "shape") and v.ndim >= 4)
        z = z.float().numpy()
    else:
        z = np.load(p).astype(np.float32)
    print(p.split("/")[-3:], "shape", z.shape)
    z = z.reshape(z.shape[-4:]) if z.ndim == 5 else z  # C, T, H, W expected
    c, t, h, w = z.shape
    if c > t and t < 40 and c > 40:
        z = z.transpose(1, 0, 2, 3)
        c, t, h, w = z.shape
    sx, sy = 1344 / w, 768 / h
    for name, (x0, x1, y0, y1) in REG.items():
        r = z[:, :, int(y0 / sy) : int(np.ceil(y1 / sy)) + 1, int(x0 / sx) : int(np.ceil(x1 / sx)) + 1]
        d1 = np.sqrt(((r[:, 1:] - r[:, :-1]) ** 2).mean(axis=(0, 2, 3)))  # step into frame t (t = 1..)
        ph = [float(d1[np.arange(1, t)[np.arange(1, t) % 5 == k] - 1].mean()) for k in range(5)]
        lvl = float(np.sqrt((r**2).mean()))
        print(
            f"  {name}: cells {r.shape[2]}x{r.shape[3]} rms {lvl:.3f}  step into latent frame by phase t%5 = "
            + " ".join(f"{k}:{v:.4f}" for k, v in enumerate(ph))
            + f"  ratio phase0/others {ph[0] / np.mean(ph[1:]):.2f}"
        )
