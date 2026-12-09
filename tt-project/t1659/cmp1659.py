"""Task 1659: our device arm hfr-fl (task 1524, HyperFlow 8 step v1.0) against the CPU reference clip of the same recipe and noise.

  cmp1659.py <reference dir> <our arm dir> <layout-tree-N.pt>

Prints: the layout by tensor (the box's layout.pt against our tree's), the pictures' clean condition rows, the final
latent per latent frame (PCC, mean and rms difference), and the PSNR of our frames against the reference's.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from read1659 import Clip, luma, psnr  # noqa: E402

ref, ours, tree = sys.argv[1:4]
load = lambda p: torch.load(p, map_location="cpu", weights_only=False)


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def tensors(o, p=""):
    if torch.is_tensor(o):
        yield p, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from tensors(v, p + str(k) + ".")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from tensors(v, p + str(i) + ".")


box, mine = dict(tensors(load(ref + "/layout.pt"))), dict(tensors(load(tree)))
print("layout tensors, box:", {k: tuple(v.shape) for k, v in box.items()})
print("layout tensors, tree:", {k: tuple(v.shape) for k, v in mine.items()})
for kb, vb in box.items():
    for km, vm in mine.items():
        if vb.numel() > 1000 and vb.squeeze().shape == vm.squeeze().shape:
            d = (vb.squeeze().double() - vm.squeeze().double()).abs().max()
            print("layout %s against tree %s: max abs difference %.6g" % (kb, km, d))

rows = load(ours + "/rows.pt")
nc = rows["num_condition_video_rows"]
o = rows["rows"][nc:].float()
r = load(ref + "/final-latent-video.pt").float().reshape(o.shape)
per = o.shape[0] // rows["num_latent_frames"]
print("final latent, all target rows: PCC %.4f, mean ours %.4f reference %.4f, rms difference %.4f (std %.4f)"
      % (pcc(o, r), o.mean(), r.mean(), (o - r).pow(2).mean().sqrt(), r.std()))
print("final latent per latent frame (frame: PCC, mean ours - reference, rms difference):")
for f in range(rows["num_latent_frames"]):
    a, b = o[f * per:(f + 1) * per], r[f * per:(f + 1) * per]
    if f < 10 or f % 6 == 0 or f > 67:
        print("  %2d: %.4f %+.4f %.4f" % (f, pcc(a, b), a.mean() - b.mean(), (a - b).pow(2).mean().sqrt()))

anchors = load(ours + "/anchors.pt")["blocks"]
x0 = load(ref + "/forward00.pt")
x = x0["x"][0].float()
print("forward 1 input of the reference: timestep", [round(float(t), 4) for t in x0["timestep"]], "rows", tuple(x.shape))
at = 0
for blk in anchors:
    n = blk["rows"].shape[0]
    part = x[at:at + n]
    if part.shape == blk["rows"].shape:
        print("  picture %s, our clean rows against the reference's input (rows %d to %d): PCC %.5f, rms %.4f"
              % (blk["name"], at, at + n, pcc(blk["rows"], part), (blk["rows"].float() - part).pow(2).mean().sqrt()))
    at += n

a, b = Clip(ref + "/frames"), Clip(ours + "/frames.yuv")
print("our frame against the reference's frame (RGB PSNR dB, luma PSNR dB, mean luma ours - reference):")
for i in (0, 1, 2, 4, 8, 16, 24, 47, 64, 96, 120, 144, 200, 236, 242):
    print("  %3d: %.2f %.2f %+.2f" % (i, psnr(a.rgb(i), b.rgb(i)), psnr(a.luma(i), b.luma(i)),
                                     float(np.mean(b.luma(i) - a.luma(i)))))

# The reference's own prediction of the clean latent after each forward (x + sigma v), against its final latent and
# against ours: which forward decides the middle of the clip, and which of the reference's predictions ours is near.
print("the reference's clean-latent prediction per forward (x + sigma v), PCC with the reference's final latent "
      "and with ours, over latent frames 0-3 / 12-42 / 68-71:")
for k in range(8):
    s = load(ref + "/forward%02d.pt" % k)
    xk, vk = s["x"][0].float(), s["v"][0].float() if s["v"].dim() == 3 else s["v"].float()
    sigma = 1.0 - float(torch.as_tensor(s["timestep"]).flatten()[0])  # the saved time is 1 - sigma, video first
    xk, vk = xk[-o.shape[0]:], vk[-o.shape[0]:]
    p = xk + sigma * vk  # v points from the noise to the clean latent: HyperFlow's v is the mean flow to the step's endpoint, so only forward 8's line (endpoint 0) must read 1.000
    spans = ((0, 4), (12, 43), (68, 72))
    print("  forward %d (sigma %.4f): reference final %s, ours %s; input x against ours %s" % (
        k + 1, sigma,
        " / ".join("%.3f" % pcc(p[a * per:b * per], r[a * per:b * per]) for a, b in spans),
        " / ".join("%.3f" % pcc(p[a * per:b * per], o[a * per:b * per]) for a, b in spans),
        " / ".join("%.3f" % pcc(xk[a * per:b * per], o[a * per:b * per]) for a, b in spans)))
