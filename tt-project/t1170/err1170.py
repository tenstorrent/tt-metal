"""err1170.py (task #1170): reads saved arrays only, CPU, seconds. No model runs here.

Splits the device's gap to ComfyUI at each forward of the text scene (task #1162, blx04 job 250: every forward on
ComfyUI's own input) into the part both device arms share and the part that differs between them, and sets it beside
how far ComfyUI itself moves under our RoPE frequencies (task #1170's CPU run).

  x   device, our RoPE frequencies          <dev>/v1t.rb-c4r-r-f8-x-s42.fwd.pt (our own job output)
  y   device, ComfyUI's RoPE frequencies    <dev>/v1t.rb-c4r-r-f8-y-s42.fwd.pt
  r   ComfyUI, its own frequencies          <ref>/x0-<n>-{video,audio}.npy (untrusted data: allow_pickle off)
  c   ComfyUI, our frequencies              <own>/ours-fwd-<n>.npy (forwards 1-4 only)

All compares are on the clean estimate in our row layout, as tt-project/t1125/cmp1125.py does it: video
(1, 24, T, H, W) -> frame-major rows of 96; audio (1, 32, 2, A) -> [2A, 32], ComfyUI's audio divided by 4.
Checks first: the control forward's saved estimate must equal ComfyUI's x0-0 exactly, and the device's inputs must
be ComfyUI's (PCC 1.00000), else it stops.

usage: python -I err1170.py <dev dir> <ref dir> <own dir>
"""
import sys
from pathlib import Path

import numpy as np
import torch

DEV, REF, OWN = (Path(p) for p in sys.argv[1:4])
SHIFT_RATIO = 4.0
VIDEO, AUDIO = (1, 24, 32, 16, 28), (1, 32, 2, 178)
NV = int(np.prod(VIDEO))


def npy(path):
    return torch.from_numpy(np.load(path, allow_pickle=False)).double()


def rows(x, stream):
    if stream == "video":  # packing.patchify_video_latents with patch 1x2x2
        b, c, t, h, w = x.shape
        return x.reshape(b, c, t, 1, h // 2, 2, w // 2, 2).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(-1, c * 4)
    return x[0].permute(1, 2, 0).reshape(-1, x.shape[1])


def ref_rows(name, n, stream):
    x = rows(npy(REF / f"{name}-{n}-{stream}.npy"), stream)
    return x


def own_rows(arm, n, stream):
    flat = npy(OWN / f"{arm}-fwd-{n}.npy").flatten()
    if flat.numel() != NV + int(np.prod(AUDIO)):
        sys.exit(f"STOP: {arm}-fwd-{n}.npy has {flat.numel()} values")
    part = flat[:NV].reshape(VIDEO) if stream == "video" else flat[NV:].reshape(AUDIO)
    return rows(part, stream)


def pcc(a, b):
    a, b = a.flatten() - a.mean(), b.flatten() - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def cos(a, b):
    return float((a.flatten() @ b.flatten()) / (a.norm() * b.norm()))


for stream in ("video", "audio"):
    if not torch.equal(own_rows("control", 0, stream), ref_rows("x0", 0, stream)):
        sys.exit(f"STOP: the control forward's {stream} estimate is not ComfyUI's x0-0 in this layout")
print("check: the control forward's saved estimate equals ComfyUI's x0-0 exactly, video and audio (the layout is right)")

dev = {a: torch.load(DEV / f"v1t.rb-c4r-r-f8-{a}-s42.fwd.pt", map_location="cpu", weights_only=True) for a in "xy"}
vsig = {int(f["i"]): float(f["sigma"]) for f in dev["x"]["video"]}
where = []
for stream in ("video", "audio"):
    print(f"\n{stream}: clean estimate, every forward on ComfyUI's own input")
    print("fwd  PCC to ComfyUI (r)          PCC      gap to r, |e|/|r|          the two device gaps        mean of x,y   x against")
    print("     x        y        c        x~y      x      y      c      x-y    cos(e_x,e_y)  shared       against r     c")
    for fx, fy in zip(dev["x"][stream], dev["y"][stream]):
        n, sigma = int(fx["i"]), float(fx["sigma"])
        r, r_in = ref_rows("x0", n, stream), None
        if n < 7 or (REF / f"x-in-{n}-{stream}.npy").exists():
            r_in = ref_rows("x-in", n, stream)
        if stream == "audio":
            r = r / SHIFT_RATIO
            r_in = None if r_in is None else r_in * (sigma / vsig[n])
        for arm, f in (("x", fx), ("y", fy)):
            if r_in is not None and pcc(f["sample"].double(), r_in) < 0.99999:
                sys.exit(f"STOP: {stream} forward {n + 1} arm {arm}: the device's input is not ComfyUI's")
        x = fx["sample"].double() + sigma * fx["model_output"].double()
        y = fy["sample"].double() + float(fy["sigma"]) * fy["model_output"].double()
        ex, ey = x - r, y - r
        c = None
        if (OWN / f"ours-fwd-{n}.npy").exists():
            c = own_rows("ours", n, stream) / (SHIFT_RATIO if stream == "audio" else 1.0)
        rn = float(r.norm())
        k = cos(ex, ey)
        # the share of the two gaps' energy that is common to both arms: |mean gap|^2 against the mean of |gap|^2
        shared = float((((ex + ey) / 2).norm() ** 2) / ((ex.norm() ** 2 + ey.norm() ** 2) / 2))
        cell = lambda v: "   -   " if v is None else f"{v:.5f}"
        print(
            f"{n + 1}    {pcc(x, r):.5f}  {pcc(y, r):.5f}  {cell(None if c is None else pcc(c, r))}  {pcc(x, y):.5f}  "
            f"{float(ex.norm()) / rn:.3f}  {float(ey.norm()) / rn:.3f}  "
            f"{'  -  ' if c is None else format(float((c - r).norm()) / rn, '.3f')}  {float((x - y).norm()) / rn:.3f}  "
            f"{k:+.3f}        {shared:.2f}         {pcc((x + y) / 2, r):.5f}       {cell(None if c is None else pcc(x, c))}"
        )
        if stream == "audio" and n < 4:
            # where the gap of arm x sits: by the 32 values of a row, and along the 178 time positions (2 rows each)
            e = ex.reshape(2, -1, ex.shape[1])
            by_value = (e**2).sum(dim=(0, 1))
            by_time = (e**2).sum(dim=(0, 2))
            total = float(by_value.sum())
            top = torch.sort(by_value, descending=True).values[:4].sum() / total
            a = by_time.numel()
            ends = (by_time[: a // 10].sum() + by_time[-(a // 10) :].sum()) / total
            halves = (e**2).sum(dim=(1, 2)) / total
            where.append(
                f"audio forward {n + 1}, gap of x: the 4 largest of 32 row values hold {float(top):.0%} (even: 12%); the first and "
                f"last tenth of the time positions hold {float(ends):.0%} (even: 20%); the largest position holds "
                f"{float(by_time.max()) / total:.1%} (even: {1 / a:.1%}); the two row groups hold {float(halves[0]):.0%} / {float(halves[1]):.0%}"
            )
print()
print("\n".join(where))
print(
    "\ncos(e_x,e_y): how alike the two device gaps are (+1: the same gap in both arms, 0: unrelated). shared: the share of"
    "\nthe gaps' energy common to both arms (1.00: all of it, 0.50: unrelated gaps). mean of x,y against r: the PCC left"
    "\nwhen the part that differs between the arms is averaged down."
)
