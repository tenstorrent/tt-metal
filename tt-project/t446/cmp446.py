# t446: compare the lossless off (float path) and on (device yuv420p) clips seed by seed.
# Usage: python -I cmp446.py <off dir> <on dir> <still dir>
# Per seed: PSNR of all yuv420p samples and of Y/U/V separately (over the whole clip), max |diff| per plane in LSB,
# share of samples off by more than 1 LSB, worst-frame Y PSNR, and the codec profile (proves qp 0 lossless).
# Stills: frame 72 of seed 0 from each arm as PNG (rgb24 via PyAV) and the Y diff x16.
import os
import sys

import av
import numpy as np
from PIL import Image

off_dir, on_dir, still_dir = sys.argv[1:4]
os.makedirs(still_dir, exist_ok=True)
SEEDS = [(0, "2"), (1, "1001"), (2, "1002"), (3, "1003"), (4, "1004")]
STILL = 72


def psnr(se, n):
    return 99.0 if se == 0 else 10 * np.log10(255.0**2 * n / se)


def frames(path):
    c = av.open(path)
    s = c.streams.video[0]
    prof = s.codec_context.profile
    for f in c.decode(s):
        yield prof, f
    c.close()


print(
    "seed frames profile_off profile_on psnr_all psnr_y psnr_u psnr_v worst_frame_psnr_y maxdiff_y maxdiff_u maxdiff_v share_gt1lsb"
)
for seed, num in SEEDS:
    a, b = (os.path.join(d, f"ltx_av_fast_1920x1088_{num}.mp4") for d in (off_dir, on_dir))
    if not (os.path.exists(a) and os.path.exists(b)):
        print(f"{seed} missing {a if not os.path.exists(a) else b}")
        continue
    se = np.zeros(3)
    cnt = np.zeros(3)
    mx = np.zeros(3, dtype=int)
    gt1 = 0
    worst = 99.0
    n = 0
    for (pa, fa), (pb, fb) in zip(frames(a), frames(b)):
        ya, yb = fa.to_ndarray(), fb.to_ndarray()  # (H*3//2, W) planar yuv420p
        h = ya.shape[0] * 2 // 3
        w = ya.shape[1]
        d = ya.astype(np.int32) - yb.astype(np.int32)
        planes = [d[:h], d[h:].reshape(-1)[: (h // 2) * (w // 2)], d[h:].reshape(-1)[(h // 2) * (w // 2) :]]
        for i, p in enumerate(planes):
            se[i] += float(np.sum(p.astype(np.int64) ** 2))
            cnt[i] += p.size
            mx[i] = max(mx[i], int(np.abs(p).max()))
        gt1 += int(np.sum(np.abs(d) > 1))
        worst = min(worst, psnr(float(np.sum(planes[0].astype(np.int64) ** 2)), planes[0].size))
        if seed == 0 and n == STILL:
            fa.to_image().save(os.path.join(still_dir, f"seed0_f{STILL}_off.png"))
            fb.to_image().save(os.path.join(still_dir, f"seed0_f{STILL}_on.png"))
            Image.fromarray(np.clip(np.abs(planes[0]) * 16, 0, 255).astype(np.uint8)).save(
                os.path.join(still_dir, f"seed0_f{STILL}_ydiff_x16.png")
            )
        n += 1
    print(
        f"{seed} {n} {pa!r} {pb!r} {psnr(se.sum(), cnt.sum()):.2f} {psnr(se[0], cnt[0]):.2f} {psnr(se[1], cnt[1]):.2f} "
        f"{psnr(se[2], cnt[2]):.2f} {worst:.2f} {mx[0]} {mx[1]} {mx[2]} {gt1 / cnt.sum():.5f}",
        flush=True,
    )
print("T446_CMP_DONE")
