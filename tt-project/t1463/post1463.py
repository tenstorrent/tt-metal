# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""post1463.py: task #1463, the numbers and sheets of arms A, M-dev, M-host and M-dev2 that need no tool of another
task: the latent PCC and per-channel level shift against A, the mean luma of every frame from the lossless frames,
the last frame's luma PSNR between arms, and one sheet a frame (rows: arms; columns: the frame at half size, two
crops at 2x). post1463.py <out dir> <name=yuv=rows.npy> ... ; the first arm is the reference. CPU only."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FRAME = W * H * 3 // 2
SHEET_FRAMES = (0, 8, 24, 120, 242)
CROPS = ((504, 288), (96, 96), (912, 432))  # x, y of 336 x 192 crops shown at 2x


def frames(path):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    assert data.size % FRAME == 0, f"{path}: {data.size} bytes is no whole number of frames"
    return data.reshape(-1, FRAME)


def rgb(frame):
    y = frame[: W * H].reshape(H, W)
    u = frame[W * H : W * H + W * H // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1)
    v = frame[W * H + W * H // 4 :].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1)
    return Image.merge("YCbCr", [Image.fromarray(np.ascontiguousarray(p)) for p in (y, u, v)]).convert("RGB")


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else round(float(10 * np.log10(255.0**2 / mse)), 2)


def main():
    out = Path(sys.argv[1])
    arms = [a.split("=") for a in sys.argv[2:]]
    names = [a[0] for a in arms]
    vids = {n: frames(y) for n, y, _ in arms}
    lats = {n: np.load(r).astype(np.float64) for n, _, r in arms}
    ref = names[0]
    luma = {n: [round(float(v[i, : W * H].mean()), 3) for i in range(v.shape[0])] for n, v in vids.items()}
    rec = {"frames": {n: int(v.shape[0]) for n, v in vids.items()}, "luma": luma, "latent": {}, "pairs": {}}
    for n in names:
        rec["latent"][n] = {"shape": list(lats[n].shape), "mean": round(float(lats[n].mean()), 5), "std": round(float(lats[n].std()), 5)}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pair = {}
            if lats[a].shape == lats[b].shape:
                pair["latent_pcc"] = round(float(np.corrcoef(lats[a].ravel(), lats[b].ravel())[0, 1]), 5)
                diff = (lats[b] - lats[a]).reshape(-1, lats[a].shape[-1]).mean(axis=0)
                pair["latent_channel_shift_max_abs"] = round(float(np.abs(diff).max()), 4)
                pair["latent_mean_shift"] = round(float((lats[b] - lats[a]).mean()), 5)
            k = min(vids[a].shape[0], vids[b].shape[0])
            pair["luma_diff_b_minus_a"] = {str(f): round(luma[b][f] - luma[a][f], 2) for f in (0, 8, 24, 60, 120, 180, 242) if f < k}
            pair["luma_diff_mean_frames_1_on"] = round(float(np.mean([luma[b][f] - luma[a][f] for f in range(1, k)])), 3)
            pair["luma_psnr"] = {str(f): psnr(vids[a][f, : W * H], vids[b][f, : W * H]) for f in (0, 8, 24, 120, 242) if f < k}
            rec["pairs"][f"{b}-vs-{a}"] = pair
    (out / "measure.json").write_text(json.dumps(rec) + "\n")
    short = {k: {x: y for x, y in v.items()} for k, v in rec["pairs"].items()}
    print(json.dumps({"luma_8_24_120": {n: [luma[n][f] for f in (8, 24, 120) if f < len(luma[n])] for n in names}, "pairs": short}))
    sheets = out / "sheets"
    sheets.mkdir(exist_ok=True)
    for f in SHEET_FRAMES:
        if any(f >= v.shape[0] for v in vids.values()):
            continue
        sheet = Image.new("RGB", (672 * (1 + len(CROPS)), 384 * len(names)))
        for row, n in enumerate(names):
            im = rgb(np.asarray(vids[n][f]))
            sheet.paste(im.resize((672, 384), Image.LANCZOS), (0, 384 * row))
            for col, (x, y) in enumerate(CROPS):
                sheet.paste(im.crop((x, y, x + 336, y + 192)).resize((672, 384), Image.NEAREST), (672 * (col + 1), 384 * row))
            ImageDraw.Draw(sheet).text((6, 384 * row + 4), f"{n} f{f} Y {luma[n][f]:.1f}", fill=(255, 255, 0))
        sheet.save(sheets / f"f{f:03d}.jpg", quality=92)
    # one strip of the difference to the reference, 8x gain, for the frames of the rows
    for f in (24, 120):
        strip = Image.new("L", (672 * (len(names) - 1), 384))
        for col, n in enumerate(names[1:]):
            d = vids[n][f, : W * H].astype(np.int16).reshape(H, W) - vids[ref][f, : W * H].astype(np.int16).reshape(H, W)
            strip.paste(Image.fromarray(np.clip(128 + 8 * d, 0, 255).astype(np.uint8)).resize((672, 384), Image.BILINEAR), (672 * col, 0))
        strip.save(sheets / f"diff-vs-{ref}-f{f:03d}.jpg", quality=90)


if __name__ == "__main__":
    main()
