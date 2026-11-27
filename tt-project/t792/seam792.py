#!/usr/bin/env python3
"""t792 seam check (CPU): the planes of one decode arm against a reference arm on the same latents.

usage: seam792.py <ref arm dir> <arm dir> <out dir> [height=768]
Planes are yuv420 planar (T, H*3//2, W) uint8, as test_t792_vae.py saves them. Per clip it prints
  psnr      PSNR of all planes, and of the worst frame (luma)
  seam      how far the luma step between neighbouring columns (and rows) stands above the 16 lines around it, the
            largest such ratio and where: a visible tile seam is a one-line spike. Given for both arms: the verdict is
            whether <arm> has spikes the reference lacks.
  diff      where the two arms differ most, by column and row (the blend zones)
and writes <out>/<clip>_f<frame>.png: reference | arm | 16x their difference, luma, for the worst frame around the
column where the arms differ most, plus <out>/seam.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ref_dir, arm_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
H = int(sys.argv[4]) if len(sys.argv) > 4 else 768
out.mkdir(parents=True, exist_ok=True)


def spikes(step):
    """Each line's step over the median of the 16 lines around it."""
    pad = np.pad(step, 8, mode="edge")
    around = np.median(np.lib.stride_tricks.sliding_window_view(pad, 17), axis=1)
    return step / np.maximum(around, 1e-6)


report = {}
for path in sorted((arm_dir / "planes").glob("*.npy")):
    name = path.stem
    arm = np.load(path, mmap_mode="r")
    ref = np.load(ref_dir / "planes" / path.name, mmap_mode="r")
    assert arm.shape == ref.shape, (name, arm.shape, ref.shape)
    frames, _, W = arm.shape
    mse_all, mse_luma = [], []
    diff_col, diff_row = np.zeros(W), np.zeros(H)
    step = {k: [np.zeros(W - 1), np.zeros(H - 1)] for k in ("ref", "arm")}
    for i in range(0, frames, 16):
        a, r = arm[i : i + 16].astype(np.float32), ref[i : i + 16].astype(np.float32)
        d = a - r
        mse_all.extend((d**2).mean(axis=(1, 2)))
        mse_luma.extend((d[:, :H] ** 2).mean(axis=(1, 2)))
        diff_col += np.abs(d[:, :H]).mean(axis=1).sum(axis=0)
        diff_row += np.abs(d[:, :H]).mean(axis=2).sum(axis=0)
        for k, y in (("ref", r[:, :H]), ("arm", a[:, :H])):
            step[k][0] += np.abs(np.diff(y, axis=2)).mean(axis=1).sum(axis=0)
            step[k][1] += np.abs(np.diff(y, axis=1)).mean(axis=2).sum(axis=0)
    psnr = lambda m: round(float(10 * np.log10(255.0**2 / max(m, 1e-12))), 2)
    worst = int(np.argmax(mse_luma))
    row = {
        "frames": frames,
        "psnr_db": psnr(float(np.mean(mse_all))),
        "worst_frame": worst,
        "worst_frame_luma_psnr_db": psnr(float(mse_luma[worst])),
    }
    for axis, label in ((0, "col"), (1, "row")):
        s_ref, s_arm = spikes(step["ref"][axis]), spikes(step["arm"][axis])
        new = s_arm / s_ref  # a spike the reference lacks
        top = np.argsort(new)[::-1][:5]
        row[f"seam_{label}"] = {
            "ref_max": round(float(s_ref.max()), 3),
            "arm_max": round(float(s_arm.max()), 3),
            "arm_over_ref_top5": [(int(x), round(float(new[x]), 3), round(float(s_arm[x]), 3)) for x in top],
        }
    diff_col /= frames
    diff_row /= frames
    row["diff_col_peak"] = (int(diff_col.argmax()), round(float(diff_col.max()), 3), round(float(np.median(diff_col)), 3))
    row["diff_row_peak"] = (int(diff_row.argmax()), round(float(diff_row.max()), 3), round(float(np.median(diff_row)), 3))
    x0 = int(np.clip(diff_col.argmax() - 192, 0, W - 384))
    a, r = arm[worst, :H, x0 : x0 + 384].astype(np.int16), ref[worst, :H, x0 : x0 + 384].astype(np.int16)
    tiles = [r, a, np.clip(np.abs(a - r) * 16, 0, 255)]
    Image.fromarray(np.concatenate(tiles, axis=1).astype(np.uint8)).save(out / f"{name}_f{worst}.png")
    row["png"] = f"{name}_f{worst}.png (columns {x0}-{x0 + 383})"
    report[name] = row
    print(name, json.dumps(row))
(out / "seam.json").write_text(json.dumps(report, indent=1))
