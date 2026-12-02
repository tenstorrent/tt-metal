#!/usr/bin/env python3
"""refjudge1140.py: JUDGE ref's numbers and its one look picture (CPU only; start it through fasth3-cpu).

Sources, all 448x256, 124 frames, the ex4 start picture, seed 44 and one start noise (task #1124's files):
  s3-ref      Sulphur 3 + LightX2V by the authors' code on CPU (ref1140.sh)
  base-ref    base H3 + LightX2V by the authors' code on CPU (task #1124, read only)
  base-twin   base H3 + LightX2V on the device from that noise (task #1124's lx.d, read only)
  s3f-twin    Sulphur 3 as the single file + LightX2V on the device (the landed path), when it exists
  s3h-twin    Sulphur 3 as the folder + LightX2V on the device, when it exists
Every clip goes through task #1124's sheet tools (x264 crf 17, then decoded), so the numbers compare with its page.
Writes <out>/REF.txt, numbers.json, look.jpg (frames 0, 8, 31, 62, 92, 123 of every source) and the clips.
Numbers are an aid beside the pictures, never a verdict.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1124")
import sheet1124 as S  # noqa: E402

R, B = Path("/home/smarton/fasth3/data/t1140"), Path("/home/smarton/fasth3/data/t1124")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/private/sulphur3/ref")
SRC = {
    "s3-ref": ("png", R / "ref-s3lx-ex4", None),
    "base-ref": ("png", B / "ref-ex4-lx", None),
    "base-twin": ("yuv", B / "out/lx.d/lx.d-ex4-s44", B / "ref-ex4-lx"),
    "s3f-twin": ("yuv", R / "twin/s3f-lx.d/s3f-lx.d-ex4-s44", R / "ref-s3lx-ex4"),
    "s3h-twin": ("yuv", R / "twin/s3h-lx.d/s3h-lx.d-ex4-s44", R / "ref-s3lx-ex4"),
}
PAIRS = [("base-twin", "base-ref"), ("s3f-twin", "s3-ref"), ("s3h-twin", "s3-ref"), ("s3f-twin", "s3h-twin"), ("s3-ref", "base-ref")]
AT, LOOK = (1, 2, 4, 8, 12, 24, 48, 120), (0, 8, 31, 62, 92, 123)


def main():
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    got, num, text = {}, {}, []
    for name, (kind, src, ref) in SRC.items():
        there = (src / "DONE").exists() if kind == "png" else Path(f"{src}.json").exists() and Path(f"{src}.yuv").exists()
        if not there:
            text.append(f"{name}: not there ({src})")
            continue
        clip = OUT / "clips" / f"{name}.mp4"
        S.export(kind, src, clip)
        frames = S.decode(clip)
        got[name] = frames
        y = S.luma(frames).mean(axis=(1, 2))
        cell = num[name] = {"frames": len(frames), "mean_luma_frame0": round(float(y[0]), 2),
                            "mean_luma_change_from_frame0": {str(i): round(float(y[i] - y[0]), 2) for i in AT if i < len(y)}}
        rec = json.loads((src / "record.json").read_text() if kind == "png" else Path(f"{src}.json").read_text())
        if kind == "png":
            cell["record"] = {k: rec.get(k) for k in ("which", "recipe", "noise_sha256", "video_sigmas", "forwards", "weights", "minutes")}
        else:
            cell["record"] = {k: rec.get(k) for k in ("job", "tree", "noise", "pattern_ran", "video_shift", "warnings", "pipeline")}
            cell["latents_against_reference"] = S.latents(ref, src)
        text.append(f"{name}: {len(frames)} frames; mean luma {cell['mean_luma_frame0']} at frame 0, then "
                    + " ".join(f"{k}:{v:+.1f}" for k, v in cell["mean_luma_change_from_frame0"].items())
                    + f"; record {json.dumps(cell['record'], default=str)[:700]}")
        for row in cell.get("latents_against_reference") or []:
            text.append(f"    latents: {json.dumps(row, default=str)[:400]}")
    num["psnr"] = {}
    for a, b in PAIRS:
        if a in got and b in got and len(got[a]) == len(got[b]):
            p = num["psnr"][f"{a} against {b}"] = S.psnr(got[a], got[b])
            mse = ((got[a].astype(np.float32) - got[b].astype(np.float32)) ** 2).mean(axis=(1, 2, 3))
            by = 10 * np.log10(255.0**2 / np.maximum(mse, 1e-9))
            p["at"] = {str(i): round(float(by[i]), 2) for i in (0, 8, 24, 62, 123)}
            text.append(f"PSNR {a} against {b}: mean {p['mean']} dB, frames 0-8 {p['frames_0_8']}, lowest {p['min']}; "
                        + " ".join(f"{k}:{v}" for k, v in p["at"].items()))
        else:
            text.append(f"PSNR {a} against {b}: not there yet")
    tiles = [S.tag(frames[i], f"{name} f{i}") for name, frames in got.items() for i in LOOK]
    S.tiles(tiles, len(LOOK)).save(OUT / "look.jpg", quality=90)
    (OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=str) + "\n")
    (OUT / "REF.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    print("look:", OUT / "look.jpg")


if __name__ == "__main__":
    main()
