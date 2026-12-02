#!/usr/bin/env python3
"""same1123.py: the two Mystic stacks at full steps on one scale, for the hedgehog start frame (ex4s, seed 44, 10 s,
49 forwards, the speed defaults off): Mystic 0.25 on Sulphur 3 (task #1123), Mystic 0.25 on ErosMax full and ErosMax
full alone (task #1143's clips, read only), beside plain Sulphur 3 (task #1140's, the reference). It picks no verdict.

Per clip: the scene detector's line, the method's whole-frame sharpness of frames 0, 8, 24 as a share of the start
picture's, and the sharpness (first.py's Laplacian variance) of the hedgehog window 220,330,256 at frames 0, 24, 60
as a share of the same window of the start picture. One crop sheet: crops/mystic-s3/ex4s-hedgehog-stacks.png.

Run with python -I from another folder, through fasth3-cpu. Reads the clips; writes only under the output folder.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import look1123m as L  # noqa: E402

M = L.M
FULL = Path("/home/smarton/fasth3/private/full-steps/clips")
TAIL = "ex4s-10-f49-d-s44"
CLIPS = {"plain Sulphur 3 (task #1140, the reference)": L.REF / f"s3-{TAIL}.mp4",
         "Sulphur 3 + Mystic V5 at 0.25 (task #1123)": L.OUT / "clips" / f"s3m025-{TAIL}.mp4",
         "ErosMax full + Mystic V5 at 0.25, v1nm025 (task #1143)": FULL / f"v1nm025-{TAIL}.mp4",
         "ErosMax full, v1n (task #1143)": FULL / f"v1n-{TAIL}.mp4"}
HX, HY, SIDE = 220, 330, 256
FRAMES = (0, 24, 60)


def main():
    pic = Image.open(L.PICTURE).convert("RGB")
    rows, heads, numbers = [], [], {}
    sl = (slice(HY, HY + SIDE), slice(HX, HX + SIDE))
    for what, clip in CLIPS.items():
        if not clip.exists():
            print(f"SAME {what}: no clip at {clip}", flush=True)
            continue
        w, h = M.size(clip)
        col, gray = L.rgb(clip), M.read(str(clip), w, h, "gray")
        p = np.asarray(M.cover(pic, w, h))
        pg = M.picture_gray(M.cover(pic, w, h), M.X264).astype(np.float32)
        line, frame = L.cut(clip, L.OUT / "stills")
        m = M.method(str(clip), L.PICTURE, still_camera=True)
        sharp = m["sharpness_f0_24_share_of_picture"]
        win = [round(M.lap(gray[f][sl].astype(np.float32)) / M.lap(pg[sl]), 2) for f in FRAMES]
        numbers[clip.stem] = {"what": what, "clip": str(clip), "scene_detector": line, "cut_frame": frame,
                              "whole_frame_sharpness_share_f0_f8_f24": [sharp[0], sharp[8], sharp[24]],
                              f"hedgehog_window_{HX}_{HY}_{SIDE}_sharpness_share_f0_f24_f60": win}
        print("SAME", json.dumps(numbers[clip.stem]), flush=True)
        rows.append([L.tile(p[sl], 2)] + [L.tile(col[f][sl], 2) for f in FRAMES])
        heads.append(f"{what}: whole frame {sharp[0]}/{sharp[8]}/{sharp[24]}, this window {win[0]}/{win[1]}/{win[2]} of the start picture's")
        del col, gray
    out = L.sheet(rows, ["start picture x2"] + [f"f{f}" for f in FRAMES], heads, L.OUT / "crops" / "mystic-s3" / "ex4s-hedgehog-stacks.png")
    (L.OUT / "numbers-stacks.json").write_text(json.dumps(numbers, indent=1))
    print("SAME sheet:", out, flush=True)


if __name__ == "__main__":
    main()
