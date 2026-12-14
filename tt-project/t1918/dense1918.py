"""Task 1918, second look at the three clips (after the rule's verdicts; the rule is not changed by it).

For each clip: (a) the rule's grey measure over frames 1..120 (where the change starts, peaks and ends);
(b) the same steps on the stored Y plane, like for like with the raw frames.yuv of task 1808 arm b on the box
(tt-project/t1918/yuvsteps1918.py); (c) a strip of frames 16..80 that tells a camera move from a cut.
Usage: fasth3-cpu python dense1918.py <out dir> <clip.mp4>...
"""
import json
import sys

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

GW, GH = 336, 192
STRIP = [16, 24, 32, 40, 48, 56, 64, 80]


def main():
    out, clips = sys.argv[1], sys.argv[2:]
    rows = []
    for mp4 in clips:
        name = mp4.rsplit("/", 1)[-1][:-4]
        g, y, keep = [], [], {}
        with av.open(mp4) as c:
            for n, fr in enumerate(c.decode(c.streams.video[0])):
                if n > 120:
                    break
                rgb = fr.to_ndarray(format="rgb24")
                g.append(cv2.resize(rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32),
                                    (GW, GH), interpolation=cv2.INTER_AREA))
                yp = fr.to_ndarray()[: fr.height].astype(np.float32)
                y.append(cv2.resize(yp, (GW, GH), interpolation=cv2.INTER_AREA))
                if n in STRIP:
                    keep[n] = Image.fromarray(rgb)
        st = [float(np.abs(g[n] - g[n - 1]).mean()) for n in range(1, len(g))]
        sy = [float(np.abs(y[n] - y[n - 1]).mean()) for n in range(1, 41)]
        over = [n + 1 for n, s in enumerate(st) if s >= 4.0]
        row = {"clip": name, "pix_fmt": fr.format.name,
               "y_plane": {"max_step": round(max(sy), 2), "at": sy.index(max(sy)) + 1,
                           "d22": round(float(np.abs(y[0] - y[22]).mean()), 2),
                           "d40": round(float(np.abs(y[0] - y[40]).mean()), 2)},
               "grey_step_every_8": {n: round(st[n - 1], 1) for n in range(8, 121, 8)},
               "max_step_1_120": [round(max(st), 2), st.index(max(st)) + 1],
               "frames_with_step_ge_4": [over[0], over[-1], len(over)] if over else [],
               "d0": {n: round(float(np.abs(g[0] - g[n]).mean()), 1) for n in (22, 40, 60, 80, 120)},
               "d_to_120": {n: round(float(np.abs(g[120] - g[n]).mean()), 1) for n in (40, 60, 80)}}
        rows.append(row)
        print(json.dumps(row))
        sheet = Image.new("RGB", (GW * 4, (GH + 14) * 2), (0, 0, 0))
        draw = ImageDraw.Draw(sheet)
        for i, n in enumerate(STRIP):
            x, y0 = GW * (i % 4), (GH + 14) * (i // 4)
            sheet.paste(keep[n].resize((GW, GH), Image.LANCZOS), (x, y0 + 14))
            draw.text((x + 3, y0 + 1), f"frame {n}  {name}", fill=(255, 255, 255))
        sheet.save(f"{out}/dense-{name}.png")
    json.dump(rows, open(f"{out}/dense.json", "w"), indent=1)


main()
