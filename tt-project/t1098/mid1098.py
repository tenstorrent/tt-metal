"""t1098: sheets of 5 mid-clip frames of every scored clip (coordinator update 06:18 PST 12-01, message id 2142):
a clip sent the H3 reference prompt draws its reference sheet mid-clip. One jpg per row of the table, 4 clips x 5 frames.
  harness/bin/fasth3-cpu $PY -I t1098/mid1098.py     writes <DEST>/pairs/stills/mid_<arm>-<size>-o<overlap>.jpg
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

DEST = Path("/home/smarton/fasth3/private/streaming/dense-lowres")
FRAMES = (40, 81, 121, 162, 202)  # of 243
CLIPS = ("ca-s6", "c4-s42", "c4-s43", "c1-s42")
ROWS = [(a, w, o) for w in (1344, 1024) for a in ("dddd", "lddd") for o in (64, 32) if not (w == 1024 and o == 32)]
# the 1024x768 overlap-32 rows hold their overlap-64 row's frames (same crc): not drawn twice

with tempfile.TemporaryDirectory() as tmp:
    for a, w, o in ROWS:
        strips = []
        for c in CLIPS:
            src, out = DEST / "clips" / f"{a}-{w}-o{o}-{c}.mp4", Path(tmp) / f"{a}-{w}-{o}-{c}.png"
            sel = "+".join(f"eq(n\\,{n})" for n in FRAMES)
            subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(src), "-vf",
                            f"select={sel},scale=400:-2,tile=5x1", "-frames:v", "1", "-vsync", "0", str(out)], check=True)  # fmt: skip
            strips.append((c, Image.open(out).convert("RGB")))
        W, h = strips[0][1].size
        page = Image.new("RGB", (W, (h + 18) * len(strips)), "white")
        d = ImageDraw.Draw(page)
        for i, (c, im) in enumerate(strips):
            d.text((4, i * (h + 18) + 3), f"{a}-{w}-o{o}-{c}: frames {', '.join(map(str, FRAMES))} of 243", fill="black")
            page.paste(im, (0, i * (h + 18) + 18))
        name = DEST / "pairs" / "stills" / f"mid_{a}-{w}-o{o}.jpg"
        page.save(name, quality=88)
        print(name, page.size, file=sys.stderr)
