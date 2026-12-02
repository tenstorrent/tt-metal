#!/usr/bin/env python3
"""judge1115.py OUTDIR CLIP...: one larger 4x2 grid per clip for reading P2, P4 and the background (RULE.txt): start picture,
frames 0, 8, 25%, 50%, 75%, last, last picture. The strips of fsheet.py are the record; these grids are scratch. `python -I`."""
import io, json, re, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw

FRAMES = Path("/home/smarton/fasth3/data/t1115/frames")
TW = 512


def frame(c, i):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", f"select=eq(n\\,{i})", "-vframes", "1", "-f", "image2pipe",
                        "-vcodec", "png", "-"], capture_output=True)
    return Image.open(io.BytesIO(r.stdout)).convert("RGB")


out = Path(sys.argv[1])
for c in sys.argv[2:]:
    name = Path(c).stem
    label, case, forwards = re.match(r"([a-z]+)-(ex\d+)-f(\d+)-", name).groups()
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets,width,height", "-of", "json", c], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    n, w, h = int(s["nb_read_packets"]), int(s["width"]), int(s["height"])
    th = round(TW * h / w)
    idx = [0, 8, n // 4, n // 2, 3 * n // 4, n - 1]
    cells = [("start picture", Image.open(FRAMES / f"{label}-{case}-f{forwards}-first.png").convert("RGB"))]
    cells += [(f"frame {i}", frame(c, i)) for i in idx]
    cells.append(("last picture", Image.open(FRAMES / f"{label}-{case}-f{forwards}-last.png").convert("RGB")))
    grid = Image.new("RGB", (TW * 4, (th + 16) * 2), "white")
    d = ImageDraw.Draw(grid)
    for k, (title, im) in enumerate(cells):
        x, y = (k % 4) * TW, (k // 4) * (th + 16)
        grid.paste(im.resize((TW, th), Image.LANCZOS), (x, y + 16))
        d.text((x + 3, y + 2), title + ("  " + name if k == 0 else ""), fill="black")
    grid.save(out / f"{name}.jpg", quality=90)
    print(name)
