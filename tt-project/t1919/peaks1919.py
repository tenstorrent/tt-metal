"""Task 1919: the frames around each clip's peak step, one line a clip. Reads only.
  fasth3-cpu python peaks1919.py [L=/home/smarton/fasth3/data/t1918] [tag=vs-f6-x483329]
Out: <L>/t1919/peaks.png (frames peak-3 .. peak+2 of each new clip) and the grey step of each of those frames.
"""
import json
import sys

import av
import numpy as np
from PIL import Image, ImageDraw

L = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1918"
TAG = sys.argv[2] if len(sys.argv) > 2 else "vs-f6-x483329"
D = f"{L}/t1919"
dense = {r["clip"]: r for r in json.load(open(f"{D}/dense.json"))}
W, H = 224, 128
names = [n for n in dense if not n.startswith("served-job")]
sheet = Image.new("RGB", (W * 6, (H + 14) * len(names)), (0, 0, 0))
draw = ImageDraw.Draw(sheet)
for row, name in enumerate(names):
    peak = int(dense[name]["max_step_1_120"][1])
    want = list(range(peak - 3, peak + 3))
    grey, steps = {}, {}
    with av.open(f"{L}/out/{TAG}/{name}.mp4") as c:
        for n, fr in enumerate(c.decode(c.streams.video[0])):
            if peak - 4 <= n <= peak + 2:
                im = Image.fromarray(fr.to_ndarray(format="rgb24"))
                grey[n] = np.asarray(im.convert("L").resize((336, 192), Image.BOX), dtype=np.float32)
                if n in want:
                    x, y = W * want.index(n), (H + 14) * row
                    sheet.paste(im.resize((W, H), Image.LANCZOS), (x, y + 14))
                    draw.text((x + 3, y + 1), f"{n} {name}", fill=(255, 255, 255))
            if n > peak + 2:
                break
    for n in want:
        if n in grey and n - 1 in grey:
            steps[n] = round(float(np.abs(grey[n] - grey[n - 1]).mean()), 2)
    print(json.dumps({"clip": name, "peak": peak, "steps": steps}))
sheet.save(f"{D}/peaks.png")
