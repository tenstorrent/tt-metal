"""t1891: a contact sheet of chosen frames of a clip beside the two reference pictures."""
import sys

import av
import numpy as np
from PIL import Image

clip, first, last, out = sys.argv[1:5]
want = [int(x) for x in sys.argv[5].split(",")]
c = av.open(clip)
frames = {}
for i, f in enumerate(c.decode(video=0)):
    if i in want:
        frames[i] = f.to_image()
tiles = [Image.open(first).convert("RGB"), *[frames[i] for i in want], Image.open(last).convert("RGB")]
w, h = 448, 256
cols = 4
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * h))
for n, t in enumerate(tiles):
    sheet.paste(t.resize((w, h)), ((n % cols) * w, (n // cols) * h))
sheet.save(out, quality=85)
g = lambda im: np.asarray(im.convert("L").resize((336, 192)), dtype=np.float32).ravel()
for i in want:
    print(
        i,
        "corr to first picture",
        round(float(np.corrcoef(g(frames[i]), g(tiles[0]))[0, 1]), 3),
        "to last picture",
        round(float(np.corrcoef(g(frames[i]), g(tiles[-1]))[0, 1]), 3),
    )
