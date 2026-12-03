"""zoom1194.py: cut the three panels of a crops/*.png (start picture | HyperFlow | LightX2V, 4x nearest neighbour)
into halves and stack the same half of each panel under one another at the stored size, so the wake's reader sees
them without the viewer scaling them down. Reads the chain's own crop pictures, writes PNGs to --out. Run with -I."""
import argparse, pathlib
from PIL import Image

a = argparse.ArgumentParser(); a.add_argument("--out", required=True); a.add_argument("pngs", nargs="+")
a = a.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
for p in map(pathlib.Path, a.pngs):
    im = Image.open(p).convert("RGB"); W, H = im.size; n = 3; pw = W // n; bar = H - pw  # square panels under a label bar
    for half, (y0, y1) in (("top", (bar, bar + pw // 2)), ("bottom", (bar + pw // 2, H))):
        st = Image.new("RGB", (pw, (y1 - y0) * n + 4 * (n - 1)), (255, 0, 255))
        for i in range(n):
            st.paste(im.crop((i * pw, y0, (i + 1) * pw, y1)), (0, i * (y1 - y0 + 4)))
        st.save(out / f"{p.stem}.{half}.png"); print(out / f"{p.stem}.{half}.png", st.size)
