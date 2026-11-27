"""Zoomed crops of the spots the worker's look names (dense left, Sol right, 3x), written to <PUB>/spots/<cell>_<arm>.png.

Source: the full-size frame tiles of look828 (<WORK>/look/<cell>_<arm>/frame_dense.png and frame_sol.png). Run through fasth3-cpu.
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells828 as C  # noqa: E402

# cell_arm: (centre x, centre y) in frame pixels
SPOTS = {"eros_f158_fl2v_s0_c@1.97": (667, 440), "eros_f243_t2v_s1_c@1.97": (765, 215)}
W, H, Z = 320, 200, 3

out = C.PUB / "spots"
out.mkdir(exist_ok=True)
for cid, (x, y) in SPOTS.items():
    im = [Image.open(C.WORK / "look" / cid / f"frame_{k}.png").convert("RGB") for k in ("dense", "sol")]
    x0, y0 = max(0, min(im[0].width - W, x - W // 2)), max(0, min(im[0].height - H, y - H // 2))
    sheet = Image.new("RGB", (2 * W * Z + 6, H * Z), "white")
    for i, m in enumerate(im):
        sheet.paste(m.crop((x0, y0, x0 + W, y0 + H)).resize((W * Z, H * Z), Image.LANCZOS), (i * (W * Z + 6), 0))
    sheet.save(out / f"{cid}.png")
    print(f"[spot828] {cid}: frame size {im[0].size}, window x {x0}-{x0 + W}, y {y0}-{y0 + H}")
