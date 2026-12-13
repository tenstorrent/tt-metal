# t1786 reader (CPU only, on the box: the raw frames stay there). For every finished clip of a cell (out/<cell>/<mode>/
# s<seed>/frames.yuv, planar yuv420 BT.601 tv range) it writes into out/<cell>/read/:
#   <mode>-s<seed>.json   the rows of tt-project/t1786/RULE.txt L4 and L5 (R3, luma against the pictures, NCC, flicker, detail)
#   <mode>-s<seed>-strip.jpg, -mid.jpg   grids of frames for the read by look (L3)
#   pair-s<seed>.mp4 (or pair-s<seed>/NNN.jpg when the venv has no encoder): reference | plain twin | cell, labelled
# Use: read1786.py <out/<cell>> <in dir> <tools dir of the tree (h3_clip_measures.py)>
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT, IN, TOOLS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
CELL = OUT.name
sys.path.insert(0, TOOLS)
import h3_clip_measures as hm  # noqa: E402

W, H = 1344, 768
SEEDS = (42, 43, 44)
M = 16
RD = OUT / "read"
RD.mkdir(exist_ok=True)
try:
    import av
except Exception:  # noqa: BLE001
    av = None
PW, PH = (672, 384) if av is not None else (448, 256)
try:
    FONT = ImageFont.load_default(size=18)
except Exception:  # noqa: BLE001
    FONT = ImageFont.load_default()


def clip(mode, seed):
    p = OUT / mode / f"s{seed}"
    if not (p / "done").exists() or not (p / "frames.yuv").exists():
        return None
    a = np.memmap(p / "frames.yuv", dtype=np.uint8, mode="r")
    n = a.size // (W * H * 3 // 2)
    return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)


def full(y):
    return (y - 16.0) * (255.0 / 219.0)


def inner(a):
    return a[..., M:-M, M:-M]


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / (a.std() * b.std() + 1e-9))


def half_rgb(fr):
    """One stored frame to RGB uint8 at 672x384 (BT.601, tv range)."""
    y = fr[:H].astype(np.float32).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    u = fr[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    v = fr[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    c, k = (y - 16.0) * (255.0 / 219.0), 255.0 / 224.0
    rgb = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], -1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def measure(fr, pics):
    y = fr[:, :H].astype(np.float32)
    n = len(y)
    m = y.mean((1, 2), dtype=np.float64)
    ends = (m[0] + m[n - 1]) / 2
    po = hm.picture_offsets(y, pics["first_tv"])
    at = po["frames"].index
    return {
        "frames": n, "y0": float(m[0]), "y_last": float(m[n - 1]),
        "R3": {k: float(m[k] - ends) for k in (8, 24, 120)},
        "start_luma": {k: float(inner(full(y[k])).mean() - inner(pics["first_full"]).mean()) for k in (0, 8, 24, 120)},
        "last_luma": float(inner(full(y[n - 1])).mean() - inner(pics["last_full"]).mean()),
        "ncc0": ncc(inner(y[0]), inner(pics["first_full"])),
        "ncc_last": ncc(inner(y[n - 1]), inner(pics["last_full"])),
        "flicker": hm.still_flicker(y),
        "still": po["still"],
        "detail": {f: float(po["detail"][at(f)]) for f in (0, 4, 8, 24)},
        "still_luma": {f: float(po["luma"][at(f)]) for f in (0, 8, 24, 120)},
    }


def tag(img, text):
    d = ImageDraw.Draw(img)
    box = d.textbbox((4, 2), text, font=FONT)
    d.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255), font=FONT)
    return img


def grid(items, path, cols=4, size=(448, 256)):
    rows = -(-len(items) // cols)
    g = Image.new("RGB", (cols * size[0], rows * size[1]))
    for i, (text, img) in enumerate(items):
        g.paste(tag(img.convert("RGB").resize(size, Image.BILINEAR), text), ((i % cols) * size[0], (i // cols) * size[1]))
    g.save(path, quality=85)


def grids(fr, mode, seed, first, last):
    n = len(fr)
    name = "cell" if mode == "ref" else "twin"
    f = lambda i: (f"{name} s{seed} f{i}", Image.fromarray(half_rgb(fr[i])))  # noqa: E731
    grid([("start picture", first)] + [f(i) for i in (0, 8, n // 4, n // 2, 3 * n // 4, n - 1)] + [("last picture", last)],
         RD / f"{mode}-s{seed}-strip.jpg")
    grid([f(i) for i in (30, 45, 60, 75, 90, 105, 121, 135, 150, 165, 181, 195, 210, 220, 230, 238) if i < n],
         RD / f"{mode}-s{seed}-mid.jpg")


def pair(seed, cell, twin, refs, what):
    """reference | plain twin | cell, labelled, 24 frames a second."""
    n = min(len(cell), len(twin))
    bar = Image.new("RGB", (3 * PW, 28))
    d = ImageDraw.Draw(bar)
    for i, text in enumerate((what, f"plain first + last twin, seed {seed}", f"ErosMax + {CELL} reference + first + last, seed {seed}")):
        d.text((i * PW + 6, 3), text, fill=(255, 255, 255), font=FONT)
    bar = np.asarray(bar)
    refs = [np.asarray(r.convert("RGB").resize((PW, PH), Image.BILINEAR)) for r in refs]

    def frame(i):
        a, b = (np.asarray(Image.fromarray(half_rgb(c[i])).resize((PW, PH), Image.BILINEAR)) for c in (twin, cell))
        return np.concatenate([bar, np.concatenate([refs[i % len(refs)], a, b], 1)], 0)

    if av is not None:
        tmp = RD / f"pair-s{seed}.tmp.mp4"
        with av.open(str(tmp), "w") as box:
            st = box.add_stream("libx264", rate=24)
            st.width, st.height, st.pix_fmt, st.options = 3 * PW, PH + 28, "yuv420p", {"crf": "18", "preset": "veryfast"}
            for i in range(n):
                for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame(i)), format="rgb24")):
                    box.mux(p)
            for p in st.encode():
                box.mux(p)
        tmp.rename(RD / f"pair-s{seed}.mp4")
        return "mp4"
    d = RD / f"pair-s{seed}"
    d.mkdir(exist_ok=True)
    for i in range(n):
        Image.fromarray(frame(i)).save(d / f"{i:03d}.jpg", quality=76)
    (d / "done").write_text(f"{n}\n")
    return "jpg"


def main():
    first, last = Image.open(IN / "first.png").convert("RGB"), Image.open(IN / "last.png").convert("RGB")
    pics = {"first_full": hm.picture_luma(IN / "first.png", W, H, True), "last_full": hm.picture_luma(IN / "last.png", W, H, True),
            "first_tv": hm.picture_luma(IN / "first.png", W, H, False)}
    if CELL == "pictures":
        refs, what = [Image.open(IN / "sheet.png")], "reference sheet"
    else:
        refs, what = [Image.open(p) for p in sorted((IN / "vref").glob("*.jpg"))], "reference clip (73 frames, loops)"
    print(f"read1786 {CELL}: encoder {'av ' + av.__version__ if av is not None else 'none (jpg frames)'}", flush=True)
    for seed in SEEDS:
        got = {}
        for mode in ("ref", "fl"):
            fr = clip(mode, seed)
            if fr is None:
                continue
            got[mode] = fr
            j = RD / f"{mode}-s{seed}.json"
            if not j.exists():
                row = dict(cell=CELL, mode=mode, seed=seed, **measure(fr, pics))
                grids(fr, mode, seed, first, last)
                j.write_text(json.dumps(row, default=float))
            print(f"READ {j.read_text()[:900]}", flush=True)
        done = (RD / f"pair-s{seed}.mp4").exists() or (RD / f"pair-s{seed}" / "done").exists()
        if len(got) == 2 and not done and "--no-pairs" not in sys.argv:
            print(f"PAIR s{seed}: {pair(seed, got['ref'], got['fl'], refs, what)}", flush=True)
    print("read1786 over", flush=True)


main()
