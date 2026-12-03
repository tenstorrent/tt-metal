#!/usr/bin/env python3
"""tcrop1177.py [ROW ...]: temporal crops of task #1177, one sheet a row and region (the model accuracy method).

A sheet: one 256 px region, the same in every arm, 8 consecutive frames at 4x (nearest neighbour, no smoothing),
one line of frames an arm, and under it the change to the next frame (abs per colour channel, x8). Arms top to
bottom in the order printed on the sheet's label bars. Written to /home/smarton/fasth3/private/sulphur3/tcrop/.

Beside each sheet two small reading sheets (tcrop/read/): NAME-native.jpg (the 256 px region at 1x, 6 consecutive
frames, the x8 change under each arm) and NAME-zoom.jpg (the middle 128 px at 4x: two consecutive frames and their
x8 change, one line an arm). They are what the task's reader opened; the 4x sheet is the full form.

Prints for each arm of a region: flicker (mean |f[t+1] - 2 f[t] + f[t-1]| of luma over the 8 frames, grey levels),
step (mean |f[t+1] - f[t]|) and sharpness (variance of the Laplacian of luma, mean over the frames). A number here
is no verdict: the sheet says what it is. Reads clips only; python -I; run through fasth3-cpu."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
O = Path("/home/smarton/fasth3/private/sulphur3")
C = O / "clips"
OUT = O / "tcrop"
S, N, Z = 256, 8, 4

ROWS = {
    "ex4-full": {
        "title": "Sulphur 3, 50 steps (49 forwards), hedgehog start frame, seed 44",
        "arms": [("tt-metal main (job 163)", C / "s3h-ex4s-10-f49-e-s44.mp4"),
                 ("ltx-rt, the seven off (job 142)", C / "s3-ex4s-10-f49-d-s44.mp4"),
                 ("ltx-rt, tree defaults (job 156)", C / "s3-ex4s-10-f49-a-s44.mp4")],
        "regions": [("sign", 1118, 268, 60), ("hedgehog", 190, 290, 60), ("aftercut", 120, 330, 200)],
    },
    "alley-full": {
        "title": "Sulphur 3, 50 steps (49 forwards), alley, text only, seed 6",
        "arms": [("tt-metal main (job 163)", C / "s3h-alley-10-f49-e-s6.mp4"),
                 ("ltx-rt, the seven off (job 140)", C / "s3-alley-10-f49-d-s6.mp4"),
                 ("ltx-rt, tree defaults (job 154)", C / "s3-alley-10-f49-a-s6.mp4")],
        "regions": [("face", 682, 300, 148), ("plants", 312, 262, 150), ("pavement", 544, 480, 60)],
    },
    "ex4-hf8": {
        "title": "HyperFlow 8 forwards, hedgehog start frame, seed 44",
        "arms": [("Sulphur 3 folder copy + HyperFlow 8, the seven off (job 226)", C / "s3hf-ex4s-10-f8-d-s44.mp4"),
                 ("base H3 + HyperFlow 8, as served at the front door", C / "beside" / "hf-ex4-i2v-10s-s44.mp4")],
        "regions": [("sign", 1118, 268, 60), ("hedgehog", 190, 290, 60), ("sign-late", 1118, 268, 200)],
    },
    "ex4-lx": {
        "title": "Sulphur 3 folder copy + LightX2V (4 forwards) at 1344x768, hedgehog start frame, seed 44",
        "arms": [("tt-metal main (task 1177)", C / "s3lx-ex4s-10-f4-e-s44.mp4"),
                 ("ltx-rt, the seven off (job 193)", C / "s3lx-ex4s-10-f4-d-s44.mp4"),
                 ("ltx-rt, tree defaults (job 192)", C / "s3lx-ex4s-10-f4-a-s44.mp4")],
        "regions": [("sign-start", 1118, 268, 0), ("hedgehog", 190, 290, 60)],
    },
}


def size(clip):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames",
                          "-of", "json", str(clip)], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s.get("nb_frames") or 0)


def crop(clip, x, y, start, n):
    """n consecutive frames of the S px region at x, y from frame start: uint8 [n, S, S, 3]."""
    vf = f"select='between(n\\,{start}\\,{start + n - 1})',crop={S}:{S}:{x}:{y}"
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(clip), "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)
    assert len(a) == n, (clip, start, len(a))
    return a


def luma(f):
    return f[..., 0].astype(np.float32) * 0.299 + f[..., 1].astype(np.float32) * 0.587 + f[..., 2].astype(np.float32) * 0.114


def lap(g):
    return (g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).var()


def up(a, z):
    return np.repeat(np.repeat(a, z, axis=0), z, axis=1)


def diff8(a, b):
    return np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * 8, 0, 255).astype(np.uint8)


def bar(w, text, h=28):
    im = Image.new("RGB", (w, h), (0, 0, 0))
    ImageDraw.Draw(im).text((6, 8), text, fill=(255, 255, 255))
    return np.asarray(im)


def one(row, spec, region):
    name, x, y, start = region
    lines, full, native, zoom = [], [], [], []
    for label, clip in spec["arms"]:
        if not clip.exists():
            lines.append(f"  {label}: no clip yet ({clip.name})")
            continue
        w, h, nb = size(clip)
        assert (w, h) == (1344, 768), (clip, w, h)
        f = crop(clip, x, y, start, N + 1)  # one more for the last change
        g = luma(f)
        flick = float(np.abs(g[2:N] - 2 * g[1:N - 1] + g[:N - 2]).mean())
        step = float(np.abs(g[1:N] - g[:N - 1]).mean())
        sharp = float(np.mean([lap(g[i]) for i in range(N)]))
        lines.append(f"  {label}: flicker {flick:.3f} step {step:.3f} sharpness {sharp:.0f} mean luma {g[:N].mean():.1f} ({clip.name}, {nb} frames)")
        head = f"{label} | {clip.name} | region {x},{y} {S} px | frames {start}-{start + N - 1}"
        full.append(bar(S * Z * N, head + f" | {Z}x"))
        full.append(np.concatenate([up(f[i], Z) for i in range(N)], axis=1))
        full.append(bar(S * Z * N, "change to the next frame, x8"))
        full.append(np.concatenate([up(diff8(f[i + 1], f[i]), Z) for i in range(N)], axis=1))
        native.append(bar(S * 6, head.replace(f"frames {start}-{start + N - 1}", f"frames {start}-{start + 5}") + " | 1x, then the x8 change", 20))
        native.append(np.concatenate([f[i] for i in range(6)], axis=1))
        native.append(np.concatenate([diff8(f[i + 1], f[i]) for i in range(6)], axis=1))
        m = slice(S // 4, S // 4 + S // 2)
        zoom.append(bar(S // 2 * Z * 3, f"{label} | middle {S // 2} px at {Z}x | frames {start + 3}, {start + 4}, their x8 change", 20))
        zoom.append(np.concatenate([up(f[start_i][m, m], Z) for start_i in (3, 4)] + [up(diff8(f[4], f[3])[m, m], Z)], axis=1))
    if not full:
        return lines
    OUT.mkdir(exist_ok=True)
    (OUT / "read").mkdir(exist_ok=True)
    base = f"{row}-{name}-f{start}"
    top = bar(S * Z * N, f"{spec['title']} | temporal crop '{name}'", 36)
    Image.fromarray(np.concatenate([top] + full, axis=0)).save(OUT / f"{base}.jpg", quality=90)
    Image.fromarray(np.concatenate(native, axis=0)).save(OUT / "read" / f"{base}-native.jpg", quality=92)
    Image.fromarray(np.concatenate(zoom, axis=0)).save(OUT / "read" / f"{base}-zoom.jpg", quality=92)
    return [f"{base}: {OUT / (base + '.jpg')}"] + lines


def main():
    rows = sys.argv[1:] or list(ROWS)
    for row in rows:
        spec = ROWS[row]
        print(f"== {row}: {spec['title']}")
        for region in spec["regions"]:
            for line in one(row, spec, region):
                print(line, flush=True)


if __name__ == "__main__":
    main()
