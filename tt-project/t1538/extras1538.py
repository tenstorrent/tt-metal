"""Task 1538: the pictures of the report beside measure1534.py's rows (CPU only; run through fasth3-cpu).

Usage: extras1538.py OUT_DIR ARMS [S_REF_DIR]   (e.g. .../out/v1tl S,T,R /home/smarton/fasth3/data/t1534/out/v1tl)
Writes under OUT_DIR:
  pairs/<clip>-S-vs-<arm>.mp4       as served left, the arm right, labelled, 1280 px wide, the whole clip
  pairs/<clip>-S-vs-<arm>-end.mp4   the same pair, its last 24 frames at a quarter of the speed
  crops/<arm>-<clip>-last8.png      the last 8 frames, person crop at full size (2x the 672x384 measure frames), 4 x 2
  crops/<arm>-<clip>-f<a>-<b>.png   the same crops, 4 frames a file (2 x 2), for a read on a small screen
  strips-<clip>.png                 per arm the last 16 frames in colour and, under them, each frame minus the one
                                    before it, times 8
  extras.json                       per arm and clip the last 16 frames' distance to the end picture (grey levels at
                                    672x384, as measure1534.py reads frames), and with S_REF_DIR the largest pixel
                                    difference between this folder's arm S clips and the ones of S_REF_DIR
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 672, 384
FULL_W, FULL_H = 1344, 768
FRAMES = 243
BOX = (240, 64, 880, 704)  # the person in both clips' last frames, full-size pixels
IN = Path(__file__).parent / "in"
PACKING = Path(__file__).parents[2] / "models/tt_dit/pipelines/minimax_h3/packing.py"
CLIPS = {"clip4": "last", "clip5": "last"}  # the end picture
NAMES = {"S": "S as served (3+1)", "T": "T text names the end shot (3+1)", "R": "R card split 8+3"}


def frames_of(path, first, width, height):
    """Frames first..242 of the clip as rgb24 at width x height."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=gte(n\\,{first}),scale={width}:{height}"]
    cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    out = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    assert out.shape[0] == FRAMES - first, f"{path}: {out.shape[0]} frames from {first}, {FRAMES - first} expected"
    return out


def luma(x):
    x = x.astype(np.float32)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def end_picture(name):
    spec = importlib.util.spec_from_file_location("h3_packing", PACKING)
    packing = importlib.util.module_from_spec(spec)
    sys.modules["h3_packing"] = packing
    spec.loader.exec_module(packing)
    image = packing.prepare_keyframe_image(Image.open(IN / f"{name}.jpg").convert("RGB"), FULL_H, FULL_W, False)
    return luma(np.asarray(image.resize((W, H))))


def pair(a, b, arm, dest, end):
    label = "drawtext=fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.6:x=10:y=10:text="
    cut = f"trim=start_frame={FRAMES - 24},setpts=4*(PTS-STARTPTS)," if end else ""
    graph = (
        f"[0:v]{cut}scale=640:-2,{label}'{NAMES['S']}'[a];[1:v]{cut}scale=640:-2,{label}'{NAMES[arm]}'[b];[a][b]hstack"
    )
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(a), "-i", str(b), "-filter_complex", graph, "-an"]
    cmd += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(dest)]
    subprocess.run(cmd, check=True)


def grid(tiles, labels, cols):
    h, w = tiles[0].shape[:2]
    sheet = Image.new("RGB", (cols * w, -(-len(tiles) // cols) * h))
    draw = ImageDraw.Draw(sheet)
    for i, (tile, text) in enumerate(zip(tiles, labels)):
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(Image.fromarray(tile), (x, y))
        draw.rectangle((x, y, x + 9 * len(text) + 8, y + 16), fill=(0, 0, 0))
        draw.text((x + 4, y + 2), text, fill=(255, 255, 0))
    return sheet


def main():
    out, arms = Path(sys.argv[1]), sys.argv[2].split(",")
    ref = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    (out / "pairs").mkdir(exist_ok=True)
    (out / "crops").mkdir(exist_ok=True)
    extras = {}
    x0, y0, x1, y1 = BOX
    for clip, end_name in CLIPS.items():
        end = end_picture(end_name)
        rows = []
        for arm in arms:
            path = out / f"{arm}-{clip}.mp4"
            if not path.exists():
                continue
            full = frames_of(path, FRAMES - 8, FULL_W, FULL_H)
            crops = [f[y0:y1, x0:x1] for f in full]
            labels = [f"{arm} {clip} frame {FRAMES - 8 + i}" for i in range(8)]
            grid(crops, labels, 4).save(out / "crops" / f"{arm}-{clip}-last8.png")
            for part in (0, 4):
                name = f"{arm}-{clip}-f{FRAMES - 8 + part}-{FRAMES - 5 + part}.png"
                grid(crops[part : part + 4], labels[part : part + 4], 2).save(out / "crops" / name)
            small = frames_of(path, FRAMES - 17, 168, 96)  # 17 frames: the last 16 and the one before them
            diff = np.clip(np.abs(small[1:].astype(np.int16) - small[:-1].astype(np.int16)) * 8, 0, 255)
            rows.append((arm, np.hstack(list(small[1:])), np.hstack(list(diff.astype(np.uint8)))))
            y = luma(frames_of(path, FRAMES - 16, W, H))
            extras[f"{arm}-{clip}"] = {
                "to_end_picture_last16": [round(float(v), 2) for v in np.abs(y - end).mean((1, 2))]
            }
            if arm != "S" and (out / f"S-{clip}.mp4").exists():
                for tail in (False, True):
                    dest = out / "pairs" / f"{clip}-S-vs-{arm}{'-end' if tail else ''}.mp4"
                    pair(out / f"S-{clip}.mp4", path, arm, dest, tail)
            if arm == "S" and ref is not None and (ref / f"S-{clip}.mp4").exists():
                mine, theirs = (frames_of(p, 0, W, H).astype(np.int16) for p in (path, ref / f"S-{clip}.mp4"))
                d = np.abs(mine - theirs)
                extras[f"S-{clip}"]["against_ref"] = {
                    "ref": str(ref / f"S-{clip}.mp4"),
                    "largest_pixel_difference": int(d.max()),
                    "mean_difference": round(float(d.mean()), 4),
                    "frames_that_differ": int((d.reshape(FRAMES, -1).max(1) > 0).sum()),
                }
        if rows:
            strip = Image.new("RGB", (60 + 16 * 168, len(rows) * 2 * 96))
            draw = ImageDraw.Draw(strip)
            for i, (arm, colour, diff) in enumerate(rows):
                strip.paste(Image.fromarray(colour), (60, i * 192))
                strip.paste(Image.fromarray(diff), (60, i * 192 + 96))
                draw.text((6, i * 192 + 40), arm, fill=(255, 255, 0))
                draw.text((6, i * 192 + 136), f"{arm} d x8", fill=(255, 255, 0))
            strip.save(out / f"strips-{clip}.png")
    (out / "extras.json").write_text(json.dumps(extras, indent=1))
    print(json.dumps(extras))


if __name__ == "__main__":
    main()
