#!/usr/bin/env python
"""t1135 step 2: the sheet of one A/B cell.

  python -I sheet1135.py <cell> <A dir> <B dir> <pair dir> <out dir> <start picture or -> [<name>=<frames dir> ...]

A is the authors' run (the adapter as a side branch, exact), B the same run with our loader's rounded weights in its
place. Both dirs hold frames/NNNN.png (lossless) and a.mp4 / b.mp4. Written to <out dir>, all from the lossless
frames, by the rule files written before any clip was opened (RULE.txt, RULE-ex4.txt):
  crops-<cell>-<region>-f<start>.png   8 frames of the 256 px region at 4x (nearest), A above B
  strips-<cell>.png                    whole frames at 0/25/50/75/100% of the clip, A above B
  pair-<cell>.mp4, pair-<cell>-<region>-4x.mp4   playable, A left, B right (x264 veryfast crf 17, no sharpening)
  look-*, detail-*, maps-*             the same pixels cut to a size a reader can open whole
  SHEET-<cell>.txt                     the first-pass numbers; none is a verdict
The extra <name>=<frames dir> clips only get the sharpness lines.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

cell, a_dir, b_dir, pair_dir, out_dir, start = sys.argv[1:7]
extras = dict(arg.split("=", 1) for arg in sys.argv[7:])
a_dir, b_dir, out_dir = Path(a_dir), Path(b_dir), Path(out_dir)
REGIONS = {"left": 0, "right": 192}  # x offset of each 256 px region, full height
SETS = {"ex4": (0, 60), "ex4lx": (0, 60), "c4": (60,)}[cell]  # ex4lx: the LightX2V A/B of cell ex4
FFMPEG = "/usr/bin/ffmpeg"
DARK = "/home/smarton/chat-run/dark.py"
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def load(folder):
    return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in sorted(Path(folder).glob("*.png"))])


def luma(frames):
    return frames.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def laplacian(y):  # 4-neighbour, interior pixels
    return y[..., 1:-1, :-2] + y[..., 1:-1, 2:] + y[..., :-2, 1:-1] + y[..., 2:, 1:-1] - 4 * y[..., 1:-1, 1:-1]


def sharpness(y):  # variance of the Laplacian of luma over the whole frame, one value a frame
    return laplacian(y).var(axis=(-2, -1))


def cells(values):  # [..., H, W] -> mean over 32x32 grid cells [..., H/32, W/32]
    h, w = values.shape[-2:]
    return values.reshape(*values.shape[:-2], h // 32, 32, w // 32, 32).mean(axis=(-3, -1))


def up(image, factor):
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)


def save(name, image):
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(out_dir / name)
    return name


def curve(name, y):
    s = sharpness(y)
    say(f"  {name}: frames 0-12 as a share of frame 24: " + " ".join(f"{v / s[24]:.2f}" for v in s[:13]))
    say(f"  {name}: sharpness at frame 24 {s[24]:.1f}, frame 120 {s[min(120, len(s) - 1)]:.1f}, "
        f"last frame ({len(s) - 1}) {s[-1]:.1f}, mean over the clip {s.mean():.1f}")
    return s


A, B = load(a_dir / "frames"), load(b_dir / "frames")
if A.shape != B.shape:
    raise SystemExit(f"arms differ in shape: {A.shape} against {B.shape}")
n, height, width = A.shape[:3]
yA, yB = luma(A), luma(B)
made = []
say(f"A/B sheet, cell {cell}: A = the authors' run with the adapter as a side branch (exact), B = the same run with "
    f"our loader's rounded bf16 weights")
say(f"written {time.strftime('%Y-%m-%d %H:%M %Z')}; {n} frames {width}x{height}; CPU, fp32, the authors' code; "
    "no device, no sparse attention")
say("No number here is a verdict on how a clip looks. Nobody watched the pair play.")
say()

say("a. sharpness (variance of the Laplacian of luma, whole frame, lossless frames)")
sA, sB = curve("A exact", yA), curve("B ours ", yB)
say(f"  B against A: frames 1-4 as a share of frame 24, B minus A: "
    + " ".join(f"{sB[i] / sB[24] - sA[i] / sA[24]:+.3f}" for i in range(1, 5))
    + f"; last frame B / A {sB[-1] / sA[-1]:.3f}; mean over the clip B / A {sB.mean() / sA.mean():.3f}")
for name, folder in extras.items():
    curve(name, luma(load(folder)))
say()

say("b. frame-to-frame difference in still, textured windows (mean |luma(t+1) - luma(t)|, 0-255 scale)")
dA, dB = np.abs(np.diff(yA, axis=0)), np.abs(np.diff(yB, axis=0))
motion = cells(dA).mean(axis=0)
energy = cells(np.pad(laplacian(yA[24]) ** 2, 1))
textured = energy > np.median(energy)
still = textured & (motion <= np.quantile(motion[textured], 0.25))
say(f"  windows: {int(still.sum())} of {still.size} cells of 32x32 (textured: over the median of A's frame-24 "
    "Laplacian energy; still: lowest quarter of those by A's own frame difference over the clip)")
for name, d in (("A exact", dA), ("B ours ", dB)):
    per = cells(d)[:, still].mean(axis=1)
    say(f"  {name}: frames 0-12 {per[:12].mean():.3f}; whole clip {per.mean():.3f}; largest single step "
        f"{per.max():.3f} at frame {int(per.argmax())}")
say()

say("c. frame 0 against the start picture (dark.py of the chat run, its own output)")
if start != "-":
    done = subprocess.run([sys.executable, "-I", DARK, start, str(a_dir / "a.mp4"), str(b_dir / "b.mp4")],
                          capture_output=True, text=True, timeout=900)
    for text in (done.stdout + done.stderr).strip().splitlines():
        say("  " + text)
else:
    say("  no start picture in this cell")
say()

say("d. B against A")
mse = ((A.astype(np.float64) - B) ** 2).mean(axis=(1, 2, 3))
psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12))
say(f"  PSNR of B against A a frame: median {np.median(psnr):.1f} dB, lowest {psnr.min():.1f} at frame "
    f"{int(psnr.argmin())}, highest {psnr.max():.1f}; frames 0-12: " + " ".join(f"{v:.1f}" for v in psnr[:13]))
say(f"  mean |A - B| of luma: {np.abs(yA - yB).mean():.2f} of 255; mean luma A {yA.mean():.2f}, B {yB.mean():.2f}")
progress = b_dir / "progress.jsonl"
if progress.exists():
    for text in progress.read_text().splitlines():
        row = json.loads(text)
        if row.get("stage") == "pair":
            say(f"  forward {row['index']}: same input {row['same_input']}; input differs by {row['x_rel']:.4f} of its "
                f"size, the transformer's output by {row['v_rel']:.4f} (cosine {row['v_cos']:.5f}); sound: input "
                f"{row['xa_rel']:.4f}, output {row['va_rel']:.4f}")
say()

# ---- pictures ----
positions = [round((n - 1) * p) for p in (0, 0.25, 0.5, 0.75, 1)]
made.append(save(f"strips-{cell}.png", np.vstack([np.hstack([arm[i] for i in positions]) for arm in (A, B)])))
gain = 16
maps = [np.abs(yA - yB).mean(axis=0), dA.mean(axis=0), dB.mean(axis=0)]
made.append(save(f"maps-{cell}.png", np.hstack([np.repeat((m * gain)[..., None], 3, axis=2) for m in maps])))
windows = {}
for region, x0 in REGIONS.items():
    for first in SETS:
        frames = list(range(first, first + 8))
        cropA, cropB = A[frames, :, x0:x0 + 256], B[frames, :, x0:x0 + 256]
        made.append(save(f"crops-{cell}-{region}-f{first}.png",
                         np.vstack([np.hstack([up(c, 4) for c in arm]) for arm in (cropA, cropB)])))
        made.append(save(f"look-{cell}-{region}-f{first}.png",
                         np.vstack([np.hstack(list(arm[:6])) for arm in (cropA, cropB)])))
        # two 96 px windows of the region at 4x, small enough to open whole: the most textured one in A's first frame
        # of the set, and the one where the arms differ most over the 8 frames
        texture = np.pad(laplacian(yA[first, :, x0:x0 + 256]) ** 2, 1)
        differ = np.abs(yA[frames, :, x0:x0 + 256] - yB[frames, :, x0:x0 + 256]).mean(axis=0)
        for kind, score in (("tex", texture), ("dif", differ)):
            spots = [(score[y:y + 96, x:x + 96].sum(), y, x) for y in range(0, 161, 16) for x in range(0, 161, 16)]
            _, y, x = max(spots)
            windows[f"{region}-f{first}-{kind}"] = [x0 + x, y]
            rows = [np.hstack([up(c[y:y + 96, x:x + 96], 4) for c in arm[half:half + 4]])
                    for half in (0, 4) for arm in (cropA, cropB)]
            made.append(save(f"detail-{cell}-{region}-f{first}-{kind}.png", np.vstack(rows)))
    scale = (f"[0:v]crop=256:256:{x0}:0,scale=1024:1024:flags=neighbor[a];"
             f"[1:v]crop=256:256:{x0}:0,scale=1024:1024:flags=neighbor[b];[a][b]hstack")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "24", "-i", str(a_dir / "frames/%04d.png"),
                    "-framerate", "24", "-i", str(b_dir / "frames/%04d.png"), "-filter_complex", scale,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                    str(out_dir / f"pair-{cell}-{region}-4x.mp4")], check=True)
    made.append(f"pair-{cell}-{region}-4x.mp4")
subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "24", "-i", str(a_dir / "frames/%04d.png"),
                "-framerate", "24", "-i", str(b_dir / "frames/%04d.png"), "-filter_complex", "hstack",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                str(out_dir / f"pair-{cell}.mp4")], check=True)
made.append(f"pair-{cell}.mp4")

say("files (A above B in pictures, A left and B right in the playable pairs):")
say(f"  crops-{cell}-<left|right>-f<first frame>.png: 8 frames of the region (left x 0-255, right x 192-447) at 4x")
say(f"  strips-{cell}.png: frames {positions}")
say(f"  pair-{cell}.mp4, pair-{cell}-<left|right>-4x.mp4: playable")
say(f"  look-*: frames first..first+5 of the region at 1x; detail-*: a 96 px window at 4x, rows A, B (first 4 frames), "
    "A, B (next 4); tex = the most textured window in A, dif = where the arms differ most")
say(f"  maps-{cell}.png: x{gain}, left to right: mean |A - B|, A's mean frame difference, B's mean frame difference")
say(f"  windows (x, y of the 96 px detail windows): {json.dumps(windows)}")
(out_dir / f"SHEET-{cell}.txt").write_text("\n".join(lines) + "\n")
print(json.dumps({"made": made}))
