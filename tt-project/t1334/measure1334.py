#!/usr/bin/env python3
"""Task 1334: exports and rows of the Mystic two-pass arms (a copy of t1315/measure1334.py with RULE-DIP's head row,
the pose figure of frames 1-2, crops of any window, the frames 0-11 sheet and the window sheet).

  measure1334.py export <clip folder> <result folder> [--sharp] NAME...
      lossless frames (<name>.yuv + <name>.json + <name>.aud.npy) -> <result>/clips/<name>.mp4, x264 veryfast crf 17
      mbtree=0; --sharp writes <name>.sharp.mp4 with serving's unsharp=5:5:0.5:5:5:0 as well
  measure1334.py rows <result folder> <start picture> <last picture> CLIP.mp4...
      one row a clip in <result>/rows.jsonl: head move, fur shares, brightness, flicker, whole-frame shares, last frame
  measure1334.py pair <result folder> LABEL BASE.mp4 ARM.mp4
      first pass (PSNR, PCC) in <result>/pairs.jsonl; pair video (base left, arm right) and its difference video
  measure1334.py crops <result folder> <start picture> OUT.jpg LABEL=CLIP.mp4...
      a window (default the fur window of RULE-DIP; --box=x,y,w,h for another) at frames 8, 24, 120 at 2x, one row a
      clip, the start picture's crop first; --frame=T --cols=N lays the clips out N a row for one frame
  measure1334.py first12 <result folder> OUT.jpg LABEL=CLIP.mp4...
      frames 0-11 of the subject window, two rows of six a clip, the clips stacked in the order given
  measure1334.py window <result folder> OUT.jpg BOX LABEL=CLIP.mp4...
      frames 8, 24, 120 at half size with the window BOX (x,y,w,h) drawn: does the subject stay in it

Luma everywhere: (Y - 16) * 255 / 219 clipped to 0..255, at native size, read from the export.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H, FPS = 1344, 768, 24
ENC = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p "
       "-x264-params mbtree=0:colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24").split()
SHARPEN = "unsharp=5:5:0.5:5:5:0"
HEAD = (240, 328, 224, 208)  # x, y, w, h
FUR = (256, 464, 176, 176)
STILL = {"sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)}
FUR_FRAMES = (8, 24, 120)
LUMA_FRAMES = (0, 8, 24, 120)


def ff(*args, capture=False):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", *map(str, args)], capture_output=capture,
                          check=True)


def read_y(path):
    """Every frame's luma plane (uint8, n x H x W) of an mp4: 250 MB for a 10 s clip."""
    raw = ff("-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-", capture=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)
    return np.ascontiguousarray(a[:, :H])


def luma(y8):
    return np.clip((y8.astype(np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)


def pic_luma(path):
    im = Image.open(path).convert("RGB")
    assert im.size == (W, H), (path, im.size)
    return np.asarray(im, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def half(a):
    a = a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2]
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def win(a, box):
    x, y, w, h = box
    return a[..., y:y + h, x:x + w]


def shift(a0, yt, box):
    """Best whole-pixel (dx, dy) within 24 px that matches frame 0's window, ties to the smaller move."""
    x0, y0, w, h = box
    best = None
    for dy in range(-24, 25):
        for dx in range(-24, 25):
            m = float(np.mean((yt[y0 + dy:y0 + dy + h, x0 + dx:x0 + dx + w] - a0) ** 2))
            key = (m, dx * dx + dy * dy)
            if best is None or key < best[0]:
                best = (key, dx, dy)
    return best[1], best[2]


def r3(x):
    return round(float(x), 3)


def clip_rows(path, start, last):
    y8 = read_y(path)
    n = len(y8)
    row = {"clip": str(path), "name": Path(path).stem, "frames": n}
    # 1. head position
    a0 = win(luma(y8[0]), HEAD)
    move, dys, dxs = [0.0], [0], [0]
    for t in range(1, 13):
        dx, dy = shift(a0, luma(y8[t]), HEAD)
        move.append(float(np.hypot(dx, dy)))
        dys.append(int(dy))
        dxs.append(int(dx))
    # RULE-DIP: D = largest dy (down) over frames 1..8, 0 when none lower; sink = largest dy over frames 1..6;
    # pose12 = the larger move at frames 1 and 2 against frame 0 (the addition's pose line: a jump at 3 px or more)
    row["head"] = {"move": [r3(m) for m in move], "dx": dxs, "dy": dys, "max_1_8": r3(max(move[1:9])),
                   "D": max(0, max(dys[1:9])), "sink": max(dys[1:7]), "pose12": r3(max(move[1:3])),
                   "pulse": r3(max(move[1:7]) - min(move[7:13]))}
    # 2. fur detail against the start picture's window
    ps, pe = lap(win(start, FUR)), lap(half(win(start, FUR)))
    row["fur"] = {str(t): {"hair": r3(lap(win(luma(y8[t]), FUR)) / ps),
                           "edge": r3(lap(half(win(luma(y8[t]), FUR))) / pe)} for t in FUR_FRAMES}
    # 3. brightness against the start picture; whole-frame shares beside it
    fs, fe = lap(start), lap(half(start))
    row["luma"] = {str(t): r3(luma(y8[t]).mean() - start.mean()) for t in LUMA_FRAMES if t < n}
    row["whole"] = {str(t): {"hair": r3(lap(luma(y8[t])) / fs), "edge": r3(lap(half(luma(y8[t]))) / fe)}
                    for t in LUMA_FRAMES if t < n}
    # 4. still-pixel flicker
    row["flicker"] = {}
    for name, box in STILL.items():
        g = luma(win(y8[24:], box))
        d = g[1:] - g[:-1]
        row["flicker"][name] = r3(np.abs(d - d.mean((1, 2), keepdims=True)).mean())
    # the last frame against the last picture
    if last is not None:
        mse = float(np.mean((luma(y8[-1]) - last) ** 2))
        row["last_psnr"] = r3(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))
        row["last_luma"] = r3(luma(y8[-1]).mean() - last.mean())
    return row


def have(path, key):
    if not path.exists():
        return set()
    return {json.loads(line)[key] for line in path.read_text().splitlines() if line.strip()}


def cmd_export(src, out, names, sharp):
    src, clips = Path(src), Path(out) / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for name in names:
        rec = json.loads((src / f"{name}.json").read_text())
        w, h = rec["size"]
        assert (w, h) == (W, H), rec["size"]
        yuv = src / f"{name}.yuv"
        assert yuv.stat().st_size == rec["frames"] * w * h * 3 // 2, (name, yuv.stat().st_size)
        wav = clips / f"{name}.wav"
        wave = np.load(src / f"{name}.aud.npy")
        wave = wave.reshape(-1, wave.shape[-1]) if wave.ndim > 2 else wave
        if wave.ndim == 2 and wave.shape[0] < wave.shape[1]:
            wave = wave.T
        pcm = np.clip(np.rint(wave.astype(np.float32) * 32767.0), -32768, 32767).astype("<i2")
        ch = 1 if pcm.ndim == 1 else pcm.shape[1]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(rec["sampling_rate"]), "-ac", str(ch),
                        "-i", "-", str(wav)], input=pcm.tobytes(), check=True)
        for tag, vf in (("", []), (".sharp", ["-vf", SHARPEN])) if sharp else (("", []),):
            dst = clips / f"{name}{tag}.mp4"
            if dst.exists():
                continue
            tmp = clips / f".{name}{tag}.v.mp4"
            ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", FPS, "-i", yuv, *vf, "-an", *ENC, tmp)
            ff("-i", tmp, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
               "-shortest", dst)
            tmp.unlink()
            print("export", dst, dst.stat().st_size, flush=True)
        wav.unlink()


def cmd_rows(out, start, last, clips):
    out = Path(out)
    dst = out / "rows.jsonl"
    done = have(dst, "clip")
    start = pic_luma(start)
    last = None if last == "-" else pic_luma(last)
    for clip in clips:
        if str(clip) in done:
            continue
        row = clip_rows(clip, start, last)
        with dst.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("rows", row["name"], row["head"]["D"], row["head"]["pose12"], row["fur"]["24"], row["luma"].get("8"), row["flicker"],
              flush=True)


def cmd_pair(out, label, base, arm):
    out = Path(out)
    dst = out / "pairs.jsonl"
    if label not in have(dst, "label"):
        a, b = read_y(base), read_y(arm)
        n = min(len(a), len(b))
        se = 0.0
        for t in range(n):
            se += float(np.mean((a[t].astype(np.float32) - b[t].astype(np.float32)) ** 2))
        mse = se / n
        idx = list(range(0, n, 8))
        pcc = float(np.corrcoef(a[idx].reshape(-1).astype(np.float32), b[idx].reshape(-1).astype(np.float32))[0, 1])
        row = {"label": label, "base": str(base), "arm": str(arm), "frames": n,
               "psnr": r3(10 * np.log10(255.0 ** 2 / max(mse, 1e-9))), "pcc": round(pcc, 5)}
        del a, b
        with dst.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("pair", row, flush=True)
    pairs = out / "pairs"
    pairs.mkdir(exist_ok=True)
    col, dif = pairs / f"{label}.mp4", pairs / f"{label}.diff.mp4"
    enc = "-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params mbtree=0".split()
    if not col.exists():
        ff("-i", base, "-i", arm, "-filter_complex",
           "[0:v]scale=640:366[a];[1:v]scale=640:366[b];[a][b]hstack=inputs=2", "-map", "1:a?", "-c:a", "copy", *enc,
           col)
    if not dif.exists():  # |arm - base| on luma, 4 times, grey; left half the difference, right half the arm for place
        ff("-i", base, "-i", arm, "-filter_complex",
           "[0:v]format=gray[a];[1:v]format=gray,split[b][c];[a][b]blend=all_mode=difference,"
           "lutyuv=y='clip(val*4,0,255)',scale=640:366[d];[c]scale=640:366[e];[d][e]hstack=inputs=2", "-an", *enc, dif)
    print("pair videos", col, dif, flush=True)


def grab(clip, frames):
    sel = "+".join(f"eq(n\\,{t})" for t in frames)
    raw = ff("-i", clip, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
             capture=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def cover(img):
    """The start picture at the clip's size, as the chat's perframe.py fits it (cover crop, Lanczos)."""
    if img.size == (W, H):
        return img
    sc = max(W / img.width, H / img.height)
    nw, nh = max(W, math.ceil(img.width * sc)), max(H, math.ceil(img.height * sc))
    x, y = (nw - W) // 2, (nh - H) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + W, y + H))


def opts(items):
    o = {a[2:].split("=", 1)[0]: a.split("=", 1)[1] for a in items if a.startswith("--")}
    return o, [a for a in items if not a.startswith("--")]


def cmd_crops(out, start, dst, items):
    o, items = opts(items)
    x, y, w, h = [int(v) for v in o["box"].split(",")] if "box" in o else FUR
    cell = (w * 2, h * 2)
    pic = cover(Image.open(start).convert("RGB")).crop((x, y, x + w, y + h))
    if "frame" in o:  # one frame, the clips N a row
        t, cols = int(o["frame"]), int(o.get("cols", 3))
        cells = [("start picture", pic)]
        for item in items:
            label, clip = item.split("=", 1)
            cells.append((f"{label}  frame {t}", Image.fromarray(grab(clip, [t])[0][y:y + h, x:x + w])))
        pad = 6
        nrow = (len(cells) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (cell[0] + pad), nrow * (cell[1] + pad + 16)), "white")
        d = ImageDraw.Draw(sheet)
        for k, (label, im) in enumerate(cells):
            px, py = (k % cols) * (cell[0] + pad), (k // cols) * (cell[1] + pad + 16)
            d.text((px + 4, py + 2), label, fill="black")
            sheet.paste(im.resize(cell, Image.NEAREST), (px, py + 16))
        sheet.save(Path(out) / dst, quality=93)
        print("crops", Path(out) / dst, flush=True)
        return
    rows = [("start picture", [pic] * len(FUR_FRAMES))]
    for item in items:
        label, clip = item.split("=", 1)
        rows.append((label, [Image.fromarray(f[y:y + h, x:x + w]) for f in grab(clip, FUR_FRAMES)]))
    pad, lab = 6, 150
    sheet = Image.new("RGB", (lab + len(FUR_FRAMES) * (cell[0] + pad), 18 + len(rows) * (cell[1] + pad)), "white")
    d = ImageDraw.Draw(sheet)
    for j, t in enumerate(FUR_FRAMES):
        d.text((lab + j * (cell[0] + pad) + 4, 3), f"frame {t}", fill="black")
    for i, (label, ims) in enumerate(rows):
        d.text((4, 18 + i * (cell[1] + pad) + 4), label, fill="black")
        for j, im in enumerate(ims):
            sheet.paste(im.resize(cell, Image.NEAREST), (lab + j * (cell[0] + pad), 18 + i * (cell[1] + pad)))
    sheet.save(Path(out) / dst, quality=92)
    print("crops", Path(out) / dst, flush=True)


SUBJECT = (96, 320, 384, 256)  # the head window and the fur window together


def cmd_first12(out, dst, items):
    x, y, w, h = SUBJECT
    pad, lab = 4, 16
    sheet = Image.new("RGB", (6 * (w + pad), len(items) * 2 * (h + pad + lab)), "white")
    d = ImageDraw.Draw(sheet)
    for i, item in enumerate(items):
        label, clip = item.split("=", 1)
        for t, f in enumerate(grab(clip, range(12))):
            px, py = (t % 6) * (w + pad), (i * 2 + t // 6) * (h + pad + lab)
            d.text((px + 4, py + 2), f"{label}  frame {t}", fill="black")
            sheet.paste(Image.fromarray(f[y:y + h, x:x + w]), (px, py + lab))
    sheet.save(Path(out) / dst, quality=92)
    print("first12", Path(out) / dst, flush=True)


def cmd_window(out, dst, box, items):
    x, y, w, h = [int(v) for v in box.split(",")]
    cw, chh, lab = W // 2, H // 2, 16
    sheet = Image.new("RGB", (len(FUR_FRAMES) * (cw + 4), len(items) * (chh + 4 + lab)), "white")
    d = ImageDraw.Draw(sheet)
    for i, item in enumerate(items):
        label, clip = item.split("=", 1)
        for j, f in enumerate(grab(clip, FUR_FRAMES)):
            im = Image.fromarray(f)
            ImageDraw.Draw(im).rectangle((x, y, x + w, y + h), outline=(255, 0, 0), width=3)
            px, py = j * (cw + 4), i * (chh + 4 + lab)
            d.text((px + 4, py + 2), f"{label}  frame {FUR_FRAMES[j]}", fill="black")
            sheet.paste(im.resize((cw, chh), Image.BILINEAR), (px, py + lab))
    sheet.save(Path(out) / dst, quality=90)
    print("window", Path(out) / dst, flush=True)


def main(argv):
    cmd = argv[0]
    if cmd == "export":
        sharp = "--sharp" in argv
        args = [a for a in argv[1:] if a != "--sharp"]
        cmd_export(args[0], args[1], args[2:], sharp)
    elif cmd == "rows":
        cmd_rows(argv[1], argv[2], argv[3], argv[4:])
    elif cmd == "pair":
        cmd_pair(argv[1], argv[2], argv[3], argv[4])
    elif cmd == "crops":
        cmd_crops(argv[1], argv[2], argv[3], argv[4:])
    elif cmd == "first12":
        cmd_first12(argv[1], argv[2], argv[3:])
    elif cmd == "window":
        cmd_window(argv[1], argv[2], argv[3], argv[4:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
