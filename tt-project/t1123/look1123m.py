#!/usr/bin/env python3
"""look1123m.py: the files RULE-MYSTIC-ON-S3.txt names, for the Mystic-on-Sulphur-3 clips of task #1123 beside task
#1140's plain Sulphur 3 clip of the same case, seed and settings (the same start noise). It picks no verdict.

  look1123m.py grid               frame 150 of each alley clip with a 64 px grid (crops/grid/), opened only to place
                                  the face and plants windows; they go into windows-mystic-s3.json beside this script
  look1123m.py look               per clip: the scene detector (task #1140's cut1140.py, unchanged), the method's numbers
                                  (method1140.py, first.py, dark.py), a difference video (diff/), the pair against the
                                  reference (pairs/), crop sheets (crops/mystic-s3/) and numbers-mystic-s3.json

Run with python -I from another folder, through fasth3-cpu. Reads the clips; writes only under the output folder.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1140"))
import method1140 as M  # noqa: E402

OUT = Path("/home/smarton/fasth3/private/lightx2v-10eros")
REF = Path("/home/smarton/fasth3/private/sulphur3/clips")
PICTURE = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
CHAT = "/home/smarton/chat-run"
WINFILE = HERE / "windows-mystic-s3.json"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TITLE = {"s3": "plain Sulphur 3 (task #1140, the reference)", "s3m025": "Sulphur 3 + Mystic V5 at 0.25",
         "s3m100": "Sulphur 3 + Mystic V5 at 1.0"}
CASES = {"alley": ("alley-10-f49-d-s6", "the alley with the sitting person (text, seed 6)"),
         "ex4s": ("ex4s-10-f49-d-s44", "the hedgehog start frame (seed 44)")}


def clips(case):
    """The reference first, then this task's clips of the case that exist."""
    tail = CASES[case][0]
    got = {"s3": REF / f"s3-{tail}.mp4"}
    for arm in ("s3m025", "s3m100"):
        p = OUT / "clips" / f"{arm}-{tail}.mp4"
        if p.exists():
            got[arm] = p
    return got


def rgb(clip):
    w, h = M.size(clip)
    raw = subprocess.run([M.FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def tile(a, k):  # nearest-neighbour enlargement
    a = np.asarray(a)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    return np.repeat(np.repeat(a, k, 0), k, 1).astype(np.uint8)


def sheet(rows, labels, heads, out):
    """rows: lists of tiles of one size; heads: one caption a row; labels: one caption a column."""
    font = ImageFont.truetype(FONT, 13)
    th, tw = rows[0][0].shape[:2]
    pad, top = 4, 18
    img = Image.new("RGB", (pad + len(labels) * (tw + pad), len(rows) * (th + 2 * top + pad) + pad), "black")
    d = ImageDraw.Draw(img)
    for r, (tiles, head) in enumerate(zip(rows, heads)):
        y = pad + r * (th + 2 * top + pad)
        d.text((pad, y), head, fill="yellow", font=font)
        for c, t in enumerate(tiles):
            x = pad + c * (tw + pad)
            d.text((x, y + top), labels[c], fill="white", font=font)
            img.paste(Image.fromarray(t), (x, y + 2 * top))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return str(out)


def window(g, x0, y0, side, a, b):  # page1140.py's: mean change a frame with each frame's brightness step removed
    d = np.diff(g[a:b, y0:y0 + side, x0:x0 + side], axis=0)
    return round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 3) if len(d) else None


def cut(clip, stills):
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, "-I", str(HERE.parent / "t1140" / "cut1140.py"), str(clip), str(stills)],
                           capture_output=True, text=True, cwd=tmp)
    line = (r.stdout.strip().splitlines() or [f"CUT failed: {r.stderr.strip()[-200:]}"])[-1]
    frame = int(line.split("(frame ")[1].split(" ")[0]) if "cut at" in line else None
    return line, frame


def tool(name, *args):
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, "-I", f"{CHAT}/{name}", *map(str, args)], capture_output=True, text=True, cwd=tmp)
    return (r.stdout.strip() or r.stderr.strip()[-300:]).splitlines()


def pair(left, right, text_l, text_r, out):
    with tempfile.TemporaryDirectory() as tmp:
        tl, tr = Path(tmp) / "l.txt", Path(tmp) / "r.txt"
        tl.write_text(text_l)
        tr.write_text(text_r)
        draw = "drawtext=fontfile={f}:textfile={t}:x=8:y=8:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.6"
        part = out.with_name("." + out.name)
        subprocess.run([M.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(left), "-i", str(right), "-filter_complex",
                        f"[0:v]scale=640:-2,{draw.format(f=FONT, t=tl)}[l];[1:v]scale=640:-2,{draw.format(f=FONT, t=tr)}[r];[l][r]hstack=shortest=1[v]",
                        "-map", "[v]", "-map", "1:a?", *M.X264, "-c:a", "copy", "-threads", "4", "-f", "mp4", str(part)], check=True)
        part.replace(out)
    return str(out)


def grid():
    font = ImageFont.truetype(FONT, 12)
    for arm, clip in clips("alley").items():
        out = OUT / "crops" / "grid" / f"{clip.stem}-f150.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(rgb(clip)[150])
        d = ImageDraw.Draw(img)
        for x in range(0, img.width, 64):
            d.line([(x, 0), (x, img.height)], fill=(255, 255, 0), width=1)
            d.text((x + 2, 2), str(x), fill=(255, 255, 0), font=font)
        for y in range(0, img.height, 64):
            d.line([(0, y), (img.width, y)], fill=(255, 255, 0), width=1)
            d.text((2, y + 2), str(y), fill=(255, 255, 0), font=font)
        img.save(out, quality=92)
        print(f"GRID {arm}: {out}", flush=True)


def look():
    wins = json.loads(WINFILE.read_text()) if WINFILE.exists() else {}
    numbers = {}
    for case, (tail, what) in CASES.items():
        got = clips(case)
        if len(got) < 2:
            print(f"LOOK {case}: no clip of this task yet", flush=True)
            continue
        col, gray, info = {}, {}, {}
        for arm, clip in got.items():
            w, h = M.size(clip)
            col[arm], gray[arm] = rgb(clip), M.read(str(clip), w, h, "gray")
            line, frame = cut(clip, OUT / "stills")
            n = {"clip": str(clip), "what": TITLE[arm], "scene_detector": line, "cut_frame": frame, "frames": len(gray[arm])}
            m = M.method(str(clip), PICTURE if case == "ex4s" else None, still_camera=case == "ex4s")
            n["method"] = M.lines(m)
            sharp = m["sharpness_f0_24_share_of_picture" if case == "ex4s" else "sharpness_f0_24_share_of_f24"]
            n["sharpness_f0_f8_f24_lowest"] = [sharp[0], sharp[8], sharp[24], min(sharp)]
            n["mean_luma_f0_f120"] = [m["mean_luma"][0], m["mean_luma"][120]]
            if case == "ex4s":
                end = frame or len(gray[arm])
                n["still_windows_f24_to_cut"] = {k: window(gray[arm], x0, y0, s, 24, end) for k, (x0, y0, s) in M.WINDOWS.items()}
                n["luma_fit"] = m["luma_fit_against_picture"]
                n["first.py"], n["dark.py"] = tool("first.py", clip), tool("dark.py", PICTURE, clip)
            if arm != "s3":
                dv = OUT / "diff" / f"{clip.stem}-diff.mp4"
                dv.parent.mkdir(parents=True, exist_ok=True)
                if not dv.exists():
                    M.difference_video(col[arm], str(dv))
                n["difference_video"] = str(dv)
                k = min(len(gray[arm]), len(gray["s3"]))
                mse = ((gray[arm][:k] - gray["s3"][:k]) ** 2).mean((1, 2))
                ps = 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-6))
                n["psnr_db_against_reference"] = {"f0": round(float(ps[0]), 1), "f24_to_last": round(float(ps[24:].mean()), 1)}
                pv = OUT / "pairs" / f"{clip.stem}-vs-s3.mp4"
                pv.parent.mkdir(parents=True, exist_ok=True)
                if not pv.exists():
                    pair(got["s3"], clip, f"{TITLE['s3']}  {case} 49 forwards, speed defaults off",
                         f"{TITLE[arm]}  same start noise and settings", pv)
                n["pair"] = str(pv)
            info[arm] = n
        heads = lambda extra: [f"{TITLE[a]}  [{got[a].stem}]  {extra(a)}  {wins.get(got[a].stem, {}).get('note', '')}" for a in got]  # noqa: E731
        sheets = {}
        if case == "alley":
            missing = [got[a].stem for a in got if got[a].stem not in wins]
            if missing:
                print(f"LOOK alley: no windows yet for {missing}: run `grid`, then fill {WINFILE}", flush=True)
            else:
                face, plants = {}, {}
                for a in got:
                    (fx, fy), (px, py) = wins[got[a].stem]["face"], wins[got[a].stem]["plants"]
                    face[a] = (slice(max(0, fy - 64), fy + 64), slice(max(0, fx - 64), fx + 64))
                    plants[a] = (slice(py, py + 192), slice(px, px + 192))
                    g = gray[a]
                    info[a]["face_window_centre"], info[a]["plants_window_corner"] = [fx, fy], [px, py]
                    info[a]["face_sharpness_f120_180"] = round(float(np.mean([M.lap(f[face[a]]) for f in g[120:181]])), 1)
                    info[a]["face_change_f120_180"] = window(g, face[a][1].start, face[a][0].start, 128, 120, 181)
                    info[a]["plants_change_f24_last"] = window(g, px, py, 192, 24, len(g))
                    info[a]["plants_change_f120_180"] = window(g, px, py, 192, 120, 181)
                fr = (120, 135, 148, 149, 150, 151, 152, 153, 165, 180)
                sheets["face"] = sheet([[tile(col[a][t][face[a]], 2) for t in fr] for a in got], [f"f{t} x2" for t in fr],
                                       heads(lambda a: f"face 128 px at {wins[got[a].stem]['face']}, sharpness f120-180 "
                                                       f"{info[a]['face_sharpness_f120_180']}, change {info[a]['face_change_f120_180']}"),
                                       OUT / "crops" / "mystic-s3" / "alley-face.png")
                d8 = lambda a, t: np.clip(np.abs(gray[a][t + 1][plants[a]] - gray[a][t][plants[a]]) * 8, 0, 255)  # noqa: E731
                sheets["plants"] = sheet([[tile(col[a][150][plants[a]], 2), tile(col[a][151][plants[a]], 2), tile(col[a][152][plants[a]], 2),
                                           tile(d8(a, 150), 2), tile(d8(a, 151), 2)] for a in got],
                                         ["f150 x2", "f151 x2", "f152 x2", "|f151-f150| x8", "|f152-f151| x8"],
                                         heads(lambda a: f"plants 192 px at {wins[got[a].stem]['plants']}, change f24-last "
                                                         f"{info[a]['plants_change_f24_last']}, f120-180 {info[a]['plants_change_f120_180']}"),
                                         OUT / "crops" / "mystic-s3" / "alley-plants.png")
        else:
            first = min(info[a]["cut_frame"] or info[a]["frames"] for a in got)
            tt = min(100, first - 4)
            pic = np.asarray(M.cover(Image.open(PICTURE).convert("RGB"), 1344, 768))
            for name, (x0, y0, s) in M.WINDOWS.items():
                sl = (slice(y0, y0 + s), slice(x0, x0 + s))
                d8 = lambda a, t: np.clip(np.abs(gray[a][t + 1][sl] - gray[a][t][sl]) * 8, 0, 255)  # noqa: E731
                sheets[name] = sheet([[tile(pic[sl], 2), tile(col[a][0][sl], 2), tile(col[a][8][sl], 2), tile(col[a][24][sl], 2),
                                       tile(col[a][60][sl], 2), tile(col[a][tt][sl], 2), tile(col[a][tt + 1][sl], 2),
                                       tile(d8(a, tt), 2), tile(d8(a, tt + 1), 2)] for a in got],
                                     ["start picture x2", "f0", "f8", "f24", "f60", f"f{tt}", f"f{tt + 1}", f"|f{tt + 1}-f{tt}| x8",
                                      f"|f{tt + 2}-f{tt + 1}| x8"],
                                     heads(lambda a: f"{name} window {x0},{y0},{s}; change f24 to the cut "
                                                     f"{info[a]['still_windows_f24_to_cut'][name]}; "
                                                     + (f"cut at frame {info[a]['cut_frame']}" if info[a]["cut_frame"] else "no cut")),
                                     OUT / "crops" / "mystic-s3" / f"ex4s-{name}.png")
            # the two subjects, the same window in each clip, before the first cut of any of them (read off the still at
            # frame 90: the hedgehog's face at x 220-476, y 330-586; the rabbit's at x 850-1106, y 250-506)
            for name, (hx, hy) in {"hedgehog": (220, 330), "rabbit": (850, 250)}.items():
                sl = (slice(hy, hy + 256), slice(hx, hx + 256))
                sheets[name] = sheet([[tile(pic[sl], 2), tile(col[a][0][sl], 2), tile(col[a][8][sl], 2), tile(col[a][24][sl], 2),
                                       tile(col[a][60][sl], 2), tile(col[a][tt][sl], 2)] for a in got],
                                     ["start picture x2", "f0", "f8", "f24", "f60", f"f{tt}"],
                                     heads(lambda a: f"{name} window {hx},{hy},256"), OUT / "crops" / "mystic-s3" / f"ex4s-{name}.png")
        # full frames: 0, 25, 50, 75, 100 % of each clip, the clips under each other
        fr = [0, 60, 121, 181, 242]
        small = lambda a, t: np.asarray(Image.fromarray(col[a][min(t, len(col[a]) - 1)]).resize((448, 256), Image.LANCZOS))  # noqa: E731
        sheets["frames"] = sheet([[small(a, t) for t in fr] for a in got], [f"f{t}" for t in fr],
                                 heads(lambda a: info[a]["scene_detector"].split("scene detector: ")[-1].split(";")[0]),
                                 OUT / "crops" / "mystic-s3" / f"{case}-frames.png")
        numbers[case] = {"what": what, "clips": info, "sheets": sheets}
        for a, n in info.items():
            print(f"LOOK {case} {a}: {json.dumps({k: v for k, v in n.items() if k not in ('method', 'first.py', 'dark.py')})}", flush=True)
            for line in n["method"]:
                print(f"    {line}", flush=True)
        print(f"LOOK {case} sheets: {json.dumps(sheets)}", flush=True)
        del col, gray
    (OUT / "numbers-mystic-s3.json").write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    {"grid": grid, "look": look}[sys.argv[1]]()
