"""t1025: the blind drink-can look (NOTES.md, the rule), t997/can20.py with the cells and folders changed.

One full-size 672x576 window a pair, the same for both arms, at 62%, 75%, 87% and 97% of the clip, A beside B in an
order drawn per pair (seed string "t1025 can <pair>"); 2 pictures a pair (2 frames each) in <sheet>/can/, the key in
<post>/can-key.json, apart from the pictures (added to, not rewritten).
can1025.py overview <group>  writes <post>/can-overview-<group>.jpg first: both arms at quarter size with the window
drawn, to check the can is inside it (WIN moves a pair's window, the same for both arms; SKIP leaves a pair out).
can1025.py sbs <group>  writes the playable side-by-side clips (dense left, Sol right, labelled, 1288 px wide, no
audio) to <sheet>/play/, and can1025.py open <group> the same windows with the arms named (dense left) to
<sheet>/crops/: both only after that group's marks are in.
Groups: i8, i68, t8 (this task's 8-step cells: start frame 10 s; 6 s; text), i4, t4 (its 4-step cells), old (step 6: the can pair of
8-step cells already on disk, in <sheet>/old/ and <post>-old/).
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1025/can1025.py [overview|sbs|open] <group>
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NEW = Path("/home/smarton/fasth3/data/t1025/out-land-9cf21b09f31b")
R979 = Path("/home/smarton/fasth3/data/t979")
SHEET, POST = Path("/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/t2va-can"), Path("/home/smarton/fasth3/data/t1025/post")
CAN = (4243, 4249, 4255, 4261)
# group -> [(pair prefix, clip folder, (dense stem, default stem), seeds)]
GROUPS = {
    "i8": [("t2va-mystic-i2v-10s-8", NEW / "t2va-mystic-i2v-10s-8", ("dense", "default"), CAN)],
    "i68": [("t2va-mystic-i2v-6s-8", NEW / "t2va-mystic-i2v-6s-8", ("dense", "default"), CAN)],
    "t8": [("t2va-mystic-t2v-10s-8", NEW / "t2va-mystic-t2v-10s-8", ("dense", "default"), CAN)],
    "i4": [("t2va-mystic-i2v-10s-4", NEW / "t2va-mystic-i2v-10s-4", ("dense", "default"), CAN)],
    "t4": [("t2va-mystic-t2v-10s-4", NEW / "t2va-mystic-t2v-10s-4", ("dense", "default"), CAN)],
    # 0.25 fuse on a ref2va pipeline (#997's re-run), then the 0.75 fuse's 8-step cells (#979: its Sol arm is named sol)
    "old": [(f"m025-{c}", R979 / "out-land-bc83f80b9d3c" / c, ("dense", "default"), CAN[:1]) for c in ("mystic-r2v-10s-8", "mystic-r2v-6s-8", "mystic-t2v-6s-8")]
    + [(f"m075-{c}", R979 / "out" / c, ("dense", "sol"), CAN[:1]) for c in ("mystic-i2v-10s-8", "mystic-r2v-10s-8", "mystic-r2v-6s-8", "mystic-t2v-10s-8")],
}
ARMS = ("dense", "default")
FRAMES = {"6": 158, "10": 243}
FRACS, CW, CH, W, H = (0.62, 0.75, 0.87, 0.97), 672, 576, 1344, 768
FONT = ImageFont.load_default(size=22)
DEJAVU = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
# pair name -> (x0, y0) where the default window (672, 192) misses the can; filled from the overview, both arms alike
WIN: dict[str, tuple[int, int]] = {
    "t2va-mystic-t2v-10s-8_s4261": (672, 96),  # the can's rim is above y 192 at frame 235 in both arms
    "t2va-mystic-t2v-10s-4_s4261": (672, 96),  # the same seed at 4 steps: the rim is above y 192 at frames 150 and 235 in both arms
}
SKIP: set[str] = set()  # pairs whose clips show no can, or whose can fits no one window in both arms


def frames(mp4, picks):
    pick = "+".join(f"eq(n\\,{n})" for n in picks)
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", str(mp4), "-an", "-vf", f"select={pick}", "-vsync", "0",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(-1, H, W, 3)


def label(sheet, x, y, text):
    ImageDraw.Draw(sheet).text((x + 6, y + 4), text, font=FONT, fill=(255, 255, 0), stroke_width=3, stroke_fill=(0, 0, 0))


def pairs(group):
    for prefix, folder, stems, seeds in GROUPS[group]:
        picks = [int(FRAMES[re.search(r"-(\d+)s-", prefix).group(1)] * f) for f in FRACS]
        for s in seeds:
            name = f"{prefix}_s{s}"
            if name not in SKIP:
                yield name, picks, {a: folder / f"{stem}_s{s}.mp4" for a, stem in zip(ARMS, stems)}, WIN.get(name, (672, 192))


def places(group):
    return (SHEET / "old", POST.with_name("post-old")) if group == "old" else (SHEET, POST)


def overview(group):
    rows = [(name, picks, clips[a], win) for name, picks, clips, win in pairs(group) for a in ARMS]
    sheet = Image.new("RGB", (336 * len(FRACS), 192 * len(rows)))
    for r, (name, picks, clip, (x0, y0)) in enumerate(rows):
        for k, frame in enumerate(frames(clip, picks)):
            sheet.paste(Image.fromarray(frame).resize((336, 192), Image.LANCZOS), (k * 336, r * 192))
            ImageDraw.Draw(sheet).rectangle((k * 336 + x0 // 4, r * 192 + y0 // 4, k * 336 + (x0 + CW) // 4 - 1, r * 192 + (y0 + CH) // 4 - 1), outline=(255, 255, 0))
        ImageDraw.Draw(sheet).text((4, r * 192 + 2), name, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    post = places(group)[1]
    post.mkdir(parents=True, exist_ok=True)
    sheet.save(post / f"can-overview-{group}.jpg", quality=90)
    print(post / f"can-overview-{group}.jpg")


def main(group, named=False):
    sheet_dir, post = places(group)
    out, keyfile = sheet_dir / ("crops" if named else "can"), post / "can-key.json"
    out.mkdir(parents=True, exist_ok=True)
    post.mkdir(parents=True, exist_ok=True)
    key = json.loads(keyfile.read_text()) if keyfile.exists() else {}
    for name, picks, clips, (x0, y0) in pairs(group):
        order = list(ARMS)
        if not named:
            random.Random(f"t1025 can {name}").shuffle(order)
        got = {a: frames(clips[a], picks) for a in order}
        for part in (0, 1):
            sheet = Image.new("RGB", (CW * 2, CH * 2))
            for col, a in enumerate(order):
                for row in (0, 1):
                    k = part * 2 + row
                    sheet.paste(Image.fromarray(got[a][k][y0:y0 + CH, x0:x0 + CW]), (col * CW, row * CH))
                    label(sheet, col * CW, row * CH, f"{('dense', 'Sol')[col] if named else 'AB'[col]}, frame {picks[k]}")
            sheet.save(out / f"{name}_can{part + 1}.jpg", quality=92)
        if not named:
            key[name] = {"A": order[0], "B": order[1], "window": [x0, y0], "frames": picks}
    if not named:
        keyfile.write_text(json.dumps(key, indent=1))
    print(f"can1025 {group}: pictures in {out}; key {keyfile} ({len(key)} pair(s))")


def sbs(group):
    play = places(group)[0] / "play"
    play.mkdir(parents=True, exist_ok=True)
    for name, _, clips, _ in pairs(group):
        out = play / f"{name}.mp4"
        if out.exists():
            continue
        half = "[{i}:v]scale=644:368:flags=lanczos,pad=iw:ih+28:0:28:black,drawtext=fontfile=" + DEJAVU + ":text='{t}':x=8:y=5:fontsize=18:fontcolor=white[h{i}]"
        seed = name.rsplit("_s", 1)[1]
        fc = ";".join([half.format(i=0, t=f"dense  seed {seed}"), half.format(i=1, t=f"Sol (default)  seed {seed}"), "[h0][h1]hstack=inputs=2[v]"])
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(clips["dense"]), "-i", str(clips["default"]), "-filter_complex", fc,
                        "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-threads", "4", str(out) + ".part.mp4"], check=True)
        Path(str(out) + ".part.mp4").replace(out)
        print("wrote", out, out.stat().st_size, flush=True)


if __name__ == "__main__":
    mode, group = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("blind", sys.argv[1])
    {"overview": overview, "sbs": sbs, "open": lambda g: main(g, named=True), "blind": main}[mode](group)
