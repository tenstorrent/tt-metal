"""t857: the side-by-side sheet for the user's look at #769's two matmul gains before and after they land on
ltx-rt: today's default beside stage 1 (BALANCED all-gather matmul pins) and stage 2 (stage 1 + FF up and to_qkv
at LoFi), same seeds and frames, with the clips linked and #769's timing, VBench, frame and audio tables. Built
only from what #769 rendered under /home/smarton/fasth3/data/t769/ (no device job, no scoring); the landing
head's own device check is added from tt-project/t857/landing.json once it exists.
Writes /home/smarton/fasth3/private/matmul-sheet/ (index.html, mp4/, png/).
Run: tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t857/sheet857.py
"""
import datetime
import html
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import zoneinfo

from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
DATA = pathlib.Path("/home/smarton/fasth3/data/t769")
OUT = pathlib.Path("/home/smarton/fasth3/private/matmul-sheet")
SEEDS = range(5)
ARMS = {  # #769's arm name -> label
    "base": "today's default (ltx-rt before the landing)",
    "balanced": "stage 1: BALANCED all-gather matmul pins",
    "lofi": "stage 2: stage 1 + FF up and to_qkv at LoFi (the landing's default)",
}
WIDE = (30, 101, 172, 242)  # frames of the whole-frame picture, scaled to 448x256
CLOSE = (101, 242)  # frames of the detail picture: centre 672x384 at full resolution, no scaling
# #769's paired timing (exabox, t2v, every arm in one job; tt-project/t769): ms a step and whole clip, seconds
TIMING = (
    ("10 s (243 frames)", "2115", "2023", "1942", "18.79", "18.04", "17.40"),
    ("6 s (158 frames)", "1203", "1133", "1057", "10.95", "10.33", "9.76"),
)


def link(src, name):
    dst = OUT / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copy2(src, dst)
    return name


def frames(clip, numbers, tmp):
    """The clip's frames `numbers` as PIL images (one ffmpeg decode, one thread)."""
    pick = "+".join(f"eq(n\\,{n})" for n in numbers)
    stem = pathlib.Path(tmp) / f"f{abs(hash(str(clip)))}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(clip), "-vf", f"select='{pick}'", "-vsync", "0",
         "-frames:v", str(len(numbers)), f"{stem}_%d.png"],
        check=True,
    )
    return [Image.open(f"{stem}_{i + 1}.png").convert("RGB") for i in range(len(numbers))]


def picture(rows, name):
    """rows: [(label, [images])] -> one picture, a row per arm, saved under png/."""
    width, height = rows[0][1][0].size
    font = ImageFont.load_default(size=18)
    sheet = Image.new("RGB", (width * len(rows[0][1]), height * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (label, images) in enumerate(rows):
        for c, image in enumerate(images):
            sheet.paste(image, (c * width, r * height))
        box = draw.textbbox((6, r * height + 4), label, font=font)
        draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill="black")
        draw.text((6, r * height + 4), label, fill="white", font=font)
    (OUT / "png").mkdir(parents=True, exist_ok=True)
    sheet.save(OUT / "png" / name, optimize=True)
    return f"png/{name}"


def crop(image):
    w, h = image.size
    return image.crop((w // 2 - 336, h // 2 - 192, w // 2 + 336, h // 2 + 192))


def table(head, rows):
    cells = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{cells}</tr>{body}</table>"


def pre(path, first=None):
    lines = path.read_text().splitlines()
    return "<pre>" + html.escape("\n".join(lines[:first] if first else lines)) + "</pre>"


def seed_block(title, clips, tag, tmp):
    """clips: [(label, mp4 path, link name)] -> the two pictures and the players of one seed."""
    wide, close = [], []
    for label, clip, _ in clips:
        shots = frames(clip, sorted(set(WIDE + CLOSE)), tmp)
        by = dict(zip(sorted(set(WIDE + CLOSE)), shots))
        wide.append((label, [by[n].resize((448, 256), Image.LANCZOS) for n in WIDE]))
        close.append((label, [crop(by[n]) for n in CLOSE]))
    videos = "".join(
        f"<div class='v'><video controls loop preload='none' src='{link(clip, name)}'></video>"
        f"<div class='small'>{label} · <a href='{name}'>{name}</a></div></div>"
        for label, clip, name in clips
    )
    return (
        f"<h2>{title}</h2><div class='small'>Rows top to bottom: {'; '.join(label for label, _, _ in clips)}. "
        f"Whole frames {', '.join(map(str, WIDE))} of 243.</div>"
        f"<img class='t' loading='lazy' src='{picture(wide, f'wide_{tag}.png')}'>"
        f"<div class='small'>Detail: frames {' and '.join(map(str, CLOSE))}, the centre 672x384 pixels at full "
        f"resolution (no scaling).</div><img class='t' loading='lazy' src='{picture(close, f'close_{tag}.png')}'>"
        f"<div class='vr'>{videos}</div>"
    )


def main():
    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M %Z, %b %d")
    landing = json.loads((HERE / "landing.json").read_text()) if (HERE / "landing.json").exists() else None
    look = (HERE / "look857.txt").read_text().strip() if (HERE / "look857.txt").exists() else ""
    blocks = []
    with tempfile.TemporaryDirectory() as tmp:
        if landing:
            clips = [(arm["label"], arm["clip"], f"mp4/landing_{arm['name']}.mp4") for arm in landing["arms"]]
            blocks.append(seed_block(f"The landing head's own clips ({landing['where']}), seed 0", clips, "landing", tmp))
        for seed in SEEDS:
            clips = [
                (label, DATA / f"q/out_{arm}_f243/t2v_ex1_s{seed}.mp4", f"mp4/{arm}_s{seed}.mp4")
                for arm, label in ARMS.items()
            ]
            blocks.append(seed_block(f"Seed {seed}", clips, f"s{seed}", tmp))

    landed = ""
    if landing:
        landed = (
            f"<h2>The landing head's own device check ({landing['where']})</h2>"
            + table(landing["head"], landing["rows"])
            + f"<div class='small'>{landing['note']}</div>"
        )
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>10Eros-Max matmul gains: default, stage 1, stage 2</title><style>
body{{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}}
h1{{font-size:22px;margin:0 0 6px}}h2{{font-size:17px;margin:28px 0 8px}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #c9c9c9;padding:4px 7px;vertical-align:top;text-align:left}}
th{{background:#eee}}.box{{background:#fff;border:1px solid #c9c9c9;padding:10px 14px;margin:10px 0;max-width:1250px}}
.look{{background:#fffbe6;border-left:4px solid #d4b106;padding:8px 12px;margin:8px 0;max-width:1250px;white-space:pre-wrap}}
.small{{font-size:12.5px;color:#555}}img.t{{max-width:1792px;width:100%;border:1px solid #999}}
pre{{background:#fff;border:1px solid #c9c9c9;padding:8px 10px;overflow-x:auto;font-size:12px}}
.vr{{display:flex;gap:6px;max-width:1900px;margin:8px 0}}.v{{flex:1}}video{{width:100%;border:1px solid #999}}
</style></head><body>
<h1>10Eros-Max matmul gains on ltx-rt: today's default beside stage 1 and stage 2</h1>
<div class='small'>FastH3 task 857 (gains measured by task 769) · page written {now} · Blackhole Galaxy 4x8 ·
10Eros-Max beta7, 1344x768, 10 s (243 frames), 8 steps, text to video with audio, prompt ex1 (FreshMart owl), seeds 0-4</div>
<div class='box'><b>What changes.</b> Stage 1 runs the to_qkv and FF up matmuls with bigger blocks and without the
32-bit accumulator (off switch MINIMAX_H3_AGMM_MODE=accurate). Stage 2 also runs those two matmuls at LoFi
(off switches MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 and MINIMAX_H3_QKV_MM_FIDELITY=hifi2). Both are numeric changes, so
each seed gives a different take of the same prompt, not the same picture.
<p><b>What to look at.</b> Each seed below has one picture of whole frames and one of full-resolution detail, three
rows each (default on top, then stage 1, then stage 2), and the three clips. Tile seams or visible artifacts in a
stage's row fail that stage whatever the numbers say.</p></div>
{landed}
<h2>Time, task 769's paired runs (exabox, every arm in one job, text to video)</h2>
{table(("clip", "ms a step: default", "stage 1", "stage 2", "whole clip s: default", "stage 1", "stage 2"), TIMING)}
<div class='small'>10 s clip, default: 8 steps x 2.115 s = 16.92 s, + 0.11 s denoise set-up + 1.76 s other stages
(encoder, audio, VAE decode) = 18.79 s. Stage 2: 15.54 + 0.09 + 1.77 = 17.40 s. NVIDIA's time for the same 10 s
clip is 3.7 s, so the gap after both stages is 13.7 s.</div>
<h2>VBench, 4 dimensions, seeds 0-4 (task 769)</h2>
{pre(DATA / 'vb/vbench_balanced.txt', 6)}{pre(DATA / 'vb/vbench_lofi.txt', 6)}
<h2>Frame figures against the default (task 769; a first pass only)</h2>
{pre(DATA / 'q/cmp/table.txt', 23)}
<div class='small'>About 16 dB means a different take of the same prompt. These figures rule nothing out alone.</div>
<h2>Audio on its own quality (task 769)</h2>
{pre(DATA / 'audio/audio.txt', 5)}{pre(DATA / 'audio/speech.txt', 5)}
{f"<div class='look'>{html.escape(look)}</div>" if look else ""}
{''.join(blocks)}
</body></html>
"""
    tmp_page = OUT / "index.html.tmp"
    tmp_page.write_text(page)
    tmp_page.rename(OUT / "index.html")
    print(f"sheet857: wrote {OUT}/index.html, {sum(1 for _ in OUT.rglob('*') if _.is_file())} files")


if __name__ == "__main__":
    main()
