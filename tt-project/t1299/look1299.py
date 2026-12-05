#!/usr/bin/env python3
"""Task 1299: the look and the page of RULE-JOIN.txt, run after `join1299.py device`.

  fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I -B look1299.py <device clip.yuv> [<n frames>]

Three sources, same request and noise: this task's device clip, job 366's device clip (before the fix), and the
authors' float join of the CPU decodes of job 366's latents (frames 0-68 only).
Writes: PAGE (crops/*.png from lossless frames, the served-export videos, the difference videos, index.html),
DATA/look (the same crop sheets cut in pieces small enough to read), rows-detail.txt beside this file.
"""
import html
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "t1260"))
import join1299 as a  # noqa: E402
import measure1260 as m  # noqa: E402

RULE = "/home/smarton/fasth3/private/flicker-17/join-fix/RULE-JOIN.txt"
# The page of this task is its own (DATA/page): the page the user reads beside RULE-JOIN.txt is task 1284's and stays.
PAGE = os.environ.get("LOOK_TRY") or os.path.join(a.DATA, "page")
READ = os.path.join(os.environ.get("LOOK_TRY") or a.DATA, "look")
ROWS = os.environ.get("LOOK_TRY") or HERE  # rows-detail.* go here
PICTURE = os.path.join(a.DATA, "frames", "ex4-first.png")
HEAD, BEFORE = "1f60777b73a1", "51a4e808fa4c"
JOINS = (17, 51)  # the first fade frame of the two joins looked at (RULE-JOIN.txt)
FRAMES = (0, 8, 24, 120)
GAIN = 32  # the step tiles: a change of one 8-bit level reads as grey 37 (the difference videos keep times 8)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
W, H = a.W, a.H
r, j = a.r, a.j


def pst(path):
    return time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(os.path.getmtime(path) - 8 * 3600))


def fade(t):
    return t >= 17 and t % 17 < 5


def tile(clip, t, box, mode, zoom):
    x, y, z = box
    if mode == "colour":
        img = Image.fromarray(np.ascontiguousarray(clip.rgb(t)[y:y + z, x:x + z]))
    else:  # the step: |frame - the one before| x GAIN, luma
        d = np.abs(clip.luma(t)[y:y + z, x:x + z] - clip.luma(t - 1)[y:y + z, x:x + z])
        img = Image.fromarray(np.clip(d * GAIN, 0, 255).astype(np.uint8)).convert("RGB")
    return img.resize((z * zoom, z * zoom), Image.NEAREST)


def sheet(srcs, box, frames, mode, zoom, title, down=True):
    """Tiles of one window. down: a row per frame, a column per source; else a row per source, a column per frame."""
    px, top = box[2] * zoom, 20
    cols, rows = (len(srcs), len(frames)) if down else (len(frames), len(srcs))
    out = Image.new("RGB", (cols * px, top + rows * px))
    dr = ImageDraw.Draw(out)
    dr.text((3, 3), title, fill=(255, 255, 0), font=FONT)
    for fi, t in enumerate(frames):
        for si, (_, label, clip) in enumerate(srcs):
            cx, cy = (si, fi) if down else (fi, si)
            out.paste(tile(clip, t, box, mode, zoom), (cx * px, top + cy * px))
            text = f"frame {t}{' (fade)' if fade(t) else ''}: {label}" if down else f"{t}{' fade' if fade(t) else ''}" + (f": {label}" if fi == 0 else "")
            dr.rectangle((cx * px, top + cy * px, cx * px + 8 + int(dr.textlength(text, font=FONT)), top + cy * px + 17), fill=(0, 0, 0))
            dr.text((cx * px + 3, top + cy * px + 1), text, fill=(255, 255, 0) if fade(t) else (255, 255, 255), font=FONT)
    return out


def crops(srcs, windows):
    """Per join and window: the colour sheet and the step sheet for the page (2x, frames join-2 .. join+6), the colour
    sheet cut in three for reading, a step sheet at native size and one of the window's middle 64 px at 4x."""
    os.makedirs(os.path.join(PAGE, "crops"), exist_ok=True)
    os.makedirs(READ, exist_ok=True)
    names = []
    for join in JOINS:
        frames = list(range(join - 2, join + 7))
        for w, box in windows.items():
            cols, slug = " | ".join(s[1] for s in srcs), w.replace(" ", "-")
            for mode in ("colour", "step"):
                what = "lossless frames" if mode == "colour" else f"|frame - the one before| x {GAIN}, luma, lossless frames"
                name = f"{mode}-{slug}-join{join}.png"
                sheet(srcs, box, frames, mode, 2, f"{w} {box}, 2x, {what}: {cols}").save(os.path.join(PAGE, "crops", name))
                names.append((join, w, mode, name))
            for k in range(3):
                sheet(srcs, box, frames[3 * k:3 * k + 3], "colour", 2, f"{w} {box}, 2x: {cols}").save(
                    os.path.join(READ, f"colour-{slug}-join{join}-{k}.png"))
            sheet(srcs, box, frames[1:8], "step", 1, f"{w} {box}: |frame - the one before| x {GAIN}; rows: {cols}", down=False).save(
                os.path.join(READ, f"step-{slug}-join{join}.png"))
            x, y, z = box
            mid = (x + z // 2 - 32, y + z // 2 - 32, 64)
            sheet(srcs, mid, frames[2:8], "step", 4, f"{w} middle 64 px {mid}, 4x: |frame - the one before| x {GAIN}; rows: {cols}",
                  down=False).save(os.path.join(READ, f"zoom-{slug}-join{join}.png"))
    return names


def encode(frames, w, h, out):
    """The served stream's recipe (x264 veryfast, crf 17, no sharpen) from RGB frames."""
    proc = subprocess.Popen([r.FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-framerate", "24", "-s", f"{w}x{h}",
                             "-pix_fmt", "rgb24", "-i", "pipe:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                             "-pix_fmt", "yuv420p", "-threads", "4", out], stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, out


def step_frames(clip, label):
    """|frame - the one before| x 8 of the whole frame's luma under a line that names the frame (frame 0: black)."""
    for t in range(clip.n):
        d = np.zeros((H, W), np.float32) if t == 0 else np.abs(clip.luma(t) - clip.luma(t - 1)) * 8.0
        fr = Image.new("RGB", (W, H + 24))
        fr.paste(Image.fromarray(np.clip(d, 0, 255).astype(np.uint8)).convert("RGB"), (0, 24))
        ImageDraw.Draw(fr).text((4, 4), f"frame {t}{'  FADE FRAME OF A JOIN' if fade(t) else ''}   |frame - the one before| x 8, {label}",
                                fill=(255, 255, 0) if fade(t) else (255, 255, 255), font=FONT)
        yield np.asarray(fr)


def videos(srcs):
    backs = {}
    for key, label, clip in srcs:
        backs[key] = j.export(clip, f"page-{key}")
        shutil.copyfile(os.path.join(a.DATA, "export", f"page-{key}.mp4"), os.path.join(PAGE, f"{key}.mp4"))
        encode(step_frames(clip, label), W, H + 24, os.path.join(PAGE, f"{key}-diff.mp4"))
    return backs


def detail(backs):
    """Hair-scale and edge-scale detail as shares of the start picture's, and the luma offset against it, on the served
    export of this clip and of job 366's; frames 0, 8, 24, 120. For information."""
    py, prgb = m.picture(PICTURE)
    ptv = 0.859 * py + 16.0  # the picture as the job gets it, TV-range Y
    ph, pe = m.bands(ptv)
    text = ["Detail and luma against the start picture, on the served export (x264 veryfast crf 17, no sharpen), frames "
            + ", ".join(map(str, FRAMES)) + ". For information, not a line.",
            "hair = detail at hair scale, edge = at edge scale, each as a share of the start picture's (1.00 = as much);",
            f"fur = the hedgehog's fur window {m.FUR}; luma = mean TV-range Y minus the picture's, grey levels."]
    store = {}
    for key, name in (("new", "this clip (the fix)"), ("job366", "job 366 (before)")):
        y = lambda t: backs[key].m[t, : W * H].reshape(H, W).astype(np.float32)  # noqa: E731
        rows = {}
        for t in FRAMES:
            hh, ee = m.bands(y(t))
            rows[t] = {"hair": float(hh.mean() / ph.mean()), "edge": float(ee.mean() / pe.mean()),
                       "hair_fur": float(m.win(hh, m.FUR).mean() / m.win(ph, m.FUR).mean()),
                       "edge_fur": float(m.win(ee, m.FUR).mean() / m.win(pe, m.FUR).mean()),
                       "luma": float(y(t).mean() - ptv.mean())}
        store[key] = rows
        for field, tag in (("hair", "whole frame hair"), ("edge", "whole frame edge"), ("hair_fur", "fur window hair"),
                           ("edge_fur", "fur window edge"), ("luma", "luma offset")):
            text.append(f"  {name:<20} {tag:<17} " + "  ".join(f"f{t} {rows[t][field]:+.2f}" if field == "luma" else
                                                                 f"f{t} {rows[t][field]:.2f}" for t in FRAMES))
    x, y0, w, h = m.FUR
    out = Image.new("RGB", (3 * w * 2, 20 + len(FRAMES) * h * 2))
    dr = ImageDraw.Draw(out)
    dr.text((3, 3), f"fur window {m.FUR}, 2x, served export: start picture | this clip | job 366 (before)", fill=(255, 255, 0), font=FONT)
    for fi, t in enumerate(FRAMES):
        for si, rgb in enumerate((prgb, backs["new"].rgb(t), backs["job366"].rgb(t))):
            out.paste(Image.fromarray(np.ascontiguousarray(rgb[y0:y0 + h, x:x + w])).resize((w * 2, h * 2), Image.NEAREST),
                      (si * w * 2, 20 + fi * h * 2))
        dr.text((3, 22 + fi * h * 2), f"frame {t}", fill=(255, 255, 0), font=FONT)
    out.save(os.path.join(PAGE, "crops", "detail-fur.png"))
    out.save(os.path.join(READ, "detail-fur.png"))
    with open(os.path.join(ROWS, "rows-detail.txt"), "w") as f:
        f.write("\n".join(text) + "\n")
    with open(os.path.join(ROWS, "rows-detail.json"), "w") as f:
        json.dump(store, f, indent=1)
    print("\n".join(text))


def read(name):
    path = os.path.join(ROWS if name.startswith("rows-detail") else HERE, name)
    return open(path).read() if os.path.exists(path) else ""


def page(srcs, names, facts):
    e = html.escape
    h = ["<!doctype html><meta charset=utf-8><title>The 8-bit chunk-join fade fix: device clip against the float join</title>",
         "<style>body{font:15px sans-serif;max-width:1500px;margin:20px auto;padding:0 12px}pre{background:#f4f4f4;padding:8px;"
         "overflow-x:auto;font-size:12px}video,img{max-width:100%}td{vertical-align:top;padding:4px;width:33%}"
         ".s{border:2px solid #c60;padding:8px;background:#fff7ee}</style>",
         "<h1>The 8-bit chunk-join fade fix: one device clip against the float join</h1>",
         "<p class=s><b>The head to land.</b> This clip was rendered on " + HEAD + ": ltx-rt d38be857ad21 with the fix and its "
         "review clean-ups on top. The 0.07 line used below is the line of option A, which the user picked (message id 3135); "
         "by task 1278's own 0.05 line the saved decodes missed by 0.011 and 0.007.</p>"]
    verdict = read("verdict.txt")
    if verdict:
        h.append("<h2>What was read</h2>" + "".join(f"<p>{e(p)}</p>" for p in verdict.strip().split("\n\n")))
    h.append("<p>The device decodes the video in chunks of 17 frames and joins them with a 5-frame cross-fade in 8-bit. Before "
             "the fix every pixel that differs by one level between two chunks changed at the same fade frame (frame 17k+3), "
             "which reads as a small pulse every 17 frames on still areas. With the fix a fifth of those pixels changes at "
             "each fade frame. Python only, no switch, no weight-cache rebuild; the sound path is not touched.</p>"
             "<p><b>An AI (Claude) read the stills and wrote the verdict on this page; no person has looked yet.</b></p>"
             f"<p>The pass lines were written before task 1284's device clip was opened and are not rewritten: RULE-JOIN.txt "
             f"(sha256 {e(facts['rule_sha'])}), at " + e(RULE) + ".</p>")
    h.append("<h2>Videos: the served export, and under each its difference video</h2>"
             "<p>Colour: x264 veryfast crf 17, no sharpen, from the lossless frames, as the stream serves it. Difference: "
             "each lossless frame minus the one before, absolute value, times 8 (luma), in the same recipe; the line on top "
             "names the frame and marks the five fade frames of each join (17k .. 17k+4). All three are the same request "
             "and the same start noise (LightX2V 4 forwards on base H3, hedgehog ex4 start picture, seed 44, 243 frames at "
             "1344x768).</p><table><tr>")
    for key, label, clip in srcs:
        h.append(f"<td><b>{e(label)}</b><br>{e(facts[key])}<br><video controls loop muted src={key}.mp4></video><br>"
                 f"<video controls loop muted src={key}-diff.mp4></video></td>")
    h.append("</tr></table>")
    h.append("<h2>The numbers</h2><p>Phase 3 = the mean frame-to-frame change at frames 17k+3 over the mean at the other "
             "frames (1.00 = no pulse); R17 = the 17-frame step. Windows: leaves, the still boxes of a 7x4 grid, the sign "
             "text. Lossless frames 0-68.</p><pre>" + e(read("rows-device.txt")) + "</pre><pre>" + e(read("rows-saved.txt")) + "</pre>")
    h.append("<h2>Enlarged crops around two joins</h2><p>Lossless frames, 2x, from two frames before each join to six after. "
             "Columns: this clip | job 366 before the fix | the float join. Left: colour. Right: each frame minus the one "
             f"before, absolute value, times {GAIN} (a change of one 8-bit level reads as dark grey; the videos above use times 8).</p>")
    for join in JOINS:
        for w in dict.fromkeys(n[1] for n in names):
            c, s = [n[3] for n in names if n[0] == join and n[1] == w]
            h.append(f"<h3>Join at frame {join}: {e(w)}</h3><table><tr><td style=width:50%><img src='crops/{c}'></td>"
                     f"<td style=width:50%><img src='crops/{s}'></td></tr></table>")
    h.append("<h2>Detail and luma against the start picture (for information)</h2><pre>" + e(read("rows-detail.txt"))
             + "</pre><img src=crops/detail-fur.png>")
    with open(os.path.join(PAGE, "index.html.tmp"), "w") as f:
        f.write("\n".join(h) + "\n")
    os.replace(os.path.join(PAGE, "index.html.tmp"), os.path.join(PAGE, "index.html"))


def main(clip_yuv, n=243, job="?"):
    n = int(n)
    patch = json.load(open(os.path.join(HERE, "rows-saved.json")))["patch"]["at"]
    windows = {"leaves": r.r17.NAMED[r.BIG]["leaves"], "sign text": r.r17.NAMED[r.BIG]["text"], "grid patch": tuple(patch)}
    cpu = os.path.join(a.L1254, "cpu.yuv")
    srcs = [("new", "this clip (the fix)", r.yuv_clip(clip_yuv, n=n)),
            ("job366", "job 366 (before the fix)", r.yuv_clip(a.v17.DEV_YUV, n=n)),
            ("float", "float join (CPU decodes)", r.yuv_clip(cpu, n=69))]
    facts = {"new": f"rendered {pst(clip_yuv)} on blx04 (job {job}), commit {HEAD} (the head to land); 8-bit join with the fix",
             "job366": f"rendered {pst(a.v17.DEV_YUV)} on blx04 (job 366), ltx-rt commit {BEFORE}; the 8-bit join before the fix",
             "float": f"decoded {pst(cpu)} on blx04's CPUs by task 1254 with the authors' code from job 366's kept latents, "
                      f"chunks joined in float; frames 0-68 only",
             "rule_sha": subprocess.run(["sha256sum", RULE], capture_output=True, text=True).stdout.split()[0]}
    names = crops(srcs, windows)
    backs = videos(srcs)
    detail(backs)
    page(srcs, names, facts)
    print("page", os.path.join(PAGE, "index.html"))


if __name__ == "__main__":
    main(*sys.argv[1:])
