#!/usr/bin/env python3
"""Task 2019: the look material of an arm, into <look folder>/<arm>/ (A left, the arm right, A's sound).

python sheet2019.py <arm> [--force]
A pair (<tag> = <arm>-<scene>-s<seed>):
  <tag>.mp4        the labelled side-by-side, 1280 px wide (pic2019.encode = pic1971.py's sheet, no difference pane)
  <tag>-diff.mp4   the colour pair, under it |A - arm| x4 (pic1971.py's difference pane), under that the
                   frame-to-frame difference |frame n - frame n-1| x8 of each side on the pixels that are still in
                   both (the common mask of the flicker line, read/<arm>/mask/<tag>-still.png; pane left out when the
                   mask is not there)
  <tag>-f8/24/120/last/worst.png   full-frame stills (pic2019.stills; worst = the frame with the lowest PSNR against A)
A scene: sheet-<arm>-<scene>.png  frames 0 / 8 / 24 / 120 down, the start picture then A and the arm of each seed across.
Files that exist are kept (--force writes them again). Run through fasth3-cpu."""
import json
import subprocess
import sys
import time
from pathlib import Path

import lay2019 as lay
import pic2019

FF = "ffmpeg"
FRAMES = (0, 8, 24, 120)
TW, TH = 448, 256


def encode3(left, right, mask, dst, labels):
    w, h = 640, 366
    dt = pic2019.dt
    g = (
        "[0:v]split=2[a0][a1];[1:v]split=2[b0][b1];"
        "[a0]scale=%d:%d:flags=area,setsar=1,format=yuv420p,split=2[h][h2];"
        "[b0]scale=%d:%d:flags=area,setsar=1,format=yuv420p,split=2[c][c2];"
        "[h]%s[hl];[c]%s[cl];[hl][cl]hstack=shortest=1[top];"
        "[h2][c2]blend=all_mode=difference,lutyuv=y='clip(val*4\\,0\\,255)':u=128:v=128,%s,pad=1280:%d:320:0:black[mid];"
        "[2:v]format=gray,split=2[m0][m1];"
        "[a1]format=gray,tblend=all_mode=difference[ta];[ta][m0]blend=all_mode=multiply:shortest=1,lut=y='clip(val*8\\,0\\,255)',"
        "scale=%d:%d:flags=area,setsar=1,format=yuv420p,%s[tl];"
        "[b1]format=gray,tblend=all_mode=difference[tb];[tb][m1]blend=all_mode=multiply:shortest=1,lut=y='clip(val*8\\,0\\,255)',"
        "scale=%d:%d:flags=area,setsar=1,format=yuv420p,%s[tr];"
        "[tl][tr]hstack=shortest=1[bot];[top][mid][bot]vstack=inputs=3:shortest=1,format=yuv420p[v]"
    ) % (
        w,
        h,
        w,
        h,
        dt(labels[0] + "  f%{n}"),
        dt(labels[1] + "  f%{n}"),
        dt("|left - right| x4 (luma)"),
        h,
        w,
        h,
        dt(labels[0] + "  |frame - frame before| x8, still pixels"),
        w,
        h,
        dt(labels[1] + "  |frame - frame before| x8, still pixels"),
    )
    cmd = [
        "nice",
        "-n",
        "19",
        FF,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(left),
        "-i",
        str(right),
        "-loop",
        "1",
        "-i",
        str(mask),
        "-filter_complex",
        g,
        "-map",
        "[v]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def grab(path, want):
    """{frame number: RGB array} of the wanted frames (decoded in order, only those kept)."""
    import av

    out, last = {}, max(want)
    with av.open(str(path)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i in want:
                out[i] = fr.to_ndarray(format="rgb24")
            if i >= last:
                break
    return out


def scene_sheet(arm, scene, pairs, dst):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(pic2019.FONT, 16) if Path(pic2019.FONT).exists() else ImageFont.load_default()

    def tile(rgb, text):
        im = (rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)).resize((TW, TH), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 10 + int(d.textlength(text, font=font)), 22), fill=(0, 0, 0))
        d.text((5, 2), text, fill=(255, 255, 255), font=font)
        return np.asarray(im)

    cols, pic = [], None
    for left, right, tag, _, _, pf, _ in pairs:
        seed = lay.split(tag)[2]
        pic = pic or pf
        cols += [("A s%d" % seed, grab(left, FRAMES)), ("%s s%d" % (arm, seed), grab(right, FRAMES))]
    rows = []
    for fr in FRAMES:
        r = []
        if pic:
            import h3_clip_measures as m  # the start picture cover-cropped as the measures crop it

            r.append(tile(m.cover(Image.open(pic).convert("RGB"), 1344, 768), "start picture"))
        r += [tile(g[fr], "%s  frame %d" % (name, fr)) for name, g in cols if fr in g]
        rows.append(np.concatenate(r, axis=1))
    wmin = min(r.shape[1] for r in rows)
    Image.fromarray(np.concatenate([r[:, :wmin] for r in rows], axis=0)).save(dst)


def main():
    arm = sys.argv[1]
    force = "--force" in sys.argv
    out = lay.LOOK / arm
    out.mkdir(parents=True, exist_ok=True)
    R = lay.read_dir(arm)
    labels = (lay.LABEL["A"], lay.LABEL.get(arm, arm))
    rp = R / ("rows-%s.jsonl" % arm)
    worst = (
        {json.loads(l)["tag"]: json.loads(l)["pair"]["worst_frame"] for l in open(rp) if l.strip()}
        if rp.exists()
        else {}
    )
    pairs = lay.pairs(arm)
    for left, right, tag, *_ in pairs:
        t0 = time.time()
        made = []
        if force or not (out / (tag + ".mp4")).exists():
            pic2019.encode(FF, left, right, out / (tag + ".mp4"), labels, False)
            made.append(tag + ".mp4")
        mask = R / "mask" / (tag + "-still.png")
        if force or not (out / (tag + "-diff.mp4")).exists():
            if mask.exists():
                encode3(left, right, mask, out / (tag + "-diff.mp4"), labels)
            else:
                pic2019.encode(FF, left, right, out / (tag + "-diff.mp4"), labels, True)
            made.append(tag + "-diff.mp4" + ("" if mask.exists() else " (no still mask: two panes)"))
        if (
            force
            or not (out / (tag + "-f8.png")).exists()
            or (tag in worst and not (out / (tag + "-fworst.png")).exists())
        ):
            made += pic2019.stills(left, right, tag, out, labels, worst.get(tag))
        print("look %s %.0fs %s" % (tag, time.time() - t0, " ".join(made) or "kept"), flush=True)
    for scene in lay.SCENES:
        ps = [p for p in pairs if lay.split(p[2])[1] == scene]
        dst = out / ("sheet-%s-%s.png" % (arm, scene))
        if ps and (force or not dst.exists() or len(ps) < len(lay.SEEDS)):
            scene_sheet(arm, scene, ps, dst)
            print("look %s (%d seeds)" % (dst.name, len(ps)), flush=True)


if __name__ == "__main__":
    main()
