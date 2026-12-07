#!/usr/bin/env python3
"""furcrop1418.py OUT_PREFIX PIC TAG=CLIP.mp4 ... : 2x crops of the head window (100,330,320,240 of 1344x768) at frames
6, 12 and 24, one row a clip, the start picture's crop first in each row. Writes OUT_PREFIX.jpg (all rows) and
OUT_PREFIX-t<k>.jpg (two rows each, for a look at full size). Rule: RULE-1418-ADDENDUM-FUR6.txt (line F3).
Run through harness/bin/fasth3-cpu; clips are only read."""
import os, subprocess, sys, tempfile
from PIL import Image, ImageDraw

W, H = 1344, 768
X, Y, BW, BH = [int(v) for v in os.environ.get("BOX", "100,330,320,240").split(",")]
SC = int(os.environ.get("SCALE", "2"))
FR = tuple(int(v) for v in os.environ.get("FRAMES", "6,12,24").split(","))  # FRAMES: other frames, e.g. the price-tag check


def pic_crop(path):
    im = Image.open(path).convert("RGB")
    s = max(W / im.width, H / im.height)  # cover, as the chat's perframe.py
    nw, nh = round(im.width * s), round(im.height * s)
    x, y = (nw - W) // 2, (nh - H) // 2
    im = im.resize((nw, nh), Image.LANCZOS).crop((x, y, x + W, y + H))
    return im.crop((X, Y, X + BW, Y + BH)).resize((BW * SC, BH * SC), Image.BICUBIC)


def clip_crops(clip, tmp, tag):
    sel = "+".join("eq(n\\,%d)" % f for f in FR)
    vf = "select='%s',scale=%d:%d:flags=lanczos,crop=%d:%d:%d:%d,scale=%d:%d:flags=bicubic" % (sel, W, H, BW, BH, X, Y, BW * SC, BH * SC)
    pat = os.path.join(tmp, tag + "-%d.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-i", clip, "-vf", vf, "-vsync", "0",
                    "-frames:v", str(len(FR)), pat], check=True, stdin=subprocess.DEVNULL)
    return [Image.open(pat % (i + 1)).convert("RGB") for i in range(len(FR))]


def sheet(rows, pc):
    cw, ch = BW * SC, BH * SC
    im = Image.new("RGB", (cw * (len(FR) + 1), ch * len(rows)), "black")
    d = ImageDraw.Draw(im)
    for r, (tag, crops) in enumerate(rows):
        for c, (lab, cr) in enumerate([("start picture", pc)] + [("%s  frame %d" % (tag, f), x) for f, x in zip(FR, crops)]):
            im.paste(cr, (c * cw, r * ch))
            d.rectangle((c * cw, r * ch, c * cw + 8 * len(lab) + 8, r * ch + 16), fill="black")
            d.text((c * cw + 4, r * ch + 2), lab, fill="white")
    return im


def main():
    out, pic = sys.argv[1], sys.argv[2]
    pc = pic_crop(pic)
    rows = []
    with tempfile.TemporaryDirectory(dir=os.path.dirname(out)) as tmp:
        for a in sys.argv[3:]:
            tag, clip = a.split("=", 1)
            if not os.path.exists(clip):
                print("missing", tag, clip)
                continue
            rows.append((tag, clip_crops(clip, tmp, tag)))
    sheet(rows, pc).save(out + ".jpg", quality=93)
    for k in range(0, len(rows), 2):
        sheet(rows[k:k + 2], pc).save("%s-t%d.jpg" % (out, k // 2 + 1), quality=93)
    print("wrote", out + ".jpg", len(rows), "rows")


if __name__ == "__main__":
    main()
