#!/usr/bin/env python3
"""strip1123s.py OUT_DIR CLIP [CLIP...]  -> OUT_DIR/<clip stem>.jpg: 5 stills at 0/25/50/75/100% of the clip, side by side.
Frame picks match bgkept.py: int(n*f) for f in 0, .25, .5, .75, .999. Run with python -I from another directory than the clips.
strip1123s.py --sheet OUT.jpg LABEL=STRIP.jpg [...]  -> the strips stacked top to bottom, each with its label."""
import subprocess, sys, os, json
from PIL import Image, ImageDraw, ImageFont

TW, TH = 672, 384
FR = (0.0, 0.25, 0.5, 0.75, 0.999)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def nframes(path):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets,width,height", "-of", "json", path], capture_output=True, text=True).stdout
    s = json.loads(o)["streams"][0]
    return int(s["nb_read_packets"]), int(s["width"]), int(s["height"])


def strip(out_dir, clip):
    n, w, h = nframes(clip)
    idx = [min(n - 1, int(n * f)) for f in FR]
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "error", "-i", clip, "-vf",
                          f"select='{sel}',scale={TW}:{TH}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True).stdout
    k = len(raw) // (TW * TH * 3)
    assert k == len(set(idx)), (clip, k, idx)
    im = Image.new("RGB", (TW * 5 + 4 * 4, TH + 30), "black")
    d = ImageDraw.Draw(im)
    f = font(20)
    stem = os.path.splitext(os.path.basename(clip))[0]
    for j in range(k):
        fr = Image.frombytes("RGB", (TW, TH), raw[j * TW * TH * 3:(j + 1) * TW * TH * 3])
        im.paste(fr, (j * (TW + 4), 30))
        d.text((j * (TW + 4) + 6, 4), f"{stem}  {int(round(FR[j] * 100))}%  frame {idx[j]}/{n}  ({w}x{h})"[:60], fill="white", font=f)
    p = os.path.join(out_dir, stem + ".jpg")
    im.save(p, quality=92)
    print(json.dumps({"clip": os.path.basename(clip), "frames": n, "size": f"{w}x{h}", "picks": idx, "strip": p}), flush=True)


def sheet(out, pairs):
    rows = []
    for a in pairs:
        lab, p = a.split("=", 1)
        rows.append((lab, Image.open(p).convert("RGB")))
    W = max(r[1].width for r in rows) // 2
    f = font(22)
    ims = []
    for lab, r in rows:
        r = r.resize((W, r.height * W // r.width), Image.LANCZOS)
        c = Image.new("RGB", (W, r.height + 34), (20, 20, 20))
        ImageDraw.Draw(c).text((8, 5), lab, fill=(255, 255, 0), font=f)
        c.paste(r, (0, 34))
        ims.append(c)
    S = Image.new("RGB", (W, sum(i.height for i in ims)), "black")
    y = 0
    for i in ims:
        S.paste(i, (0, y)); y += i.height
    S.save(out, quality=90)
    print(out, S.size)


if __name__ == "__main__":
    if sys.argv[1] == "--sheet":
        sheet(sys.argv[2], sys.argv[3:])
    else:
        os.makedirs(sys.argv[1], exist_ok=True)
        for c in sys.argv[2:]:
            strip(sys.argv[1], c)
