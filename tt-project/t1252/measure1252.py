# READY1252MEASURE
# measure1252.py <v1t|v1tm025>: CPU only, task #1252. The rows RULE-CONFIRM.txt names, on the served export
# (x264 veryfast crf 17, no sharpen) of this task's two clips of one model and of task 1236's head two-pass clip:
#   D  hair band  mean of (Y - blur(Y, 0.8))^2, edge band mean of (blur(Y, 0.8) - blur(Y, 3.0))^2 at native 1344x768,
#      whole frame and the fur window (x 256..431, y 464..639), frames 0, 8, 24, 120; shares of the start picture's;
#   L  mean Y (TV range scaled to 0..255) and its offset to the start picture;
#   text job: the same bands and mean Y as absolute values (it has no picture to compare with);
#   sound: present or silent (RMS of the mp4's sound);
#   look files: full frames at native size, a contact sheet, crops of the fur and sign-text windows.
# No time is read or written. Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I measure1252.py <label>
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

W, H = 1344, 768
FRAMES = (0, 8, 24, 120)
FUR = (256, 464, 176)
SIGN = (1150, 300, 192)
X = Path("/home/smarton/fasth3/private/two-pass-recipe")
HEAD = Path("/home/smarton/fasth3/private/two-pass-erosmax/clips")
PIC = Path("/home/smarton/fasth3/data/t1236/frames/ex4-first.png")


def decode_y(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)[:, :H]


def decode_rgb(path, frames):
    sel = "+".join(f"eq(n\\,{f})" for f in frames)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select={sel}", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout  # fmt: skip
    a = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(a) == len(frames), (len(a), frames)
    return dict(zip(frames, a))


def luma(y8):  # TV-range Y plane -> 0..255 float
    return np.clip((y8.astype(np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)


def bands(y):
    b1 = gaussian_filter(y, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(y, 3.0, mode="reflect", truncate=4.0)
    return (y - b1) ** 2, (b1 - b3) ** 2


def regions(a):
    x0, y0, s = FUR
    return {"whole": float(a.mean()), "fur": float(a[y0:y0 + s, x0:x0 + s].mean())}


def detail(y):
    h, e = bands(y)
    return {"hair": regions(h), "edge": regions(e)}


def sound(path):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-f", "s16le", "-"], capture_output=True)
    if p.returncode != 0 or not p.stdout:
        return {"state": "no sound stream"}
    a = np.frombuffer(p.stdout, "<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt((a * a).mean()))
    return {"state": "present" if rms > 1e-3 else "silent", "rms": round(rms, 5), "samples": int(a.size)}


def rows(path, ref=None):
    y8 = decode_y(path)
    out = {"clip": path.name, "frames": int(len(y8)), "sound": sound(path), "at": {}}
    for f in FRAMES:
        y = luma(y8[f])
        d = detail(y)
        r = {"mean_y": round(float(y.mean()), 2), "hair": d["hair"], "edge": d["edge"]}
        if ref is not None:
            r["luma_offset"] = round(float(y.mean() - ref["mean_y"]), 2)
            r["share"] = {b: {k: round(d[b][k] / ref[b][k], 3) for k in ("whole", "fur")} for b in ("hair", "edge")}
        out["at"][str(f)] = r
    return out


def label(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 + 6 * len(text), 14], fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 255))
    return img


def crop(a, box, k=2):
    x0, y0, s = box
    return Image.fromarray(a[y0:y0 + s, x0:x0 + s]).resize((s * k, s * k), Image.NEAREST)


def main():
    L = sys.argv[1]
    assert L in ("v1t", "v1tm025"), L
    for d in ("rows", "crops", "stills", "sheets"):
        (X / d).mkdir(parents=True, exist_ok=True)
    pim = Image.open(PIC).convert("RGB")
    assert pim.size == (W, H), pim.size
    prgb = np.asarray(pim, np.uint8)
    py = np.asarray(pim, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    pd = detail(py)
    ref = {"mean_y": float(py.mean()), "hair": pd["hair"], "edge": pd["edge"]}
    clips = {"head": HEAD / f"{L}-ex4s-10-f8-2p-s44.mp4", "start": X / "clips" / f"{L}-ex4s-10-f8-2p-s44.mp4",
             "text": X / "clips" / f"{L}-ex4t-10-f8-2p-s44.mp4"}  # fmt: skip
    res = {"label": L, "picture": {"mean_y": round(ref["mean_y"], 2), "hair": pd["hair"], "edge": pd["edge"]}, "clips": {}}
    rgb = {}
    for k, p in clips.items():
        if not p.is_file():
            res["clips"][k] = {"clip": p.name, "missing": True}
            continue
        res["clips"][k] = rows(p, None if k == "text" else ref)
        rgb[k] = decode_rgb(p, FRAMES)
    h, s = res["clips"].get("head", {}), res["clips"].get("start", {})
    if "at" in h and "at" in s:  # this task's start-picture clip against task 1236's head clip
        cmp = {}
        for f in FRAMES:
            a, b = s["at"][str(f)], h["at"][str(f)]
            cmp[str(f)] = {"luma_offset_minus_head": round(a["luma_offset"] - b["luma_offset"], 2),
                           "share_over_head": {x: {r: round(a["share"][x][r] / b["share"][x][r], 3) for r in ("whole", "fur")}
                                               for x in ("hair", "edge")}}  # fmt: skip
        res["start_against_head"] = cmp
    (X / "rows" / f"measure-{L}.json").write_text(json.dumps(res, indent=1))
    # look files: full frames of this task's clips, crops of every clip beside the picture, one contact sheet
    for k in ("start", "text"):
        for f, a in rgb.get(k, {}).items():
            Image.fromarray(a).save(X / "stills" / f"{clips[k].stem}-f{f:03d}.png")
    names = [("picture", None)] + [(k, k) for k in ("head", "start") if k in rgb]
    for wname, box in (("fur", FUR), ("sign", SIGN)):
        s2 = box[2] * 2
        sheet = Image.new("RGB", (s2 * len(FRAMES), s2 * len(names)))
        for r, (nm, k) in enumerate(names):
            for c, f in enumerate(FRAMES):
                a = prgb if k is None else rgb[k][f]
                sheet.paste(label(crop(a, box), f"{nm} f{f}" if k else "start picture"), (c * s2, r * s2))
        sheet.save(X / "crops" / f"{L}-{wname}-picture-head-served.png")
    if "text" in rgb:
        s2 = FUR[2] * 2
        sheet = Image.new("RGB", (s2 * len(FRAMES), s2))
        for c, f in enumerate(FRAMES):
            sheet.paste(label(crop(rgb["text"][f], ((W - FUR[2]) // 2, (H - FUR[2]) // 2, FUR[2])), f"text job centre f{f}"), (c * s2, 0))
        sheet.save(X / "crops" / f"{L}-text-centre.png")
    order = [k for k in ("head", "start", "text") if k in rgb]
    hw, hh = W // 2, H // 2
    sheet = Image.new("RGB", (hw * len(FRAMES), hh * (len(order) + 1)))
    sheet.paste(label(pim.resize((hw, hh), Image.LANCZOS), "start picture"), (0, 0))
    for r, k in enumerate(order, 1):
        for c, f in enumerate(FRAMES):
            tag = {"head": "task 1236 head clip", "start": "start picture, set like served", "text": "text job, set like served"}[k]
            sheet.paste(label(Image.fromarray(rgb[k][f]).resize((hw, hh), Image.LANCZOS), f"{tag} f{f}"), (c * hw, r * hh))
    sheet.save(X / "sheets" / f"{L}-sheet.png")
    # the table (numbers only; the words come from RULE-CONFIRM.txt after the look)
    print(f"measure1252 {L}: start picture mean Y {ref['mean_y']:.2f}, hair whole {pd['hair']['whole']:.3f} fur {pd['hair']['fur']:.3f}, "
          f"edge whole {pd['edge']['whole']:.3f} fur {pd['edge']['fur']:.3f}")
    for k in ("head", "start"):
        c = res["clips"].get(k, {})
        if "at" not in c:
            print(f"{k}: {c.get('clip')} missing")
            continue
        print(f"{k}: {c['clip']} frames {c['frames']} sound {c['sound']}")
        for f in FRAMES:
            a = c["at"][str(f)]
            sh = a["share"]
            print(f"  f{f:<3d} luma offset {a['luma_offset']:+.2f}  hair share whole {sh['hair']['whole']:.3f} fur {sh['hair']['fur']:.3f}  "
                  f"edge share whole {sh['edge']['whole']:.3f} fur {sh['edge']['fur']:.3f}")
    for f, a in res.get("start_against_head", {}).items():
        so = a["share_over_head"]
        print(f"  start/head f{f}: luma offset difference {a['luma_offset_minus_head']:+.2f}  hair whole {so['hair']['whole']:.3f} "
              f"fur {so['hair']['fur']:.3f}  edge whole {so['edge']['whole']:.3f} fur {so['edge']['fur']:.3f}")
    c = res["clips"].get("text", {})
    if "at" in c:
        print(f"text: {c['clip']} frames {c['frames']} sound {c['sound']}")
        for f in FRAMES:
            a = c["at"][str(f)]
            b = s.get("at", {}).get(str(f))
            beside = f"  | start-picture clip: mean Y {b['mean_y']:.2f} hair {b['hair']['whole']:.3f} edge {b['edge']['whole']:.3f}" if b else ""
            print(f"  f{f:<3d} mean Y {a['mean_y']:.2f}  hair whole {a['hair']['whole']:.3f}  edge whole {a['edge']['whole']:.3f}{beside}")
    else:
        print(f"text: {c.get('clip')} missing")


main()
