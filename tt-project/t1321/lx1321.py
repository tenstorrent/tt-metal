#!/usr/bin/env python3
"""lx1321.py: task 1321's exports, rows and page, by /home/smarton/fasth3/private/lx-frame0-pin/RULE-PIN.txt.
CPU only; run with python -I through tt-project/harness/bin/fasth3-cpu.

  lx1321.py export FRAMES.yuv PICTURE.png OUT_DIR TAG
      lossless yuv420p frames (243 x 1344x768) -> OUT_DIR/TAG-<arm>.mp4 and TAG-<arm>.pre.npy (the luma of the rule's
      frames before x264). Arms: pin (level match, then the pin with its 8-frame hand-off: as served), nopin (level
      match only), raw (as decoded), all three x264 veryfast crf 17 mbtree=0 with serving's arguments; raw23 (raw at
      crf 23 ultrafast, the spec's Console recipe) and raw23sf (raw at crf 23 superfast with the film tune: what the
      header of Console's own clips reads; an added row, named in the tables as added after the rule).
  lx1321.py rows PICTURE OUT.jsonl LABEL=CLIP.mp4[,PRE.npy] ...
      one row a clip: the rule's figures D, H, E, L, P, F, S.
  lx1321.py table OUT.jsonl [LABEL ...]
  lx1321.py page OUT_DIR PICTURE PAGE.json     (see cmd_page)

Luma is the Y plane as stored (16-235), read with ffmpeg's extractplanes=y as the chat's perframe.py reads it since
02:50 PST 12-05. The picture's luma is BT.601 mapped to 16-235. The flicker is first.py's formula on first.py's own
decode (-pix_fmt gray, which stretches 16-235 to 0-255), so its grey levels are first.py's.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serving1321 as sv  # noqa: E402

W, H, FPS, N = 1344, 768, 24, 243
FR = (0, 1, 4, 8, 24, 120)
FUR = (256, 464, 176, 176)  # x, y, w, h
STILL = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}  # first.py's windows
ARMS = {
    "pin": sv.X264_ARGS, "nopin": sv.X264_ARGS, "raw": sv.X264_ARGS,
    "raw23": ("-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p"),
    "raw23sf": ("-c:v", "libx264", "-preset", "superfast", "-tune", "film", "-crf", "23", "-pix_fmt", "yuv420p"),
}


def ff(*args, data=None, capture=False):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", *map(str, args)], input=data,
                          capture_output=capture, check=True)


def r(x, n=3):
    return round(float(x), n)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def bands(y):
    """Mean squares of the hair band (Y - gauss 0.8) and of the edge band (gauss 0.8 - gauss 3.0): fur window, frame."""
    b1 = gaussian_filter(y, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(y, 3.0, mode="reflect", truncate=4.0)
    hair, edge = (y - b1) ** 2, (b1 - b3) ** 2
    x0, y0, w, h = FUR
    f = (slice(y0, y0 + h), slice(x0, x0 + w))
    return float(hair[f].mean()), float(hair.mean()), float(edge[f].mean()), float(edge.mean())


def pic_luma(path, full=False):
    rgb = np.asarray(sv.cover_crop(Image.open(path).convert("RGB"), W, H), dtype=np.float32)
    yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return yp if full else 16 + yp * 219 / 255


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,color_range,nb_frames,bit_rate", "-of", "json", str(path)],
                         capture_output=True, check=True, text=True).stdout
    return json.loads(out)["streams"][0]


# Every decode keeps the stream's own frames (-vsync passthrough). ffmpeg's default for a raw output is a constant
# frame rate from the file's start: a clip whose audio starts before its video (serving's clips: AAC start -0.032 s)
# then comes out with frame 0 twice and every later frame one late (244 frames for 243). LX1321_SYNC=default gives
# that read back, as the chat's perframe.py and first.py decode.
SYNC = () if os.environ.get("LX1321_SYNC") == "default" else ("-map", "0:v:0", "-vsync", "passthrough")


def stored_y(path):
    raw = ff("-i", path, *SYNC, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-", capture=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def stretched_y(path):  # first.py's decode
    raw = ff("-i", path, *SYNC, "-f", "rawvideo", "-pix_fmt", "gray", "-", capture=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def flicker(y, lo, hi):
    """first.py's still-area figure over frames lo..hi (inclusive): mean |f[t+1] - f[t]| with each step's mean removed."""
    out = {}
    for name, (x0, y0, s) in STILL.items():
        win = y[lo:hi + 1, y0:y0 + s, x0:x0 + s].astype(np.float32)
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        out[name] = r(np.abs(d).mean())
    return out


M16 = 16  # the border the chat's perframe.py leaves out by default since 05:09 PST 12-05 (its MARGIN)


def detail(yf, ref):
    """yf: one float32 luma frame; ref: the picture's figures. D, the four band shares and the level offset."""
    hf, hw, ef, ew = bands(yf)
    return {"D": r(lap(yf) / ref["lap"]), "D16": r(lap(yf[M16:-M16, M16:-M16]) / ref["lap16"]),
            "Hfur": r(hf / ref["hf"]), "Hall": r(hw / ref["hw"]),
            "Efur": r(ef / ref["ef"]), "Eall": r(ew / ref["ew"]), "L": r(float(yf.mean()) - ref["mean"], 2)}


def pic_ref(yp):
    hf, hw, ef, ew = bands(yp)
    return {"lap": lap(yp), "lap16": lap(yp[M16:-M16, M16:-M16]), "hf": hf, "hw": hw, "ef": ef, "ew": ew,
            "mean": float(yp.mean())}


def row(label, clip, pre, yp, ref):
    info = probe(clip)
    assert (info["width"], info["height"]) == (W, H), info
    assert info.get("color_range") != "pc", (clip, "full range: the picture's luma would need the 0-255 map")
    y = stored_y(clip)
    out = {"label": label, "clip": str(clip), "frames": int(y.shape[0]), "bit_rate": int(info.get("bit_rate") or 0),
           "color_range": info.get("color_range") or "untagged"}
    out["export"] = {str(f): detail(y[f].astype(np.float32), ref) for f in FR}
    if pre:
        p = np.load(pre)
        assert p.shape == (len(FR), H, W), p.shape
        out["pre"] = {str(f): detail(p[i].astype(np.float32), ref) for i, f in enumerate(FR)}
    y0 = y[0].astype(np.float32)
    mse = float(np.mean((y0 - yp) ** 2))
    out["P"] = {"psnr": r(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse), 2),
                "pcc": r(np.corrcoef(y0.ravel(), yp.ravel())[0, 1], 4)}
    e = out["export"]
    out["S"] = {"D": r(e["8"]["D"] / e["0"]["D"]), "Hfur": r(e["8"]["Hfur"] / e["0"]["Hfur"])}
    out["mean_8_24_120"] = {k: r(np.mean([e[str(f)][k] for f in (8, 24, 120)])) for k in ("D", "Hfur", "Hall", "Efur")}
    del y
    g = stretched_y(clip)
    out["F"] = {"0-24": flicker(g, 0, 24), "all": flicker(g, 0, g.shape[0] - 1), "24-end": flicker(g, 24, g.shape[0] - 1)}
    return out


def cmd_export(frames, picture, out, tag):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    v = np.fromfile(frames, np.uint8)
    assert v.size == N * H * 3 // 2 * W, (frames, v.size)
    v = v.reshape(N, H * 3 // 2, W)
    img = Image.open(picture).convert("RGB")
    assert img.size == (W, H), img.size
    pin, ab = sv.start_fix(v, img, pin=True)
    nopin, ab2 = sv.start_fix(v, img, pin=False)
    assert ab == ab2
    json.dump({"frames": str(frames), "picture": str(picture), "luma_fit_a": ab[0], "luma_fit_b": ab[1],
               "note": "serving's fit of decoded frame 0 against the picture; its inverse is applied to every frame"},
              open(out / f"{tag}.fit.json", "w"), indent=1)
    print(f"export {tag}: luma fit a={ab[0]:.6f} b={ab[1]:.3f}", flush=True)
    src = {"pin": pin, "nopin": nopin, "raw": v, "raw23": v, "raw23sf": v}
    for arm, enc in ARMS.items():
        a = src[arm]
        if arm in ("pin", "nopin", "raw"):
            np.save(out / f"{tag}-{arm}.pre.npy", np.ascontiguousarray(a[list(FR), :H]))
        dst = out / f"{tag}-{arm}.mp4"
        ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", FPS, "-i", "-", "-an", *enc, f"{dst}.tmp.mp4",
           data=a.tobytes())
        Path(f"{dst}.tmp.mp4").rename(dst)
        print(f"export {dst.name} {dst.stat().st_size} bytes", flush=True)


def cmd_rows(picture, dst, items):
    yp = pic_luma(picture)
    ref = pic_ref(yp)
    done = set()
    if Path(dst).exists():
        done = {json.loads(x)["label"] for x in open(dst) if x.strip()}
    with open(dst, "a") as f:
        for item in items:
            label, _, rest = item.partition("=")
            if label in done:
                continue
            clip, _, pre = rest.partition(",")
            f.write(json.dumps(row(label, clip, pre or None, yp, ref)) + "\n")
            f.flush()
            print("row", label, flush=True)


def cmd_table(src, labels):
    rows = {}
    for x in open(src):
        if x.strip():
            j = json.loads(x)
            rows[j["label"]] = j
    labels = labels or list(rows)
    fr = [str(f) for f in FR]
    print("D (the chat's detail, export) at frames " + " ".join(fr) + " | S = D8/D0 | frame 0: L, PCC, PSNR")
    for k in labels:
        j = rows[k]
        e = j["export"]
        print(f"{k:22s} " + " ".join(f"{e[f]['D']:.2f}" for f in fr) + f" | {j['S']['D']:.2f} | {e['0']['L']:+.2f} "
              f"{j['P']['pcc']:.4f} {j['P']['psnr']:.2f}")
    if all("D16" in rows[k]["export"]["0"] for k in labels):
        print("D16 (D with a 16-pixel border left out of frame and picture, perframe.py's default since 05:09 PST 12-05; "
              "export) at frames " + " ".join(fr) + " | D16 at 8 over 0")
        for k in labels:
            e = rows[k]["export"]
            print(f"{k:22s} " + " ".join(f"{e[f]['D16']:.2f}" for f in fr) + f" | {e['8']['D16'] / e['0']['D16']:.2f}")
    for key, words in (("Hfur", "hair scale, fur window"), ("Hall", "hair scale, whole frame"), ("Efur", "edge scale, fur window"),
                       ("Eall", "edge scale, whole frame")):
        print(f"{key} ({words}; export, then before x264 where there is one) at frames " + " ".join(fr))
        for k in labels:
            j = rows[k]
            line = f"{k:22s} " + " ".join(f"{j['export'][f][key]:.2f}" for f in fr)
            if "pre" in j:
                line += " | " + " ".join(f"{j['pre'][f][key]:.2f}" for f in fr)
            print(line)
    print("L (level offset against the picture, grey levels of 16-235; export) at frames " + " ".join(fr))
    for k in labels:
        print(f"{k:22s} " + " ".join(f"{rows[k]['export'][f]['L']:+.2f}" for f in fr))
    print("F (still-area flicker, first.py's formula and decode): text 0-24, leaves 0-24 | text all, leaves all | text 24-end, leaves 24-end")
    for k in labels:
        F = rows[k]["F"]
        print(f"{k:22s} " + " | ".join(f"{F[s]['text']:.2f} {F[s]['leaves']:.2f}" for s in ("0-24", "all", "24-end")))
    print("S with hair scale in the fur window (H at frame 8 over frame 0), mean of frames 8, 24, 120 of D and H(fur), kbit/s")
    for k in labels:
        j = rows[k]
        print(f"{k:22s} {j['S']['Hfur']:.2f} | {j['mean_8_24_120']['D']:.2f} {j['mean_8_24_120']['Hfur']:.2f} | {j['bit_rate'] / 1000:.0f}")


PAGE_ENC = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", "-x264-params",
            sv.X264_PARAMS, "-r", str(FPS))


def crop_sheet(dst, tiles, frames):
    x0, y0, w, h = FUR
    sheet = Image.new("RGB", (120 + len(frames) * (2 * w + 6), len(tiles) * (2 * h + 6) + 22), "white")
    d = ImageDraw.Draw(sheet)
    for i, f in enumerate(frames):
        d.text((120 + i * (2 * w + 6), 4), f"frame {f}", fill="black")
    for rr, (label, ims) in enumerate(tiles):
        d.text((4, 22 + rr * (2 * h + 6) + h), label, fill="black")
        for i, f in enumerate(frames):
            sheet.paste(ims[f].resize((2 * w, 2 * h), Image.NEAREST), (120 + i * (2 * w + 6), 22 + rr * (2 * h + 6)))
    sheet.save(dst)


SHEETS = (("crops-fur-2x.png", (0, 8, 24, 120)), ("crops-fur-2x-start.png", (0, 1, 2, 4, 8)))


def cmd_page(out, picture, spec):
    """PAGE.json: {"title": .., "facts": [..], "tools": [..], "columns": [[label, clip.mp4, words], ..],
    "tables": "text"}. Writes OUT_DIR/index.html with, per column, the colour video and under it the difference
    video (|frame - the one before| x 8 on the stored luma, frame 0 black), every video one encode (veryfast crf 14,
    from the decoded clip), and 2x crops of the fur window (frames 0, 8, 24, 120, and the start 0, 1, 2, 4, 8) with
    the picture's crop first."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.load(open(spec))
    cols = spec["columns"]
    x0, y0, w, h = FUR
    pic = sv.cover_crop(Image.open(picture).convert("RGB"), W, H)
    want = sorted({f for _, fs in SHEETS for f in fs})
    tiles = [("picture", {f: pic.crop((x0, y0, x0 + w, y0 + h)) for f in want})]
    for label, clip, _ in cols:
        key = label.replace(" ", "-")
        ff("-i", clip, "-map", "0:v:0", "-an", *PAGE_ENC, out / f"v-{key}.mp4")
        y = stored_y(clip)
        dif = np.zeros_like(y)
        dif[1:] = np.clip(np.abs(y[1:].astype(np.int16) - y[:-1]) * 8, 0, 255)
        ff("-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", FPS, "-i", "-", *PAGE_ENC, out / f"d-{key}.mp4",
           data=dif.tobytes())
        del y, dif
        raw = ff("-i", clip, "-map", "0:v:0", "-vf", "select='" + "+".join(f"eq(n,{f})" for f in want) + "'", "-vsync", "0",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-", capture=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
        tiles.append((label, {f: Image.fromarray(fr[i][y0:y0 + h, x0:x0 + w]) for i, f in enumerate(want)}))
        print("page column", label, flush=True)
    for name, frames in SHEETS:
        crop_sheet(out / name, tiles, frames)
    html = ["<!doctype html><meta charset=utf-8>", f"<title>{spec['title']}</title>",
            "<style>body{font:14px sans-serif;margin:16px}video{width:100%}td{vertical-align:top;padding:4px}"
            "pre{font-size:12px;overflow-x:auto}</style>", f"<h2>{spec['title']}</h2>"]
    html += [f"<p>{x}</p>" for x in spec["facts"]]
    html.append("<p><button onclick=\"document.querySelectorAll('video').forEach(v=>{v.currentTime=0;v.play()})\">play all "
                "from the start</button> <button onclick=\"document.querySelectorAll('video').forEach(v=>v.pause())\">pause"
                "</button> <button onclick=\"document.querySelectorAll('video').forEach(v=>{v.pause();v.currentTime=0})\">"
                "frame 0</button></p>")
    html.append("<table><tr>" + "".join(f"<td><b>{c[0]}</b><br>{c[2]}</td>" for c in cols) + "</tr>")
    for kind in ("v", "d"):
        html.append("<tr>" + "".join(f"<td><video src='{kind}-{c[0].replace(' ', '-')}.mp4' muted loop playsinline controls>"
                                     "</video></td>" for c in cols) + "</tr>")
    html.append("</table><p>Second row: the difference video, |frame minus the one before| times 8 on luma.</p>")
    html.append("<h3>Fur window (x 256, y 464, 176 x 176) at 2x, frames 0, 8, 24, 120</h3><img src='crops-fur-2x.png'>")
    html.append("<h3>The same window over the start, frames 0, 1, 2, 4, 8</h3><img src='crops-fur-2x-start.png'>")
    html.append("<h3>Rows</h3><pre>" + spec["tables"].replace("&", "&amp;").replace("<", "&lt;") + "</pre>")
    html += [f"<p>{x}</p>" for x in spec["tools"]]
    (out / "index.html").write_text("\n".join(html) + "\n")
    print("page", out / "index.html")


def main(a):
    if a[:1] == ["export"] and len(a) == 5:
        cmd_export(*a[1:])
    elif a[:1] == ["rows"] and len(a) >= 4:
        cmd_rows(a[1], a[2], a[3:])
    elif a[:1] == ["table"] and len(a) >= 2:
        cmd_table(a[1], a[2:])
    elif a[:1] == ["page"] and len(a) == 4:
        cmd_page(*a[1:])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
