#!/usr/bin/env python3
"""look1216.py <out folder> <result folder> [flicker] [stills] [page]: the look of task #1216's chain (CPU only).

  flicker  per kept clip, on the lossless frames (<name>.yuv, as rendered, no pin): static flicker = mean absolute
           frame-to-frame change of luma in a window, the whole frame's mean step removed, frames 24..242, in
           RULE.txt's two windows (sign text, leaves) and the centre; mean luma of the clip. -> flicker.json, .txt
  stills   one sheet: the start picture and the last frame of clips 1, 4 and the last kept clip as the client gets
           them (decoded from <name>.served.mp4), each whole and with 3x crops of the windows. -> stills.png and
           one full-size PNG per column
  ref      the stills sheet for LightX2V as served, from the chat agent's chain clips 1, 4, 8 (read only)
           -> stills-lightx2v.png, crop-<window>-lightx2v.png
  page     per clip the served export over its x8 frame difference (page/c<k>-diff.mp4) and index.html with the
           rows, the stills and the videos

Run through harness/bin/fasth3-cpu, and only while no job of the chain renders (it reads the last clip's files).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import html
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, N = 1344, 768, 243
FB = W * H * 3 // 2
WIN = {"sign text": (1150, 300, 192), "leaves": (0, 270, 192), "centre": (576, 288, 192)}   # x, y, side
PIC = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LXDIR = "/home/smarton/chat-run/fl/chain8-lx"


def clips(root):
    return [(int(j.stem[-1]), str(j)[:-5]) for j in sorted(root.glob("*-k[1-8].json"), key=lambda p: int(p.stem[-1]))]


def flicker(root, res):
    rows = []
    for k, stem in clips(root):
        v = np.memmap(stem + ".yuv", dtype=np.uint8, mode="r")
        if v.size != N * FB:
            sys.exit(f"{stem}.yuv: {v.size} bytes, not {N} frames")
        v = v.reshape(N, H * 3 // 2, W)
        ml = np.array([float(v[n, :H].mean(dtype=np.float64)) for n in range(N)])
        wd = {w: [] for w in WIN}
        for n in range(1, N):
            step = ml[n] - ml[n - 1]
            for w, (x0, y0, q) in WIN.items():
                s = v[n, y0:y0 + q, x0:x0 + q].astype(np.float32) - v[n - 1, y0:y0 + q, x0:x0 + q].astype(np.float32)
                wd[w].append(float(np.abs(s - step).mean()))
        rows.append({"clip": k, "mean_luma": round(float(ml.mean()), 2), "last8_luma": round(float(ml[-8:].mean()), 2),
                     "static": {w: round(float(np.mean(wd[w][23:])), 3) for w in WIN},          # frames 24..242
                     "static_last24": {w: round(float(np.mean(wd[w][-24:])), 3) for w in WIN}})
    json.dump(rows, open(res / "flicker.json", "w"), indent=1)
    t = ["static flicker on lossless frames (grey levels, frames 24..242; in brackets the last 24 frames), mean luma",
         "clip   sign text      leaves         centre         mean luma  last 8 frames"]
    for r in rows:
        t.append(f"{r['clip']:>4}   " + "".join(f"{r['static'][w]:5.2f} ({r['static_last24'][w]:5.2f})  " for w in WIN)
                 + f"{r['mean_luma']:8.2f}  {r['last8_luma']:8.2f}")
    open(res / "flicker.txt", "w").write("\n".join(t) + "\n")
    print("\n".join(t))


def served_frame(stem, n):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", stem + ".served.mp4", "-vf", f"select=eq(n\\,{n})", "-vsync", "0",
                          "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True,
                         stdin=subprocess.DEVNULL, check=True).stdout
    return Image.fromarray(np.frombuffer(raw, np.uint8).reshape(H, W, 3))


def last_frame(mp4):
    """The last frame of an mp4, whatever its frame count (the chat's stream clips have 245)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-sseof", "-0.5", "-i", mp4, "-vsync", "0", "-pix_fmt", "rgb24", "-f",
                          "rawvideo", "-"], capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout
    return Image.fromarray(np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)[-1])


def sheets(cols, res, tag=""):
    font = ImageFont.truetype(FONT, 22)
    tw, th, q = 672, 384, 576
    sheet = Image.new("RGB", (tw * len(cols), 30 + th + len(WIN) * (q + 30)), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(cols):
        im.save(res / ("still-" + name.split(" (")[0].replace(" ", "-") + tag + ".png"))
        dr.text((i * tw + 6, 3), name, fill=(255, 255, 255), font=font)
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (i * tw, 30))
        for r, (w, (x0, y0, s)) in enumerate(WIN.items()):
            top = 30 + th + r * (q + 30)
            dr.text((i * tw + 6, top + 3), f"{w} (x {x0}, y {y0}, {s} px, 3x)", fill=(200, 200, 200), font=font)
            sheet.paste(im.crop((x0, y0, x0 + s, y0 + s)).resize((q, q), Image.NEAREST), (i * tw + 48, top + 30))
    sheet.save(res / f"stills{tag}.png")
    print(res / f"stills{tag}.png")
    for r, w in enumerate(WIN):                                    # one strip per window, for a close read
        x0, y0, s = WIN[w]
        strip = Image.new("RGB", (q * len(cols), q + 30), (24, 24, 24))
        d2 = ImageDraw.Draw(strip)
        for i, (name, im) in enumerate(cols):
            d2.text((i * q + 6, 3), name, fill=(255, 255, 255), font=font)
            strip.paste(im.crop((x0, y0, x0 + s, y0 + s)).resize((q, q), Image.NEAREST), (i * q, 30))
        strip.save(res / f"crop-{w.replace(' ', '-')}{tag}.png")
        print(res / f"crop-{w.replace(' ', '-')}{tag}.png")


def stills(root, res):
    cl = {k: s for k, s in clips(root) if os.path.exists(s + ".served.mp4")}   # a job's last clip gets its export late
    pick = [k for k in (1, 4) if k in cl]
    if cl and max(cl) not in pick:
        pick.append(max(cl))
    cols = [("start picture", Image.open(PIC).convert("RGB").resize((W, H), Image.LANCZOS))]
    cols += [(f"HyperFlow 8 clip {k} last frame (served)", served_frame(cl[k], N - 1)) for k in pick]
    sheets(cols, res)


def ref(root, res):
    """The same sheet for LightX2V as served: the chat agent's chain (read only), clips 1, 4 and 8."""
    cols = [("start picture", Image.open(PIC).convert("RGB").resize((W, H), Image.LANCZOS))]
    cols += [(f"LightX2V clip {k} last frame (chat's chain)", last_frame(f"{LXDIR}/c{k}.mp4")) for k in (1, 4, 8)]
    sheets(cols, res, "-lightx2v")


def page(root, res):
    font = ImageFont.truetype(FONT, 28)
    (res / "page").mkdir(exist_ok=True)
    vids = []
    for k, stem in clips(root):
        if not os.path.exists(stem + ".served.mp4"):
            continue
        out = res / "page" / f"c{k}-diff.mp4"
        vids.append((k, out))
        if out.exists() and out.stat().st_mtime > os.path.getmtime(stem + ".served.mp4"):
            continue
        src = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "4", "-i", stem + ".served.mp4", "-f", "rawvideo",
                                "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        tmp = str(out) + ".tmp.mp4"
        dst = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                f"{W}x{2 * H}", "-r", "24", "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
                                "-crf", "17", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
        prev, n = None, 0
        while True:
            b = src.stdout.read(W * H * 3)
            if len(b) != W * H * 3:
                break
            f = np.frombuffer(b, np.uint8).reshape(H, W, 3)
            g = f.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
            top = Image.fromarray(f)
            ImageDraw.Draw(top).text((12, 8), f"HyperFlow 8, clip {k} frame {n}", fill=(255, 255, 0), font=font,
                                     stroke_width=2, stroke_fill=(0, 0, 0))
            dd = np.zeros((H, W), np.uint8) if prev is None else np.clip(np.abs(g - prev) * 8, 0, 255).astype(np.uint8)
            dst.stdin.write(np.concatenate([np.asarray(top), np.repeat(dd[..., None], 3, -1)], 0).tobytes())
            prev, n = g, n + 1
        dst.stdin.close()
        if dst.wait() or src.wait() or n != N:
            sys.exit(f"{out}: {n} frames")
        os.replace(tmp, out)
        print(out)

    def text(name):
        p = res / name
        return html.escape(p.read_text()) if p.exists() else f"({name}: not written yet)"
    h = ["<!doctype html><meta charset=utf-8><title>HyperFlow 8 chain, task #1216</title>",
         "<style>body{background:#181818;color:#ddd;font:15px sans-serif;margin:16px}pre{background:#222;padding:8px;"
         "overflow:auto}video,img{max-width:100%}.g{display:grid;grid-template-columns:1fr 1fr;gap:10px}</style>",
         "<h2>HyperFlow 8 on base H3: 8-clip start-frame chain on blx04 (task #1216)</h2>",
         "<p>Each clip starts from the last frame of the clip before it, taken from that clip's served export. "
         "Top of each video: the served export. Bottom: the difference between neighbouring frames, x8.</p>",
         "<h3>Answer</h3><pre>" + text("CONCLUSION.txt") + "</pre>",
         "<h3>Rule (written before any clip)</h3><pre>" + text("RULE.txt") + "</pre>",
         "<h3>D per clip</h3><pre>" + text("d-rows.txt") + "</pre>",
         "<h3>Flicker in the two windows</h3><pre>" + text("flicker.txt") + "</pre>",
         "<h3>Brightness and colour at each clip's end (luma1216.py)</h3><pre>" + text("luma-rows.txt") + "</pre>",
         "<h3>Where a hop loses brightness (hop1216.py)</h3><pre>" + text("hop-rows.txt") + "</pre>",
         "<h3>Stills: HyperFlow 8</h3><img src=stills.png>",
         "<h3>Stills: LightX2V as served, the chat's chain (for comparison)</h3><img src=stills-lightx2v.png>",
         "<h3>Clips</h3><div class=g>"]
    h += [f"<div><b>clip {k}</b><br><video src=page/{o.name} controls loop muted preload=metadata></video></div>"
          for k, o in vids]
    h.append("</div>")
    (res / "index.html").write_text("\n".join(h) + "\n")
    print(res / "index.html")


def main():
    root, res, modes = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or ["flicker", "stills", "page"]
    res.mkdir(parents=True, exist_ok=True)
    for m in modes:
        {"flicker": flicker, "stills": stills, "page": page, "ref": ref}[m](root, res)


if __name__ == "__main__":
    main()
