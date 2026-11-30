#!/usr/bin/env python3
"""websol1048.py: bandnoise in the fur and shelf-edge windows on the Turbo 6-forward dense and Sol clips of TURBO6.txt,
in their /v1 and web-way exports, beside the low-res row's unsharpened control. Rule: lowres-upscale/WEBSOL-RULE.txt.

Run: harness/bin/fasth3-cpu $PY -I t1048/websol1048.py check     frame check and sheets/websol-windows.png (plain crops)
     harness/bin/fasth3-cpu $PY -I t1048/websol1048.py measure   websol-measures.jsonl (a rerun skips what is there)
     harness/bin/fasth3-cpu $PY -I t1048/websol1048.py sharp     the control's lossless frames with unsharp 1.0 and 0.5 (websol/)
     $PY -I t1048/websol1048.py table                            websol.txt
"""
import contextlib, io, json, os, re, runpy, subprocess, sys, time

import numpy as np
from PIL import Image, ImageDraw

D = "/home/smarton/fasth3/private/fine-noise/lowres-upscale/"
T6 = "/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/turbo6-sol/"
TOOLS = "/home/smarton/chat-run/"
OUT = D + "websol-measures.jsonl"
ROWS = [  # label, attention, export, path pattern
    ("control", "dense", "veryfast crf 17, no sharpen (lossless frames)", D + "clips/turbo-6f-1344x768-dense-c4-s%d.mp4"),
    ("dense /v1", "dense", "/v1: ultrafast crf 20, no sharpen", T6 + "clips/turbo6-euler-served-dense-c4-s%d.mp4"),
    ("dense web", "dense", "web: veryfast crf 17, luma unsharp 1.0", T6 + "web/turbo6-euler-served-dense-c4-s%d.web.mp4"),
    ("Sol /v1", "Sol (3 dense, then 3 sparse)", "/v1: ultrafast crf 20, no sharpen", T6 + "clips/turbo6-euler-served-sol-c4-s%d.mp4"),
    ("Sol web", "Sol (3 dense, then 3 sparse)", "web: veryfast crf 17, luma unsharp 1.0", T6 + "web/turbo6-euler-served-sol-c4-s%d.web.mp4"),
]
WIN = json.load(open(D + "windows.json"))


def frame(path, n=100):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-vf", f"select=eq(n\\,{n})", "-vsync", "0",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(768, 1344, 3)


def run_tool(name, *args):
    argv, out = sys.argv, io.StringIO()
    sys.argv = [TOOLS + name, *map(str, args)]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(TOOLS + name, run_name="__main__")
    finally:
        sys.argv = argv
    return [json.loads(x) for x in out.getvalue().splitlines() if x.startswith("{")]


def bands(rec):
    return {b: [float(v) for v in re.split("[/=]", rec[b])[:2]] for b in ("b1", "b2", "b3", "b4")}


def check():
    tiles = []
    for seed in (42, 43):
        w = WIN[f"turbo-6f-1344x768-dense-c4-s{seed}"]
        fr = [frame(p % seed) for _, _, _, p in ROWS]
        g = [f.astype(np.float32).mean(2) for f in fr]
        print(f"seed {seed}: frame 100 mean absolute difference from the control, gray levels: "
              + ", ".join(f"{ROWS[i][0]} {np.abs(g[i] - g[0]).mean():.2f}" for i in range(1, len(ROWS))))
        for kind, size in (("fur", 128), ("edge", 96)):
            if kind not in w:
                continue
            x, y = w[kind]
            row = []
            for (label, *_), f in zip(ROWS, fr):
                im = Image.fromarray(f[y:y + size, x:x + size]).resize((256, 256), Image.LANCZOS)
                ImageDraw.Draw(im).text((4, 4), f"{label} s{seed} {kind}", fill=(255, 255, 0))
                row.append(im)
            tiles.append(row)
    sheet = Image.new("RGB", (256 * len(ROWS), 256 * len(tiles)))
    for j, row in enumerate(tiles):
        for i, im in enumerate(row):
            sheet.paste(im, (256 * i, 256 * j))
    sheet.save(D + "sheets/websol-windows.png")
    print("sheet", D + "sheets/websol-windows.png")


def measure():
    have = {json.loads(x)["key"] for x in open(OUT)} if os.path.exists(OUT) else set()
    for seed in (42, 43):
        w = WIN[f"turbo-6f-1344x768-dense-c4-s{seed}"]
        for label, att, export, pat in ROWS:
            for kind, size in (("fur", 128), ("edge", 96)):
                key = f"{label}|s{seed}|{kind}"
                if kind not in w or key in have:
                    continue
                x, y = w[kind]
                t0 = time.time()
                r = {"key": key, "row": label, "attention": att, "export": export, "seed": seed, "kind": kind, "win": [x, y, size, size],
                     "band": bands(run_tool("bandnoise.py", f"{pat % seed}@{x}:{y}:{size}:{size}")[0]), "file": pat % seed,
                     "at": time.strftime("%H:%M PST %m-%d"), "took_s": round(time.time() - t0, 1)}
                with open(OUT, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print("measured", key, r["band"]["b1"], r["band"]["b2"])


def sharp():
    """The control's own lossless frames, same encoder setting, with the web app's luma unsharp at 1.0 and 0.5."""
    src = {json.loads(x)["file"]: json.loads(x) for x in open(D + "exports.jsonl")}
    os.makedirs(D + "websol", exist_ok=True)
    have = {json.loads(x)["key"] for x in open(OUT)} if os.path.exists(OUT) else set()
    for model, seed in [(m, s) for m in ("turbo-6f", "turbo-8f", "mystic-8f") for s in (42, 43)]:
        name = f"{model}-1344x768-dense-c4-s{seed}"
        w, e = WIN[name], src[name + ".mp4"]
        for amt in (("1.0", "0.5") if model == "turbo-6f" else ("1.0",)):
            out = D + f"websol/{name}-unsharp{amt}.mp4"
            if not os.path.exists(out):
                tmp = out[:-4] + ".tmp.mp4"
                subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", e["size"], "-r", "24",
                                "-i", e["from"], "-vf", f"unsharp=5:5:{amt}:5:5:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                                "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart", tmp], check=True)
                os.replace(tmp, out)
            label = f"control + unsharp {amt}" if model == "turbo-6f" else f"{model} + unsharp {amt}"
            for kind, size in (("fur", 128), ("edge", 96)):
                key = f"{label}|s{seed}|{kind}"
                if kind not in w or key in have:
                    continue
                x, y = w[kind]
                r = {"key": key, "row": label, "attention": "dense", "export": f"veryfast crf 17, luma unsharp {amt} (the control's lossless frames)",
                     "seed": seed, "kind": kind, "win": [x, y, size, size], "band": bands(run_tool("bandnoise.py", f"{out}@{x}:{y}:{size}:{size}")[0]),
                     "file": out, "at": time.strftime("%H:%M PST %m-%d")}
                with open(OUT, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print("measured", key, r["band"]["b1"], r["band"]["b2"])


def table():
    m = {json.loads(x)["key"]: json.loads(x) for x in open(OUT)}
    L = ["bandnoise flicker / amount, gray levels; 10Eros-Max v1.0 Turbo, 6 forwards, Euler, served math, 1344x768, hedgehog",
         "export: named per row (compare arms inside one export; the two exports of the same frames show the export's effect)",
         "%-21s %-29s %-48s %-27s %-27s %-27s" % ("row", "attention", "export", "fur s42 1-3 | 3-7 px", "fur s43 1-3 | 3-7 px", "shelf edge s42 1-3 | 3-7 px")]
    extra = [(f"control + unsharp {a}", "dense", f"veryfast crf 17, luma unsharp {a} (control's frames)", None) for a in ("0.5", "1.0")]
    cell = lambda k: "%.2f / %.2f | %.2f / %.2f" % (*m[k]["band"]["b1"], *m[k]["band"]["b2"]) if k in m else "-"
    for label, att, export, _ in ROWS[:1] + [x for x in extra if f"{x[0]}|s42|fur" in m] + ROWS[1:]:
        L.append("%-21s %-29s %-48s %-27s %-27s %-27s" % (label, att, export, cell(f"{label}|s42|fur"), cell(f"{label}|s43|fur"), cell(f"{label}|s42|edge")))
    L.append("%-21s %-29s %-48s %-27s %-27s %-27s" % ("Chili", "Chili's own", "Chili's own encode", "2.13 / 3.27 | 2.09 / 5.08", "2.00 / 3.03 | 1.78 / 4.39", "0.86 / 1.45 | 0.83 / 3.99"))
    L += ["", "The 8-forward 1344x768 controls of the low-res row (dense, veryfast crf 17 from their lossless frames), without and with the web app's sharpen:"]
    fm = {(r["key"], r["kind"]): r for r in map(json.loads, open(D + "measures.jsonl"))}
    em = {r["key"]: r for r in map(json.loads, open(D + "edge-measures.jsonl"))}
    for model in ("turbo-8f", "mystic-8f"):
        def base(seed, kind):
            r = fm.get((f"{model}-1344x768-dense-c4-s{seed}", "fur")) if kind == "fur" else em.get(f"{model}-1344x768-dense-c4-s{seed}")
            return "%.2f / %.2f | %.2f / %.2f" % (*r["band"]["b1"], *r["band"]["b2"]) if r else "-"
        L.append("%-21s %-29s %-48s %-27s %-27s %-27s" % (model + " control", "dense", "veryfast crf 17, no sharpen", base(42, "fur"), base(43, "fur"), base(42, "edge")))
        lab = f"{model} + unsharp 1.0"
        L.append("%-21s %-29s %-48s %-27s %-27s %-27s" % (lab, "dense", "veryfast crf 17, luma unsharp 1.0", cell(f"{lab}|s42|fur"), cell(f"{lab}|s43|fur"), cell(f"{lab}|s42|edge")))
    open(D + "websol.txt.tmp", "w").write("\n".join(L) + "\n")
    os.replace(D + "websol.txt.tmp", D + "websol.txt")
    print("\n".join(L))


{"check": check, "measure": measure, "sharp": sharp, "table": table}[sys.argv[1]]()
