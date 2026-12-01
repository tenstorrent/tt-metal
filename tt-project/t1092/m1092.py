#!/usr/bin/env python3
"""Task 1092: base H3 against 10Eros-Max Turbo by forward count, the measures. CPU only; run the whole script as
`tt-project/harness/bin/fasth3-cpu <python> m1092.py <step>` (one process at a time, 4 threads, cores 16-23).

  m1092.py measure [rec|new]   finenoise.py (whole frame), shimmer.py and motion1079.py of every clip -> measures.jsonl
  m1092.py bg [rec|new]        bgstab.py of every clip against the Turbo control of its seed -> bg.jsonl
  m1092.py pairs [rec|new]     playable side-by-side pairs (Turbo control left, the row right) -> pairs/
  m1092.py table               the numbers of every row read so far, as text (stdout)
  m1092.py psnr [rec|new]      PSNR of every row against the Turbo control of its seed (record only) -> psnr.jsonl
  m1092.py stills [rec|new]    frames 0, 100, 242 as PNG, frame 100 with a grid (for placing the fur window) -> stills/
  m1092.py boxes [rec|new]     the fur window of windows.json drawn on frames 0, 100, 242 (the check before fur) -> stills/
  m1092.py fur [rec|new]       bandnoise.py whole frame and in the 128x128 fur window of windows.json -> fur.jsonl
  m1092.py looks [rec|new]     frame 100 and the fur crop of each row beside the control's -> stills/look-*.png
`rec`: the clips on record (tasks 1048 and 1079); `new`: this task's own rows in file-or-forwards/clips.
windows.json ({key: {"fur": [x, y]}}) is written by hand from one still (frame 100), by the window rule of task 1048
(lowres-upscale/LOWRES-RULE.txt), before `fur` runs on that clip, and a window is never moved afterwards.
Every clip is 1344x768, 243 frames, one export: x264 veryfast crf 17 yuv420p, no sharpen. The tools are read only
(/home/smarton/chat-run, tt-project/t990, tt-project/t1079) and run with -I from a scratch folder.
"""
import json
import os
import re
import statistics as st
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/home/smarton/fasth3/private/fine-noise/file-or-forwards"
RS = "/home/smarton/fasth3/private/fine-noise/render-sweep/clips"
R4 = "/home/smarton/fasth3/private/fine-noise/row4-forwards/clips"
TOOLS = "/home/smarton/chat-run"
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
FF = "/usr/bin/ffmpeg"
EXPORT = "export: x264 veryfast crf 17 yuv420p, no sharpen, from the raw frames; 1344x768, 243 frames, 24 fps"


def rows(which="all"):
    """key, file (turbo/base), forwards, seed, clip path, where the row comes from."""
    r = []
    for seed in (42, 43):
        for arm, src in (("ctl", "task 1079 control"), ("nzphilox", "task 1079, other start noise (Philox draw)"),
                         ("nzaudio1st", "task 1079, other start noise (audio drawn first)")):
            r.append({"key": f"turbo-8f-{arm}-s{seed}", "file": "turbo", "forwards": 8, "seed": seed, "set": "rec",
                      "clip": f"{RS}/turbo-exact-8f-1344x768-dense-{arm}-c4-s{seed}.mp4", "from": src,
                      "same_noise": arm == "ctl"})
        for fw in (8, 12, 16, 24):
            r.append({"key": f"turbo-{fw}f-r4-s{seed}", "file": "turbo", "forwards": fw, "seed": seed, "set": "rec",
                      "clip": f"{R4}/turbo-exact-{fw}f-1344x768-dense-c4-s{seed}.mp4", "from": "task 1048 row 4 (tree 044720054576)",
                      "same_noise": True})
        r.append({"key": f"base-49f-s{seed}", "file": "base", "forwards": 49, "seed": seed, "set": "rec",
                  "clip": f"{RS}/base-exact-49f-1344x768-dense-base-c4-s{seed}.mp4", "from": "task 1079 base H3 pair",
                  "same_noise": True})
        for file, fw in (("turbo", 49), ("base", 24), ("base", 8)):
            r.append({"key": f"{file}-{fw}f-s{seed}", "file": file, "forwards": fw, "seed": seed, "set": "new",
                      "clip": f"{OUT}/clips/{file}-exact-{fw}f-1344x768-dense-c4-s{seed}.mp4", "from": "task 1092",
                      "same_noise": True})
    order = {"base-49f": 0, "turbo-8f-ctl": 1}
    r.sort(key=lambda x: (order.get(x["key"].rsplit("-s", 1)[0], 2), x["key"]))
    return [x for x in r if which in ("all", x["set"]) and os.path.exists(x["clip"])]


def control(seed):
    return f"{RS}/turbo-exact-8f-1344x768-dense-ctl-c4-s{seed}.mp4"


def load(name):
    p = f"{OUT}/{name}"
    return [json.loads(ln) for ln in open(p) if ln.strip()] if os.path.exists(p) else []


def tool(scr, *cmd):
    p = subprocess.run([PY, "-I", *cmd], capture_output=True, text=True, cwd=scr)
    if p.returncode:
        sys.exit(f"{cmd[0]} failed: {p.stderr[-800:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def stamp():
    return time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))


def measure(which):
    done = {d["key"] for d in load("measures.jsonl")}
    with tempfile.TemporaryDirectory(dir="/home/smarton/fasth3/data/t1092/tmp") as scr:
        for r in rows(which):
            if r["key"] in done:
                continue
            t0 = time.time()
            fine = tool(scr, f"{TOOLS}/finenoise.py", r["clip"])
            shim = tool(scr, f"{TOOLS}/shimmer.py", r["clip"])
            mot = tool(scr, f"{HERE}/../t1079/motion1079.py", r["clip"])
            row = {**r, "attention": "dense on every forward", "fine": fine, "shimmer": shim, "motion": mot,
                   "at": stamp(), "took_s": round(time.time() - t0, 1)}
            with open(f"{OUT}/measures.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(r["key"], fine["tex_ratio"], shim["shimmer_p90"], mot["coarse_median"], flush=True)


def bg(which):
    done = {d["label"] for d in load("bg.jsonl")}
    todo = [r for r in rows(which) if r["key"] not in done and r["clip"] != control(r["seed"])]
    if not todo:
        return
    with tempfile.TemporaryDirectory(dir="/home/smarton/fasth3/data/t1092/tmp") as scr:
        with open(f"{scr}/pairs.txt", "w") as f:
            for r in sorted(todo, key=lambda x: x["seed"]):  # one dense side at a time: its flow is computed once
                f.write(f"{r['key']} {control(r['seed'])} {r['clip']}\n")
        os.makedirs(f"{OUT}/bg-viz", exist_ok=True)
        p = subprocess.run([PY, f"{HERE}/../t990/bgstab.py", "--pairs", f"{scr}/pairs.txt", "--out", f"{OUT}/bg.jsonl",
                            "--viz", f"{OUT}/bg-viz"], cwd=scr)
        if p.returncode:
            sys.exit("bgstab.py failed")


def pairs(which):
    """Turbo control (8 forwards) left, the row right, same seed, full size side by side, labelled; the one export."""
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    for r in rows(which):
        if r["clip"] == control(r["seed"]) or r["key"].startswith("turbo-8f-nz") or (r["set"] == "rec" and "-r4-" in r["key"]
                                                                                 and r["forwards"] != 24):
            continue
        out = f"{OUT}/pairs/ctl8-vs-{r['key']}.mp4"
        if os.path.exists(out):
            continue
        name = {"turbo": "10Eros-Max Turbo", "base": "base H3"}[r["file"]]
        left = f"Turbo 8 forwards (control) seed {r['seed']}"
        right = f"{name} {r['forwards']} forwards seed {r['seed']}"

        def text(t):
            return f"drawtext=fontfile={font}:text='{t}':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6"
        vf = f"[0:v]{text(left)}[a];[1:v]{text(right)}[b];[a][b]hstack=inputs=2[v]"
        tmp = out[:-4] + ".part.mp4"
        subprocess.run([FF, "-v", "error", "-y", "-i", control(r["seed"]), "-i", r["clip"], "-filter_complex", vf, "-map", "[v]",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4", tmp],
                       check=True)
        os.replace(tmp, out)
        print(out, flush=True)


def psnr(which):
    done = {d["key"] for d in load("psnr.jsonl")}
    for r in rows(which):
        if r["key"] in done or r["clip"] == control(r["seed"]):
            continue
        p = subprocess.run([FF, "-v", "info", "-nostats", "-threads", "4", "-i", r["clip"], "-i", control(r["seed"]), "-lavfi", "psnr",
                            "-f", "null", "-"], capture_output=True, text=True)
        m = re.search(r"PSNR.*average:(\S+)", p.stderr)
        if p.returncode or not m:
            sys.exit(f"psnr failed for {r['key']}: {p.stderr[-400:]}")
        with open(f"{OUT}/psnr.jsonl", "a") as f:
            f.write(json.dumps({"key": r["key"], "against": os.path.basename(control(r["seed"])), "psnr_db": float(m.group(1)),
                                "at": stamp()}) + "\n")
        print(r["key"], m.group(1), flush=True)


def still_rows(which):
    return [r for r in rows(which) if r["set"] == "new" or r["clip"] == control(r["seed"]) or r["key"].startswith("base-49f")]


def still(r, n):
    o = f"{OUT}/stills/{r['key']}-f{n}.png"
    if not os.path.exists(o):
        os.makedirs(f"{OUT}/stills", exist_ok=True)
        subprocess.run([FF, "-v", "error", "-y", "-i", r["clip"], "-vf", f"select=eq(n\\,{n})", "-frames:v", "1", o], check=True)
    return o


def stills(which):
    from PIL import Image, ImageDraw
    for r in still_rows(which):
        for n in (0, 100, 242):
            still(r, n)
        g = f"{OUT}/stills/{r['key']}-f100-grid.png"
        if os.path.exists(g):
            continue
        im = Image.open(still(r, 100)).convert("RGB")
        d = ImageDraw.Draw(im)
        for x in range(64, im.width, 64):
            d.line([(x, 0), (x, im.height)], fill=(255, 255, 0) if x % 128 == 0 else (150, 150, 0), width=1)
            if x % 128 == 0:
                d.text((x + 3, 2), str(x), fill=(255, 255, 0))
        for y in range(64, im.height, 64):
            d.line([(0, y), (im.width, y)], fill=(255, 255, 0) if y % 128 == 0 else (150, 150, 0), width=1)
            if y % 128 == 0:
                d.text((3, y + 2), str(y), fill=(255, 255, 0))
        im.save(g)
        print(g, flush=True)


def windows():
    p = f"{OUT}/windows.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def boxes(which):
    from PIL import Image, ImageDraw
    w = windows()
    for r in still_rows(which):
        if r["key"] not in w:
            continue
        x, y = w[r["key"]]["fur"]
        o = f"{OUT}/stills/{r['key']}-window-{x}-{y}.png"
        if os.path.exists(o):
            continue
        tiles = []
        for n in (0, 100, 242):
            im = Image.open(still(r, n)).convert("RGB")
            ImageDraw.Draw(im).rectangle([x, y, x + 127, y + 127], outline=(255, 255, 0), width=2)
            tiles.append(im.crop((max(0, x - 256), max(0, y - 192), min(im.width, x + 384), min(im.height, y + 320))))
        sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
        at = 0
        for t in tiles:
            sheet.paste(t, (at, 0))
            at += t.width
        sheet.save(o)
        print(o, flush=True)


def fur(which):
    w = windows()
    done = {d["key"] for d in load("fur.jsonl")}
    with tempfile.TemporaryDirectory(dir="/home/smarton/fasth3/data/t1092/tmp") as scr:
        for r in still_rows(which):
            if r["key"] in done or r["key"] not in w:
                continue
            x, y = w[r["key"]]["fur"]
            win = tool(scr, f"{TOOLS}/bandnoise.py", f"{r['clip']}@{x}:{y}:128:128")
            whole = tool(scr, f"{TOOLS}/bandnoise.py", r["clip"])

            def b1(d):
                f, a = d["b1"].split("=")[0].split("/")
                return {"flicker": float(f), "amount": float(a)}
            row = {"key": r["key"], "window": [x, y, 128, 128], "fur_b1": b1(win), "whole_b1": b1(whole), "fur_bands": win,
                   "whole_bands": whole, "at": stamp()}
            with open(f"{OUT}/fur.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(r["key"], row["fur_b1"], row["whole_b1"], flush=True)


def looks(which):
    """Frame 100 of the control (left) and the row (right) at half size; below, the two fur crops at 3x. An AI look reads these."""
    from PIL import Image
    w = windows()
    for r in still_rows(which):
        if r["clip"] == control(r["seed"]):
            continue
        o = f"{OUT}/stills/look-{r['key']}.png"
        if os.path.exists(o):
            continue
        c = next(x for x in rows() if x["clip"] == control(r["seed"]))
        a, b = Image.open(still(c, 100)).convert("RGB"), Image.open(still(r, 100)).convert("RGB")
        half = (a.width // 2, a.height // 2)
        sheet = Image.new("RGB", (half[0] * 2, half[1] + 384))
        sheet.paste(a.resize(half, Image.LANCZOS), (0, 0))
        sheet.paste(b.resize(half, Image.LANCZOS), (half[0], 0))
        for im, key, at in ((a, c["key"], 0), (b, r["key"], half[0])):
            if key in w:
                x, y = w[key]["fur"]
                sheet.paste(im.crop((x, y, x + 128, y + 128)).resize((384, 384), Image.NEAREST), (at, half[1]))
        sheet.save(o)
        print(o, flush=True)


def table():
    m = {d["key"]: d for d in load("measures.jsonl")}
    b = {d["label"]: d for d in load("bg.jsonl")}
    print(EXPORT)
    print("attention: dense on every forward in every row; exact math; hedgehog slow-camera prompt (case 4)")
    head = (f"{'row':24} {'file':5} {'fwd':>3} {'seed':>4} {'tex_sigma':>9} {'tex_fine':>8} {'tex_ratio':>9} {'flat_sigma':>10} "
            f"{'shim':>6} {'shim_p90':>8} {'coarse':>6} {'cam_px':>6} {'static':>6} {'swim':>6} {'ratio_own':>9}")
    print(head)
    for r in rows():
        d = m.get(r["key"])
        if not d:
            continue
        f, s, mo = d["fine"], d["shimmer"], d["motion"]
        g = b.get(r["key"])
        if g and g.get("valid"):
            a = g["arm"]
            own = a.get("own", {})
            bgs = f"{own.get('cam_px', a['cam_px']):6.2f} {a['static_frac']:6.2f} {own.get('swim_mean', a['swim_mean']):6.3f} {g.get('ratio_own', float('nan')):9.2f}"
        elif r["clip"] == control(r["seed"]):
            g = next((x for x in b.values() if x.get("valid") and x["dense_clip"] == r["clip"]), None)
            bgs = f"{g['dense']['cam_px']:6.2f} {g['dense']['static_frac']:6.2f} {g['dense']['swim_mean']:6.3f} {'(dense)':>9}" if g else ""
        else:
            bgs = "(no valid background pair)" if g else ""
        print(f"{r['key']:24} {r['file']:5} {r['forwards']:3d} {r['seed']:4d} {f['tex_sigma']:9.2f} {f['tex_fine']:8.2f} "
              f"{f['tex_ratio']:9.3f} {f['flat_sigma']:10.2f} {s['shimmer']:6.3f} {s['shimmer_p90']:8.3f} {mo['coarse_median']:6.2f} {bgs}")
    t8 = [m[k]["fine"]["tex_ratio"] for k in m if m[k]["file"] == "turbo" and m[k]["forwards"] == 8]
    if len(t8) > 1:
        print(f"Turbo at 8 forwards, {len(t8)} clips: tex_ratio {min(t8):.3f} to {max(t8):.3f}, mean {st.mean(t8):.3f}, SD {st.stdev(t8):.3f}")


if __name__ == "__main__":
    step = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    {"measure": measure, "bg": bg, "pairs": pairs, "psnr": psnr, "stills": stills, "boxes": boxes, "fur": fur,
     "looks": looks}.get(step, lambda w: table())(which)
