#!/usr/bin/env python3
"""score1048l.py <stage>: export, measure and lay out the low-resolution row of task 1048 (rule: LOWRES-RULE.txt,
never rewritten) and, with T1048_ROW=r4, row 4 (forward counts). Run from tt-project:

  harness/bin/fasth3-cpu $PY -I t1048/score1048l.py export      lossless frames -> clips/<name>.mp4 and <name>-grain.mp4
  harness/bin/fasth3-cpu $PY -I t1048/score1048l.py stills      stills/place-<n>.png: frame 100 with a grid, to place windows
  harness/bin/fasth3-cpu $PY -I t1048/score1048l.py crops       stills/check-<n>.png: each placed window on frames 0, 100, 242
  harness/bin/fasth3-score --py t1048/score1048l.py measure [i/n]   the chat agent's bandnoise.py, finenoise.py and
                                                                shimmer.py, each run as it is, on every export and reference
  harness/bin/fasth3-cpu $PY -I t1048/score1048l.py sheets      its look.py at the fur window and the shelf edge; face stills
  harness/bin/fasth3-cpu $PY -I t1048/score1048l.py bgpairs     bg-pairs.txt for tt-project/t990/bgstab.py
  harness/bin/fasth3-cpu $PY -I t1048/score1048l.py notes       one `ttp note "result: ..."` per cell newly scored
  harness/bin/fasth3-cpu $PY -I t1048/score1048l.py page        LOWRES.txt (ROW4.txt) and index.html

Export (one for every compared row): from the lossless frames, Lanczos to 1344 wide where the render is smaller, x264
veryfast crf 17, no sharpen; `-grain` adds ffmpeg noise c0s=4:c0f=t after the scale. Chili's clips are Chili's files.
Windows (windows.json, written by hand from the stills before a clip's fur window is measured, never moved after):
{"<clip or ref:<file>>": {"fur": [x, y], "edge": [x, y], "face": [x, y]}}; a -grain export uses its clip's windows.
"""
import contextlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
import time

if not sys.flags.isolated:  # downloaded clips are read below: never with the caller's PYTHON* settings or folder on the path
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"  # the tools' ffmpeg decodes with one thread
ROW = os.environ.get("T1048_ROW", "lr")
SHA = "044720054576"
DATA = Path("/home/smarton/fasth3/data/t1048")
DEST = Path("/home/smarton/fasth3/private/fine-noise") / {"lr": "lowres-upscale", "r4": "row4-forwards"}[ROW]
LABELS = {"lr": ("turbo-lr", "mystic-lr"), "r4": ("turbo-r4",)}[ROW]
TOOLS = Path("/home/smarton/chat-run")
MODEL = {"turbo": "10Eros-Max v1.0 Turbo", "mystic": "Mystic 0.25"}
SIZES = ("896x512", "1024x576", "1056x608")
CTL = "1344x768"
FILTER = {CTL: None, "896x512": "scale=1344:768:flags=lanczos", "1024x576": "scale=1344:756:flags=lanczos",
          "1056x608": "scale=1344:774:flags=lanczos,crop=1344:768"}
OUT_SIZE = {CTL: "1344x768", "896x512": "1344x768", "1024x576": "1344x756", "1056x608": "1344x768 (1344x774 cropped)"}
GRAIN = "noise=c0s=4:c0f=t"
EXPORT = "export: x264 veryfast crf 17, no sharpen, from the lossless frames (Lanczos to 1344 wide where smaller); Chili's clips keep Chili's own encode"
CASE = {"4": "hedgehog", "1": "owl", "a": "alley"}
REFS = {("4", 42): "chili-slo-ex4-t2v-10s_42.mp4", ("4", 43): "chili-slo-ex4-t2v-10s_43.mp4", ("1", 42): "chili-slo-ex1-t2v-10s_42.mp4",
        ("1", 43): "chili-slo-ex1-t2v-10s_43.mp4", ("a", 6): "chili-cam-ex1-t2v-10s_6.mp4"}
EXTRA_REFS = ("h3-slo-ex4-t2v-10s_42.mp4",)
TARGET_S = 3.7
PST = "PST"


def now():
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    return time.strftime("%H:%M ") + PST + time.strftime(" %m-%d")


def rows(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def records():
    """The kept clips of this row's jobs that have their lossless frames: name -> the driver's record."""
    out = {}
    for label in LABELS:
        d = DATA / "out" / f"{SHA}-{label}"
        for r in rows(d / "results.jsonl"):
            n = r.get("name", "")
            if n.startswith("warm_") or r.get("error") or r.get("warm_up"):
                continue
            if (d / "frames" / f"{n}.yuv").exists() and (d / f"{n}.mp4").exists():
                out[n] = {**r, "dir": str(d)}
    return out


def clip_path(name, grain=False):
    return DEST / "clips" / f"{name}{'-grain' if grain else ''}.mp4"


def ref_path(file):
    return TOOLS / "ref" / file


def windows():
    p = Path(os.environ.get("T1048_WINDOWS") or DEST / "windows.json")  # T1048_WINDOWS: a draft file, for the check sheets only
    return json.loads(p.read_text()) if p.exists() else {}


def targets():
    """Every file to measure: key -> (path, the key its windows are filed under). Quick and deciding ones first."""
    recs, out = records(), {}
    refs = [REFS[k] for k in REFS if ROW == "lr" or k[0] == "4"] + list(EXTRA_REFS)
    for f in refs:
        out[f"ref:{f}"] = (ref_path(f), f"ref:{f}")
    pairs = [(n, g) for n in recs for g in ((False, True) if ROW == "lr" else (False,))]
    for n, grain in sorted(pairs, key=lambda p: (recs[p[0]]["case"] != "4", p[1], recs[p[0]]["size"] == CTL, p[0])):  # the rule's hedgehog clips first
        if clip_path(n, grain).exists():
            out[n + ("-grain" if grain else "")] = (clip_path(n, grain), n)
    only = os.environ.get("T1048_ONLY")
    return {k: v for k, v in out.items() if not only or k.startswith(only)}


def export():
    (DEST / "clips").mkdir(parents=True, exist_ok=True)
    (DEST / "refs").mkdir(exist_ok=True)
    for f in list(REFS.values()) + list(EXTRA_REFS):  # the page plays them from its own folder; Chili's files as they are
        if not (DEST / "refs" / f).exists() and ref_path(f).exists():
            (DEST / "refs" / f).write_bytes(ref_path(f).read_bytes())
    done = 0
    for n, r in records().items():
        for grain in ((False, True) if ROW == "lr" else (False,)):
            out = clip_path(n, grain)
            if out.exists():
                continue
            vf = ",".join(x for x in (FILTER[r["size"]], GRAIN if grain else None) if x)
            tmp = out.with_suffix(".tmp.mp4")
            cmd = ["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", r["size"], "-r", "24",
                   "-i", f"{r['dir']}/frames/{n}.yuv", "-i", f"{r['dir']}/{n}.mp4", "-map", "0:v", "-map", "1:a?"]
            cmd += (["-vf", vf] if vf else []) + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                                                   "-threads", "4", "-c:a", "copy", "-movflags", "+faststart", str(tmp)]
            subprocess.run(cmd, check=True)
            tmp.rename(out)
            with (DEST / "exports.jsonl").open("a") as f:
                f.write(json.dumps({"file": out.name, "from": f"{r['dir']}/frames/{n}.yuv", "frames_sha256": r.get("frames_sha256"),
                                    "size": r["size"], "filter": vf or "none", "at": now()}) + "\n")
            done += 1
            print("exported", out.name, vf or "no filter", now(), flush=True)
    print(f"export: {done} new files", flush=True)


def grab(path, idx):
    """RGB frames idx of a clip."""
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select={sel}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _label(im, text, xy=(4, 2), size=None):
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    d.rectangle([xy[0] - 3, xy[1] - 1, xy[0] + 7 * len(text) + 3, xy[1] + 12], fill=(0, 0, 0))
    d.text(xy, text, fill=(255, 255, 0))


def stills(names):
    """Frame 100 of each clip or reference that lacks a window, half size, with a grid in full-size pixels."""
    from PIL import Image, ImageDraw
    (DEST / "stills").mkdir(parents=True, exist_ok=True)
    win, tg = windows(), targets()
    todo = [k for k, (p, wk) in tg.items() if k == wk and (k in names if names else not win.get(k))]
    tiles = []
    for k in todo:
        f = grab(tg[k][0], [242 if "-ca-" in k or "cam-ex1" in k else 100])[0]
        im = Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        for x in range(0, f.shape[1], 128):
            d.line([x // 2, 0, x // 2, im.height], fill=(255, 255, 0) if x % 256 == 0 else (120, 120, 0))
            d.text((x // 2 + 2, 14), str(x), fill=(255, 255, 0))
        for y in range(0, f.shape[0], 128):
            d.line([0, y // 2, im.width, y // 2], fill=(255, 255, 0) if y % 256 == 0 else (120, 120, 0))
            d.text((2, y // 2 + 2), str(y), fill=(255, 255, 0))
        _label(im, k)
        canvas = Image.new("RGB", (672, 388))
        canvas.paste(im, (0, 0))
        tiles.append(canvas)
    stamp = time.strftime("%H%M%S")
    for i in range(0, len(tiles), 6):
        part = tiles[i:i + 6]
        sheet = Image.new("RGB", (1344, 388 * ((len(part) + 1) // 2)))
        for j, t in enumerate(part):
            sheet.paste(t, (672 * (j % 2), 388 * (j // 2)))
        out = DEST / "stills" / f"place-{stamp}-{i // 6}.png"
        sheet.save(out)
        print(out, [k for k in todo[i:i + 6]], flush=True)


def crops(names):
    """Each placed window on frames 0, 100 and 242: the frame with its box (quarter size) and the window itself (1.5x)."""
    from PIL import Image, ImageDraw
    win, tg = windows(), targets()
    todo = [k for k in tg if k == tg[k][1] and win.get(k) and (not names or k in names)]
    rws = []
    for k in todo:
        fr = grab(tg[k][0], [0, 100, 242])
        row = Image.new("RGB", (3 * 336 + 3 * 196 * len([w for w in ("fur", "edge") if w in win[k]]) + 0, 196))
        for i, f in enumerate(fr):
            im = Image.fromarray(f).resize((336, f.shape[0] * 336 // f.shape[1]), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            for w, col in (("fur", (255, 255, 0)), ("edge", (0, 255, 255))):
                if w in win[k]:
                    x, y = win[k][w]
                    d.rectangle([x // 4, y // 4, (x + 128) // 4, (y + 128) // 4], outline=col)
            row.paste(im, (336 * i, 0))
        x0 = 3 * 336
        for w in ("fur", "edge"):
            if w in win[k]:
                x, y = win[k][w]
                for i, f in enumerate(fr):
                    row.paste(Image.fromarray(f[y:y + 128, x:x + 128]).resize((192, 192), Image.LANCZOS), (x0 + 196 * i, 0))
                x0 += 3 * 196
        _label(row, f"{k} {win[k]}")
        rws.append(row)
    stamp = time.strftime("%H%M%S")
    for i in range(0, len(rws), 6):
        part = rws[i:i + 6]
        sheet = Image.new("RGB", (max(r.width for r in part), 196 * len(part)))
        for j, r in enumerate(part):
            sheet.paste(r, (0, 196 * j))
        out = DEST / "stills" / f"check-{stamp}-{i // 6}.png"
        sheet.save(out)
        print(out, todo[i:i + 6], flush=True)


def run_tool(name, *args):
    """The chat agent's script, run as it is with its own command line, in this process; the JSON lines it prints."""
    argv, out = sys.argv, io.StringIO()
    sys.argv = [str(TOOLS / name), *map(str, args)]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(TOOLS / name), run_name="__main__")
    finally:
        sys.argv = argv
    return [json.loads(x) for x in out.getvalue().splitlines() if x.startswith("{")]


def _bands(rec):
    return {b: [float(v) for v in re.split("[/=]", rec[b])[:2]] for b in ("b1", "b2", "b3", "b4")}


def measured():
    out = {}
    for r in rows(DEST / "measures.jsonl"):
        out[(r["key"], r["kind"])] = r
    return out


def measure(shard):
    i, n = (int(x) for x in shard.split("/")) if shard else (0, 1)
    tg, left = targets(), int(os.environ.get("T1048_MAX", "100000"))  # T1048_MAX files a call: a place is held for minutes, not an hour
    for j, (key, (path, wkey)) in enumerate(tg.items()):
        if j % n != i:
            continue
        have, win = measured(), windows()
        w = win.get(wkey, {}).get("fur")
        jobs = []
        if w and (key, "fur") not in have:
            jobs.append("fur")
        if (key, "whole") not in have:
            jobs.append("whole")
        if jobs and left <= 0:
            sys.exit(3)  # more to measure: the caller starts the next call
        left -= bool(jobs)
        for kind in jobs:
            t0 = time.time()
            if kind == "fur":
                spec = f"{path}@{w[0]}:{w[1]}:128:128"
                rec = {"key": key, "kind": "fur", "win": w, "band": _bands(run_tool("bandnoise.py", spec)[0])}
            else:
                rec = {"key": key, "kind": "whole", "band": _bands(run_tool("bandnoise.py", path)[0]),
                       "fine": run_tool("finenoise.py", path)[0], "shimmer": run_tool("shimmer.py", path)[0]}
            rec.update(file=str(path), at=now(), took_s=round(time.time() - t0, 1))
            with (DEST / "measures.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print("measured", key, kind, rec["band"]["b1"], rec.get("fine", {}).get("tex_ratio"), rec.get("shimmer", {}).get("shimmer_p90"),
                  rec["took_s"], now(), flush=True)


# ---- cells and the rule ----

def parse(name):
    m = re.match(r"(turbo|mystic)-(exact-)?(\d+)f-(\d+x\d+)-dense-c(\w+)-s(\d+)(-grain)?$", name)
    return {"file": m.group(1), "exact": bool(m.group(2)), "forwards": int(m.group(3)), "size": m.group(4), "case": m.group(5),
            "seed": int(m.group(6)), "grain": bool(m.group(7))}


def name_of(file, forwards, size, case, seed, grain=False, exact=False):
    return f"{file}-{'exact-' if exact else ''}{forwards}f-{size}-dense-c{case}-s{seed}{'-grain' if grain else ''}"


def figs(have, key):
    """One file's figures: fur and whole-frame pixel-band flicker / amount, b2 amount, tex_ratio, shimmer worst tenth."""
    f, w = have.get((key, "fur")), have.get((key, "whole"))
    out = {}
    if f:
        out.update(fur_f=f["band"]["b1"][0], fur_a=f["band"]["b1"][1], fur_b2a=f["band"]["b2"][1])
    if w:
        out.update(whole_f=w["band"]["b1"][0], whole_a=w["band"]["b1"][1], tex_ratio=w["fine"]["tex_ratio"], tex_sigma=w["fine"]["tex_sigma"],
                   tex_fine=w["fine"]["tex_fine"], shimmer_p90=w["shimmer"]["shimmer_p90"], shimmer=w["shimmer"]["shimmer"])
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def timing(recs, file, forwards, size, exact=False):
    """Device seconds of a cell from the driver's records: steady forward, whole clip and its parts (medians over the clips)."""
    rs = [r for n, r in recs.items() if (parse(n)["file"], parse(n)["forwards"], parse(n)["size"], parse(n)["exact"]) == (file, forwards, size, exact)]
    if not rs:
        return None
    med = lambda xs: float(np.median(xs))
    t = {"n": len(rs), "forward_s": med([np.median(r["step_s"][1:]) for r in rs]), "first_s": med([r["step_s"][0] for r in rs]),
         "clip_s": med([r["render_s"] for r in rs])}
    for k in ("encoder", "denoising", "audio", "vae"):
        t[k] = med([r["sections_s"].get(k, 0.0) for r in rs])
    t["first_extra"] = t["first_s"] - t["forward_s"]
    t["denoise_other"] = t["denoising"] - forwards * t["forward_s"] - t["first_extra"]
    t["residue"] = t["clip_s"] - t["encoder"] - t["denoising"] - t["audio"] - t["vae"]
    return t


def cells():
    """Every cell (model, forwards, size, export) with its hedgehog figures beside the control and Chili, and the rule's verdict."""
    have, recs, out = measured(), records(), []
    chili = {s: figs(have, f"ref:{REFS[('4', s)]}") for s in (42, 43)}
    combos = sorted({(parse(n)["file"], parse(n)["forwards"], parse(n)["size"]) for n in recs}, key=lambda c: (c[0] != "turbo", -c[1], c[2] == CTL, c[2]))
    for file, fw, size in combos:
        for grain in (False, True):
            c = {"file": file, "forwards": fw, "size": size, "grain": grain, "clips": {}, "ctl": {}, "chili": chili}
            for case, seed in REFS:
                c["clips"][(case, seed)] = figs(have, name_of(file, fw, size, case, seed, grain))
                c["ctl"][(case, seed)] = figs(have, name_of(file, fw, CTL, case, seed, grain))
            hh = [c["clips"][("4", s)] for s in (42, 43)]
            c["complete"] = all("fur_f" in h and "whole_f" in h for h in hh)
            c["timing"] = timing(recs, file, fw, size)
            c["ctl_timing"] = timing(recs, file, fw, CTL)
            if c["complete"] and all("fur_f" in chili[s] for s in (42, 43)):
                c["reaches"] = all(c["clips"][("4", s)]["fur_f"] <= chili[s]["fur_f"] and c["clips"][("4", s)]["fur_a"] <= 1.05 * chili[s]["fur_a"] for s in (42, 43))
                cc = [c["ctl"][("4", s)] for s in (42, 43)]
                if size != CTL and all("fur_f" in x for x in cc):
                    c["closes"] = {}
                    for k in ("fur_f", "fur_a"):
                        ctl, own, ch = mean([x[k] for x in cc]), mean([h[k] for h in hh]), mean([chili[s][k] for s in (42, 43)])
                        c["closes"][k] = (ctl - own) / (ctl - ch) if ctl > ch else None
                    half = all(v is not None and v >= 0.5 for v in c["closes"].values())
                    c["verdict"] = "yes" if c["reaches"] else "partly" if half else "no"
                elif c["reaches"]:
                    c["verdict"] = "yes"
            out.append(c)
    return out


def f2(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def cell_label(c):
    up = "" if c["size"] == CTL else f", upscaled to {OUT_SIZE[c['size']]}"
    return f"{MODEL[c['file']]}, {c['forwards']} forwards, dense, {c['size']}{up}, {'light grain' if c['grain'] else 'no grain'}"


def hmean(clips, k):
    return mean([(clips.get(("4", s)) or clips.get(s) or {}).get(k) for s in (42, 43)])  # chili is keyed by the seed alone


def cell_line(c):
    t, tc = c["timing"], c["ctl_timing"]
    h = lambda src, k, nd=2: f2(hmean(src, k), nd)
    s = (f"{cell_label(c)}: bandnoise fur {h(c['clips'], 'fur_f')} / {h(c['clips'], 'fur_a')} (seed 42 {f2(c['clips'][('4', 42)].get('fur_f'))} / "
         f"{f2(c['clips'][('4', 42)].get('fur_a'))}, seed 43 {f2(c['clips'][('4', 43)].get('fur_f'))} / {f2(c['clips'][('4', 43)].get('fur_a'))}), "
         f"whole frame {h(c['clips'], 'whole_f')} / {h(c['clips'], 'whole_a')}, tex_ratio {h(c['clips'], 'tex_ratio', 3)}, shimmer worst tenth {h(c['clips'], 'shimmer_p90', 3)}")
    if t:
        s += f", device {f2(t['forward_s'])} s per forward and {f2(t['clip_s'], 1)} s a clip"
    s += (f". Chili: fur {h(c['chili'], 'fur_f')} / {h(c['chili'], 'fur_a')}, whole frame {h(c['chili'], 'whole_f')} / {h(c['chili'], 'whole_a')}, "
          f"tex_ratio {h(c['chili'], 'tex_ratio', 3)}, shimmer {h(c['chili'], 'shimmer_p90', 3)}")
    if c["size"] != CTL:
        s += (f". 1344x768 control (same model, forwards, seeds, export): fur {h(c['ctl'], 'fur_f')} / {h(c['ctl'], 'fur_a')}, whole frame "
              f"{h(c['ctl'], 'whole_f')} / {h(c['ctl'], 'whole_a')}, tex_ratio {h(c['ctl'], 'tex_ratio', 3)}, shimmer {h(c['ctl'], 'shimmer_p90', 3)}"
              + (f", {f2(tc['forward_s'])} s per forward and {f2(tc['clip_s'], 1)} s a clip" if tc else ""))
    if c.get("closes"):
        pc = lambda v: "-" if v is None else f"{100 * v:.0f}%"
        s += f". Rule: {c['verdict']} (closes {pc(c['closes']['fur_f'])} of the flicker gap and {pc(c['closes']['fur_a'])} of the amount gap to Chili)"
    elif "reaches" in c:
        s += f". Reaches Chili by the rule: {'yes' if c['reaches'] else 'no'}"
    s += f". Figures are flicker / amount of the pixel-size band, mean of the two hedgehog seeds. [{EXPORT}]"
    return s


def notes():
    p = DEST / "noted.json"
    done = json.loads(p.read_text()) if p.exists() else {}
    for c in cells():
        key = f"{c['file']}-{c['forwards']}f-{c['size']}-{'grain' if c['grain'] else 'plain'}"
        if not c["complete"] or key in done or (c["size"] != CTL and "verdict" not in c):
            continue
        n42 = name_of(c["file"], c["forwards"], c["size"], "4", 42, c["grain"])
        sheet = DEST / "sheets" / f"fur-{c['file']}-{c['forwards']}f-c4-s42.png"
        text = ("result: ABSENT " if c.get("reaches") else "result: ") + cell_line(c) + f" Sheet {sheet}, clip {clip_path(n42)}"
        text = text.replace("-grain-grain", "-grain")
        r = subprocess.run(["ttp", "note", text], capture_output=True, text=True)
        print("note", key, r.returncode, (r.stdout + r.stderr).strip()[-200:], flush=True)
        if r.returncode == 0:
            done[key] = {"at": now(), "text": text}
            p.write_text(json.dumps(done, indent=1))


def sheets():
    """look.py rows per model, forward count and clip: Chili, the 1344x768 control, each size, each with and without grain."""
    (DEST / "sheets").mkdir(parents=True, exist_ok=True)
    win, recs = windows(), records()
    combos = sorted({(parse(n)["file"], parse(n)["forwards"]) for n in recs})
    for file, fw in combos:
        for (case, seed), ref in REFS.items():
            for wname in ("fur", "edge"):
                specs, off = [], 16 if wname == "fur" else 0  # fur: the middle 96 of the 128 window; edge: look.py's own 96 crop
                rk = f"ref:{ref}"
                if win.get(rk, {}).get(wname):
                    x, y = win[rk][wname]
                    specs.append(f"Chili={ref_path(ref)}:{x + off}:{y + off}")
                for size in (CTL,) + SIZES:
                    n = name_of(file, fw, size, case, seed)
                    if win.get(n, {}).get(wname) and clip_path(n).exists():
                        x, y = win[n][wname]
                        for grain in (False, True):
                            if clip_path(n, grain).exists():
                                specs.append(f"{size}{' grain' if grain else ''}={clip_path(n, grain)}:{x + off}:{y + off}")
                out = DEST / "sheets" / f"{wname}-{file}-{fw}f-c{case}-s{seed}.png"
                mark = out.with_suffix(".rows")
                if len(specs) > 1 and (not out.exists() or mark.read_text() != "\n".join(specs)):
                    run_tool("look.py", out, *specs)
                    mark.write_text("\n".join(specs))
                    print(out, len(specs), "rows", flush=True)


def face():
    """Seed 6, the rule's stills: frames 130, 170, 210, 242 of the no-grain export, a 320x280 crop on the face, 2x."""
    from PIL import Image
    win, recs = windows(), records()
    for file, fw in sorted({(parse(n)["file"], parse(n)["forwards"]) for n in recs}):
        rws = []
        entries = [("Chili", f"ref:{REFS[('a', 6)]}", ref_path(REFS[("a", 6)]))]
        entries += [(size, name_of(file, fw, size, "a", 6), clip_path(name_of(file, fw, size, "a", 6))) for size in (CTL,) + SIZES]
        for label, key, path in entries:
            if not win.get(key, {}).get("face") or not Path(path).exists():
                continue
            x, y = win[key]["face"]
            fr = grab(path, [130, 170, 210, 242])
            row = Image.new("RGB", (4 * 644, 560))
            for i, f in enumerate(fr):
                row.paste(Image.fromarray(f[y:y + 280, x:x + 320]).resize((640, 560), Image.LANCZOS), (644 * i, 0))
            _label(row, f"{label} frames 130, 170, 210, 242")
            rws.append(row)
        if len(rws) > 1:
            sheet = Image.new("RGB", (4 * 644, 564 * len(rws)))
            for j, r in enumerate(rws):
                sheet.paste(r, (0, 564 * j))
            out = DEST / "sheets" / f"face-{file}-{fw}f-s6.png"
            sheet.save(out)
            sheet.resize((sheet.width // 2, sheet.height // 2), Image.LANCZOS).save(DEST / "sheets" / f"face-{file}-{fw}f-s6-small.png")
            print(out, len(rws), "rows", flush=True)


def facezoom():
    """The face itself at frames 210 and 242: a 140x140 crop on the face centre ('facec' in windows.json), 2.2x; one sheet a model."""
    from PIL import Image
    win, recs = windows(), records()
    for file in sorted({parse(n)["file"] for n in recs}):
        rws = []
        for fw in sorted({parse(n)["forwards"] for n in recs if parse(n)["file"] == file}):
            entries = [("Chili", f"ref:{REFS[('a', 6)]}", ref_path(REFS[("a", 6)]))]
            entries += [(f"{size} {fw}f", name_of(file, fw, size, "a", 6), clip_path(name_of(file, fw, size, "a", 6))) for size in (CTL,) + SIZES]
            for fr in ("210", "242"):
                row = Image.new("RGB", (len(entries) * 312, 308))
                for i, (label, key, path) in enumerate(entries):
                    c = win.get(key, {}).get("facec", {}).get(fr)
                    if not c or not Path(path).exists():
                        continue
                    f = grab(path, [int(fr)])[0]
                    x, y = max(0, min(f.shape[1] - 140, c[0] - 70)), max(0, min(f.shape[0] - 140, c[1] - 70))
                    t = Image.fromarray(f[y:y + 140, x:x + 140]).resize((308, 308), Image.LANCZOS)
                    _label(t, f"{label} frame {fr}")
                    row.paste(t, (312 * i, 0))
                rws.append(row)
        sheet = Image.new("RGB", (rws[0].width, 312 * len(rws)))
        for j, r in enumerate(rws):
            sheet.paste(r, (0, 312 * j))
        out = DEST / "sheets" / f"facezoom-{file}-s6.png"
        sheet.save(out)
        print(out, len(rws), "rows", flush=True)


def bgpairs():
    recs, lines = records(), []
    for n in recs:
        p = parse(n)
        ctl = name_of(p["file"], p["forwards"], CTL, p["case"], p["seed"])
        if p["size"] != CTL and clip_path(ctl).exists() and clip_path(n).exists():
            lines.append(f"{n} {clip_path(ctl)} {clip_path(n)}")
    (DEST / "bg").mkdir(parents=True, exist_ok=True)
    (DEST / "bg-pairs.txt").write_text("\n".join(lines) + "\n")
    print(f"bg-pairs.txt: {len(lines)} pairs", flush=True)


# ---- the page ----

def table(cs, key_rows):
    L = []
    for c in cs:
        L.append(cell_label(c) + ":")
        for (case, seed) in key_rows:
            a, k, ch = c["clips"][(case, seed)], c["ctl"][(case, seed)], figs(measured(), f"ref:{REFS[(case, seed)]}")
            if not a:
                continue
            L.append(f"  {CASE[case]} seed {seed}: fur {f2(a.get('fur_f'))} / {f2(a.get('fur_a'))} (strand band amount {f2(a.get('fur_b2a'))}), whole frame "
                     f"{f2(a.get('whole_f'))} / {f2(a.get('whole_a'))}, tex_ratio {f2(a.get('tex_ratio'), 3)}, shimmer worst tenth {f2(a.get('shimmer_p90'), 3)}"
                     f" | Chili fur {f2(ch.get('fur_f'))} / {f2(ch.get('fur_a'))} (strand {f2(ch.get('fur_b2a'))}), whole {f2(ch.get('whole_f'))} / {f2(ch.get('whole_a'))}, "
                     f"tex_ratio {f2(ch.get('tex_ratio'), 3)}, shimmer {f2(ch.get('shimmer_p90'), 3)}")
        if c.get("closes"):
            pc = lambda v: "-" if v is None else f"{100 * v:.0f}%"
            L.append(f"  rule (hedgehog, both seeds): {c['verdict']}: closes {pc(c['closes']['fur_f'])} of the flicker gap and {pc(c['closes']['fur_a'])} of the amount gap from the control to Chili")
        elif "reaches" in c:
            L.append(f"  reaches Chili by the rule: {'yes' if c['reaches'] else 'no'}")
    return L


def time_lines(cs):
    L, seen = [], set()
    for c in cs:
        k, t = (c["file"], c["forwards"], c["size"]), c["timing"]
        if k in seen or not t:
            continue
        seen.add(k)
        fw = c["forwards"]
        L.append(f"  {MODEL[c['file']]}, {fw} forwards, {c['size']}: {f2(t['forward_s'])} s per forward, clip {f2(t['clip_s'], 2)} s = {fw} x {f2(t['forward_s'], 3)} "
                 f"+ first-forward extra {f2(t['first_extra'], 2)} + other denoise {f2(t['denoise_other'], 2)} + encoder {f2(t['encoder'], 2)} + audio {f2(t['audio'], 2)} "
                 f"+ VAE decode {f2(t['vae'], 2)} + residue {f2(t['residue'], 2)} (medians of {t['n']} clips); against the {TARGET_S} s target: {f2(t['clip_s'] - TARGET_S, 1)} s over")
    return L


def page():
    cs = cells()
    extra = lambda f: (DEST / f).read_text().rstrip() if (DEST / f).exists() else None
    L = [f"Low-resolution render plus pixel upscale, against Chili and the 1344x768 control. Written {now()}.",
         "Question: does a single pass at the card's size plus a pixel upscale remove the fine noise the user sees?", ""]
    if extra("conclusion.txt"):
        L += [extra("conclusion.txt"), ""]
    L += [EXPORT + ".", "attention: every row of ours is dense (H3_SOL_DENSE_JOB=1 for the request), Euler, the tree's default math, no refine, MINIMAX_H3_LOWRES_STEPS=0.",
          "step cache: off for every row (MINIMAX_H3_STEP_CACHE unset; the tree has no step-cache entry for 10 s clips of either model, every forward runs).",
          "measure: the chat agent's bandnoise.py, pixel-size band b1, flicker / amount (gray levels), in a 128x128 fur or feather window and on the whole frame;",
          "         finenoise.py tex_ratio; shimmer.py worst tenth. Windows: windows.json, placed before a clip was measured. Rule: LOWRES-RULE.txt (copy here).",
          "sizes: 896x512 -> 1344x768; 1024x576 -> 1344x756 (16:9, the rule names no crop for it); 1056x608 -> 1344x774, cropped to 1344x768.", ""]
    for file in MODEL:
        mine = [c for c in cs if c["file"] == file and any(c["clips"].values())]
        if not mine:
            continue
        L += [f"== {MODEL[file]} =="]
        L += table(mine, list(REFS))
        L += ["device seconds (the driver's records; reconcile: forwards x steady forward + parts = clip):"] + time_lines(mine) + [""]
    for f in ("face.txt", "bg.txt", "notrun.txt"):
        if extra(f):
            L += [extra(f), ""]
    (DEST / "LOWRES.txt").write_text("\n".join(L) + "\n")
    # index.html: every clip plays on its own
    H = ["<!doctype html><meta charset='utf-8'><title>Low-resolution render plus upscale</title>",
         "<style>body{font:15px/1.45 sans-serif;margin:24px;max-width:1900px}video{max-width:100%}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}"
         ".ref{background:#eef}.base{background:#ffe}pre{white-space:pre-wrap;background:#f6f6f6;padding:10px}figure{margin:0;padding:4px}figcaption{font-size:13px}img{max-width:100%}</style>",
         "<h1>Low-resolution render plus pixel upscale</h1>", "<pre>" + "\n".join(L).replace("&", "&amp;").replace("<", "&lt;") + "</pre>"]
    vid = lambda src, cap, cls="": f"<figure class='{cls}'><video controls loop muted preload='none' width='100%' src='{src}'></video><figcaption>{cap}</figcaption></figure>"
    recs = records()
    for file, fw in sorted({(parse(n)["file"], parse(n)["forwards"]) for n in recs}, key=lambda c: (c[0] != "turbo", -c[1])):
        for (case, seed), ref in REFS.items():
            items = [vid(f"refs/{ref}", "Chili (its own file)", "ref")]
            for size in (CTL,) + SIZES:
                for grain in (False, True):
                    n = name_of(file, fw, size, case, seed)
                    if clip_path(n, grain).exists():
                        cap = f"{size}{'' if size == CTL else ' upscaled'}{', light grain' if grain else ''}"
                        items.append(vid(f"clips/{clip_path(n, grain).name}", cap, "base" if size == CTL else ""))
            if len(items) > 1:
                H.append(f"<h2>{MODEL[file]}, {fw} forwards, dense: {CASE[case]}, seed {seed}</h2><div class='grid'>" + "".join(items) + "</div>")
                for w in ("fur", "edge", "face"):
                    s = f"sheets/{w}-{file}-{fw}f-c{case}-s{seed}.png" if w != "face" else f"sheets/face-{file}-{fw}f-s6.png"
                    if (DEST / s).exists() and (w != "face" or case == "a"):
                        H.append(f"<p>{w} sheet (rows top to bottom as in the sheet's labels):<br><img src='{s}'></p>")
    (DEST / "index.html").write_text("\n".join(H) + "\n")
    print("page:", DEST / "LOWRES.txt", DEST / "index.html", flush=True)


if __name__ == "__main__":
    stage, args = sys.argv[1], sys.argv[2:]
    DEST.mkdir(parents=True, exist_ok=True)
    {"export": export, "stills": lambda: stills(args), "crops": lambda: crops(args), "measure": lambda: measure(args[0] if args else None),
     "sheets": sheets, "face": face, "facezoom": facezoom, "bgpairs": bgpairs, "notes": notes, "page": page,
     "cells": lambda: [print(cell_line(c)) for c in cells() if c["complete"]]}[stage]()
