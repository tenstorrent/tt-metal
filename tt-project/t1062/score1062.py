#!/usr/bin/env python3
"""t1062 scorer: the recipe-audit arms of drive_t1062.py (blx04 job label turbo-ra) beside their in-job control.
  harness/bin/fasth3-cpu $PY -I t1062/score1062.py export              the lossless export of every kept clip
  harness/bin/fasth3-score --py t1062/score1062.py measure ARM[,ARM]   bandnoise.py and finenoise.py (the chat agent's
                                                                       tools, read only, run as they are)
  harness/bin/fasth3-cpu $PY -I t1062/score1062.py note ARM            prints `ROWS: <the result note's text>`
  harness/bin/fasth3-cpu $PY -I t1062/score1062.py sheets|page        look.py sheets; index.html and TABLE.txt
export: x264 qp 0 (lossless) of the driver's raw yuv420p frames, no sharpen, no scaling: the one export every measure
of ours reads. Chili's clips are Chili's own files. The playable clips are the driver's own mp4 (the /v1 export: x264
ultrafast crf 20, no sharpen), never measured here.
Rule: RULE.txt (written before any clip existed). Windows: the control's fur windows of task 1048's row 4.
Writes only under /home/smarton/fasth3/private/fine-noise/recipe-audit and /home/smarton/fasth3/data/t1062."""
import contextlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
import time

if not sys.flags.isolated:  # other people's clips are read below: never with the caller's PYTHON* settings on the path
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"  # the tools' ffmpeg decodes with one thread
OUT = Path("/home/smarton/fasth3/data/t1062/out/044720054576-turbo-ra")
EXP = Path("/home/smarton/fasth3/data/t1062/exports")
DEST = Path("/home/smarton/fasth3/private/fine-noise/recipe-audit")
TOOLS = Path("/home/smarton/chat-run")
ROW4 = Path("/home/smarton/fasth3/data/t1048/out/044720054576-turbo-r4/results.jsonl")
SEEDS = (42, 43)
WIN = {42: (330, 510), 43: (300, 492)}  # the control's fur windows (task 1048 row 4), 128x128
CHILI = {42: ("chili-slo-ex4-t2v-10s_42.mp4", (300, 480)), 43: ("chili-slo-ex4-t2v-10s_43.mp4", (268, 512))}
# earlier rows, each at the export its own table names (quoted, not measured again)
REF = {"Chili (Chili's own file)": {42: "T 0.447, fur 2.13 / 3.27, whole 1.90 / 3.47", 43: "fur 2.00 / 3.03, whole 2.04 / 3.63"},
       "HyperFlow 8 forwards dense exact (task 1059, lossless)": {42: "T 0.267, fur 2.88 / 5.81, whole 1.73 / 4.17",
                                                                 43: "T 0.104, fur 2.85 / 6.05, whole 1.64 / 4.71"}}
ARM = {"ctl": "control (formula RoPE, Euler, our sigma list)", "ropefile": "RoPE frequencies from the model file",
       "hfsig": "10Eros-Max under HyperFlow's sigma list"}
EXPORT = "export: x264 qp 0 (lossless) of the raw frames, no sharpen; Chili's row is Chili's own file"
MODE = "10Eros-Max Turbo, 8 forwards, all 8 dense (DDDDDDDD), exact math, Euler, 1344x768, 10 s, hedgehog"


def now():
    return time.strftime("%H:%M PST", time.gmtime(time.time() - 8 * 3600))


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def records():
    return {r["arm"] + f"-s{r['seed']}": r for r in rows(OUT / "results.jsonl") if not r.get("warm_up") and not r.get("error")}


def export():
    EXP.mkdir(parents=True, exist_ok=True)
    for key, r in records().items():
        out = EXP / f"{r['name']}.mp4"
        if out.exists():
            continue
        tmp = out.with_suffix(".tmp.mp4")
        subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1344x768", "-r", "24",
                        "-i", str(OUT / "frames" / f"{r['name']}.yuv"), "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
                        "-pix_fmt", "yuv420p", "-threads", "4", "-an", str(tmp)], check=True)
        tmp.rename(out)
        print("exported", out, now(), flush=True)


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


def _b1(rec):
    return [float(v) for v in re.split("[/=]", rec["b1"])[:2]]


def measured():
    return {(r["key"], r["kind"]): r for r in rows(DEST / "measures.jsonl")}


def psnr(a, b):
    """PSNR of the luma of two raw frame files: mean over frames and the lowest frame (first pass only)."""
    n = 1344 * 1152
    x = np.memmap(a, np.uint8, "r").reshape(-1, n)[:, : 1344 * 768]
    y = np.memmap(b, np.uint8, "r").reshape(-1, n)[:, : 1344 * 768]
    out = []
    for i in range(len(x)):
        mse = float(np.mean((x[i].astype(np.float32) - y[i].astype(np.float32)) ** 2))
        out.append(99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse))
    return round(float(np.mean(out)), 2), round(float(np.min(out)), 2)


def measure(arms):
    recs = records()
    for key in [f"{a}-s{s}" for a in arms for s in SEEDS]:
        if key not in recs:
            print("no clip for", key, flush=True)
            continue
        r, have = recs[key], measured()
        path, w = EXP / f"{r['name']}.mp4", WIN[r["seed"]]
        for kind in ("fur", "whole", "psnr"):
            if (key, kind) in have or (kind == "psnr" and (r["arm"] == "ctl" or f"ctl-s{r['seed']}" not in recs)):
                continue
            t0 = time.time()
            if kind == "fur":
                rec = {"win": w, "b1": _b1(run_tool("bandnoise.py", f"{path}@{w[0]}:{w[1]}:128:128")[0])}
            elif kind == "whole":
                rec = {"b1": _b1(run_tool("bandnoise.py", path)[0]), "tex_ratio": run_tool("finenoise.py", path)[0].get("tex_ratio")}
            else:
                c = recs[f"ctl-s{r['seed']}"]
                rec = {"psnr": psnr(OUT / "frames" / f"{r['name']}.yuv", OUT / "frames" / f"{c['name']}.yuv")}
            rec.update(key=key, kind=kind, file=str(path), at=now(), took_s=round(time.time() - t0, 1))
            with (DEST / "measures.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print("measured", key, kind, rec.get("b1"), rec.get("tex_ratio"), rec.get("psnr"), rec["took_s"], now(), flush=True)


def klass(f):
    return "absent" if f <= 2.13 else "weaker" if f < 2.875 else "same"


def cell(have, key):
    f, w = have.get((key, "fur")), have.get((key, "whole"))
    if not f or not w:
        return None
    return {"T": w["tex_ratio"], "fur": f["b1"], "whole": w["b1"], "psnr": (have.get((key, "psnr")) or {}).get("psnr")}


def text(c):
    s = f"T {c['T']:.3f}, fur {c['fur'][0]:.2f} / {c['fur'][1]:.2f}, whole {c['whole'][0]:.2f} / {c['whole'][1]:.2f}"
    return s + (f", PSNR to control {c['psnr'][0]} / {c['psnr'][1]} dB (mean / lowest frame)" if c.get("psnr") else "")


def verdict(have, arm):
    a = [cell(have, f"{arm}-s{s}") for s in SEEDS]
    c = [cell(have, f"ctl-s{s}") for s in SEEDS]
    if None in a:
        return None, a, c
    order = ("absent", "weaker", "same")
    k = max((klass(x["fur"][0]) for x in a), key=order.index)
    better = None
    if None not in c:
        spread = abs(c[0]["fur"][0] - c[1]["fur"][0])
        better = all(ci["fur"][0] - ai["fur"][0] > spread for ai, ci in zip(a, c))
    return (k, better), a, c


def note(arm):
    have, recs = measured(), records()
    v, a, c = verdict(have, arm)
    if v is None:
        print(f"ROWS: {arm}: clips missing ({[k for k in recs]} on disk): no row")
        return
    row4 = {r["seed"]: r.get("frames_sha256") for r in rows(ROW4) if "8f-" in r["name"] and not r.get("warm_up")}
    same = [recs.get(f"ctl-s{s}", {}).get("frames_sha256") == row4.get(s) for s in SEEDS]
    noise = [recs[f"{arm}-s{s}"]["noise_sha256"]["video"] for s in SEEDS]
    s = f"{arm} ({ARM[arm]}; {MODE}; {EXPORT}; T = tex_ratio, F / A = flicker / amount of the 1-3 px band, fur = the control's 128x128 fur window): "
    for i, seed in enumerate(SEEDS):
        s += f"seed {seed}: {text(a[i])}; control {text(c[i]) if c[i] else 'not on disk'}; "
        s += "; ".join(f"{k}: {v2[seed]}" for k, v2 in REF.items()) + ". "
    s += f"Class by RULE.txt on fur F: {v[0]} (absent at or below 2.13, weaker under 2.875, same from there; the worse seed counts)"
    s += {True: "; lower than the control on both seeds by more than the control's seed-to-seed spread.",
          False: "; not better than the control (the difference is inside the control's seed-to-seed spread or the wrong way).",
          None: "."}[v[1]]
    s += f" Same start noise as the control (video sha256 {noise[0]}, {noise[1]}); the in-job control's frames "
    s += "are bit for bit task 1048's row 4 control." if all(same) else f"match task 1048's row 4 control bit for bit: {same}."
    if arm == "ropefile":
        d = recs[f"{arm}-s42"].get("rope_max_abs_diff")
        s += (f" The RoPE tables the job ran differ from the formula's by at most {d} (cos, sin; the 0.013 of the 15:46 PST note was for short positions only). Task 1029's fp32 torch reference (official diffusers code, "
              "PR 14355) computes the RoPE frequencies by formula too (transformer_minimax_h3.py:82-88, a non-persistent buffer; our converter "
              "drops the file's key), so its parity verdict shared this difference with the device and did not clear it; this arm does.")
    if arm == "hfsig":
        s += f" Video sigmas run: {recs[f'{arm}-s42'].get('video_sigmas')}."
    print("ROWS: " + s)
    if all(x["fur"][0] <= 2.13 for x in a):
        print("ABSENT: " + arm)


def sheets():
    (DEST / "sheets").mkdir(parents=True, exist_ok=True)
    recs = records()
    for seed in SEEDS:
        specs = [f"Chili={TOOLS / 'ref' / CHILI[seed][0]}:{CHILI[seed][1][0] + 16}:{CHILI[seed][1][1] + 16}"]
        for arm in ("ctl", "ropefile", "hfsig"):
            r = recs.get(f"{arm}-s{seed}")
            if r:
                specs.append(f"{arm}={EXP / (r['name'] + '.mp4')}:{WIN[seed][0] + 16}:{WIN[seed][1] + 16}")
        run_tool("look.py", DEST / "sheets" / f"fur-s{seed}.png", *specs)
        print("sheet", seed, len(specs), flush=True)


def page():
    (DEST / "clips").mkdir(parents=True, exist_ok=True)
    have, recs, lines = measured(), records(), [EXPORT, f"rows: {MODE}; attention by forward: DDDDDDDD in every row of ours",
                                                "T = finenoise.py tex_ratio (whole frame); F / A = bandnoise.py 1-3 px band flicker / amount", ""]
    html = ["<!doctype html><meta charset=utf-8><title>10Eros-Max recipe audit (task 1062)</title><body style='font-family:sans-serif'>",
            "<h2>10Eros-Max recipe audit: arms beside the control</h2><p>Each clip plays on its own. Playable clips: the /v1 export "
            "(x264 ultrafast crf 20, no sharpen). The numbers are measured on the lossless export (x264 qp 0), never on these files. "
            "Looks named in RECIPE.txt are by AI on stills, not playback.</p><p><a href=RECIPE.txt>RECIPE.txt</a> · <a href=TABLE.txt>TABLE.txt</a> · "
            "<a href=RULE.txt>RULE.txt</a></p>"]
    for arm in ("ctl", "ropefile", "hfsig"):
        v = verdict(have, arm)[0]
        for seed in SEEDS:
            r, c = recs.get(f"{arm}-s{seed}"), cell(have, f"{arm}-s{seed}")
            if not r:
                lines.append(f"{arm:9s} s{seed}  not on disk")
                continue
            dst = DEST / "clips" / f"{r['name']}.mp4"
            if not dst.exists():
                dst.write_bytes((OUT / f"{r['name']}.mp4").read_bytes())
            lines.append(f"{arm:9s} s{seed}  {text(c) if c else 'not measured'}" + (f"  class {v[0]}" if v and arm != "ctl" else ""))
            html.append(f"<h3>{arm}, seed {seed}: {ARM[arm]}</h3><p>{text(c) if c else 'not measured'}</p>"
                        f"<video controls loop width=896 src='clips/{r['name']}.mp4'></video>")
    for k, v2 in REF.items():
        lines += [f"{k}: s{seed}  {v2[seed]}" for seed in SEEDS]
    for seed in SEEDS:
        if (DEST / "sheets" / f"fur-s{seed}.png").exists():
            html.append(f"<h3>Fur window sheet, seed {seed} (look.py: frames, frame differences x6, x-t strip)</h3><img src='sheets/fur-s{seed}.png' style='max-width:100%'>")
    (DEST / "TABLE.txt").write_text("\n".join(lines) + "\n")
    (DEST / "index.html").write_text("\n".join(html) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    {"export": export, "measure": lambda: measure(sys.argv[2].split(",")), "note": lambda: note(sys.argv[2]), "sheets": sheets, "page": page}[cmd]()
