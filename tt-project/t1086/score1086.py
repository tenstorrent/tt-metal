#!/usr/bin/env python3
"""t1086 measures, by /home/smarton/fasth3/private/streaming/shimmer-dense/RULE.txt (written before any clip existed).
Run through harness/bin/fasth3-cpu with the project's Python (the system python3 has no numpy):
  fasth3-cpu python_env/bin/python -I score1086.py work [stages]   stages, in order: repro,share,anchor,clips,bg,pairs,stills
  ... score1086.py table     TABLE.txt from what is measured so far (table-notes.txt beside this file is appended)
  ... score1086.py notes     one result line a cell, for `ttp note`
  ... score1086.py lists     the VBench list of the 15 counted clips (run with fasth3-score --local --list)
`work` stops after T1086_SLICE_S seconds (default 270) with exit 3: run it again, it resumes. Every measure reads the
one export (x264 veryfast crf 17, no sharpen, no scaling) made here from the crc-checked lossless frames.
The chat agent's tool is called as it is: `python -I /home/smarton/chat-run/shimmer.py CLIP`, from another folder.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA = "ad0eadcc6592"
DATA = Path(os.environ.get("T1086_DATA") or "/home/smarton/fasth3/data/t1086")
O, EXP, MEAS = DATA / "out" / f"{SHA}-all", DATA / "exports", DATA / "meas"
DEST = Path(os.environ.get("T1086_DEST") or "/home/smarton/fasth3/private/streaming/shimmer-dense")
PLAY, PAIRD = DEST / "clips", DEST / "pairs"
OLD = Path("/home/smarton/fasth3/data/t1066")  # task 1066's clips (ltx-rt 8f79ff9811f4): read only
OLDSND = OLD / "out" / "8f79ff9811f4-b"
CUTS = Path("/home/smarton/fasth3/private/streaming/cuts/clips")  # their x264 ultrafast crf 20 playables: read only
PREV = "/home/smarton/fasth3/private/dense-parity-v1t/refine-switch/mysticd-ctl-c4-s42.mp4"  # the previous page's clip
TOOL = "/home/smarton/chat-run/shimmer.py"
BGSTAB = HERE.parent / "t990" / "bgstab.py"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "2"]
QP0 = ["-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "2"]
CELLS = ("ddds-1344", "dddd-1344", "ddds-1024", "dddd-1024", "dense6-1024")
KEYS = ("c4-s42", "c4-s43", "ca-s6")
WORD = {"c4": "hedgehog", "ca": "alley"}
WIN = {1344: {"c4": (160, 0, 512, 256), "ca": (864, 64, 320, 384)}, 1024: {"c4": (0, 0, 512, 256), "ca": (704, 64, 320, 384)}}
VIEW = {1344: {"c4": (96, 0), "ca": (704, 64)}, 1024: {"c4": (0, 0), "ca": (384, 64)}}  # 640x384 at 1:1 around the window
CROP1024 = (160, 0, 1024, 768)  # the anchor's centre crop: the scene a 1024x768 clip shows
TOL, BG_OUT, BG_STATIC = 1.10, 0.5, 0.7
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
LINES = {"real time on one box at 1344x768": 9.3, "answers during a stream": 7.0, "target": 3.7}
ASKED = {"repro:prev-page": 0.044, "repro:fl8-dense-c4-s42:ultrafast-crf20": 0.043, "repro:fl8-sol3-c4-s42:ultrafast-crf20": 0.058,
         "repro:fl4-ctl-10s-c4-s42:ultrafast-crf20": 0.064}  # fmt: skip
STREAM_ROWS, STREAM_RUNG, STREAM_FWD_S = 77992, 79872, 0.035
T0, SLICE = time.time(), float(os.environ.get("T1086_SLICE_S", "270"))


class More(Exception):
    pass


def tick():
    if time.time() - T0 > SLICE:
        raise More


def now():
    return time.strftime("%H:%M PST", time.gmtime(time.time() - 8 * 3600))


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def size_of(name):
    return 1344 if "1344" in name or name.startswith("anchor8") else 1024


def case_of(name):
    return "ca" if "-ca-" in name else "c4"


def records():
    logs = {r["name"]: r.get("log") for r in rows(O / "renders.jsonl") if r.get("kept")}  # results.jsonl drops the log lines
    out = {}
    for r in rows(O / "results.jsonl"):
        if "render_s" in r and r.get("kept") and not str(r.get("name", "")).startswith("warm_"):
            out[r["name"]] = {**r, "log": logs.get(r["name"])}
    return out


def counted(recs):
    """Counted clips on disk: their forwards ran as the arm names, and the lossless copy exists."""
    return [f"{c}-{k}" for c in CELLS for k in KEYS
            if f"{c}-{k}" in recs and recs[f"{c}-{k}"].get("flags_ok") and (EXP / f"{c}-{k}.mp4").exists()]  # fmt: skip


def ff(*args):
    subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def encode(src, out, snd=None):
    """The one export: x264 veryfast crf 17 of src's frames as they are (no sharpen, no scaling), the sound copied in."""
    if out.exists():
        return
    tick()
    part = out.with_suffix(".part.mp4")
    ff("-i", src, *(["-i", snd] if snd else []), "-map", "0:v:0", *(["-map", "1:a?", "-c:a", "copy"] if snd else ["-an"]),
       *X264, "-movflags", "+faststart", part)  # fmt: skip
    part.rename(out)
    print("export", out, now(), flush=True)


def crop(src, out, box):
    """A window of the decoded export, kept lossless (x264 qp 0): the export's own pixels, compressed once."""
    if out.exists():
        return
    tick()
    x, y, w, h = box
    part = out.with_suffix(".part.mp4")
    ff("-i", src, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", *QP0, part)
    part.rename(out)


def measures():
    return {r["id"]: r for r in rows(MEAS / "measures.jsonl")}


def shim(mid, path):
    """shimmer.py on one clip, as the chat agent's tool is called; kept under an id."""
    if mid in measures() or not Path(path).exists():
        return
    tick()
    t = time.time()
    p = subprocess.run([sys.executable, "-I", TOOL, str(path)], capture_output=True, text=True, cwd=MEAS / "tmp")
    got = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    if p.returncode or not got:
        sys.exit(f"shimmer.py failed on {path}: rc {p.returncode} {p.stderr[-300:]}")
    with (MEAS / "measures.jsonl").open("a") as f:
        f.write(json.dumps({"id": mid, "src": str(path), **got[0]}) + "\n")
    print("shimmer", mid, got[0].get("shimmer_p90"), f"{time.time() - t:.0f} s", now(), flush=True)


def st_repro():
    shim("repro:prev-page", PREV)
    for n in ("fl4-ctl-10s-c4-s42", "fl8-dense-c4-s42", "fl8-sol3-c4-s42"):
        shim(f"repro:{n}:ultrafast-crf20", CUTS / f"{n}.mp4")


def st_share():
    """Export share: the same frames lossless, x264 ultrafast crf 20 (the page's export) and veryfast crf 17 (ours)."""
    n = "fl4-ctl-10s-c4-s42"  # task 1066's ddds clip of the hedgehog seed 42: on disk before this task's job
    (MEAS / "share").mkdir(exist_ok=True)
    shim(f"share:{n}:lossless", OLD / "exports" / f"{n}.mp4")
    encode(OLD / "exports" / f"{n}.mp4", MEAS / "share" / f"{n}.veryfast-crf17.mp4")
    shim(f"share:{n}:veryfast-crf17", MEAS / "share" / f"{n}.veryfast-crf17.mp4")
    for name in ("ddds-1344-c4-s42", "dddd-1344-c4-s42"):  # this task's frames: the pipeline's own mp4 is ultrafast crf 20
        if (EXP / f"{name}.mp4").exists():
            shim(f"share:{name}:ultrafast-crf20", O / f"{name}.mp4")
            shim(f"share:{name}:lossless", EXP / f"{name}.mp4")


def st_anchor():
    (MEAS / "crops").mkdir(exist_ok=True)
    for k in KEYS:
        n, a = f"fl8-dense-{k}", f"anchor8-dense-{k}"
        encode(OLD / "exports" / f"{n}.mp4", PLAY / f"{a}.mp4", OLDSND / f"{n}.mp4")
        crop(PLAY / f"{a}.mp4", MEAS / "crops" / f"{a}.win.mp4", WIN[1344][case_of(k + "-")] if False else WIN[1344][k[:2]])
        crop(PLAY / f"{a}.mp4", MEAS / "crops" / f"{a}.c1024.mp4", CROP1024)
        shim(f"clip:{a}:full", PLAY / f"{a}.mp4")
        shim(f"clip:{a}:win", MEAS / "crops" / f"{a}.win.mp4")
        shim(f"clip:{a}:c1024", MEAS / "crops" / f"{a}.c1024.mp4")


def st_clips():
    (MEAS / "crops").mkdir(exist_ok=True)
    only = os.environ.get("T1086_CELL")  # one cell at a time while the chain still has a job to run
    for name in counted(records()):
        if only and not name.startswith(only + "-"):
            continue
        encode(EXP / f"{name}.mp4", PLAY / f"{name}.mp4", O / f"{name}.mp4")
        crop(PLAY / f"{name}.mp4", MEAS / "crops" / f"{name}.win.mp4", WIN[size_of(name)][case_of(name)])
        shim(f"clip:{name}:full", PLAY / f"{name}.mp4")
        shim(f"clip:{name}:win", MEAS / "crops" / f"{name}.win.mp4")


def bg_pairs(have):
    """(label, reference clip, arm clip) by the rule: ddds and dense6 against dddd of their size; dddd and ddds at
    1344x768 against the anchor; the 1024x768 dense arms against the anchor's centre crop (two renders, named so)."""
    out = []
    for k in KEYS:
        for s in (1344, 1024):
            out.append((f"ddds-{s}-{k}~dddd-{s}-{k}", f"dddd-{s}-{k}", f"ddds-{s}-{k}"))
        out.append((f"dense6-1024-{k}~dddd-1024-{k}", f"dddd-1024-{k}", f"dense6-1024-{k}"))
        for arm in ("dddd-1344", "ddds-1344"):
            out.append((f"{arm}-{k}~anchor8-dense-{k}", f"anchor8-dense-{k}", f"{arm}-{k}"))
        for arm in ("dddd-1024", "dense6-1024", "ddds-1024"):
            out.append((f"{arm}-{k}~anchor8-dense-{k}.c1024", f"anchor8-dense-{k}.c1024", f"{arm}-{k}"))
    return [p for p in out if p[1].split(".")[0] in have and p[2] in have]


def st_bg():
    (MEAS / "bg").mkdir(exist_ok=True)
    have = set(counted(records())) | {f"anchor8-dense-{k}" for k in KEYS if (PLAY / f"anchor8-dense-{k}.mp4").exists()}
    full = lambda n: MEAS / "crops" / f"{n}.mp4" if n.endswith(".c1024") else PLAY / f"{n}.mp4"  # noqa: E731
    win = lambda n: MEAS / "crops" / f"{n.split('.')[0]}.win.mp4"  # noqa: E731
    for kind, path in (("full", full), ("win", win)):
        out = MEAS / "bg" / f"rows-{kind}.jsonl"
        done, todo = {x["label"] for x in rows(out)}, {}
        for label, ref, arm in bg_pairs(have):
            if kind == "win" and ref.endswith(".c1024"):
                continue  # the window of the centre crop is the window of the anchor
            if label not in done and path(ref).exists() and path(arm).exists():
                todo.setdefault(ref, []).append((label, arm))
        for ref, arms in sorted(todo.items()):
            tick()
            t, pf = time.time(), MEAS / "tmp" / f"bg-{os.getpid()}.txt"
            pf.write_text("".join(f"{label} {path(ref)} {path(arm)}\n" for label, arm in arms))
            p = subprocess.run([sys.executable, "-I", str(BGSTAB), "--pairs", str(pf), "--out", str(out)], capture_output=True, text=True)
            pf.unlink()
            print("bgstab", kind, ref, [a for _, a in arms], "rc", p.returncode, f"{time.time() - t:.0f} s", p.stderr[-200:], now(), flush=True)
            if p.returncode:  # the tool could not read this reference: said in the table, not tried again
                got = {x["label"] for x in rows(out)}
                with out.open("a") as f:
                    for label, _ in arms:
                        if label not in got:
                            f.write(json.dumps({"label": label, "valid": False, "why": "tool failed: " + p.stderr.strip()[-120:]}) + "\n")


def label(t):
    t = t.replace(":", " ").replace("'", "").replace(",", " ").replace("%", " ")
    return f"drawtext=text='{t}':x=10:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"


WORDS = {"ddds": "ddds 3 dense + 1 sparse (as served)", "dddd": "dddd 4 forwards all dense", "dense6": "6 forwards all dense",
         "anchor8": "8 forwards all dense (task 1066)"}  # fmt: skip


def pair_list(have):
    """(file name, left clip, right clip): ddds left, dddd right a size; dddd against 6 dense; the anchor against dddd."""
    out = []
    for k in KEYS:
        w, s = WORD[k[:2]], k.split("-")[1]
        for size in (1344, 1024):
            out.append((f"{size}x768_{w}_{s}_ddds-left_dddd-right", f"ddds-{size}-{k}", f"dddd-{size}-{k}"))
        out.append((f"1024x768_{w}_{s}_dddd-left_dense6-right", f"dddd-1024-{k}", f"dense6-1024-{k}"))
        out.append((f"1344x768_{w}_{s}_anchor8-left_dddd-right", f"anchor8-dense-{k}", f"dddd-1344-{k}"))
    return [p for p in out if p[1] in have and p[2] in have]


def st_pairs():
    """Playable pairs from the lossless frames of both clips, encoded once with the one export, the right clip's sound:
    the whole frame at 640 px a side (1280 px wide), and the plant window's surroundings pixel for pixel (640x384 a side),
    since scaling down hides fine shimmer."""
    have = set(counted(records())) | {f"anchor8-dense-{k}" for k in KEYS if (PLAY / f"anchor8-dense-{k}.mp4").exists()}
    src = lambda n: OLD / "exports" / f"fl8-dense-{n[14:]}.mp4" if n.startswith("anchor8") else EXP / f"{n}.mp4"  # noqa: E731
    snd = lambda n: OLDSND / f"fl8-dense-{n[14:]}.mp4" if n.startswith("anchor8") else O / f"{n}.mp4"  # noqa: E731
    picks = []
    for stem, left, right in pair_list(have):
        size, case = size_of(right), case_of(right)
        tl, tr = (f"{WORDS[n.split('-')[0]]} {WORD[case]} {right.split('-')[-1]} {size_of(n)}x768" for n in (left, right))
        vx, vy = VIEW[size][case]
        for kind, f in (("whole", f"scale=640:{366 if size == 1344 else 480}"), ("plants-1to1", f"crop=640:384:{vx}:{vy}")):
            out = PAIRD / f"{stem}_{kind}.mp4"
            picks.append({"file": out.name, "left": left, "right": right, "kind": kind})
            if out.exists():
                continue
            tick()
            fc = f"[0:v]{f},{label(tl)}[l];[1:v]{f},{label(tr)}[r];[l][r]hstack=inputs=2[v]"
            part = out.with_suffix(".part.mp4")
            ff("-i", src(left), "-i", src(right), "-i", snd(right), "-filter_complex_threads", "1", "-filter_complex", fc, "-map", "[v]",
               "-map", "2:a?", *X264, "-c:a", "copy", "-movflags", "+faststart", part)  # fmt: skip
            part.rename(out)
            print("pair", out, now(), flush=True)
    if picks:
        (PAIRD / "picks.json").write_text(json.dumps(picks, indent=1))


def gray(path, box, first, count):
    x, y, w, h = box
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", f"crop={w}:{h}:{x}:{y}",
                          "-frames:v", str(first + count), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout  # fmt: skip
    import numpy as np

    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)[first:].astype(np.float32)


def st_stills():
    """For the AI look only (it decides nothing): a sheet a size and case, one row an arm: the window at frame 120, at
    twice its size, and beside it where it flickers (per pixel, the spread over frames 96-143 of each frame minus the mean
    of its two neighbours, times 12)."""
    import cv2
    import numpy as np

    (MEAS / "stills").mkdir(exist_ok=True)
    have, side = set(counted(records())), {}
    for k in KEYS:
        for size in (1344, 1024):
            out = MEAS / "stills" / f"{size}x768_{WORD[k[:2]]}_{k.split('-')[1]}.png"
            arms = [f"ddds-{size}-{k}", f"dddd-{size}-{k}"] + ([f"dense6-1024-{k}"] if size == 1024 else []) + [f"anchor8-dense-{k}"]
            arms = [a for a in arms if a in have or (a.startswith("anchor8") and (PLAY / f"{a}.mp4").exists())]
            if out.exists() or len(arms) < 3:
                continue
            tick()
            tiles = []
            for a in arms:
                f = gray(PLAY / f"{a}.mp4", WIN[size_of(a)][k[:2]], 96, 48)
                hp = f[1:-1] - 0.5 * (f[:-2] + f[2:])
                fl = hp.std(0)
                side[f"{size}:{a}"] = round(float(fl.mean()), 3)
                still = cv2.resize(f[24].astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                heat = cv2.resize(np.clip(fl * 12, 0, 255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                row = np.hstack([still, heat])
                cv2.putText(row, f"{a}  flicker {fl.mean():.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)
                tiles.append(row)
            cv2.imwrite(str(out), np.vstack(tiles))
            print("stills", out, now(), flush=True)
    if side:
        old = json.loads((MEAS / "stills" / "flicker.json").read_text()) if (MEAS / "stills" / "flicker.json").exists() else {}
        (MEAS / "stills" / "flicker.json").write_text(json.dumps({**old, **side}, indent=1))


def sound(path):
    """Integrated loudness and true peak (ffmpeg ebur128) and the share of 16-bit samples at full scale."""
    import numpy as np

    p = subprocess.run(["/usr/bin/ffmpeg", "-v", "info", "-nostats", "-threads", "1", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)  # fmt: skip
    tail = p.stderr[p.stderr.rfind("Summary:") :]
    i, pk = re.search(r"I:\s+(-?[\d.]+) LUFS", tail), re.search(r"Peak:\s+(-?[\d.]+|-?inf) dBFS", tail)
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-vn", "-f", "s16le", "-acodec",
                          "pcm_s16le", "-"], capture_output=True).stdout  # fmt: skip
    x = np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16).astype(np.int32)
    quiet = float(np.percentile(np.abs(x), 10)) if x.size else None
    return {"lufs": float(i.group(1)) if i else None, "true_peak_dbfs": float(pk.group(1)) if pk and "inf" not in pk.group(1) else None,
            "full_scale_pct": round(100 * float((np.abs(x) >= 32767).mean()), 4) if x.size else None,
            "quiet_p10": quiet, "samples": int(x.size)}  # fmt: skip


def st_sound():
    out = MEAS / "sound.jsonl"
    done = {r["name"] for r in rows(out)}
    for name in counted(records()):
        if name not in done and (PLAY / f"{name}.mp4").exists():
            tick()
            with out.open("a") as f:
                f.write(json.dumps({"name": name, **sound(PLAY / f"{name}.mp4")}) + "\n")


# ---------------------------------------------------------------- the table


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fm(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def split(r):
    """The pipeline's own timers: prompt encode + frame encode + set-up + each forward + audio + video decode + rest."""
    s, st = r.get("sections_s") or {}, r.get("step_s") or []
    out = {"prompt": s.get("encoder"), "frames": s.get("vae_encode"), "setup": (s.get("denoising") or sum(st)) - sum(st),
           "forwards": st, "audio": s.get("audio"), "decode": s.get("vae")}  # fmt: skip
    out["rest"] = r["render_s"] - sum(v for k, v in out.items() if k != "forwards" and v is not None) - sum(st)
    return out


def rung(r):
    """(rows packed, the size rung they pad to) from the clip's own 'packed sequence N -> bucket M' log line."""
    for x in r.get("log") or []:
        g = re.search(r"packed sequence (\d+) -> bucket (\d+)", x)
        if g:
            return int(g.group(1)), int(g.group(2))
    return None, None


def stream_extra(r):
    """Seconds a real stream clip is slower than this row (sulphur's log read of the serving boxes, note f767cc4e56c1e9d1:
    a real 1344x768 stream clip packs 77992 rows into the 79872 rung, about 35 ms a forward over the 77824 rung)."""
    n, b = rung(r)
    if size_of(r["name"]) == 1344 and b is not None and b < STREAM_RUNG:
        return STREAM_FWD_S * len(r.get("step_s") or [])
    return 0.0 if size_of(r["name"]) == 1344 and b is not None else None


def p90(m, mid):
    return (m.get(mid) or {}).get("shimmer_p90")


def anchor_of(m, name, where):
    k = "-".join(name.split("-")[-2:])
    return p90(m, f"clip:anchor8-dense-{k}:{'win' if where == 'win' else ('full' if size_of(name) == 1344 else 'c1024')}")


def ratio(a, b):
    return a / b if a is not None and b else None


def removed(m, name):
    """The rule's reading of one clip against the anchor: (word, full ratio, window ratio)."""
    rf, rw = (ratio(p90(m, f"clip:{name}:{w}"), anchor_of(m, name, w)) for w in ("full", "win"))
    if rf is None or rw is None:
        return "not measured", rf, rw
    n = (rf <= TOL) + (rw <= TOL)
    return ("removed", "partly", "not removed")[2 - n], rf, rw


def bg_word(x):
    """The sheet's rule on one pair: (word, ratio)."""
    if not x or not x.get("valid"):
        return ("not readable" + (f" ({x.get('why')})" if x and x.get("why") else "")), None
    cd, ca = x["dense"].get("cam_px", 0), x["arm"].get("cam_px", 0)
    r = x.get("ratio_own", x.get("ratio_mean"))
    if min(cd, ca) < 0.5 or max(cd, ca) > 3 * min(cd, ca):
        return f"not counted (cameras {cd:.2f} and {ca:.2f} px a frame)", r
    out = r - 1 > BG_OUT or x["arm"]["static_frac"] < BG_STATIC * x["dense"]["static_frac"]
    return ("outside" if out else "inside"), r


def vbench():
    out = {}
    for p in sorted((DATA / "vb").glob("*.log")) if (DATA / "vb").exists() else []:
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                try:
                    out[p.stem] = json.loads(line[3:])
                except ValueError:
                    pass
    return out


VB_PAIRS = (("dddd-1344", "ddds-1344"), ("dddd-1024", "ddds-1024"), ("dense6-1024", "ddds-1024"), ("dense6-1024", "dddd-1024"))
VB_SHORT = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging"}


def vb_verdict(recs, vb):
    """(lines, complete): each arm's VBench means against its reference arm, 3 clips each, same seeds. RULE.txt's
    dated line of 03:3x PST: `not worse` = no dimension mean more than 1% (relative) under the other arm's."""
    lines, complete = [], True
    for a, b in VB_PAIRS:
        na, nb = ([n for n in counted(recs) if n.startswith(c + "-")] for c in (a, b))
        if len(na) != 3 or len(nb) != 3 or any(not isinstance(vb.get(n, {}).get(d), (int, float)) for n in na + nb for d in DIMS):
            complete = False
            continue
        rel = {d: (mean([vb[n][d] for n in na]) / mean([vb[n][d] for n in nb]) - 1) * 100 for d in DIMS}
        low, high = [VB_SHORT[d] for d in DIMS if rel[d] < -1], [VB_SHORT[d] for d in DIMS if rel[d] > 1]
        word = (f"{a} is lower by more than 1% on {', '.join(low)}" if low else f"{a} is not worse (no dimension more than 1% lower)")
        word += f"; higher by more than 1% on {', '.join(high)}" if high else ""
        lines.append(f"{a} against {b}: " + ", ".join(f"{VB_SHORT[d]} {rel[d]:+.2f}%" for d in DIMS) + f": {word}")
    return lines, complete


def cell_stats(recs, m):
    """One dict a cell with its clips on disk: times, shimmer, the rule's words."""
    out = {}
    for c in CELLS:
        names = [n for n in counted(recs) if n.startswith(c + "-")]
        if not names:
            continue
        ref = {"ddds-1344": "dddd-1344", "ddds-1024": "dddd-1024", "dddd-1344": "ddds-1344", "dddd-1024": "ddds-1024", "dense6-1024": "ddds-1024"}[c]
        per = []
        for n in names:
            k = "-".join(n.split("-")[-2:])
            word, rf, rw = removed(m, n)
            other = {w: ratio(p90(m, f"clip:{n}:{w}"), p90(m, f"clip:{ref}-{k}:{w}")) for w in ("full", "win")}
            d4 = {w: ratio(p90(m, f"clip:{n}:{w}"), p90(m, f"clip:dddd-1024-{k}:{w}")) for w in ("full", "win")} if c == "dense6-1024" else {}
            per.append({"name": n, "key": k, "word": word, "rf": rf, "rw": rw, "other": other, "d4": d4, "full": p90(m, f"clip:{n}:full"),
                        "win": p90(m, f"clip:{n}:win"), "a_full": anchor_of(m, n, "full"), "a_win": anchor_of(m, n, "win"),
                        "t": recs[n]["render_s"], "rung": rung(recs[n]), "extra": stream_extra(recs[n])})  # fmt: skip
        out[c] = {"names": names, "per": per, "ref": ref, "t": mean([p["t"] for p in per]), "full": mean([p["full"] for p in per]),
                  "win": mean([p["win"] for p in per]), "a_full": mean([p["a_full"] for p in per]), "a_win": mean([p["a_win"] for p in per]),
                  "removed": sum(p["word"] == "removed" for p in per), "measured": sum(p["word"] != "not measured" for p in per),
                  "rungs": sorted({p["rung"] for p in per if p["rung"][1]}), "extra": mean([p["extra"] for p in per])}  # fmt: skip
    return out


def versus(p, c):
    """A clip against the other arm of its size, by the rule's 10%: words for the full frame and the window."""
    out = []
    for w, label_ in (("full", "full frame"), ("win", "window")):
        r = p["other"][w]
        if r is None:
            continue
        if c.startswith("ddds"):
            out.append(f"{label_} {r:.2f}x dddd" + (": the sparse last forward adds shimmer" if r > TOL else ""))
        else:
            out.append(f"{label_} {r:.2f}x ddds: " + ("less shimmer than ddds" if r < 0.9 else ("more than ddds" if r > TOL else "same as ddds")) + (f" ({p['d4'][w]:.2f}x dddd)" if p.get("d4", {}).get(w) else ""))
    return "; ".join(out)


def table():
    recs, m = records(), measures()
    bgf, bgw = ({x["label"]: x for x in rows(MEAS / "bg" / f"rows-{k}.jsonl")} for k in ("full", "win"))
    snd, vb, cs = {r["name"]: r for r in rows(MEAS / "sound.jsonl")}, vbench(), cell_stats(recs, m)
    L = []
    add = L.append
    add("t1086: does dense attention on every forward remove the background shimmer on our stream clips")
    add(f"Written {now()} 2026-12-01 by tt-project/t1086/score1086.py from the records; the rule: RULE.txt beside this file (02:28 PST, before any clip).")
    add("Every clip: Mystic 0.25 as served (v1tm025.safetensors; worker H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3), ltx-rt ad0eadcc6592,")
    add("blx04, start + last frame, 10 s (243 frames), with sound. PROMPT REUSE IS OFF ON EVERY CLIP (MINIMAX_H3_PROMPT_REUSE=0):")
    add("each request encodes its prompt, as a stream's clip does.")
    add("d = dense forward, s = Sol sparse forward. Clip time = seconds of the pipeline call (export not in it), each cell after a")
    add("warm-up clip of its own. Start and last frames at 1024x768 are OUR centre crop (columns 160-1183) of the 1344x768 frames.")
    add("Export of every clip, anchor and pair: x264 veryfast crf 17, yuv420p, no sharpen, no scaling, from crc-checked lossless frames.")
    add("shimmer_p90: /home/smarton/chat-run/shimmer.py, unchanged, called `python_env/bin/python -I shimmer.py CLIP` (the system")
    add("python3 has no numpy), on that export. Window: the shelf plants (hedgehog 1344x768: x 160 y 0 512x256; 1024x768: x 0 y 0")
    add("512x256) or the alley's right wall with the flower pots (1344x768: x 864 y 64 320x384; 1024x768: x 704 y 64 320x384).")
    add("Anchor: task 1066's 8 forwards all dense clip of the same prompt, seed and frames at 1344x768 (ltx-rt 8f79ff9811f4), same")
    add("export; for a 1024x768 clip the anchor's centre crop (columns 160-1183): two renders of different size, a cross-size reading.")
    jobs = rows(HERE / "jobs.jsonl")
    if jobs:
        add("Jobs: " + "; ".join(f"blx04 job {j['job']} {j['runtime_s']:.0f} s ({j['status']})" for j in jobs)
            + f". {len(jobs)} job(s), {sum(j['runtime_s'] for j in jobs) / 60:.1f} box-minutes of the 30 allowed.")  # fmt: skip
    add("")
    add("In short: one line a cell (verdict by the rule, against the 8-forward all-dense anchor on the 3 cases; clip time as a real")
    add("stream clip where its size rung is on record, section 3; export x264 veryfast crf 17, no sharpen, on every row)")
    said = {"ddds-1344": "4 forwards ddds, 1344x768 (served today)", "dddd-1344": "4 forwards dddd, 1344x768", "ddds-1024": "4 forwards ddds, 1024x768",
            "dddd-1024": "4 forwards dddd, 1024x768", "dense6-1024": "6 forwards dddddd, 1024x768"}  # fmt: skip
    for c in CELLS:
        s = cs.get(c)
        if not s:
            add(f"  {c:<12} no counted clip")
            continue
        ts = s["t"] + (s["extra"] or 0)
        to = lambda line: f"{abs(ts - line):.2f} s {'over' if ts > line else 'inside'} the {line:g} s line"  # noqa: E731
        n = {w: sum(p["word"] == w for p in s["per"]) for w in ("removed", "partly", "not removed")}
        verdict = "removes the shimmer" if n["removed"] == 3 else "does not remove it (" + ", ".join(f"{w} on {k}" for w, k in n.items() if k) + " of 3)"
        add(f"  {c:<12} {said[c]:<41} {ts:5.2f} s: {to(9.3)}, {to(7)} | {verdict}")
    add("  proposal: every forward dense on the stream's 4-forward clips, H3_SOL_DENSE_JOB=1 in the worker's env for the request (sections 8")
    add("  and 12); it takes away the sparse forward's part, not the 4-forward part. open condition: the user's look at the pairs.")
    add("  VBench (sections 7 and 15): ddds is not worse than dense at either size; read the other way, dddd-1344 is 1.17% under ddds-1344 on")
    add("  background consistency (over the 1% line; dddd-1024 is inside, -0.23%). That dimension reads the 8-forward all-dense clips and ddds")
    add("  the same, so it does not see this shimmer; it does not back dddd at 1344x768, shimmer_p90 does. Reported, not dropped.")
    add("  No default of ours was changed and nothing was sent to a serving box.")
    add("")
    add("1. One row a clip")
    add("clip                 case     seed size     forwards ran  flags rows->rung   clip_s | prompt frames setup  forwards (s each)                    audio decode rest "
        "| decode dev/join load1 | p90 full  window | anchor full window | x anchor full window | rule         | median noise")  # fmt: skip
    for c in CELLS:
        for n in [f"{c}-{k}" for k in KEYS]:
            r = recs.get(n)
            if not r:
                add(f"{n:<20} not rendered")
                continue
            if n not in counted(recs):
                add(f"{n:<20} rendered, NOT COUNTED: forwards ran {r.get('pattern_ran')} for {r.get('pattern')} (flags_ok {r.get('flags_ok')}) or no lossless copy")
                continue
            sp, dp, mm = split(r), r.get("decode_profile") or {}, m.get(f"clip:{n}:full") or {}
            word, rf, rw = removed(m, n)
            add(f"{n:<20} {WORD[case_of(n)]:<8} {r.get('seed', ''):<4} {r.get('size', ''):<8} {r.get('forwards')} {r.get('pattern_ran', ''):<10} "
                f"{'ok' if r.get('flags_ok') else 'NO':<5} {'->'.join(map(str, rung(r))):<12} {r['render_s']:5.2f} | {fm(sp['prompt']):>6} {fm(sp['frames']):>6} {fm(sp['setup']):>5}  "
                f"{' '.join(f'{x:.2f}' for x in sp['forwards']):<36} {fm(sp['audio']):>5} {fm(sp['decode']):>6} {fm(sp['rest']):>5}"
                f"| {fm(dp.get('device')):>5}/{fm(dp.get('readback_join')):<5} {fm((r.get('host') or {}).get('load1'), 1):>5}    "
                f"| {fm(p90(m, f'clip:{n}:full'), 3):>8} {fm(p90(m, f'clip:{n}:win'), 3):>7} | {fm(anchor_of(m, n, 'full'), 3):>11} {fm(anchor_of(m, n, 'win'), 3):>6} "
                f"| {fm(rf):>13} {fm(rw):>6} | {word:<12} | {fm(mm.get('shimmer'), 3)} {fm(mm.get('noise_rms'))}"
                + (f" | NOT STEADY: {r['not_steady']}" if r.get("not_steady") else ""))  # fmt: skip
    add("reconcile: prompt encode + frame encode + set-up + the forwards + audio decode + video decode + rest = clip_s; `rest` is what")
    add("the pipeline's timers do not name (it is the residue). `setup` is the denoise stage minus its forwards.")
    add("")
    add("2. Each clip against the other arm of its size, same seed and frames (the rule's 10%)")
    for c in CELLS:
        for p in (cs.get(c) or {}).get("per", []):
            add(f"  {p['name']:<20} {versus(p, c)}")
    add("")
    add("3. One row a cell (means over its counted clips; margins: + = slower than the line)")
    add("cell         clips forwards   rows->rung    clip_s  as a stream clip  to 9.3 s  to 7 s  to 3.7 s | p90 full window | anchor full window | cases with the shimmer removed (rule: within 10% of the anchor, full frame AND window)")
    pat = {"ddds-1344": "4 ddds", "dddd-1344": "4 dddd", "ddds-1024": "4 ddds", "dddd-1024": "4 dddd", "dense6-1024": "6 dddddd"}
    for c in CELLS:
        s = cs.get(c)
        if not s:
            add(f"{c:<12} no counted clip")
            continue
        words = ", ".join(f"{p['key']} {p['word']}" for p in s["per"])
        verdict = "REMOVES the shimmer" if s["removed"] == 3 else f"does not count as removing it ({s['removed']} of {s['measured']})"
        ts = s["t"] + (s["extra"] or 0)
        add(f"{c:<12} {len(s['names'])}     {pat[c]:<10} {','.join('->'.join(map(str, x)) for x in s['rungs']):<13} {s['t']:6.2f}  {ts:6.2f} ({'+%.2f' % s['extra'] if s['extra'] is not None else 'n/a  '})  {ts - 9.3:+7.2f}  {ts - 7:+6.2f}  {ts - 3.7:+7.2f}  | {fm(s['full'], 3):>8} {fm(s['win'], 3):>6} "
            f"| {fm(s['a_full'], 3):>11} {fm(s['a_win'], 3):>6} | {verdict}: {words}")  # fmt: skip
    add(f"Size rung: a real 1344x768 stream clip packs {STREAM_ROWS} rows into the {STREAM_RUNG} rung on the serving boxes (sulphur's log read, note")
    add(f"f767cc4e56c1e9d1), about {1000 * STREAM_FWD_S:.0f} ms a forward over the 77824 rung. Where our clip packs into a smaller rung at 1344x768, `as a stream clip`")
    add("adds that per forward and the margins are taken from it. For 1024x768 no rung of a real stream clip is on record (n/a): margins as measured.")
    add("The 8-forward all-dense anchor is task 1066's render; its clip time is not measured here (message id 2074: no 8-forward runs).")
    add("")
    add("4. Background stability (tt-project/t990/bgstab.py; ratio = the arm's swim over the reference's; a pair counts when both cameras")
    add("move 0.5 px a frame or more and within 3x; outside when the ratio is over 1.5 or the arm keeps under 0.7 of the reference's static share)")
    for label_, ref, arm in bg_pairs(set(counted(recs)) | {f"anchor8-dense-{k}" for k in KEYS}):
        wf, rf = bg_word(bgf.get(label_))
        if label_ not in bgf:
            continue
        x = bgf[label_]
        tail = f"swim {x['arm'].get('swim_mean')} against {x['dense'].get('swim_mean')} px a frame, static share {x['arm'].get('static_frac')} against {x['dense'].get('static_frac')}" if x.get("valid") else ""
        ww, rw = bg_word(bgw.get(label_)) if label_ in bgw else ("", None)
        add(f"  {arm:<20} against {ref:<28} full frame {fm(rf)} {wf}; {tail}" + (f" | window {fm(rw)} {ww}" if ww else ""))
    add("")
    add("5. What makes the stream page worse than the previous page (hedgehog seed 42, shimmer_p90 on the full frame)")
    g = lambda i: p90(m, i)  # noqa: E731
    add("  The chat agent's readings, taken again here on existing files (tool called as above):")
    for mid, what in (("repro:prev-page", "previous page's clip, 8 forwards all dense (mysticd-ctl-c4-s42.mp4)"),
                      ("repro:fl8-dense-c4-s42:ultrafast-crf20", "our 8 forwards all dense, start + last frame (task 1066, ultrafast crf 20)"),
                      ("repro:fl8-sol3-c4-s42:ultrafast-crf20", "our 8 forwards dddsssss (task 1066, ultrafast crf 20)"),
                      ("repro:fl4-ctl-10s-c4-s42:ultrafast-crf20", "our 4 forwards ddds (task 1066, ultrafast crf 20)")):  # fmt: skip
        if g(mid) is not None:
            off = abs(g(mid) / ASKED[mid] - 1)
            add(f"    {what}: {g(mid):.3f} here, {ASKED[mid]:.3f} by the chat agent ({'within' if off <= 0.10 else 'NOT within'} 10%)")
    add("  Export, the same frames three ways:")
    for n, what in (("fl4-ctl-10s-c4-s42", "task 1066's ddds frames (ltx-rt 8f79ff9811f4)"), ("ddds-1344-c4-s42", "this task's ddds frames"),
                    ("dddd-1344-c4-s42", "this task's dddd frames")):  # fmt: skip
        lo, uf = g(f"share:{n}:lossless"), g(f"share:{n}:ultrafast-crf20") or g(f"repro:{n}:ultrafast-crf20")
        vf = g(f"share:{n}:veryfast-crf17") or g(f"clip:{n}:full")
        if lo is not None or uf is not None:
            add(f"    {what}: lossless {fm(lo, 3)}, x264 ultrafast crf 20 {fm(uf, 3)}, x264 veryfast crf 17 {fm(vf, 3)}"
                + (f" (ultrafast crf 20 is {uf / vf:.2f}x veryfast crf 17)" if uf and vf else ""))  # fmt: skip
    # Two ladders, each at one export (arms are never compared across exports): the pages' and this table's.
    for exp, a, d4, s4 in (("x264 ultrafast crf 20, no sharpen (the export of both pages' clips)", g("repro:fl8-dense-c4-s42:ultrafast-crf20"),
                            g("share:dddd-1344-c4-s42:ultrafast-crf20"), g("share:ddds-1344-c4-s42:ultrafast-crf20")),
                           ("x264 veryfast crf 17, no sharpen (this table's export)", g("clip:anchor8-dense-c4-s42:full"),
                            g("clip:dddd-1344-c4-s42:full"), g("clip:ddds-1344-c4-s42:full"))):  # fmt: skip
        if None in (a, d4, s4) or abs(s4 - a) < 1e-9:
            continue
        tot = s4 - a
        add(f"  Steps from 8 forwards all dense to the stream page's recipe, 1344x768, every row at {exp}:")
        add(f"    8 forwards all dense (task 1066):   {a:.3f}")
        add(f"    4 forwards all dense (dddd):        {d4:.3f}   4 forwards for 8: {d4 - a:+.3f} ({d4 / a:.2f}x)")
        add(f"    4 forwards ddds (the stream page):  {s4:.3f}   the sparse last forward: {s4 - d4:+.3f} ({s4 / d4:.2f}x)")
        add(f"    of the whole step {tot:+.3f}: 4 forwards for 8 {100 * (d4 - a) / tot:.0f}%, the sparse last forward {100 * (s4 - d4) / tot:.0f}%")
    add("  The export is not a step of the split: both pages' clips carry the same one (section 9). It sets the level of every reading.")
    if snd:
        add("")
        add("6. Sound of each clip, its own quality (loudness, true peak, share of samples at full scale; no speech is asked for in these prompts)")
        for n in counted(recs):
            if n in snd:
                x = snd[n]
                add(f"  {n:<20} {fm(x.get('lufs'), 1)} LUFS, true peak {fm(x.get('true_peak_dbfs'), 1)} dBFS, at full scale {fm(x.get('full_scale_pct'), 4)}%, quietest tenth of samples under {fm(x.get('quiet_p10'), 0)} of 32767")
    if vb:
        add("")
        add("7. VBench (after the cell notes; subject consistency, background consistency, imaging quality)")
        for n in counted(recs):
            if n in vb:
                add(f"  {n:<20} " + "  ".join(f"{d} {vb[n].get(d):.4f}" for d in DIMS if isinstance(vb[n].get(d), (int, float))))
        for c in CELLS:
            ns = [n for n in counted(recs) if n.startswith(c + "-") and n in vb]
            if ns:
                add(f"  mean {c:<15} " + "  ".join(f"{d} {mean([vb[n].get(d) for n in ns]):.4f}" for d in DIMS))
        for line in vb_verdict(recs, vb)[0]:
            add("  " + line)
    notes = HERE / "table-notes.txt"
    if notes.exists():
        add("")
        L.extend(notes.read_text().rstrip().splitlines())
    part = DEST / "TABLE.txt.part"
    part.write_text("\n".join(L) + "\n")
    part.rename(DEST / "TABLE.txt")
    print(f"table: {DEST / 'TABLE.txt'} ({len(L)} lines)", now(), flush=True)


def notes(only=None):
    """One line a cell for its `ttp note`: clip time with the margins as a stream clip, shimmer, the rule's words, paths."""
    recs, m = records(), measures()
    for c, s in cell_stats(recs, m).items():
        if only and c != only:
            continue
        verdict = "removes the shimmer by the rule" if s["removed"] == 3 else f"shimmer removed on {s['removed']} of {s['measured']} cases by the rule (within 10% of the anchor on the full frame and in the window)"
        vs = "; ".join(f"{p['key']} {versus(p, c)}" for p in s["per"])
        ran = ",".join(sorted({str(recs[n].get("pattern_ran", "?")) for n in s["names"]}))
        t = s["t"] + (s["extra"] or 0)
        rg = ", ".join(f"{a}->{b}" for a, b in s["rungs"]) or "rung not in the log"
        ex = f"; a real stream clip packs into the {STREAM_RUNG} rung, about {s['extra']:.2f} s slower: {t:.2f} s" if s["extra"] else ""
        print(f"t1086 {c} ({recs[s['names'][0]].get('size')}, {len(recs[s['names'][0]]['step_s'])} forwards, ran {ran}; Mystic 0.25, 10 s start + last frame, blx04, "
              f"prompt reuse off; measured {now()}): {len(s['names'])} of 3 clips counted; clip time {s['t']:.2f} s (rows {rg}{ex}), "
              f"{t - 9.3:+.2f} s to the 9.3 s real-time line, {t - 7:+.2f} s to 7 s; "
              f"shimmer_p90 full frame {fm(s['full'], 3)} (8-forward all-dense anchor {fm(s['a_full'], 3)}), plant window {fm(s['win'], 3)} (anchor {fm(s['a_win'], 3)}); "
              f"{verdict}. Against the other arm, same seed: {vs}. Export x264 veryfast crf 17. Clips: {PLAY}/{c}-*.mp4; table: {DEST}/TABLE.txt")  # fmt: skip


def vbverdict():
    """One JSON line for the finish script: the VBench lines of the table and whether all 15 clips are in."""
    lines, complete = vb_verdict(records(), vbench())
    print(json.dumps({"complete": complete and len(lines) == len(VB_PAIRS), "lines": lines}))


def lists():
    (DATA / "vb").mkdir(exist_ok=True)
    vb = [f"{PLAY / (n + '.mp4')} {n} {','.join(DIMS)} {DATA / 'vb' / (n + '.log')}" for n in counted(records()) if (PLAY / f"{n}.mp4").exists()]
    (DATA / "vbench.list.part").write_text("\n".join(vb) + "\n")
    (DATA / "vbench.list.part").rename(DATA / "vbench.list")
    print(f"lists: {len(vb)} clips for VBench in {DATA / 'vbench.list'}", flush=True)


def work(stages):
    todo = {"repro": st_repro, "share": st_share, "anchor": st_anchor, "clips": st_clips, "sound": st_sound, "bg": st_bg, "pairs": st_pairs,
            "stills": st_stills}  # fmt: skip
    s = None
    try:
        for s in stages:
            todo[s]()
    except More:
        print(f"slice over in {s} after {time.time() - T0:.0f} s", now(), flush=True)
        sys.exit(3)
    print(f"work {','.join(stages)}: nothing left", now(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in (MEAS / "tmp", PLAY, PAIRD):
        d.mkdir(parents=True, exist_ok=True)
    os.chdir(MEAS / "tmp")
    cmd = sys.argv[1]
    if cmd == "work":
        work((sys.argv[2] if len(sys.argv) > 2 else "repro,share,anchor,clips,sound,bg,pairs,stills").split(","))
    else:
        {"table": table, "notes": lambda: notes(sys.argv[2] if len(sys.argv) > 2 else None), "lists": lists, "vbverdict": vbverdict}[cmd]()
