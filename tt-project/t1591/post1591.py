#!/usr/bin/env python3
"""post1591.py <label>: task 1591's rows of one label, arm L (low-res first two forwards) against arm S (as served).

CPU only. Reads <root>/out/<label>/<label>-<clip>-s<seed>-arm<arm>.json and .mp4 (run.log too when it is there),
measures every seed that has both arms and writes <out>/rows-<label>.txt (rows a person reads, one line per check,
the VERDICT line last) and <out>/rows-<label>.json (all numbers). Warm-up clips (w...) are never read. Each heavy
step is its own `fasth3-cpu` command, one at a time; what is measured is kept under <out>/work/<label>/ by the size
and time of the clip, so a second run does only what is new. Run this script itself WITHOUT fasth3-cpu.

  t1591-hfT3  text clip hmos-n243-f8-t: arms S and L on seeds 44, 42, 43; arm D (no low-res key) on seed 44
  t1591-hfP3  first-picture clip hex4s-n243-f8-a (hedgehog ex4): arms S and L on seeds 44, 42, 43

The lines (NOTES.md's pass line), L against S of the same seed and start noise:
  flicker     picture label: first.py's two still windows, L at most 1.05x S on both, every seed. Judged on a copy of
              first.py's formula at full precision (first.py prints two decimals); first.py's own line is beside it.
  luma        picture label: frame mean luma minus the start picture's at frames 0,1,2,4,8,12,24: L within 0.5 grey
              levels of S, and the frame's RMS contrast not more than 2% under S's (48 and 120 printed, not judged).
              text label: clip mean luma within 0.5 of S, clip RMS contrast not more than 2% under S's.
  background  t990/bgstab.py on the pair: ratio_own (L's swim in its own mask over S's) at most 1.10 on every seed.
              A miss fails the picture label; on the text label it reads `background: check` (two different pictures).
  detail      sharpness, hair-scale and edge-scale detail at frames 0, 8, 24, 120, L/S; under 0.95 = `detail: check`
              (no hard fail: a person decides).
  seconds     warm call per arm (mean of the timed clips), the stage split, load per clip; text label: L at most 15.0 s.
  load        a timed clip with a 1-minute host load over 16 = `load: retake`.
  pattern     S dddddddd, L LLdddddd, D (text label, seed 44) LLdddddd.     noise: S and L start from the same noise.
Where each measure comes from: seconds and stage split = t1586/rows1586.py (t1573/time1573.py record,
harness/bin/fasth3_ab.py split); flicker = /home/smarton/chat-run/first.py (run with -I, as rows1586.py does) and a
copy of its still-window lines; luma and sharpness = first.py's reading (ffmpeg -pix_fmt gray, Laplacian variance,
16 px border left out); hair-scale and edge-scale = a copy of g(), bands() and cover() of /home/smarton/chat-run/bands.py
(finest and mid band, MARGIN 16: the rows t1402/post1402.sh made and measure1402.py printed); background =
t990/bgstab.py --pairs; the difference video = rows1586.py's filter, two clips side by side.

Exit: 0 everything measured (whatever the verdict), 1 inputs missing (named), 2 a measure step failed (named).
Env, for tests: T1591_ROOT (records), T1591_OUT (rows and work files), T1591_VIDEOS, T1591_KIND=text|picture,
T1591_ARMS=S,L[,D], T1591_SEEDS=44,42,43, T1591_CLIP. To judge another way: T1591_LUMA_FRAMES=0,1,2,4,8,12,24 (the
frames of the luma line; first.py's row goes on to 48 and 120), T1591_BG_RATIO=ratio_own|ratio_mean.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

DATA = "/home/smarton/fasth3/data/t1591"
ROOT = Path(os.environ.get("T1591_ROOT", DATA))
OUT = Path(os.environ.get("T1591_OUT", DATA))
VID = Path(os.environ.get("T1591_VIDEOS", "/home/smarton/fasth3/private/h3-warm-seconds/t1591"))
P = Path("/home/smarton/fasth3/tt-metal/tt-project")
CPU = str(P / "harness/bin/fasth3-cpu")
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
FIRST = "/home/smarton/chat-run/first.py"
BGSTAB = str(P / "t990/bgstab.py")
PIC = "/home/smarton/fasth3/data/t1444/frames/ex4-first.png"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
KINDS = {"text": dict(clip="hmos-n243-f8-t", arms="S,L,D", pic=None, what="text clip"),
         "picture": dict(clip="hex4s-n243-f8-a", arms="S,L", pic=PIC, what="first-picture clip (hedgehog ex4)")}
FLICK_LINE, LUMA_LINE, CONTRAST_LINE, BG_LINE, DETAIL_LINE, LOAD_LINE, TARGET_S, THEN_S = 1.05, 0.5, 0.98, 1.10, 0.95, 16.0, 15.0, 14.7
DARK = (0, 1, 2, 4, 8, 12, 24, 48, 120)  # first.py's luma row
LUMA_FRAMES = tuple(int(t) for t in os.environ.get("T1591_LUMA_FRAMES", "0,1,2,4,8,12,24").split(","))  # the judged ones
LUMA_BESIDE = tuple(t for t in DARK if t not in LUMA_FRAMES)
SOFT, FRAMES, MARGIN = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24), (0, 8, 24, 120), 16  # first.py's sharpness row; the detail rows
BG_KEY = os.environ.get("T1591_BG_RATIO", "ratio_own")  # ratio_own (tasks 1573, 1574, 1581) or ratio_mean (S's mask for both)
VERSION = "2"  # of what _measure prints: a new one makes the kept measures stale
WINDOWS = (("text", (1150, 300, 192)), ("leaves", (0, 270, 192)))  # first.py's: sign text, leaves
X264 = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0 -r 24").split()
FIXED = ("set-up", "forwards", "denoise other", "decode device", "decode joining", "decode other", "other")
FAILED = []  # measure steps that did not work: "<what>: <why>"


# ---- the frame measures of one clip: run as `fasth3-cpu python -I post1591.py _measure CLIP PIC|-` ----
def measure_clip(clip, pic):
    import math

    import numpy as np
    from PIL import Image

    def cover(img, w, h):  # first.py's and bands.py's
        k = max(w / img.width, h / img.height)
        nw, nh = max(w, math.ceil(img.width * k)), max(h, math.ceil(img.height * k))
        x0, y0 = (nw - w) // 2, (nh - h) // 2
        return img.resize((nw, nh), Image.LANCZOS).crop((x0, y0, x0 + w, y0 + h))

    def lap(f):  # first.py's sharpness
        f = f[MARGIN:-MARGIN, MARGIN:-MARGIN]
        return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())

    def g(a, r):  # bands.py's
        fy = np.fft.fftfreq(a.shape[0])[:, None]
        fx = np.fft.rfftfreq(a.shape[1])[None, :]
        return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2 * (np.pi * r) ** 2 * (fx ** 2 + fy ** 2)), s=a.shape).astype(np.float32)

    def bands(y):  # bands.py's finest (hair-scale) and mid (edge-scale) band
        y = y[MARGIN:-MARGIN, MARGIN:-MARGIN]
        b1, b2 = g(y, 0.8), g(y, 1.8)
        return float(np.var(y - b1)), float(np.var(b1 - b2))

    ff = ["ffmpeg", "-v", "error", "-threads", "4", "-i", clip]
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range",
                                   "-of", "json", clip], capture_output=True, text=True, check=True).stdout)["streams"][0]
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(ff + ["-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(-1, h, w)  # first.py's reading
    n = len(y)
    out = {"w": w, "h": h, "frames": n, "mean": [round(float(f.mean()), 4) for f in y], "std": [round(float(f.std()), 4) for f in y]}
    sx, sy = w / 1344.0, h / 768.0
    for name, (x0, y0, q0) in WINDOWS:  # first.py's still windows: frames 24..last, each frame's mean step removed
        a, b, q = int(x0 * sx), int(y0 * sy), int(q0 * sx)
        win = y[24:, b:b + q, a:a + q].astype(np.float32)
        d = win[1:] - win[:-1]
        out[name] = round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 5)
    idx = [k for k in FRAMES if k < n]
    sel = "+".join("eq(n,%d)" % k for k in idx)  # bands.py's reading: the Y plane as stored
    raw = subprocess.run(ff + ["-vf", "select='%s',extractplanes=y" % sel, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    yp = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    out["at"] = {}
    for i, k in enumerate(idx):
        hair, edge = bands(yp[i])
        out["at"][str(k)] = {"sharp": lap(y[k].astype(np.float32)), "hair": hair, "edge": edge}
    out["soft"] = {str(k): lap(y[k].astype(np.float32)) for k in SOFT if k < n}
    if pic:
        rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
        p = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        hair, edge = bands(p if full else 16 + p * 219 / 255)
        out["pic"] = {"mean": float(p.mean()), "std": float(p.std()), "sharp": lap(p), "hair": hair, "edge": edge}
    print(json.dumps(out))


# ---- the commands ----
def sh(cmd, cwd=None):
    return subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)


def keep(work, tag, paths, fn):
    """fn()'s value, kept in work/<tag>.json for as long as the files it was read from keep their size and time."""
    key = VERSION + "|" + "|".join("%s:%d:%d" % (p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    f = work / (tag + ".json")
    if f.exists():
        j = json.loads(f.read_text())
        if j.get("key") == key:
            return j["v"]
    v = fn()
    tmp = work / (tag + ".json.tmp")
    tmp.write_text(json.dumps({"key": key, "v": v}, indent=1))
    tmp.rename(f)
    return v


def step(what, fn):
    """fn(), or None with the reason noted in FAILED: one measure that fails never stops the others."""
    try:
        return fn()
    except Exception as e:
        FAILED.append("%s: %s" % (what, " ".join(str(e).split())[-240:] or type(e).__name__))
        return None


def measure(mp4, pic):
    r = sh([CPU, PY, "-I", __file__, "_measure", mp4, pic or "-"])
    if r.returncode != 0:
        raise RuntimeError(r.stderr or "exit %d" % r.returncode)
    return json.loads(r.stdout.strip().splitlines()[-1])


def first_py(mp4, pic, cwd):
    r = sh([CPU, PY, "-I", FIRST] + ([pic] if pic else []) + [mp4], cwd=cwd)
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", r.stdout)
    if not m:
        raise RuntimeError(r.stderr or "no static line in first.py's output")
    return dict(text=float(m.group(1)), leaves=float(m.group(2)), line=r.stdout.strip().splitlines()[-1])


def bgstab(work, tag, s_mp4, l_mp4):
    pairs, out = work / (tag + ".pairs"), work / (tag + ".jsonl.tmp")
    pairs.write_text("%s %s %s\n" % (tag, s_mp4, l_mp4))
    out.unlink(missing_ok=True)
    r = sh([CPU, PY, "-I", BGSTAB, "--pairs", pairs, "--out", out])
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(r.stderr or "bgstab.py wrote no row")
    return json.loads(out.read_text().strip().splitlines()[-1])


def video(out, s_mp4, l_mp4):
    """S | L in colour on top, each one's frame difference x8 under it, full size (2688x1536)."""
    if out.exists() and out.stat().st_mtime >= max(s_mp4.stat().st_mtime, l_mp4.stat().st_mtime):
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dif = ("format=gbrp,tblend=all_mode=difference,lutrgb=r=min(val*8\\,255):g=min(val*8\\,255):b=min(val*8\\,255),format=yuv420p,"
           "drawtext=fontfile=%s:text='%%s':x=16:y=16:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6" % FONT)
    filt = ("[0:v]split[a0][b0];[1:v]split[a1][b1];[a0]format=yuv420p[c0];[a1]format=yuv420p[c1];[b0]%s[d0];[b1]%s[d1];"
            "[c0][c1]hstack=inputs=2[t];[d0][d1]hstack=inputs=2[b];[t][b]vstack=inputs=2"
            % (dif % "as served - frame difference x8", dif % "low-res first 2 forwards - frame difference x8"))
    tmp = out.with_suffix(".tmp.mp4")
    r = sh([CPU, "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-i", s_mp4, "-i", l_mp4, "-filter_complex", filt, *X264, "-an", tmp])
    if r.returncode != 0 or not tmp.exists():
        raise RuntimeError(r.stderr or "ffmpeg exit %d" % r.returncode)
    tmp.rename(out)
    return str(out)


def crf17(work, mp4, shape):
    """The clip's lossless frames (kept beside a job's records on its own box only) encoded as the 12-02 records were."""
    yuv = mp4.parent / "frames" / (mp4.stem + ".yuv")
    if not yuv.exists() or not shape:
        return None
    out = work / (mp4.stem + "-crf17.mp4")
    if not out.exists() or out.stat().st_mtime < yuv.stat().st_mtime:
        tmp = work / (mp4.stem + "-crf17.tmp.mp4")
        r = sh([CPU, "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                "%dx%d" % (shape[2], shape[1] * 2 // 3), "-r", "24", "-i", yuv, "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                "-pix_fmt", "yuv420p", "-an", tmp])
        if r.returncode != 0:
            raise RuntimeError(r.stderr or "ffmpeg exit %d" % r.returncode)
        tmp.rename(out)
    m = keep(work, out.stem + "-measure", [out], lambda: measure(out, None))
    return {"text": m["text"], "leaves": m["leaves"]}


# ---- the seconds of one clip (rows1586.py's clip()) ----
def runs(pattern):
    out = []
    for ch in pattern:
        if out and out[-1][0] == ch:
            out[-1][1] += 1
        else:
            out.append([ch, 1])
    return out


def seconds(T, label, name, lines, j):
    r = T.record(label, name, lines)
    pat, se = j.get("pattern") or "", r["step_end_s"]
    if pat and len(pat) == len(se):
        r["stage_steps"] = [n for _, n in runs(pat)]
    p = T.fasth3_ab.split(r)
    f = [se[0]] + [se[i] - se[i - 1] for i in range(1, len(se))]
    later, a = {}, 0
    for ch, n in runs(pat if len(pat) == len(se) else "?" * len(se)):
        later.setdefault(ch, []).extend(f[a + 1:a + n] if n > 1 else [])
        a += n
    return dict(call=r["wall_s"], parts={k: round(v, 3) for k, v in p.items()}, forwards=[round(x, 3) for x in f],
                steady={ch: round(statistics.median(v), 3) for ch, v in later.items() if v},
                encodes=round(sum(v for k, v in p.items() if k not in FIXED), 3),
                decode=round(p["decode device"] + p["decode joining"] + p["decode other"], 3), decode_split=bool(r["log"]))


def arm_seconds(cs):
    def mean(fn):
        return statistics.mean(fn(c) for c in cs)

    pat = cs[0]["pattern"]
    steady = {ch: round(statistics.mean(c["steady"][ch] for c in cs if ch in c["steady"]), 3)
              for ch in dict.fromkeys(pat) if any(ch in c["steady"] for c in cs)}
    return dict(clips=len(cs), seeds=[c["seed"] for c in cs], call=round(mean(lambda c: c["call"]), 3), pattern=pat,
                encodes=round(mean(lambda c: c["encodes"]), 3), set_up=round(mean(lambda c: c["parts"]["set-up"]), 3),
                forwards=round(mean(lambda c: c["parts"]["forwards"]), 3), steady=steady,
                denoise_other=round(mean(lambda c: c["parts"]["denoise other"]), 3), decode=round(mean(lambda c: c["decode"]), 3),
                decode_device=round(mean(lambda c: c["parts"]["decode device"]), 3) if all(c["decode_split"] for c in cs) else None,
                decode_joining=round(mean(lambda c: c["parts"]["decode joining"]), 3) if all(c["decode_split"] for c in cs) else None,
                other=round(mean(lambda c: c["parts"]["other"]), 3), load=[min(c["load"] for c in cs), max(c["load"] for c in cs)])


def arm_line(what, a, ref):
    out = "%s (forwards %s): %.2f s warm, mean of %d clip(s), seeds %s" % (what, a["pattern"], a["call"], a["clips"], ",".join(map(str, a["seeds"])))
    if ref and ref is not a:
        out += " (%+.2f s against as served)" % (a["call"] - ref["call"])
    dec = " (device %.2f, joining %.2f)" % (a["decode_device"], a["decode_joining"]) if a["decode_device"] is not None else " (no run.log: not split)"
    return out + " = encodes %.2f + set-up %.2f + forwards %.2f (steady forward: %s) + denoise other %.2f + decode %.2f%s + other %.2f; load %.1f to %.1f" % (
        a["encodes"], a["set_up"], a["forwards"], ", ".join("%s %.2f s" % kv for kv in a["steady"].items()) or "none",
        a["denoise_other"], a["decode"], dec, a["other"], a["load"][0], a["load"][1])


# ---- one label ----
def main(label):
    kind = os.environ.get("T1591_KIND") or ("text" if "hfT" in label else "picture" if "hfP" in label else None)
    if kind not in KINDS:
        print("post1591.py: label %s is neither hfT nor hfP: set T1591_KIND=text|picture" % label)
        return 1
    K = KINDS[kind]
    token, pic = os.environ.get("T1591_CLIP", K["clip"]), K["pic"]
    arms = os.environ.get("T1591_ARMS", K["arms"]).split(",")
    ref, arm, dflt = arms[0], arms[1], (arms[2] if len(arms) > 2 else None)
    seeds = [int(s) for s in os.environ.get("T1591_SEEDS", "44,42,43").split(",")]
    expect = {ref: "dddddddd", arm: "LLdddddd", dflt: "LLdddddd"}
    src, work = ROOT / "out" / label, OUT / "work" / label
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ["T1526_ROOT"] = str(ROOT)
    sys.path.insert(0, str(P / "t1573"))
    import time1573 as T

    lines = T.log_lines(label)[0]
    missing, clips, picname = [], {}, Path(pic).name if pic else None
    if pic and not Path(pic).exists():
        missing.append(pic)

    def name(seed, a):
        return "%s-%s-s%d-arm%s" % (label, token, seed, a)

    # the records and the seconds of every timed clip that is there
    for s, a in [(s, a) for s in seeds for a in (ref, arm)] + ([(seeds[0], dflt)] if dflt else []):
        n = name(s, a)
        if not ((src / (n + ".json")).exists() and (src / (n + ".mp4")).exists()):
            missing.append(n)
            continue
        j = json.loads((src / (n + ".json")).read_text())
        c = dict(name=n, seed=s, arm=a, pattern=j.get("pattern") or "", noise=j.get("noise_sha256") or {}, job=j.get("job"),
                 load=round((j.get("host") or {}).get("load1", float("nan")), 1), frames_sha256=j.get("frames_sha256"),
                 arm_env=j.get("arm_env"), warm_up_clip=j.get("warm_up_clip"), shape=j.get("frames_shape"), mp4=str(src / (n + ".mp4")))
        sec = step("seconds of %s" % n, lambda: seconds(T, label, n, lines, j))
        clips[(s, a)] = dict(c, **(sec or {"call": j.get("call_s")}), split=bool(sec))

    # the picture measures of every seed that has both arms
    rows = {}
    for s in seeds:
        if (s, ref) not in clips or (s, arm) not in clips:
            continue
        row, mp = {}, {a: Path(clips[(s, a)]["mp4"]) for a in (ref, arm)}
        for a in (ref, arm):
            m = step("frame measures of %s" % mp[a].name, lambda: keep(work, mp[a].stem + "-measure", [mp[a]], lambda: measure(mp[a], pic)))
            f = step("first.py on %s" % mp[a].name, lambda: keep(work, mp[a].stem + "-first", [mp[a]], lambda: first_py(mp[a], pic, work / "tmp"))) if pic else None
            if m and f and max(abs(round(m[w], 2) - f[w]) for w in ("text", "leaves")) > 0.0101:
                FAILED.append("flicker of %s: first.py prints %.2f / %.2f, the copy of its formula reads %.3f / %.3f" % (mp[a].name, f["text"], f["leaves"], m["text"], m["leaves"]))
            e = step("crf 17 encode of %s" % mp[a].name, lambda: crf17(work, mp[a], clips[(s, a)]["shape"])) if pic else None
            row[a] = dict(m=m, first=f, crf17=e)
        row["bg"] = step("bgstab.py on seed %d" % s, lambda: keep(work, "bg-s%d" % s, [mp[ref], mp[arm]], lambda: bgstab(work, "bg-s%d" % s, mp[ref], mp[arm])))
        row["video"] = step("difference video of seed %d" % s, lambda: video(VID / ("%s-s%d-%s-vs-%s.mp4" % (label, s, ref, arm)), mp[ref], mp[arm]))
        rows[s] = row

    # ---- the table ----
    L = ["task 1591 rows of %s: HyperFlow 8-step, %s %s, 10 s 1344x768 (243 frames); arm %s (low-res first two forwards) against arm %s (as served), same start noise per seed"
         % (label, K["what"], token, arm, ref),
         "records %s; written %s" % (src, time.strftime("%Y-%m-%d %H:%M %Z")), ""]
    checks, res = {}, {}

    def check(key, word, text):
        checks[key] = dict(word=word, text=text)

    def count(done):
        return "" if done == len(seeds) else " (%d of %d seeds)" % (done, len(seeds))

    # seconds, load, pattern, noise
    L.append("SECONDS (warm call; warm-up clips left out; encodes + set-up + forwards + denoise other + decode + other = the call)")
    by_arm = {a: [clips[(s, a)] for s in seeds if (s, a) in clips and clips[(s, a)]["split"]] for a in (ref, arm)}
    if dflt:
        by_arm[dflt] = [c for c in [clips.get((seeds[0], dflt))] if c and c["split"]]
    sec = {a: arm_seconds(cs) for a, cs in by_arm.items() if cs}
    what = {ref: "%s as served" % ref, arm: "%s low-res first two forwards" % arm, dflt: "%s no low-res key (the tree's default)" % dflt}
    for a in sec:
        L.append("- " + arm_line(what[a], sec[a], sec.get(ref)))
        for c in by_arm[a]:
            L.append("    s%d %s job %s load %.1f call %.3f | %s | forwards %s | %s" % (
                c["seed"], c["name"], c["job"], c["load"], c["call"], " ".join("%s %.3f" % kv for kv in c["parts"].items()),
                " ".join("%.3f" % x for x in c["forwards"]), json.dumps(c["arm_env"])))
    L.append("")
    if kind == "text":
        if arm in sec:
            ok = sec[arm]["call"] <= TARGET_S + 1e-9
            check("seconds", "pass" if ok else "fail", "arm %s %.2f s, target at most %.1f s (12-01 row %.1f s)%s%s" % (
                arm, sec[arm]["call"], TARGET_S, THEN_S, "; as served %.2f s" % sec[ref]["call"] if ref in sec else "", count(sec[arm]["clips"])))
        else:
            check("seconds", "unread", "no timed clip of arm %s" % arm)
    else:
        check("seconds", "reported" if arm in sec and ref in sec else "unread", "no target on the first-picture clip: %s" % ("; ".join(
            "arm %s %.2f s%s" % (a, sec[a]["call"], count(sec[a]["clips"])) for a in sec) or "no timed clip"))
    hot = ["%s %.1f" % (c["name"], c["load"]) for c in clips.values() if not c["load"] <= LOAD_LINE]
    loads = [c["load"] for c in clips.values()]
    check("load", "retake" if hot else "ok" if clips else "unread", ("over %.0f on %d of %d timed clips: %s" % (LOAD_LINE, len(hot), len(clips), ", ".join(hot))) if hot
          else "1-minute host load at most %.1f on %d timed clips (line %.0f)" % (max(loads, default=0), len(clips), LOAD_LINE) if clips else "no timed clip")
    bad = ["%s %s (wanted %s)" % (c["name"], c["pattern"] or "none", expect[c["arm"]]) for c in clips.values() if c["pattern"] != expect[c["arm"]]]
    same = ""
    if dflt and (seeds[0], dflt) in clips and (seeds[0], arm) in clips:
        d, l = clips[(seeds[0], dflt)], clips[(seeds[0], arm)]
        same = "; arm %s (no key) shows %s on seed %d, its frames' hash %s arm %s's (reported only)" % (
            dflt, d["pattern"], seeds[0], "equals" if d["frames_sha256"] and d["frames_sha256"] == l["frames_sha256"] else "differs from", arm)
    check("pattern", "fail" if bad else "pass" if clips else "unread", ("; ".join(bad) if bad else "%d timed clips show their arm's forwards (%s)" % (
        len(clips), ", ".join("%s %s" % (a, expect[a]) for a in arms))) + same)
    pairs = [s for s in seeds if (s, ref) in clips and (s, arm) in clips]
    odd = [s for s in pairs if not clips[(s, ref)]["noise"] or clips[(s, ref)]["noise"] != clips[(s, arm)]["noise"]]
    check("noise", "fail" if odd else "pass" if pairs else "unread", ("NOT the same start noise on seed %s: its rows are no rows" % ", ".join(map(str, odd))) if odd
          else "%s and %s start from the same noise on seed %s" % (ref, arm, ", ".join(map(str, pairs)) or "none"))

    # flicker
    fl = {}
    for s, r in rows.items():
        a, b = r[ref]["m"], r[arm]["m"]
        if a and b and a["text"] > 0 and a["leaves"] > 0:
            fl[s] = dict(S=[a["text"], a["leaves"]], L=[b["text"], b["leaves"]], ratio=[b["text"] / a["text"], b["leaves"] / a["leaves"]])
            fl[s]["pass"] = max(fl[s]["ratio"]) <= FLICK_LINE + 1e-9
    L.append("FLICKER (first.py's still windows, mean change per frame in grey levels, frames 24 to last; sign text 1150,300,192 and leaves 0,270,192%s)"
             % ("" if pic else "; a text clip has no still picture under these windows: reported, not judged"))
    L.append("seed | sign text %s  %s  %s/%s | leaves %s  %s  %s/%s | line %.2fx" % (ref, arm, arm, ref, ref, arm, arm, ref, FLICK_LINE))
    for s, f in fl.items():
        L.append("%4d |          %.3f  %.3f  %.3f |        %.3f  %.3f  %.3f | %s" % (
            s, f["S"][0], f["L"][0], f["ratio"][0], f["S"][1], f["L"][1], f["ratio"][1], ("passes" if f["pass"] else "FAILS") if pic else "not judged"))
        for a in (ref, arm):
            if rows[s][a]["first"]:
                L.append("       first.py %s: %s" % (a, rows[s][a]["first"]["line"]))
            if rows[s][a]["crf17"]:
                L.append("       %s from its lossless frames at x264 veryfast crf 17: sign text %.3f, leaves %.3f" % (a, rows[s][a]["crf17"]["text"], rows[s][a]["crf17"]["leaves"]))
    served = ("AS SERVED (arm %s) on the sign-text window, the clip as exported: %s" if pic else
              "AS SERVED (arm %s) in first.py's two windows, the clip as exported; a text clip has no sign and no still picture there, so this is "
              "motion, not the sign-text reading (that one is on the first-picture label): %s") % (ref, "; ".join(
                  "seed %d %.2f (leaves %.2f)" % (s, f["S"][0], f["S"][1]) for s, f in fl.items()) or "no clip measured")
    c17 = ["seed %d %.2f (leaves %.2f)" % (s, r[ref]["crf17"]["text"], r[ref]["crf17"]["leaves"]) for s, r in rows.items() if r[ref]["crf17"]]
    if pic:
        served += ". The same frames encoded as the 12-02 records were (lossless frames, x264 veryfast crf 17): " + (
            "; ".join(c17) if c17 else "not read, the lossless frames are not beside the records")
    L += [served, ""]
    if not pic:
        check("flicker", "n/a", "text clips: judged on the first-picture label; windows reported above")
    elif not fl:
        check("flicker", "unread", "no pair measured")
    else:
        miss = [s for s, f in fl.items() if not f["pass"]]
        check("flicker", "fail" if miss else "pass", "%s/%s sign text and leaves: %s; line %.2fx on both windows%s%s" % (
            arm, ref, "; ".join("seed %d %.2fx and %.2fx" % (s, f["ratio"][0], f["ratio"][1]) for s, f in fl.items()), FLICK_LINE,
            ", missed on seed %s" % ", ".join(map(str, miss)) if miss else "", count(len(fl))))

    # luma and contrast
    lu = {}
    for s, r in rows.items():
        a, b = r[ref]["m"], r[arm]["m"]
        if not (a and b):
            continue
        e = dict(mean=[statistics.mean(a["mean"]), statistics.mean(b["mean"])], contrast=[statistics.mean(a["std"]), statistics.mean(b["std"])])
        e["d_mean"], e["contrast_ratio"] = e["mean"][1] - e["mean"][0], e["contrast"][1] / e["contrast"][0]
        if pic:
            pm = a["pic"]["mean"]
            e["frames"] = {t: dict(S=a["mean"][t] - pm, L=b["mean"][t] - pm, d=b["mean"][t] - a["mean"][t], contrast=b["std"][t] / a["std"][t])
                           for t in LUMA_FRAMES + LUMA_BESIDE if t < min(a["frames"], b["frames"])}
            j = [v for t, v in e["frames"].items() if t in LUMA_FRAMES]
            e["worst_d"], e["worst_contrast"] = max((abs(v["d"]) for v in j)), min(v["contrast"] for v in j)
            e["worst_at"] = next(t for t, v in e["frames"].items() if t in LUMA_FRAMES and abs(v["d"]) == e["worst_d"])
            e["over"] = [t for t, v in e["frames"].items() if t in LUMA_FRAMES and (abs(v["d"]) > LUMA_LINE + 1e-9 or v["contrast"] < CONTRAST_LINE - 1e-9)]
            e["pass"] = e["worst_d"] <= LUMA_LINE + 1e-9 and e["worst_contrast"] >= CONTRAST_LINE - 1e-9
        else:
            e["pass"] = abs(e["d_mean"]) <= LUMA_LINE + 1e-9 and e["contrast_ratio"] >= CONTRAST_LINE - 1e-9
        lu[s] = e
    if pic:
        L.append("LUMA (frame mean luma minus the start picture's, grey levels, first.py's reading; judged at frames %s: %s within %.1f of %s, RMS contrast at least %.2fx; %s beside)"
                 % (",".join(map(str, LUMA_FRAMES)), arm, LUMA_LINE, ref, CONTRAST_LINE, ",".join(map(str, LUMA_BESIDE))))
        for s, e in lu.items():
            for k, lab in (("S", "%s luma - picture" % ref), ("L", "%s luma - picture" % arm), ("d", "%s - %s" % (arm, ref)), ("contrast", "RMS contrast %s/%s" % (arm, ref))):
                L.append("%4d | %-22s | %s" % (s, lab, "  ".join("f%d %+.2f" % (t, v[k]) if k != "contrast" else "f%d %.3f" % (t, v[k]) for t, v in e["frames"].items())))
            L.append("     | whole clip: mean luma %s %.2f, %s %.2f (%+.2f); RMS contrast %.2f, %.2f (%.3fx) | %s" % (
                ref, e["mean"][0], arm, e["mean"][1], e["d_mean"], e["contrast"][0], e["contrast"][1], e["contrast_ratio"], "passes" if e["pass"] else "FAILS"))
    else:
        L.append("LUMA (whole clip, first.py's reading: mean luma within %.1f grey levels of %s, RMS contrast = a frame's luma spread, mean of the frames, at least %.2fx)" % (LUMA_LINE, ref, CONTRAST_LINE))
        for s, e in lu.items():
            L.append("%4d | mean luma %s %.2f, %s %.2f (%+.2f) | RMS contrast %.2f, %.2f (%.3fx) | %s" % (
                s, ref, e["mean"][0], arm, e["mean"][1], e["d_mean"], e["contrast"][0], e["contrast"][1], e["contrast_ratio"], "passes" if e["pass"] else "FAILS"))
    L.append("")
    if not lu:
        check("luma", "unread", "no pair measured")
    else:
        miss = [s for s, e in lu.items() if not e["pass"]]
        each = "; ".join(("seed %d largest %s - %s %.2f at frame %d, lowest contrast %.3fx%s" % (
            s, arm, ref, e["worst_d"], e["worst_at"], e["worst_contrast"], " (over the line at frame %s)" % ",".join(map(str, e["over"])) if e["over"] else "")) if pic
                         else "seed %d mean luma %+.2f, contrast %.3fx" % (s, e["d_mean"], e["contrast_ratio"]) for s, e in lu.items())
        check("luma", "fail" if miss else "pass", "%s; line %.1f grey levels and %.2fx%s%s%s" % (
            each, LUMA_LINE, CONTRAST_LINE, " at frames %s" % ",".join(map(str, LUMA_FRAMES)) if pic else "",
            ", missed on seed %s" % ", ".join(map(str, miss)) if miss else "", count(len(lu))))

    # background
    bg = {}
    L.append("BACKGROUND (t990/bgstab.py: swim of the static background, px a frame; ratio_own = %s in its own mask over %s in its own, ratio_mean = both in %s's mask; judged: %s at most %.2f on every seed)"
             % (arm, ref, ref, BG_KEY, BG_LINE))
    for s, r in rows.items():
        b = r["bg"]
        if not b:
            continue
        if not b.get("valid") or b.get("ratio_own") is None or b.get(BG_KEY) is None:
            bg[s] = dict(valid=False, why=b.get("why") or "no textured static background in a mask")
            L.append("%4d | not read: bgstab.py calls the pair not valid (%s)" % (s, bg[s]["why"]))
            continue
        d, a = b["dense"], b["arm"]
        own = a.get("own") or {}
        bg[s] = dict(valid=True, ratio_own=b["ratio_own"], ratio_mean=b.get("ratio_mean"), swim_S=d["swim_mean"], swim_L_own=own.get("swim_mean"),
                     swim_L_in_S_mask=a["swim_mean"], static_S=d.get("static_frac"), static_L=a.get("static_frac"), cam_S=d.get("cam_px"),
                     cam_L=own.get("cam_px"), mask_iou=a.get("mask_iou"), stride=d.get("stride"))
        bg[s]["judged"], bg[s]["pass"] = b[BG_KEY], b[BG_KEY] <= BG_LINE + 1e-9
        L.append("%4d | swim %s %.3f, %s %.3f (own mask) = ratio_own %.3f; in %s's mask %.3f = ratio_mean %.3f | static share %s, %s | camera px a frame %s, %s | mask overlap %s | %s" % (
            s, ref, d["swim_mean"], arm, own.get("swim_mean", float("nan")), b["ratio_own"], ref, a["swim_mean"], b.get("ratio_mean", float("nan")),
            d.get("static_frac"), a.get("static_frac"), d.get("cam_px"), own.get("cam_px"), a.get("mask_iou"), "passes" if bg[s]["pass"] else "FAILS"))
    L.append("")
    read = {s: e for s, e in bg.items() if e["valid"]}
    blind = ["seed %d (%s)" % (s, e["why"]) for s, e in bg.items() if not e["valid"]]
    if not read:
        check("background", "n/a" if blind and not pic else "unread", "bgstab.py read no pair" + (": " + "; ".join(blind) if blind else ""))
    else:
        miss = [s for s, e in read.items() if not e["pass"]]
        other = "ratio_mean" if BG_KEY == "ratio_own" else "ratio_own"
        # a text clip: the two arms are two pictures (other layout, other camera), so a miss is for a person to look at, no hard fail
        check("background", ("fail" if pic else "check") if miss else "pass", "%s %s; line %.2f%s%s%s%s" % (
            BG_KEY, "; ".join("seed %d %.3f (swim %.3f against %.3f px a frame; %s %.3f)" % (
                s, e["judged"], e["swim_L_own"] if BG_KEY == "ratio_own" else e["swim_L_in_S_mask"], e["swim_S"], other,
                e[other] if e[other] is not None else float("nan")) for s, e in read.items()), BG_LINE,
            ", missed on seed %s" % ", ".join(map(str, miss)) if miss else "",
            "" if pic else "; text clip, the arms differ in layout and camera (static share %s; camera px a frame %s; mask overlap %s): a person decides" % (
                ", ".join("%s/%s" % (e["static_S"], e["static_L"]) for e in read.values()), ", ".join("%s/%s" % (e["cam_S"], e["cam_L"]) for e in read.values()),
                ", ".join(str(e["mask_iou"]) for e in read.values())),
            "; not read: " + "; ".join(blind) if blind else "", count(len(read))))

    # detail
    de, low = {}, []
    names = (("sharp", "sharpness"), ("hair", "hair-scale"), ("edge", "edge-scale"))
    L.append("DETAIL at frames %s (sharpness = variance of the Laplacian, first.py; hair-scale and edge-scale = bands.py's finest and mid band; 16 px border left out; %s; %s/%s under %.2f is flagged)"
             % (", ".join(map(str, FRAMES)), "each as a share of the start picture's" if pic else "no start picture: the clip's own values", arm, ref, DETAIL_LINE))
    for s, r in rows.items():
        a, b = r[ref]["m"], r[arm]["m"]
        if not (a and b):
            continue
        de[s] = {}
        for k, lab in names:
            row = {}
            for t in FRAMES:
                if str(t) in a["at"] and str(t) in b["at"]:
                    div = a["pic"][k] if pic else 1.0
                    x, y = a["at"][str(t)][k] / div, b["at"][str(t)][k] / div
                    row[t] = dict(S=x, L=y, ratio=y / x)
                    if y / x < DETAIL_LINE:
                        low.append("seed %d %s frame %d %.2fx" % (s, lab, t, y / x))
            de[s][k] = row
            num = "%.3f" if pic else "%.4g"
            L.append("%4d | %-10s | %s" % (s, lab, " | ".join(("f%d %s " + num + " %s " + num + " = %.3fx") % (t, ref, v["S"], arm, v["L"], v["ratio"]) for t, v in row.items())))
        soft = {int(t): b["soft"][t] / a["soft"][t] for t in a["soft"] if t in b["soft"]}  # first.py's first-frames sharpness row
        de[s]["sharp_first_frames"] = soft
        low += ["seed %d first-frames sharpness frame %d %.2fx" % (s, t, v) for t, v in soft.items() if v < DETAIL_LINE and t not in FRAMES]
        L.append("%4d | sharpness %s/%s at first.py's first frames | %s" % (s, arm, ref, "  ".join("f%d %.3f" % tv for tv in soft.items())))
    L.append("")
    if not de:
        check("detail", "unread", "no pair measured")
    else:
        check("detail", "check" if low else "ok", ("%s under %.2fx %s on: %s" % (arm, DETAIL_LINE, ref, "; ".join(low)) if low else
              "no row of %s under %.2fx %s (lowest %.3fx)" % (arm, DETAIL_LINE, ref, min(
                  [v["ratio"] for d in de.values() for k, _ in names for v in d[k].values()] + [v for d in de.values() for v in d["sharp_first_frames"].values()]))) + count(len(de)))

    vids = {s: r["video"] for s, r in rows.items() if r["video"]}
    check("video", "written" if vids else "none", "%s | %s in colour over each one's frame difference x8 (2688x1536, x264 veryfast crf 17)%s: %s" % (
        ref, arm, count(len(vids)), " ".join(vids.values()) or "none"))
    if missing:
        check("inputs", "missing", ", ".join(missing))
    if FAILED:
        check("steps", "failed", "; ".join(FAILED))

    # ---- the verdict ----
    hard = [k for k in ("flicker", "luma", "background", "pattern", "noise") if checks[k]["word"] == "fail"]
    if checks["seconds"]["word"] == "fail" and checks["load"]["word"] == "ok":
        hard.append("seconds")
    wait = (["inputs missing: " + ", ".join(missing)] if missing else []) + (["steps failed: " + "; ".join(FAILED)] if FAILED else [])
    wait += ["%s not read" % k for k in ("flicker", "luma", "background", "seconds", "pattern", "noise", "detail") if checks[k]["word"] == "unread"]
    if kind == "text" and checks["load"]["word"] == "retake":
        wait.append("the seconds were taken under a host load over %.0f: retake" % LOAD_LINE)
    beside = ("; detail: check (a person decides)" if checks["detail"]["word"] == "check" else "") + (
        "; background: check (a person decides)" if checks["background"]["word"] == "check" else "") + (
        "; load: retake (the seconds only)" if kind != "text" and checks["load"]["word"] == "retake" else "")
    if hard:
        word, why = "fail", ", ".join("%s (%s)" % (k, checks[k]["text"]) for k in hard) + ("; also " + "; ".join(wait) if wait else "")
    elif wait:
        word, why = "incomplete", "; ".join(wait)
    else:
        word, why = "pass", "; ".join("%s %s" % (k, checks[k]["word"]) for k in ("flicker", "luma", "background", "seconds", "pattern", "noise"))
    L += ["%s: %s %s" % (k, c["word"], c["text"]) for k, c in checks.items()]
    L.append("VERDICT %s %s: %s%s" % (label, word, why, beside))

    res.update(label=label, kind=kind, clip=token, records=str(src), arms=dict(ref=ref, arm=arm, default=dflt), seeds=seeds, missing=missing,
               failed=FAILED, lines=dict(flicker=FLICK_LINE, luma=LUMA_LINE, contrast=CONTRAST_LINE, background=BG_LINE, detail=DETAIL_LINE,
                                         load=LOAD_LINE, target_s=TARGET_S), luma_frames=LUMA_FRAMES, background_judged=BG_KEY,
               clips={c["name"]: c for c in clips.values()}, seconds=sec, flicker=fl, luma=lu, background=bg, detail=de, videos=vids,
               first_py={s: {a: r[a]["first"] for a in (ref, arm)} for s, r in rows.items()},
               crf17={s: {a: r[a]["crf17"] for a in (ref, arm)} for s, r in rows.items()},
               bgstab_rows={s: r["bg"] for s, r in rows.items()}, checks=checks, verdict=dict(word=word, why=why + beside))
    for ext, text in ((".txt", "\n".join(L) + "\n"), (".json", json.dumps(res, indent=1) + "\n")):
        tmp = OUT / ("rows-%s%s.tmp" % (label, ext))
        tmp.write_text(text)
        tmp.rename(OUT / ("rows-%s%s" % (label, ext)))
    print(served)
    print("\n".join(L[-len(checks) - 1:]))
    print("Table: %s" % (OUT / ("rows-%s.txt" % label)))
    return 1 if missing else 2 if FAILED else 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_measure":
        measure_clip(sys.argv[2], None if sys.argv[3] == "-" else sys.argv[3])
        sys.exit(0)
    if len(sys.argv) != 2:
        sys.exit(__doc__.strip())
    try:  # started under fasth3-cpu by mistake: give its lock back, each step below takes it itself
        if "/fasth3-score/cpu." in os.readlink("/proc/self/fd/8"):
            os.close(8)
    except OSError:
        pass
    sys.exit(main(sys.argv[1]))
