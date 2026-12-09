#!/usr/bin/env python3
"""qualtab1574.py: the Python half of qual1574.sh (task 1574's picture rows; the row code is t1526/qual1526.sh's and,
for the first-keyframe cell, t1488/qual1488.sh's). CPU only, run under fasth3-cpu with python -I.
  qualtab1574.py first <out>/<OFF label>/<clip> <out>/<arm label>/<clip>   one pair's first pass, json on stdout
  qualtab1574.py table     <out>/QUAL-1574.txt and QUAL-1574.json from the tools' outputs in <out>/pairs1574/work/
Per cell and arm (ON = 2c / 2f, the base with the driver's own rung = 2b / 2e, DENSE2) against OFF from the same
start noise: the first pass, the picture lines of RULE-port-add-1574.txt, bgstab ratio_own on every seed, the audio
lines (t1526/audio1526.py's measure). A clip whose bytes (frames, audio) are another measured clip's is not measured
again (work/same/<clip>.txt names its twin): its rows are the twin's, and against OFF itself they read SAME.
Labels, root and output: lib1574.py's environment.
"""
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1526")
import lib1574 as L  # noqa: E402

W = L.WORK
SAME = "SAME"
OUT, ROWS, CACHE, SOUND, FS, ALIAS = [], {}, {}, {}, {}, {}
WHY = {"text": "no method.py output", "leaves": "no method.py output", "pulse": "no pulse1432.py output",
       "still": "no method.py output, or no still pixel", "held": "no cadence.py output",
       "kept_min": "no bgkept.py output", "max_over_median": "no steps1429.py output",
       "psnr_first_vs_start_picture": "no start picture in this request", "lufs": "no loudness figure",
       "clipped": "no .audio.npy", "floor": "no .audio.npy"}


def first(dn, sp):
    """The first pass of one pair, as qual1526.sh takes it: luma PSNR of the lossless frames, PCC of the denoised
    latent (.rows.npy), cosine of the sound (.audio.npy), and what the two records say of the arms."""
    import numpy as np

    def rec(p):
        v = json.load(open(p + ".json"))
        return v[0] if isinstance(v, list) else v

    def fr(p, ext):
        return os.path.join(os.path.dirname(p), "frames", os.path.basename(p) + ext)

    rd, rp = rec(dn), rec(sp)
    nd, ns = rd.get("noise_sha256"), rp.get("noise_sha256")
    eq = bool(nd) and nd == ns and (all(nd.values()) if isinstance(nd, dict) else True)
    out = {"noise_dense": nd, "noise_sparse": ns, "noise_equal": eq}
    keys = ("job", "tree", "sol_schedule", "vsa_sparsity", "dynamic_length", "forwards", "call_s", "noise_error",
            "bucket", "buckets_seen", "extra_rungs", "frames_sha256", "audio_sha256")
    for k, r in (("dense", rd), ("sparse", rp)):
        out[k] = {x: r.get(x) for x in keys}
    sh = rd.get("frames_shape") or [0, 1152, 1344]
    w, h = int(sh[2]), int(sh[1]) * 2 // 3
    fs = w * h * 3 // 2
    a, b = np.memmap(fr(dn, ".yuv"), np.uint8, "r"), np.memmap(fr(sp, ".yuv"), np.uint8, "r")
    if a.size == b.size and a.size and a.size % fs == 0:
        per = []
        for i in range(a.size // fs):
            d = a[i * fs:i * fs + w * h].astype(np.float32) - b[i * fs:i * fs + w * h].astype(np.float32)
            mse = float(np.mean(d * d, dtype=np.float64))
            per.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
        out.update(frames=len(per), psnr_mean=round(float(np.mean(per)), 2), psnr_min=round(float(np.min(per)), 2),
                   psnr_min_at=int(np.argmin(per)))
    else:
        out["psnr_why"] = "frame files differ in size or are not whole %dx%d frames (%d and %d bytes)" % (
            w, h, a.size, b.size)
    for key, ext, f in (("pcc_latent", ".rows.npy", lambda p, e: p + e), ("audio_cos", ".audio.npy", fr)):
        try:
            x, y = (np.load(f(p, ext)).astype(np.float64).ravel() for p in (dn, sp))
            if x.size != y.size:
                out[key + "_why"] = "sizes differ (%d and %d)" % (x.size, y.size)
            elif key == "pcc_latent":
                out[key] = round(float(np.corrcoef(x, y)[0, 1]), 5)
            else:
                out[key] = round(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)), 5)
        except Exception as e:
            out[key + "_why"] = ("%s: %s" % (type(e).__name__, e))[:120]
    print(json.dumps(out))
    return 0


def say(s=""):
    OUT.append(s)


def jload(p):
    try:
        v = json.load(open(p))
        return v[0] if isinstance(v, list) and v else v
    except Exception:
        return None


def jlines(p):
    try:
        return [json.loads(x) for x in open(p) if x.strip().startswith("{")]
    except Exception:
        return []


def text(p):
    try:
        return open(p).read()
    except Exception:
        return ""


def real(n):
    """The clip whose tool outputs are this clip's: itself, or the twin work/same/<clip>.txt names."""
    seen = set()
    while n in ALIAS and n not in seen:
        seen.add(n)
        n = ALIAS[n]
    return n


def clip(name):
    """The measures of one clip from the tools' own outputs (qual1526.sh's and qual1488.sh's reading of them)."""
    n = real(name)
    if n in CACHE:
        return CACHE[n]
    r = {}
    m = jload(W / "method" / (n + "-raw.json")) or {}
    r["text"], r["leaves"] = m.get("static_text"), m.get("static_leaves")
    r["still"] = m.get("static_still") if m.get("static_still") == m.get("static_still") else None
    pu = jlines(W / "pulse" / (n + ".jsonl"))
    if pu:
        r["pulse"] = (pu[-1].get("still") or {}).get("amp")
        r["pulse_why"] = None if pu[-1].get("still") else "pulse1432: under 2000 still pixels in this clip"
        r["pulse_box"], r["pulse_sign"] = (pu[-1].get("fur") or {}).get("amp"), (pu[-1].get("sign") or {}).get("amp")
    try:
        rows = text(W / "pf-fur" / (n + "-raw.txt")).splitlines()
        fr = [x for x in rows if x.strip().startswith("frame")][0].split(":", 1)[1].split()
        de = [x for x in rows if x.strip().startswith("detail")][0].split(":", 1)[1].split()
        for f, v in zip(fr, de):
            r["fur" + f] = float(v)
    except Exception:
        pass
    h = re.search(r"held (\d+)%", text(W / "cadence" / (n + "-raw.txt")))
    if h:
        r["held"] = float(h.group(1))
    b = jlines(W / "bgkept" / (n + "-raw.json"))
    if b:
        r["kept_min"] = b[-1].get("kept_min")
    for row in text(W / "dark" / (n + "-raw.txt")).splitlines():
        if "mean Y" in row:
            for f, y in re.findall(r"f(\d+) ([\d.]+)/", row):
                r["Y" + f] = float(y)
    s = jload(W / "steps" / (n + ".json")) or {}
    for key in ("max_over_median", "psnr_first_vs_start_picture", "pcc_vs_S", "psnr_vs_S_mean"):
        r[key] = s.get(key)
    CACHE[n] = r
    return r


def audio_file(n):
    """The clip's sound: the script's link, else the driver's own file under its label."""
    p = W / "fr" / (n + ".aud.npy")
    for a in [a for c in L.CELLS.values() for a in c["arms"] + c["beside"]] if not p.exists() else []:
        q = L.CLIPS / a[2] / "frames" / (n + ".audio.npy")
        if n.startswith(a[2] + "-") and q.exists():
            return q
    return p


def sound(name):
    """audio1526.py's measure of one clip's sound (work/fr/<clip>.aud.npy, a link to the driver's .audio.npy)."""
    n = real(name)
    if n not in SOUND:
        SOUND[n] = {}
        try:
            import audio1526
            import numpy as np
            x, fs = np.load(audio_file(n)), int(FS.get(n) or FS.get(name) or audio1526.RATE)
            if "method" not in SOUND:
                SOUND["method"] = audio1526.pick(x, fs)[0] or ""
            m = audio1526.measure(x, fs, SOUND["method"])
            SOUND[n] = {"lufs": m["lufs"], "clipped": 100 * m["clipped"], "floor": m["floor"]}
        except Exception as e:
            SOUND[n] = {k + "_why": ("%s: %s" % (type(e).__name__, e))[:90] for k in ("lufs", "clipped", "floor")}
    return SOUND[n]


def names(c, key, s):
    """(OFF's clip, the arm's clip) of one cell, arm key and seed."""
    tok = L.CELLS[c]["token"]
    return L.clip_name(L.arm(c, "off")[2], tok, s), L.clip_name(L.arm(c, key)[2], tok, s)


def recs(c, key, s):
    d, p = names(c, key, s)
    return L.load(L.arm(c, "off")[2], d), L.load(L.arm(c, key)[2], p)


def fpass(c, key, s):
    """The pair's first-pass record; {'same': True} when the arm's bytes are OFF's; None when it was not measured."""
    d, p = names(c, key, s)
    rd, rp = recs(c, key, s)
    if rd is None or rp is None:
        return None
    a, b = rd.get("noise_sha256"), rp.get("noise_sha256")
    eq = bool(a) and a == b and (all(a.values()) if isinstance(a, dict) else True)
    if real(p) == d:
        return {"same": True, "noise_equal": eq}
    fp = jload(W / "first" / (real(p) + ".json"))
    return dict(fp, noise_equal=eq) if fp else None


def val(c, key, mkey, src=clip):
    def g(s):
        d, p = names(c, key, s)
        fp = fpass(c, key, s)
        if not fp:
            return "pair not measured"
        if not fp["noise_equal"]:
            return "start noise differs: the pair is not a row"
        dv = src(d).get(mkey)
        if fp.get("same"):
            return (SAME, dv)
        a = src(p)
        if a.get(mkey) is None or dv is None:
            return a.get(mkey + "_why") or src(d).get(mkey + "_why") or WHY.get(mkey, "no tool output: see the log")
        return a[mkey], dv
    return g


def over(kind, x, p, d):
    """How far the arm is outside the line (above 0 = outside). ratio: p <= x * d; le: p <= d; gt / ge: p not lower
    than d by x or more / by more than x; abs: within x of d; up: not more than x above d."""
    if kind == "ratio":
        return p - x * d
    if kind == "le":
        return p - d
    if kind == "up":
        return p - d - x
    if kind == "abs":
        return abs(p - d) - x
    return d - x - p


def ok(kind, x, p, d):
    v = round(over(kind, x, p, d), 6)
    return v < 0 if kind == "gt" else v <= 1e-9


def line(name, cells, mean, thr, verdict, why=None):
    say("%-42s" % name + "".join("%17s" % c for c in cells) + "%17s  %-40s %s" % (mean, thr, verdict)
        + ("   [n/a: %s]" % why if why else ""))


def emit(rid, name, get, nd, kind=None, x=None, how="mean", thr="posted, no threshold"):
    """A row of arm/OFF cells; how: 'mean' = judged on the three-seed mean (a seed that misses alone gets a *),
    'both' = every seed and the mean. A judged row goes to QUAL-1574.json under its id."""
    cells, ps, ds, bad, why, read, worst = [], [], [], [], None, 0, None
    for s in L.SEEDS:
        v = get(s)
        if isinstance(v, str):
            cells.append("n/a")
            why = why or "s%d: %s" % (s, v)
            continue
        read += 1
        if v[0] is SAME:
            cells.append(SAME)
            if v[1] is not None:
                ps.append(v[1])
                ds.append(v[1])
            continue
        p, d = v
        miss = bool(kind) and not ok(kind, x, p, d)
        ps.append(p)
        ds.append(d)
        bad += [s] if miss else []
        if kind and how != "mean":
            worst = max(over(kind, x, p, d), worst if worst is not None else -1e9)
        cells.append("%.*f/%.*f" % (nd, p, nd, d) + ("*" if miss else ""))
    row = dict(name=name, kind=kind, x=x, how=how, thr=thr, seeds=read, why=why, arm=None, off=None, miss_by=None)
    if not read:
        row["verdict"] = verdict = "n/a" if kind else "-"
        line(name, cells, "n/a", thr, verdict, why)
    elif not ps:
        row["verdict"] = "HOLD" if kind else "-"
        verdict = row["verdict"] + (" (%d of %d seeds)" % (read, len(L.SEEDS)) if kind and read < len(L.SEEDS) else "")
        line(name, cells, SAME, thr, verdict, why)
    else:
        mp, md = sum(ps) / len(ps), sum(ds) / len(ds)
        verdict = "-"
        if kind:
            good = ok(kind, x, mp, md) and (how == "mean" or not bad)
            row["verdict"] = "HOLD" if good else "MISS"
            verdict = row["verdict"] + (" (%d of %d seeds)" % (read, len(L.SEEDS)) if read < len(L.SEEDS) else "")
            if not good:
                row["miss_by"] = max(over(kind, x, mp, md), worst if worst is not None else -1e9)
        row.update(arm=mp, off=md)
        line(name, cells, "%.*f/%.*f" % (nd, mp, nd, md), thr, verdict, why)
    if kind:
        ROWS[rid] = row


def firstpass(c, key):
    fps = [fpass(c, key, s) for s in L.SEEDS]

    def one(name, k, nd, extra=None):
        cells, vals, why = [], [], None
        for s, fp in zip(L.SEEDS, fps):
            v = (fp or {}).get(k)
            if fp and fp.get("same"):
                cells.append(SAME)
            elif v is None:
                cells.append("n/a")
                why = why or "s%d: " % s + ("pair not measured" if not fp else fp.get(k + "_why") or (
                    fp.get("psnr_why") if k == "psnr_mean" else None) or "not in the first-pass record")
            else:
                vals.append(v)
                cells.append("%.*f" % (nd, v) + (extra(fp) if extra else ""))
        mean = "%.*f" % (nd, sum(vals) / len(vals)) if vals else SAME if SAME in cells else "n/a"
        line(name, cells, mean, "posted, decides nothing", "-", why)

    twins = []
    for s in L.SEEDS:
        d, p = names(c, key, s)
        t = real(p)
        twins.append("n/a" if fpass(c, key, s) is None else "differ" if t == p else "SAME as OFF" if t == d
                     else "= " + t.split("-" + L.CELLS[c]["token"])[0][-13:])
    line("bytes (frames, audio sha256)", twins, "", "a SAME clip is not measured again", "-")
    eq = [None if fp is None else fp["noise_equal"] for fp in fps]
    verdict = ("n/a" if all(e is None for e in eq) else "MISS" if any(e is False for e in eq) else "HOLD"
               + ("" if all(eq) else " (%d of %d seeds)" % (sum(1 for e in eq if e), len(eq))))
    line("valid arm: start noise sha256", ["n/a" if e is None else "equal" if e else "DIFFERS" for e in eq], "",
         "equal to OFF's, else run again", verdict)
    ROWS["noise"] = dict(name="start noise sha256 equal to OFF's", verdict=verdict.split()[0], kind="valid",
                         seeds=sum(1 for e in eq if e is not None), arm=None, off=None, miss_by=None, why=None)
    want = (L.arm(c, key)[3], L.arm(c, "off")[3])
    bk = []
    for s in L.SEEDS:
        rd, rp = recs(c, key, s)
        bk.append(None if rd is None or rp is None else (rp.get("bucket"), rd.get("bucket")))
    verdict = ("n/a" if all(b is None for b in bk) else "MISS" if any(b is not None and b != want for b in bk)
               else "HOLD" + ("" if None not in bk else " (%d of %d seeds)" % (sum(1 for b in bk if b), len(bk))))
    line("valid arm: bucket (padded length)", ["n/a" if b is None else "%s/%s" % b + ("" if b == want else "*")
                                               for b in bk], "", "%s/%s, else run again" % want, verdict)
    ROWS["bucket"] = dict(name="bucket %s (OFF %s)" % want, verdict=verdict.split()[0], kind="valid",
                          seeds=sum(1 for b in bk if b), arm=None, off=None, miss_by=None, why=None)
    one("first pass: luma PSNR dB (min)", "psnr_mean", 2, lambda fp: " (%.1f)" % fp.get("psnr_min"))
    one("first pass: PCC denoised latent", "pcc_latent", 4)
    emit("", "first pass: PCC frames (steps1429)",
         lambda s: (lambda v: v if isinstance(v, str) or v[0] is SAME else (v[0], 1.0))(val(c, key, "pcc_vs_S")(s)),
         4, thr="posted (arm / OFF against itself)")
    one("first pass: audio cosine", "audio_cos", 4)


def background(c, key):
    """bgstab.py ratio_own of the arm over OFF. RULE-port-add-1574: at most 1.10 on every seed; a seed outside the
    sheet's rule (ratio_own - 1 over 0.3, or a static share under 0.7 of OFF's where OFF's is 0.15 or more) is a miss
    too. Read on the seeds whose pair the tool calls valid; under two valid seeds the row is UNREAD."""
    cells, flags, vals, outside, over110, why, rows = [], [], [], [], [], None, {}
    for s in L.SEEDS:
        d, p = names(c, key, s)
        fp = fpass(c, key, s)
        if fp and fp.get("same") and fp["noise_equal"]:
            cells.append(SAME)
            flags.append("same bytes")
            vals.append(1.0)
            rows[s] = SAME
            continue
        r = (jlines(W / "bg" / (real(p) + ".jsonl")) or [None])[-1]
        rows[s] = r
        if not fp or not fp["noise_equal"] or not r or not r.get("valid") or r.get("ratio_own") is None:
            cells.append("n/a")
            flags.append("no pair" if not fp or not fp["noise_equal"] or not r else "invalid" if not r.get("valid")
                         else "no own mask")
            why = why or "s%d: " % s + (
                "pair not measured" if not fp else "start noise differs: the pair is not a row"
                if not fp["noise_equal"] else "no bgstab.py output" if not r
                else "bgstab: " + r.get("why", "no textured static background in a mask"))
            continue
        dn, a = r["dense"], r["arm"]
        out = r["ratio_own"] - 1 > 0.3 or (dn["static_frac"] >= 0.15 and a["static_frac"] < 0.7 * dn["static_frac"])
        vals.append(r["ratio_own"])
        outside += [s] if out else []
        over110 += [s] if r["ratio_own"] > 1.10 + 1e-9 else []
        flags.append("valid, OUTSIDE" if out else "valid")
        cells.append("%.3f" % r["ratio_own"] + ("*" if out or r["ratio_own"] > 1.10 + 1e-9 else ""))
    if len(vals) < min(2, len(L.SEEDS)):
        verdict = "UNREAD (%d of %d seeds valid)" % (len(vals), len(L.SEEDS))
    else:
        verdict = ("HOLD" if not over110 and not outside else "MISS") + (
            " (%d of %d seeds)" % (len(vals), len(L.SEEDS)) if len(vals) < len(L.SEEDS) else "")
    line("BACKGROUND ratio_own (bgstab)", cells, "%.3f" % (sum(vals) / len(vals)) if vals else "n/a",
         "every seed <= 1.10, none outside", verdict, why)
    line("  bgstab valid flag / outside the rule", flags, "", "outside: ratio-1 > 0.3 or share < 0.7x",
         ("%d seed(s) outside" % len(outside) if outside else "none outside") if vals else "n/a")
    ROWS["bgstab"] = dict(name="bgstab ratio_own", verdict=verdict.split()[0], kind="seed", seeds=len(vals), why=why,
                          arm=max(vals) if vals else None, off=1.0, miss_by=None, swims=bool(over110 or outside))

    def sub(k, own):
        def g(s):
            r = rows.get(s)
            if r is SAME:
                return (SAME, None)
            if not r or not r.get("valid"):
                return "no valid bgstab.py row"
            a = r["arm"].get("own", {}) if own else r["arm"]
            return (a[k], r["dense"][k]) if k in a else "no own-mask figure"
        return g
    emit("", "  swim px a frame (own mask)", sub("swim_mean", True), 3)
    emit("", "  camera px a frame", sub("cam_px", True), 2)
    emit("", "  static_frac", sub("static_frac", False), 3)


def block(c, key):
    v = lambda k, src=clip: val(c, key, k, src)  # noqa: E731
    line("row (tool)", ["seed %d" % s for s in L.SEEDS], "3-seed mean", "threshold", "HOLD/MISS")
    firstpass(c, key)
    if c == "text":
        emit("flicker_text", "1 FLICKER static_text window (method)", v("text"), 3, "ratio", 1.03,
             thr="mean <= 1.03 x OFF")
        emit("flicker_leaves", "1 FLICKER static_leaves window (method)", v("leaves"), 3, "ratio", 1.03,
             thr="mean <= 1.03 x OFF")
        emit("", "1 beside: static_still (method)", v("still"), 3, thr="posted: all still pixels")
        emit("pulse", "2 PULSE still amp (pulse1432)", v("pulse"), 4, "le", None, thr="mean not higher than OFF's")
        emit("", "2 beside: amp, window 100,330,320x240", v("pulse_box"), 4, thr="posted: a fixed window")
        emit("", "2 beside: amp, window 1150,300,192", v("pulse_sign"), 4, thr="posted: a fixed window")
        emit("held", "3 HELD FRAMES % (cadence)", v("held"), 1, "le", None, thr="mean not higher than OFF's")
        emit("hitch", "8 PAN hitch: max step / median", v("max_over_median"), 3, "ratio", 1.25, how="both",
             thr="each seed and the mean <= 1.25 x OFF")
        emit("kept_min", "8 PAN background kept_min (bgkept)", v("kept_min"), 3, "ge", 0.02,
             thr="mean not lower than OFF by over 0.02")
    else:
        emit("flicker_text", "1 FLICKER static_text: sign (method)", v("text"), 3, "ratio", 1.03,
             thr="mean <= 1.03 x OFF")
        emit("flicker_leaves", "1 FLICKER static_leaves (method)", v("leaves"), 3, "ratio", 1.03,
             thr="mean <= 1.03 x OFF")
        emit("pulse", "2 PULSE still amp (pulse1432)", v("pulse"), 4, "le", None, thr="mean not higher than OFF's")
        emit("fur120", "4 FUR DETAIL frame 120 (perframe)", v("fur120"), 2, "gt", 0.10,
             thr="mean not lower than OFF by 0.10 or more")
        for f in (8, 24):
            emit("", "4 beside: fur detail frame %d" % f, v("fur%d" % f), 2, thr="posted, 1.00 = start picture")
        for f in (0, 8, 24, 120):
            emit("luma%d" % f, "6 LUMA mean Y frame %d (dark)" % f, v("Y%d" % f), 1, "abs", 1.0,
                 thr="mean within 1.0 grey level of OFF")
        emit("", "beside: frame 0 vs start picture dB", v("psnr_first_vs_start_picture"), 2, thr="posted")
        emit("", "beside: HELD FRAMES % (cadence)", v("held"), 1, thr="posted")
        emit("", "beside: max step / median (steps1429)", v("max_over_median"), 3, thr="posted")
    background(c, key)
    emit("audio_lufs", "AUDIO loudness LUFS (%s)" % (SOUND.get("method") or "audio1526"), v("lufs", sound), 2, "abs",
         2.0, thr="mean within 2 LU of OFF")
    emit("audio_clipped", "AUDIO clipped share %", v("clipped", sound), 4, "le", None, thr="mean not above OFF's")
    emit("audio_floor", "AUDIO noise floor dB", v("floor", sound), 2, "up", 3.0, thr="mean at most 3 dB above OFF")
    say("9 NO NEW ARTIFACT BY EYE: n/a [by eye: the pairs named at the end; no number]")


def table():
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    for f in glob.glob(str(W / "same" / "*.txt")):
        ALIAS[os.path.basename(f)[:-4]] = (text(f).split() or [""])[0]
    res = {}
    say("QUAL-1574 (task 1574): picture rows of the HyperFlow Flash 10 s cells, each arm against OFF from the same "
        "start noise. Written %s by tt-project/t1574/qual1574.sh." % time.strftime("%Y-%m-%d %H:%M %Z"))
    say("Rule: %s (PICTURE LINES; three-seed means unless the row says every seed)." % L.RULE)
    say("Cells are arm/OFF. '*' = that seed alone is outside the line. SAME = the arm clip's frames and audio are "
        "byte for byte OFF's (not measured again);")
    say("'= <label>' in the bytes row = byte for byte another arm's clip, whose measures the rows then show. "
        "n/a = not computed, the reason at the end of its row.")
    say("First-pass rows decide nothing. DENSE2 is the spread arm: its HOLD/MISS words decide nothing; the tolerated "
        "miss of a line is |mean OFF - mean DENSE2| of its row (verdict1574.py).")
    say("Text cell, line 1: method.py's two fixed windows hold moving picture on the tracking shot (as RULE-port-add-"
        "1526's table says); static_still stands beside.")
    say("Tool outputs and log: %s/ (log/qual.log)" % W)
    for c, cell in L.CELLS.items():
        res[c] = {}
        say()
        say("=" * 20 + " %s CELL: %s-s%s; OFF is %s %s (bucket %s)" % (
            cell["name"].upper(), cell["token"], "/".join(map(str, L.SEEDS)), L.arm(c, "off")[0], L.arm(c, "off")[2],
            L.arm(c, "off")[3]))
        for s in L.SEEDS:
            for key in ("off", "on", "ld", "s"):
                j = L.load(L.arm(c, key)[2], names(c, key, s)[1])
                FS[names(c, key, s)[1]] = (j or {}).get("sampling_rate")
        for key in ("on", "ld", "s"):
            tag, _, label, bucket = L.arm(c, key)
            ROWS.clear()
            say("== %s %s (%s; bucket %s) against OFF %s" % (tag, label, L.WHAT[key], bucket, L.arm(c, "off")[2]))
            block(c, key)
            res[c][key] = dict(tag=tag, label=label, rows=dict(ROWS))
            say()
    run = text(W / "log" / "qual.log").rsplit(" qual start", 1)[-1].splitlines()[1:]
    fails = [x.strip() for x in run if " FAILED " in x or " skip " in x]
    if fails:
        say("skipped or failed in this run's log (last 12):\n  " + "\n  ".join(fails[-12:]))
    say("Not in this table: VBench (%s for fasth3-score --list; never started here), the gain line (TIME-1574.txt), "
        "the byte checks (BYTES-1574.txt)." % L.VBLIST)
    say("For looking (line 9), per pair: OFF left and the arm right, labelled; the page (the pair over each clip's own"
        " frame steps x8); arm minus OFF x8; 2x crop sheets:")
    got = sorted(glob.glob(str(L.PAIRS / "*.mp4")) + glob.glob(str(L.PAIRS / "*.png")))
    say("\n".join(got) if got else "nothing written under %s" % L.PAIRS)
    L.write(L.OUT / "QUAL-1574.txt", "\n".join(OUT) + "\n")
    L.write(L.OUT / "QUAL-1574.json", json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "first":
        sys.exit(first(sys.argv[2], sys.argv[3]))
    if sys.argv[1:] == ["table"]:
        sys.exit(table())
    sys.exit(__doc__.strip())
