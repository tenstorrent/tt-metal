"""rows1801.py: the rows of task 1801 (Flash at the model card's 4-step grid; labels t1801t-served, text cafe, and
t1801e-served, first+last; seeds 42-44; arms f6-dense = the twin, f6-t2, f4-dense, f4-s23, f4-s24), from the jobs'
per-clip records and the reads of post1801.sh. Modelled on task 1781's rows1781b.py and rows1781c.py.
Prints to stdout (post1801.sh writes rows/rows.txt): 1 seconds per clip, 2 seconds per arm and kind (three seeds, range,
median, gap to 8.0 s, ratio to the twin, the 6-step records, reconcile with residue), 3 flicker (line 2), 4 background
(line 3), 5 brightness (line 4), 6 VBench (line 1), 7 the look (line 5) and audio, 8 the verdict of RULE-1801.txt per
clip and as k of 3 per arm and kind, 9 the checks, then the lines that start with ROWS, FASTEST and PATHS.
A read that is not there prints as "pending" or "-"; nothing is written by this file. Warm-up clips (tokens that start
with w) are not read anywhere.
  python -I rows1801.py              the rows from the files
  python -I rows1801.py --selftest   the rule logic on made-up numbers, no file is read; prints SELFTEST OK"""
import contextlib
import io
import json
import os
import re
import sys

D = "/home/smarton/fasth3/data/flash-4step"
W = f"{D}/rows"
E = f"{D}/enc23"
VD, VC = f"{D}/vb/logs-dev", f"{D}/vb/logs"  # vb1801.sh's logs: device (tags t1801-, t1801r-), CPU (t1801c-, t1801cr-)
PR = "/home/smarton/fasth3/private/flash-4step"
D0 = "/home/smarton/fasth3/data/flash-still"  # task 1762's clips and records (read only)
S0 = "/home/smarton/fasth3/private/flash-still/rows"  # task 1762's reads (read only)
CL = "/home/smarton/fasth3/data/console-lines/clips"  # Console's first+last clips and their records (read only)
KINDS = ("text", "first+last")
KD = {
    "text": dict(lab="t1801t-served", sc="st1", m="t", req="text-cafe", name="text cafe"),
    "first+last": dict(lab="t1801e-served", sc="ex4", m="e", req="first-last", name="first+last"),
}
SEEDS = (42, 43, 44)
TWIN = "f6-dense"
# arm, forwards, the token's -d<n>, the dense flags its forwards must carry, what it is
ARMS = [
    ("f6-dense", 6, 5, "DDDDDD", "6 forwards, the card's 6-step grid, every forward dense: the twin"),
    ("f6-t2", 6, 2, "DsssDD", "6 forwards, forwards 2-4 sparse (T2)"),
    ("f4-dense", 4, 3, "DDDD", "4 forwards, the card's 4-step grid, every forward dense"),
    ("f4-s23", 4, 1, "DssD", "4 forwards, forwards 2-3 sparse"),
    ("f4-s24", 4, 0, "Dsss", "4 forwards, forwards 2-4 sparse (the T2 key as it stands)"),
]
A = [x[0] for x in ARMS]
FW = {x[0]: x[1] for x in ARMS}
DT = {x[0]: x[2] for x in ARMS}
FLAGS = {x[0]: x[3] for x in ARMS}
OTHERS = A[1:]
FOUR = [a for a in A if FW[a] == 4]
TARGET = 8.0
# the 6-step records (RULE-1801.txt): device seconds of a 10 s 1344x768 clip
RECORD = {
    ("f6-dense", "text"): (13.76, 14.05), ("f6-dense", "first+last"): (14.77, 15.11),
    ("f6-t2", "text"): (11.43, 11.78), ("f6-t2", "first+last"): (12.75, 12.84),
}  # fmt: skip
HEAD_LUMA = "Luma lines are read on raw clips; the serving host corrects them for users."
HEAD_DEV = (
    "device backend: wide sweeps and first reads; CPU scoring: any line within 0.002 of its bar and every figure on a "
    "page against Console"
)
# the coordinator's update of 17:14 PST 12-13 (turn 7109.3): flicker per seed in grey levels and as a ratio to the arm's own
# dense twin (6-step dense for the 6-step arms, 4-step dense for the 4-step arms), with the scene, regions, script and encode named
OWN = {a: (TWIN if FW[a] == 6 else "f4-dense") for a in A}
SPARSE = [a for a in A if "s" in FLAGS[a]]
BAR, BAR_T2 = 1.2, 1.10  # line (2): RULE-1801.txt's bar; the bar of the T2 review
JUDGED = (
    "per seed on both scales: grey levels, and the ratio to the 6-step dense arm of the same seed (f6-dense; a 4-step sparse arm also to f4-dense). Judged against f6-dense of the same seed: a seed holds at or under 1.2x of it (RULE-1801.txt's bar for the measure's spread; the T2 review's bar is 1.10x, named per seed). Beside each: Console LightX2V's figure on its clip of the same scene and seed, same crf 23 encode and regions, with 'at or under Console: yes / no' (at or under Console alone is not a pass)"
)  # fmt: skip
T2_TEXT_OFF = (
    "off for users since 17:07 PST 12-13: still-area flicker 1.4-2.2x stock on 5 of 6 of our clips, served check up on 3 of 3 "
    "(message id 5530); first + last holds. Off on text for good by the owner's agent's call (message id 5541): f4-dense has the "
    "same flicker class and is faster; T2 stays only as the 6-step first + last option"
)
FLK_HEAD = {
    "text": "still-area flicker: grey levels a frame, scene text cafe (st1, still camera), region the clip's own still area "
    "(flicker1634c.py, on_own_mask), read on the crf 23 encode (enc1781a.py), " + JUDGED,
    "first+last": "still-area flicker: grey levels a frame, scene ex4 hedgehog (start + last pictures), regions first.py's two "
    "windows, sign text / leaves (fine1781a.py), read on the crf 23 encode (enc1781a.py), " + JUDGED,
}
F302 = "served check of T2 text on f302 read flicker up 1.5-1.9x; this arm's text flicker here: "
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]
REP = (TWIN, "text", 42)  # the clip vb1801.sh lists twice: the scorer's spread
LF = ("8", "24", "120")  # the frames of line (4)
# Console LightX2V on record (RULE-1801.txt line 2; carried from RULE-1781.txt line 1 and rows1781b.py): the flicker
# at crf 23, the record.json of the clip (wall seconds through the service), task 1762's read the figure comes from
CONSOLE = {
    ("text", 42): (0.0367, f"{D0}/console-text/clips/ttc-lx-st1s-t-s42/record.json", (f"{S0}/dt/flicker-console-s42-crf23.json", None)),
    ("text", 43): (0.0282, f"{D0}/console-text/clips/ttc-lx-st1s-t-s43/record.json", (f"{S0}/dt/flicker-console-s43-crf23.json", None)),
    ("text", 44): (None, None, None),  # no Console clip of text cafe seed 44 on record
    ("first+last", 42): ((0.1459, 0.1386), f"{CL}/ttc-lx-ex4s-e-s42/record.json", (f"{S0}/dg/fine.json", "console-s42")),
    ("first+last", 43): ((0.1482, 0.1675), f"{CL}/ttc-lx-ex4s-e-s43/record.json", (f"{S0}/dg/fine.json", "console-s43")),
    ("first+last", 44): ((0.1833, 0.1482), f"{CL}/ttc-lx-ex4s-e-s44/record.json", (f"{S0}/dg/fine.json", "console-s44")),
}  # fmt: skip
LINES = ((1, "VBench"), (2, "flicker"), (3, "background"), (4, "brightness"), (5, "look"), ("audio", "audio"))
KEYS = [(a, kd, s) for kd in KINDS for a in A for s in SEEDS]


def tok(a, kd, s):
    k = KD[kd]
    return f"{k['sc']}s-n243-f{FW[a]}-{k['m']}-s{s}-d{DT[a]}"


def clip(a, kd, s):
    return f"{KD[kd]['lab']}-{tok(a, kd, s)}"


def req(kd, s):
    return f"{KD[kd]['req']}-s{s}"


def what(a, kd, s):
    return f"{a} | {KD[kd]['name']} s{s}"


# ---- the state: what the files hold (load) or made-up numbers (fake)
def empty():
    return dict(
        rec={}, flk={}, first={}, bg={}, luma={}, aud={}, look={}, vb={"device": {}, "CPU": {}},
        rep={"device": (None, None), "CPU": (None, None)}, rescore=[], cons_secs={}, cons_read={}, two=[],
        files=dict(enc=0, sheets=0, pairs=0, diff=0),
    )  # fmt: skip


S = empty()


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}


def vbf(p):
    try:
        for ln in open(p, errors="replace"):
            if ln.startswith("VB "):
                return json.loads(ln[3:])
    except Exception:
        pass
    return None


def load():
    s = empty()
    for a, kd, sd in KEYS:
        n, name = f"{D}/out/{KD[kd]['lab']}", clip(a, kd, sd)
        r = None
        try:
            r = json.load(open(f"{n}/{name}.json"))
        except Exception:
            try:
                for ln in open(f"{n}/results.jsonl"):
                    x = json.loads(ln)
                    if os.path.basename(str(x.get("clip", ""))).replace(".mp4", "") == name:
                        r = x
            except Exception:
                pass
        if r:
            s["rec"][(a, kd, sd)] = r
    fine, luma, aud = jload(f"{W}/fine.json"), jload(f"{W}/luma.json"), jload(f"{W}/audio.json")

    def fj(t, side):
        try:
            return float(json.load(open(f"{W}/flicker-{t}-crf23.json"))[side]["on_own_mask"])
        except Exception:
            return None

    def first(t):
        try:
            x = open(f"{W}/first-{t}-crf23.txt").read()
        except Exception:
            return None
        m = re.search(r"static text ([0-9.]+) leaves ([0-9.]+)", x)
        d = re.search(r"dark ([0-9.]+) \|(.*?)\| soft (.*?) \| static", x)
        if not m:
            return None
        return float(m.group(1)), float(m.group(2)), (d.group(1), d.group(2).strip()) if d else None

    for sd in SEEDS:  # text: each clip on its own still area; the twin's figure is the base of any arm's read
        for a in OTHERS:
            v = fj(tok(a, "text", sd), "arm")
            if v is not None:
                s["flk"][(a, "text", sd)] = v
            b = fj(tok(a, "text", sd), "base")
            if b is not None and (TWIN, "text", sd) not in s["flk"]:
                s["flk"][(TWIN, "text", sd)] = b
        for a in A:  # first+last: the two windows, four decimals (fine1781a.py), else first.py's two
            t = tok(a, "first+last", sd)
            f = first(t)
            if f and f[2]:
                s["first"][(a, "first+last", sd)] = f[2]
            if fine.get(t):
                s["flk"][(a, "first+last", sd)] = (float(fine[t][0]), float(fine[t][1]))
            elif f:
                s["flk"][(a, "first+last", sd)] = (f[0], f[1])
                s["two"].append(what(a, "first+last", sd))
            if luma.get(t):
                s["luma"][(a, "first+last", sd)] = luma[t]
    bgr = {}
    try:
        for ln in open(f"{W}/bg.jsonl"):
            try:
                x = json.loads(ln)
                bgr[x["label"]] = x
            except Exception:
                pass
    except Exception:
        pass
    look = {}
    try:
        for ln in open(f"{W}/LOOK.txt"):
            p = ln.split(None, 2)
            if len(p) >= 2 and p[1] in ("ok", "miss"):
                look[p[0]] = (p[1] == "ok", p[2].strip() if len(p) > 2 else "")
    except Exception:
        pass
    for a, kd, sd in KEYS:
        t, key = tok(a, kd, sd), (a, kd, sd)
        if t in bgr:
            s["bg"][key] = bgr[t]
        if t in aud:
            s["aud"][key] = aud[t]
        lk = look.get(clip(a, kd, sd)) or look.get(t)
        if lk:
            s["look"][key] = lk
        for b, p in (("device", f"{VD}/t1801-{t}.log"), ("CPU", f"{VC}/t1801c-{t}.log")):
            v = vbf(p)
            if v:
                s["vb"][b][key] = v
        try:
            if any(ln.startswith("CPU-RESCORE") for ln in open(f"{VD}/t1801-{t}.log", errors="replace")):
                s["rescore"].append(what(a, kd, sd))
        except Exception:
            pass
        s["files"]["enc"] += os.path.exists(f"{E}/{clip(a, kd, sd)}-crf23.mp4")
        if a != TWIN:
            s["files"]["sheets"] += os.path.exists(f"{PR}/sheets/{req(kd, sd)}-{a}.jpg")
            s["files"]["pairs"] += os.path.exists(f"{PR}/pairs/{req(kd, sd)}-{TWIN}-left-{a}-right.mp4")
            s["files"]["diff"] += os.path.exists(f"{PR}/diff/{req(kd, sd)}-{TWIN}-left-{a}-right-diff.mp4")
    t = tok(*REP)
    s["rep"]["device"] = (vbf(f"{VD}/t1801-{t}.log"), vbf(f"{VD}/t1801r-{t}.log"))
    s["rep"]["CPU"] = (vbf(f"{VC}/t1801c-{t}.log"), vbf(f"{VC}/t1801cr-{t}.log"))
    for k, (c, recp, rd) in CONSOLE.items():
        if not recp:
            continue
        try:
            r = json.load(open(recp))
            s["cons_secs"][k] = (float(r["wall_submit_to_final_s"]), float(r["wall_submit_to_file_s"]))
        except Exception:
            pass
        try:
            j = json.load(open(rd[0]))
            s["cons_read"][k] = (float(j[rd[1]][0]), float(j[rd[1]][1])) if rd[1] else float(j["arm"]["on_own_mask"])
        except Exception:
            pass
    return s


# ---- seconds
def mean(v):
    return sum(v) / len(v)


def med(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def flags(r):
    n = len(r.get("step_t") or [])
    return "".join("D" if x else "s" for x in (r.get("sol_dense_set") or [])[-n:]) if n else ""


def split(r):
    """rows1781a.py's split: each forward from its own start (forward_start_t) to its end (step_t), the picture
    encode of first+last out of the set-up; the video decode with its device part and its joining (decode_profile's
    device and readback_join); other = what the marks do not cover"""
    m, st, fs = r["marks"], r["step_t"], r.get("forward_start_t") or []
    enc = m["encoder:end"] - m["encoder:start"]
    pic = m["vae_encode:end"] - m["vae_encode:start"] if "vae_encode:end" in m and "vae_encode:start" in m else 0.0
    if len(fs) == len(st):
        fw = [st[i] - fs[i] for i in range(len(st))]
    else:
        fs = fs or [m["denoising:start"]]
        fw = [st[0] - fs[0]] + [st[i] - st[i - 1] for i in range(1, len(st))]
    setup = fs[0] - m["encoder:end"] - pic
    tail = m["denoising:end"] - st[-1]
    aud = m["audio:end"] - m["audio:start"]
    vae = m["vae:end"] - m["vae:start"]
    dp = r.get("decode_profile") or {}
    fl = flags(r)
    fl = fl if len(fl) == len(fw) else "?" * len(fw)
    rest = r["call_s"] - (enc + pic + setup + sum(fw) + tail + aud + vae)
    return dict(
        enc=enc, pic=pic, setup=setup, fw=fw, fl=fl, tail=tail, aud=aud, vae=vae, rest=rest,
        dev=dp.get("device"), join=dp.get("readback_join"),
        dense=[x for x, f in zip(fw, fl) if f != "s"], sparse=[x for x, f in zip(fw, fl) if f == "s"],
    )  # fmt: skip


def decode_words(vae, dev, join):
    if dev is None or join is None:
        return f"video decode {vae:.2f} (device part and joining: not in the record)"
    return f"video decode {vae:.2f} (device {dev:.2f}, joining {join:.2f}, other {vae - dev - join:.2f})"


def clip_secs(r):
    s = split(r)
    fw = " ".join(f"{x:.2f}{f}" for x, f in zip(s["fw"], s["fl"]))
    load = (r.get("host") or {}).get("load1")
    return (
        f"{r['call_s']:.2f} s (to {TARGET:.1f}: {r['call_s'] - TARGET:+.2f}) | forwards {r.get('forwards', len(s['fw']))}: {fw} = "
        f"{sum(s['fw']):.2f} | enc {s['enc']:.2f}" + (f" pictures {s['pic']:.2f}" if s["pic"] else "")
        + f" set-up {s['setup']:.2f} | after {s['tail']:.2f} audio {s['aud']:.2f} | {decode_words(s['vae'], s['dev'], s['join'])}"
        + f" | other {s['rest']:.2f} | padded {r.get('padded')} (rows {r.get('rows')}) | load1 "
        + ("-" if load is None else f"{load:.1f}")
    )  # fmt: skip


def counted(ts):
    """ts: [(seed, seconds)] in the job's order. The range leaves out the arm's first clip (seed 42) where all three
    are there and it reads above the other two. Returns (the counted list, dropped or not)"""
    if len(ts) == len(SEEDS) and ts[0][0] == SEEDS[0] and ts[0][1] > max(t for _, t in ts[1:]):
        return ts[1:], True
    return ts, False


def stage(a, kd):
    rs = [(s, S["rec"][(a, kd, s)]) for s in SEEDS if (a, kd, s) in S["rec"]]
    if not rs:
        return None
    ts = [(s, r["call_s"]) for s, r in rs]
    use, dropped = counted(ts)
    keep = {s for s, _ in use}
    sp = [split(r) for s, r in rs if s in keep]
    nd, ns = sorted({len(x["dense"]) for x in sp}), sorted({len(x["sparse"]) for x in sp})
    m = {
        "encode": mean([x["enc"] for x in sp]),
        "pictures": mean([x["pic"] for x in sp]),
        "set-up": mean([x["setup"] for x in sp]),
        "dense forwards": mean([sum(x["dense"]) for x in sp]),
        "sparse forwards": mean([sum(x["sparse"]) for x in sp]),
        "after the last forward": mean([x["tail"] for x in sp]),
        "audio decode": mean([x["aud"] for x in sp]),
        "video decode": mean([x["vae"] for x in sp]),
        "other": mean([x["rest"] for x in sp]),
    }
    dj = [(x["dev"], x["join"]) for x in sp if x["dev"] is not None and x["join"] is not None]
    ld = [x for x in ((r.get("host") or {}).get("load1") for s, r in rs if s in keep) if x is not None]
    t = [x for _, x in use]
    return dict(
        all=ts, used=len(use), dropped=dropped, lo=min(t), hi=max(t), mean=mean(t), med=med([x for _, x in ts]), m=m,
        nd=nd, ns=ns, dev=mean([d for d, _ in dj]) if dj else None, join=mean([j for _, j in dj]) if dj else None,
        load=ld, padded=sorted({str(r.get("padded")) for _, r in rs}),
    )  # fmt: skip


def reconcile(a, kd, s):
    """per-forward seconds x forwards plus the marked stages against the whole clip, on the means of the counted clips"""
    items = []
    for nm, c in (("dense forwards", s["nd"]), ("sparse forwards", s["ns"])):
        v = s["m"][nm]
        if c == [0]:
            continue
        if len(c) == 1:
            items.append((f"{nm} {c[0]} x {v / c[0]:.3f} = {v:.3f}", v))
        else:
            items.append((f"{nm} {v:.3f} (the count differs over the clips: {c})", v))
    for nm in ("encode", "pictures", "set-up", "after the last forward", "audio decode", "video decode"):
        if nm == "pictures" and not s["m"][nm]:
            continue
        items.append((f"{nm} {s['m'][nm]:.3f}", s["m"][nm]))
    tot = sum(v for _, v in items)
    return (
        f"reconcile {a} | {kd} (mean of the {s['used']} counted clips, seconds): " + " + ".join(t for t, _ in items)
        + f" = {tot:.3f} | whole clip {s['mean']:.3f} | residue {s['mean'] - tot:+.3f} (the time between the marks: 'other')"
    )  # fmt: skip


def record_word(a, kd, sec):
    """a 6-step arm's median against the middle of its record range (RULE-1801.txt: over 3 % above is said)"""
    if (a, kd) not in RECORD or sec is None:
        return ""
    lo, hi = RECORD[(a, kd)]
    mid = (lo + hi) / 2
    pc = 100 * (sec / mid - 1)
    if sec > 1.03 * mid:
        return f"READS OVER THE RECORD: {pc:+.1f} % against the middle {mid:.2f} of the record {lo:.2f}-{hi:.2f} s (over 3 %)"
    return f"record {lo:.2f}-{hi:.2f} s, middle {mid:.2f}: {pc:+.1f} % (inside 3 %)"


def gap_word(sec):
    g = sec - TARGET
    return f"{g:.2f} s over {TARGET:.1f}" if g > 0 else f"{-g:.2f} s under {TARGET:.1f}"


# ---- the lines of RULE-1801.txt per clip: (state, words); state True holds, False misses, None pending, "skip" not judged
def ratio_word(v, t):
    """line (2): at most 1.2 x the twin's; the plain ratio is printed"""
    if t <= 0:
        return (v <= 0), f"{v:.4f} against the twin's {t:.4f}"
    r = v / t
    if v <= t:
        return True, f"{v:.4f} against the twin's {t:.4f}: x {r:.2f}, holds"
    if v <= 1.2 * t:
        return True, f"{v:.4f} against the twin's {t:.4f}: x {r:.2f}, holds, above the twin by {100 * (r - 1):.0f} %"
    return False, f"{v:.4f} against the twin's {t:.4f}: x {r:.2f}, MISSES (over 1.2 x the twin)"


def console_word(kd, s, v=None):
    c = CONSOLE[(kd, s)][0]
    if c is None:
        return f"Console: no figure on record for seed {s}"
    if kd == "text":
        return f"Console {c:.4f}" + ("" if v is None else ": at or under" if v <= c else ": over")
    w = f"Console sign text {c[0]:.4f} leaves {c[1]:.4f}"
    if v is None:
        return w
    return w + f": {'at or under' if v[0] <= c[0] else 'over'}, {'at or under' if v[1] <= c[1] else 'over'}"


def l2(a, kd, s):
    if a == TWIN:
        return "skip", "the twin"
    v, t = S["flk"].get((a, kd, s)), S["flk"].get((TWIN, kd, s))
    if v is None or t is None:
        return None, "pending (flicker not read)"
    if kd == "text":
        st, w = ratio_word(v, t)
        return st, w + " | " + console_word(kd, s, v)
    a0, w0 = ratio_word(v[0], t[0])
    a1, w1 = ratio_word(v[1], t[1])
    return (a0 and a1), f"sign text {w0}; leaves {w1} | " + console_word(kd, s, v)


def spread(backend):
    """the scorer's own spread: |one clip scored twice| per dimension on that backend; None when not scored"""
    x, y = S["rep"].get(backend) or (None, None)
    if x and y and all(d in x and d in y for d in DIMS):
        return {d: abs(x[d] - y[d]) for d in DIMS}
    return None


def spread_word(backend):
    sp = spread(backend)
    if sp:
        return f"{backend}: " + ", ".join(f"{d[:10]} {sp[d]:.5f}" for d in DIMS) + f" ({what(*REP)}, scored twice)"
    if backend == "CPU":
        return "CPU: not measured here (the clip is not scored twice on CPU yet); taken as 0, task 1762's record: the same file scored twice on CPU differs by 0"
    return "device: not scored yet (taken as 0 until it is; a clip under its bar by then reads pending)"


def vb_have(backend, a, kd, s):
    g = S["vb"][backend]
    return bool(g.get((a, kd, s))) and all(g.get((TWIN, kd, x)) for x in SEEDS)


def vb_margin(backend, a, kd, s, d):
    """the clip's score minus its bar (the twin's lowest over the three seeds less the scorer's spread)"""
    g = S["vb"][backend]
    lo = min(g[(TWIN, kd, x)][d] for x in SEEDS)
    sp = spread(backend)
    return g[(a, kd, s)][d] - (lo - (sp[d] if sp else 0.0))


NEED = {}  # token -> why: the clips CPU scoring is needed for


def l1(a, kd, s):
    """the device backend decides when the clip is more than 0.002 from its bar; nearer than that the CPU scores
    decide, and without them the line is pending"""
    if a == TWIN:
        return "skip", "the twin"
    hd, hc = vb_have("device", a, kd, s), vb_have("CPU", a, kd, s)
    if not hd and not hc:
        return None, "pending (not scored yet)"
    out, near, wait = [], [], []
    sd = spread("device")
    for d in DIMS:
        try:
            if hc:  # the CPU scores are there: they decide
                mg = vb_margin("CPU", a, kd, s, d)
                if mg < 0:
                    out.append(f"{d[:10]} {mg:+.4f} CPU")
                continue
            mg = vb_margin("device", a, kd, s, d)
        except Exception:
            return None, f"pending (a score of {d} is missing)"
        if abs(mg) <= 0.002:
            near.append(f"{d[:10]} {mg:+.4f}")
        elif mg < 0 and sd is None:
            wait.append(f"{d[:10]} {mg:+.4f}")
        elif mg < 0:
            out.append(f"{d[:10]} {mg:+.4f} device")
    if near:
        for x in [(a, kd, s)] + [(TWIN, kd, z) for z in SEEDS]:
            if x not in S["vb"]["CPU"]:
                NEED.setdefault(tok(*x), []).append(f"{what(a, kd, s)}: " + ", ".join(near))
    if out:
        return False, "MISSES: under its bar on " + ", ".join(out) + (
            " | needs CPU scoring: " + ", ".join(near) if near else ""
        )
    if near:
        return None, "pending (within 0.002 of its bar, needs CPU scoring: " + ", ".join(near) + ")"
    if wait:
        return (
            None,
            "pending (the scorer's spread is not scored yet; under the twin's lowest on " + ", ".join(wait) + ")",
        )
    return True, "holds (" + ("CPU" if hc else "device") + ")"


def l3(a, kd, s):
    """at most 1.10 x the twin's, read where the twin's still area is at least 10 % of the frame"""
    if a == TWIN:
        return "skip", "the twin"
    r = S["bg"].get((a, kd, s))
    if not r:
        return None, "pending (background not read)"
    ro = r.get("ratio_own")
    dn = r.get("dense") or {}
    still = dn.get("static_frac", dn.get("mask_frac"))
    if ro is None or not r.get("valid"):
        return None, f"pending (the read is not valid, still area {still})"
    sw = "still area -" if still is None else f"still area {still:.0%}"
    if still is not None and still < 0.10:
        return "skip", f"x {ro:.2f} ({sw}: under 10 %, not judged)"
    return (ro <= 1.10), f"x {ro:.2f} the twin ({sw}): " + ("holds" if ro <= 1.10 else "MISSES (over 1.10)")


def l4(a, kd, s):
    """first+last: the fit's mean luma change at frames 8, 24, 120 not lower than the twin's by more than 0.2"""
    if kd != "first+last":
        return "skip", "first+last only"
    if a == TWIN:
        return "skip", "the twin"
    u, t = S["luma"].get((a, kd, s)), S["luma"].get((TWIN, kd, s))
    if not u or not t:
        return None, "pending (brightness not read)"
    try:
        d = [u["change"][f] - t["change"][f] for f in LF]
        beside = f"; beside, deciding nothing: last frame minus the last picture {u['last_minus_pic']:+.2f}, twin {t['last_minus_pic']:+.2f}"
    except Exception:
        return None, "pending (a figure is missing in luma.json)"
    low = [f"frame {f} {x:+.2f}" for f, x in zip(LF, d) if x < -0.2]
    w = "change minus the twin's at 8, 24, 120: " + " ".join(f"{x:+.2f}" for x in d)
    return (not low), w + (": MISSES (" + ", ".join(low) + ")" if low else ": holds") + beside


def l5(a, kd, s):
    if a == TWIN:
        return "skip", "the twin"
    v = S["look"].get((a, kd, s))
    if not v:
        return None, "pending (not looked at yet)"
    return v[0], ("ok" if v[0] else "MISS") + (": " + v[1] if v[1] else "")


def aud_figs(d):
    if not d:
        return "-"
    if not d.get("has_audio") or not d.get("samples"):
        return "no sound track"

    def f(k, fmt):
        return "-" if d.get(k) is None else fmt % d[k]

    return (
        f"I {f('i_lufs', '%.1f')} LUFS, LRA {f('lra_lu', '%.1f')} LU, true peak {f('true_peak_dbfs', '%.1f')} dBFS, RMS "
        f"{f('rms_db', '%.1f')} dB, noise floor {f('noise_floor_db', '%.1f')} dB, peak {f('peak', '%.3f')}, at or over full scale "
        f"{f('over', '%d')} (longest run {f('run', '%d')}, near {f('near', '%d')}), track {f('audio_s', '%.2f')} s of "
        f"{f('video_s', '%.2f')} s video, silent end {f('tail_silence_s', '%.2f')} s"
    )


def aud_why(d):
    """what fails a track by its own quality: silent, clipped, cut short (the figures are the kit's: the rule names
    the three faults and gives no number)"""
    if not d.get("has_audio") or not d.get("samples"):
        return ["silent: no sound track"]
    why = []
    pk, i = d.get("peak"), d.get("i_lufs")
    if (pk is not None and pk < 0.001) or (i is not None and i <= -70.0) or "i_lufs" in (d.get("inf") or []):
        why.append("silent (peak under 0.001 of full scale or loudness at or under -70 LUFS)")
    if (d.get("over") or 0) > 0:
        why.append(f"clipped ({d['over']} samples at or over full scale, longest run {d.get('run')})")
    au, vi, tl = d.get("audio_s"), d.get("video_s"), d.get("tail_silence_s")
    if au is not None and vi is not None and au < vi - 0.1:
        why.append(f"cut short (track {au:.2f} s, video {vi:.2f} s)")
    elif tl is not None and tl > 0.5:
        why.append(f"cut short (the last {tl:.2f} s are digital silence)")
    return why


def l6(a, kd, s):
    d = S["aud"].get((a, kd, s))
    if not d:
        return None, "pending (audio not read)"
    why = aud_why(d)
    return (not why), ("MISSES: " + "; ".join(why)) if why else "holds"


FN = {1: l1, 2: l2, 3: l3, 4: l4, 5: l5, "audio": l6}
J = {}


def judge():
    """every line of every clip, once: {(arm, kind, seed): {line: (state, words)}}"""
    if not J:
        NEED.clear()
        for key in KEYS:
            J[key] = {n: FN[n](*key) for n, _ in LINES}
    return J


def kof(states):
    """the k of 3 of a line over an arm's seeds, and what it means for the arm: holds, MISSES, pending, or - (no clip judged)"""
    t = sum(1 for x in states if x is True)
    f = sum(1 for x in states if x is False)
    n = sum(1 for x in states if x is None)
    sk = sum(1 for x in states if x == "skip")
    if sk == len(states):
        return "-", "-"
    if f:
        st = "MISSES"
    elif n:
        st = "pending"
    else:
        st = "holds"
    if n and not t and not f:
        return "pending", st
    return f"{t} of {len(states) - sk}" + (f" ({n} pending)" if n else "") + (f" ({sk} not judged)" if sk else ""), st


def arm_verdict(a, kd):
    """{line: (k of 3 words, state)} and the arm's state for the kind: holds only when every judged line holds on 3 of 3"""
    j = judge()
    per = {n: kof([j[(a, kd, s)][n][0] for s in SEEDS]) for n, _ in LINES}
    sts = [st for _, st in per.values() if st != "-"]
    state = "MISSES" if "MISSES" in sts else "pending" if "pending" in sts or not sts else "holds"
    return per, state


def sec_of(a, kd):
    ts = [S["rec"][(a, kd, s)]["call_s"] for s in SEEDS if (a, kd, s) in S["rec"]]
    return med(ts) if ts else None


def carry(n, kd):
    """which forward carries a miss of line n on kind kd among the 4-step arms, by which arms miss it"""
    st = {a: arm_verdict(a, kd)[0][n] for a in A}
    miss = {a: st[a][1] == "MISSES" for a in A}
    kw = ", ".join(f"{a} {st[a][0]}" for a in FOUR)
    if miss["f4-dense"]:
        w = "carried by the 4-step grid itself: f4-dense, every forward dense, misses it"
        w += " (f6-t2 misses it too at 6 forwards)" if miss["f6-t2"] else ""
    elif miss["f4-s23"]:
        w = "carried by the sparse forwards 2-3: f4-dense " + (
            "holds it" if st["f4-dense"][1] == "holds" else "is " + st["f4-dense"][1]
        )
        w += " (f6-t2 misses it too at 6 forwards)" if miss["f6-t2"] else ""
    else:
        w = "carried by forward 4 run sparse: f4-s23, forward 4 dense, " + (
            "holds it" if st["f4-s23"][1] == "holds" else "is " + st["f4-s23"][1]
        )
    return f"line ({n}) {dict(LINES)[n]} on {kd}: {kw}: {w}"


def ratio_fmt(r):
    """Two decimals, three where two would hide which side of a bar the ratio is on."""
    return f"{r:.3f}" if r not in (1.0, BAR_T2, BAR) and round(r, 2) in (1.0, BAR_T2, BAR) else f"{r:.2f}"


def bar_word(r):
    """A seed's flicker ratio to f6-dense against the two bars."""
    if r <= 1.0:
        return "at or under f6-dense"
    if r <= BAR_T2:
        return f"inside {BAR_T2:.2f}x"
    return f"holds at {BAR:.1f}x, over {BAR_T2:.2f}x" if r <= BAR else f"over {BAR:.1f}x"


def flk_word(a, kd):
    """Flicker per seed in grey levels, and as a ratio to the arm's own dense twin (and to f6-dense where that is another arm)."""
    out = []
    for s in SEEDS:
        v = S["flk"].get((a, kd, s))
        if v is None:
            out.append(f"s{s} pending")
            continue
        vv = (v,) if kd == "text" else tuple(v)
        rs = []
        for ref in dict.fromkeys((OWN[a], TWIN)):
            t = S["flk"].get((ref, kd, s))
            if ref == a or t is None:
                continue
            tt = (t,) if kd == "text" else tuple(t)
            w = " / ".join("x " + ratio_fmt(x / y) for x, y in zip(vv, tt)) + f" of {ref}"
            if ref == TWIN:
                w += ": " + " / ".join(bar_word(x / y) for x, y in zip(vv, tt))
            rs.append(w)
        c = CONSOLE[(kd, s)][0]
        if c is None:
            rs.append("no Console clip of this seed")
        else:
            cc = (c,) if kd == "text" else tuple(c)
            rs.append(
                "Console " + " / ".join(f"{y:.4f}" for y in cc)
                + ", at or under Console: " + " / ".join("yes" if x <= y else "no" for x, y in zip(vv, cc))
            )  # fmt: skip
        out.append(f"s{s} " + " / ".join(f"{x:.4f}" for x in vv) + " (" + "; ".join(rs) + ")")
    return ", ".join(out)


def fastest():
    d, names = "f4-dense", dict(LINES)
    secs = ", ".join(f"{sec_of(d, kd):.2f} s {kd}" if sec_of(d, kd) is not None else f"- {kd}" for kd in KINDS)
    gap = f" ({gap_word(sec_of(d, 'text'))} on text)" if sec_of(d, "text") is not None else ""
    miss = "; ".join(
        f"{kd}: " + (", ".join(f"({n}) {names[n]} {w}" for n, (w, st) in arm_verdict(d, kd)[0].items() if st in ("MISSES", "pending")) or "none")
        for kd in KINDS
    )  # fmt: skip
    return (
        f"{d} (the card's 4-step grid, every forward dense) is Flash's fast setting by the owner's agent's call of 17:44 PST 12-13 "
        f"(message id 5541), a per-job choice (MINIMAX_H3_FLASH_STEPS_JOB=4; 6 stays the default): {secs}{gap}. It does not hold "
        f"every line of RULE-1801.txt; lines it misses or that are pending, in seeds held: {miss}. Its still-area flicker on both scales, "
        f"text: {flk_word(d, 'text')}; first+last, sign text / leaves: {flk_word(d, 'first+last')}"
        " | 4-step sparse arms (f4-s23, f4-s24): rows stay as measured, no more device time, reads or scores on them (message id 5541)"
        " | by the lines alone: " + fastest_by_lines()
    )


def fastest_by_lines():
    v = {(a, kd): arm_verdict(a, kd) for a in A for kd in KINDS}
    sec = {(a, kd): sec_of(a, kd) for a in A for kd in KINDS}

    def secs(a):
        return ", ".join(f"{sec[(a, kd)]:.2f} s {kd}" if sec[(a, kd)] is not None else f"- {kd}" for kd in KINDS)

    def rank(a):
        x = [sec[(a, kd)] for kd in KINDS if sec[(a, kd)] is not None]
        return mean(x) if x else float("inf")

    def left(a):
        return "; ".join(
            f"{kd}: " + ", ".join(f"({n}) {w}" for n, (w, st) in v[(a, kd)][0].items() if st == "pending")
            for kd in KINDS
            if v[(a, kd)][1] == "pending"
        )

    def state(a):
        return "; ".join(
            f"{kd} {v[(a, kd)][1]}"
            + (
                " ("
                + ", ".join(f"({n}) {w}" for n, (w, st) in v[(a, kd)][0].items() if st in ("MISSES", "pending"))
                + ")"
                if v[(a, kd)][1] != "holds"
                else ""
            )
            for kd in KINDS
        )

    def beside(named):
        d = "f4-dense"
        w = f" | fastest dense arm: {d} {secs(d)}: {state(d)}"
        if any(v[(d, kd)][1] != "holds" for kd in KINDS):
            w += f"; the dense arm that holds every line is the twin {TWIN} {secs(TWIN)}"
        sp = [a for a in SPARSE if a in named]
        if sp:
            w += " | arms with sparse forwards on text: " + "; ".join(
                f"{a} {sec[(a, 'text')]:.2f} s text: " + F302 + flk_word(a, "text") if sec[(a, "text")] is not None
                else f"{a}: " + F302 + flk_word(a, "text")
                for a in sp
            )  # fmt: skip
        return w

    hold = [a for a in FOUR if all(v[(a, kd)][1] == "holds" for kd in KINDS)]
    und = [a for a in FOUR if a not in hold and not any(v[(a, kd)][1] == "MISSES" for kd in KINDS)]
    misses = [carry(n, kd) for kd in KINDS for n, _ in LINES if any(v[(a, kd)][0][n][1] == "MISSES" for a in FOUR)]
    if hold:
        best = min(hold, key=rank)
        w = f"{best} {secs(best)}"
        fa = [a for a in und if rank(a) < rank(best)]
        if fa:
            w += " | not decided yet and faster: " + "; ".join(f"{a} {secs(a)} (pending {left(a)})" for a in fa)
        return w + beside([best] + fa)
    if und:
        return (
            "pending: no 4-step arm holds every line yet; not decided: "
            + "; ".join(f"{a} {secs(a)} (pending {left(a)})" for a in und)
            + (" | misses so far: " + "; ".join(misses) if misses else "")
            + beside(und)
        )
    return "none (" + "; ".join(misses) + ")" + beside(SPARSE)


# ---- the parts of rows.txt
def head():
    jobs = sorted({str(r.get("job")) for r in S["rec"].values()})
    print(
        f"task 1801, Flash at the model card's 4-step grid ({', '.join(jobs) or 'no record yet'}; yyz2-c21u08; labels "
        f"{KD['text']['lab']} = text cafe, {KD['first+last']['lab']} = first+last): HyperFlow Flash 10 s, 243 frames, 1344x768, seeds "
        f"42-44; target {TARGET:.1f} s | records here: {len(S['rec'])} of {len(KEYS)}"
    )
    print("arms: " + " | ".join(f"{x[0]} = {x[4]}" for x in ARMS))
    print(
        "every line is read per seed against f6-dense of the same job, kind and seed (the twin) and reported as k of 3 "
        "(RULE-1801.txt). The Console LightX2V rows are from the records, are shown beside and decide nothing; their seconds "
        "are wall time through the service, not device seconds"
    )


def per_clip():
    print("== 1. seconds on the device per clip")
    print(
        "arm | clip | seconds | each forward with its dense flag (D dense, s sparse) | stages | video decode with its device "
        "part and its joining (the record's decode_profile: device, readback_join) | other = the time between the marks | "
        "padded = the padded length (rows before padding) | load1 = the box's 1-minute load at the clip"
    )
    for kd in KINDS:
        for a in A:
            for s in SEEDS:
                r = S["rec"].get((a, kd, s))
                print(f"{what(a, kd, s)} | " + (clip_secs(r) if r else "pending (no record)"))


def seconds():
    print(f"== 2. seconds per arm and kind, and what is left to {TARGET:.1f} s")
    print(
        "the three clips are all printed; the range leaves out the arm's first clip (seed 42) where it reads above the other two; "
        "the arm's seconds = the median of the clips that are there; ratio = the arm's seconds over f6-dense's of the same kind"
    )
    st = {(a, kd): stage(a, kd) for a in A for kd in KINDS}
    for kd in KINDS:
        tw = st[(TWIN, kd)]
        for a in A:
            s = st[(a, kd)]
            if not s:
                print(f"{a} | {kd} | pending (no record)")
                continue
            how = "first clip left out" if s["dropped"] else "nothing left out" + ("" if len(s["all"]) == len(SEEDS) else f" ({len(s['all'])} of {len(SEEDS)} clips here)")  # fmt: skip
            load = "-" if not s["load"] else f"{min(s['load']):.1f} to {max(s['load']):.1f}"
            line = (
                f"{a} | {kd} | seeds "
                + " ".join(f"s{sd} {t:.2f}" for sd, t in s["all"])
                + f" | range ({how}) {s['lo']:.2f} to "
                f"{s['hi']:.2f} s | median {s['med']:.2f} s | to {TARGET:.1f} s: {gap_word(s['med'])}"
            )
            if a != TWIN:
                line += " | ratio to f6-dense " + (f"{s['med'] / tw['med']:.3f}" if tw else "pending (no twin record)")
            rw = record_word(a, kd, s["med"])
            if rw:
                line += " | " + rw
            line += (
                f" | padded {' '.join(s['padded'])} | load1 {load} | mean by stage: "
                + ", ".join(f"{n} {v:.2f}" for n, v in s["m"].items() if v or n not in ("pictures", "sparse forwards"))
                + (
                    f" | of the video decode: device {s['dev']:.2f}, joining {s['join']:.2f}"
                    if s["dev"] is not None
                    else ""
                )
            )
            print(line)
        for a in A:
            if st[(a, kd)]:
                print(reconcile(a, kd, st[(a, kd)]))
    over = [f"{a} {kd}" for (a, kd) in RECORD if st[(a, kd)] and st[(a, kd)]["med"] > 1.03 * sum(RECORD[(a, kd)]) / 2]
    print(
        "6-step arms against their records: "
        + (
            "all inside 3 % of the middle of the record range"
            if not over
            else "OVER by more than 3 %: " + ", ".join(over)
        )
        + (" (of those with a record here)" if not all(st[k] for k in RECORD) else "")
    )
    for kd in KINDS:
        cs = [S["cons_secs"][(kd, s)] for s in SEEDS if (kd, s) in S["cons_secs"]]
        print(
            f"Console LightX2V beside, {kd} (wall time through its service, not device seconds; decides nothing): "
            + (
                "; ".join(
                    f"s{s} " + (f"{S['cons_secs'][(kd, s)][0]:.1f} s to the final answer, {S['cons_secs'][(kd, s)][1]:.1f} s to the file ({CONSOLE[(kd, s)][1]})"
                                if (kd, s) in S["cons_secs"] else "no record" + ("" if CONSOLE[(kd, s)][1] else " (no Console clip of this seed)"))
                    for s in SEEDS
                )
                if cs
                else "no record read"
            )
        )  # fmt: skip
    return st


def flicker():
    print("== 3. line (2): flicker on still areas at crf 23, at most 1.2 x the twin's of the same seed")
    print(
        "grey levels a frame at crf 23 (our clips re-encoded on the box, enc1781a.py). Text: the clip's own still area "
        "(flicker1634c.py, on_own_mask). First+last: first.py's two windows, sign text and leaves, each judged by itself "
        "(four decimals: fine1781a.py). Console's figure of the same prompt and seed is beside (RULE-1801.txt line 2, from "
        "task 1762's reads); the twin decides"
    )
    for kd in KINDS:
        for s in SEEDS:
            t = S["flk"].get((TWIN, kd, s))
            tw = "pending" if t is None else f"{t:.4f}" if kd == "text" else f"sign text {t[0]:.4f} leaves {t[1]:.4f}"
            print(f"{what(TWIN, kd, s)} | {tw} (the twin) | {console_word(kd, s, t)}")
            for a in OTHERS:
                print(f"{what(a, kd, s)} | {l2(a, kd, s)[1]}")
            c, recp, rd = CONSOLE[(kd, s)]
            if c is None:
                print(f"Console LightX2V | {KD[kd]['name']} s{s} | no clip and no figure on record for this seed")
                continue
            got = S["cons_read"].get((kd, s))
            gw = "not found" if got is None else f"{got:.4f}" if kd == "text" else f"{got[0]:.4f} {got[1]:.4f}"
            print(
                f"Console LightX2V | {KD[kd]['name']} s{s} | {console_word(kd, s)} (RULE-1801.txt line 2; task 1762's read {gw}, "
                f"{rd[0]}" + (f" key {rd[1]}" if rd[1] else " arm.on_own_mask") + ")"
            )
    print(
        "each arm per seed, and as a ratio to its own dense twin (f6-dense for the 6-step arms, f4-dense for the 4-step arms):"
    )
    for kd in KINDS:
        print(f"{kd} | {FLK_HEAD[kd]}")
        for a in A:
            print(f"own twin | {a} | {kd} | {flk_word(a, kd)}")


def background():
    print(
        "== 4. line (3): background stability, at most 1.10 x the twin's on the same seed where the still area is at least 10 %"
    )
    print(
        "t990/bgstab.py on the exports: the arm in its own still area over the twin's (ratio_own); still area = the twin's"
    )
    for kd in KINDS:
        for s in SEEDS:
            for a in OTHERS:
                print(f"{what(a, kd, s)} | {l3(a, kd, s)[1]}")


def brightness():
    print("== 5. line (4), first+last only: brightness against the start picture not worse than the twin")
    print(HEAD_LUMA)
    print(
        "luma1781b.py on the exports (dark.py's fit, unrounded): the mean luma change in grey levels that the fit implies at "
        "frames 8, 24, 120 against frame 0 on the clip's still pixels. Line: not lower than the twin's by more than 0.2 at each "
        "of the three frames. Beside, deciding nothing: frame 0 against the start picture, the last frame's mean luma minus "
        "the last picture's"
    )
    print(
        "clip | change at 8, 24, 120 | still pixels | beside: change at frame 0, last frame minus the last picture | against the twin"
    )
    kd = "first+last"
    for s in SEEDS:
        for a in A:
            u = S["luma"].get((a, kd, s))
            if not u:
                print(f"{what(a, kd, s)} | pending (not read)")
                continue
            try:
                line = (
                    f"{what(a, kd, s)} | "
                    + " ".join("%+.2f" % u["change"][f] for f in LF)
                    + f" | {u.get('still_pct')}% | "
                    f"{u['change']['0']:+.2f}, {u['last_minus_pic']:+.2f} (frame {u.get('last_frame')})"
                )
            except Exception:
                print(f"{what(a, kd, s)} | pending (a figure is missing in luma.json)")
                continue
            print(line + " | " + ("the twin" if a == TWIN else l4(a, kd, s)[1]))
    print(HEAD_LUMA)
    print(
        "first.py on the crf 23 clips: clip | mean luma of frame 0 | change against frame 0 at frames 1, 2, 4, 8, 12, 24, 48, 120"
    )
    for s in SEEDS:
        for a in A:
            f = S["first"].get((a, kd, s))
            print(f"{what(a, kd, s)} | " + (f"{f[0]} | {f[1]}" if f else "pending (not read)"))


def vbench():
    print(
        "== 6. line (1): VBench, per dimension and kind each of the arm's three clips at or above the twin's lowest score "
        "over the three seeds, less the scorer's own spread"
    )
    print(HEAD_DEV)
    print("the scorer's spread (the absolute difference of one clip scored twice on the same backend): " + spread_word("device") + " | " + spread_word("CPU"))  # fmt: skip
    print(
        f"logs: device {VD}/t1801-<clip>.log, CPU {VC}/t1801c-<clip>.log (lists of vb1801.sh); the clips scored are the exports"
    )
    for b in ("device", "CPU"):
        g = S["vb"][b]
        if not g:
            print(f"VBench {b}: pending (no log with a VB line)")
            continue
        sp = spread(b)
        for kd in KINDS:
            tw = [g.get((TWIN, kd, s)) for s in SEEDS]
            for a in OTHERS:
                ar = [g.get((a, kd, s)) for s in SEEDS]
                if not all(tw) or not all(ar):
                    if any(ar) or b == "device":
                        print(f"VBench {b} | {a} | {kd} | pending: twin {sum(1 for x in tw if x)} of 3 scored, arm {sum(1 for x in ar if x)} of 3")  # fmt: skip
                    continue
                for d in DIMS:
                    try:
                        lo, hi = min(r[d] for r in tw), max(r[d] for r in tw)
                        av = [r[d] for r in ar]
                    except Exception:
                        print(f"VBench {b} | {a} | {kd} | {d}: pending (a log has no score of it)")
                        continue
                    bar = lo - (sp[d] if sp else 0.0)
                    k = sum(1 for v in av if v >= bar)
                    mg = min(av) - bar
                    print(
                        f"{b} | {a} | {kd} | {d} | twin {lo:.4f} to {hi:.4f}, mean {mean([r[d] for r in tw]):.4f} | arm {min(av):.4f} to "
                        f"{max(av):.4f}, mean {mean(av):.4f} | bar {bar:.4f} (the twin's lowest less the spread "
                        + (f"{sp[d]:.5f}" if sp else "0, not measured yet")
                        + f") | at or above the bar: {k} of 3 | lowest arm clip minus the bar {mg:+.4f}"
                        + (
                            " WITHIN 0.002 OF THE BAR" + (": needs CPU scoring" if b == "device" else "")
                            if abs(mg) <= 0.002
                            else ""
                        )
                        + f" | per seed, arm minus twin: "
                        + " ".join(f"{u[d] - t[d]:+.4f}" for u, t in zip(ar, tw))
                    )
    j = judge()
    for kd in KINDS:
        for a in OTHERS:
            print(f"line (1) | {a} | {kd} | " + "; ".join(f"s{s} {j[(a, kd, s)][1][1]}" for s in SEEDS))
    if S["rescore"]:
        print(
            "device logs with a CPU-RESCORE line (dynamic degree, which is not a dimension of line (1)): "
            + ", ".join(S["rescore"])
        )
    if NEED:
        print(
            "CPU-NEED lines: the clips that decide a line within 0.002 of its bar and have no CPU score yet (the arm's clip and "
            "the twin's three of the kind, the bar). `bash vb1801.sh cpu` writes their list"
        )
        for t in sorted(NEED):
            print(f"CPU-NEED {t} | for " + "; ".join(sorted(set(NEED[t]))))
    else:
        print(
            "CPU scoring: no clip needs it by the scores read so far (no line within 0.002 of its bar without a CPU score)"
        )
    if any(S["vb"]["device"].values()) or any(S["vb"]["CPU"].values()):
        print("per clip (device | CPU): " + ", ".join(A))
        for kd in KINDS:
            for s in SEEDS:
                for b in ("device", "CPU"):
                    rr = [S["vb"][b].get((a, kd, s)) for a in A]
                    if any(rr):
                        print(
                            f"{KD[kd]['name']} s{s} | {b} | "
                            + " | ".join(f"{d[:10]} " + " ".join("-" if r is None or d not in r else f"{r[d]:.4f}" for r in rr) for d in DIMS)
                        )  # fmt: skip


def look_audio():
    print("== 7. line (5): frames 8, 60, 120, 180, 240 looked at, twin | arm; and the audio by its own quality")
    print(
        f"the look: {W}/LOOK.txt, one line a clip: <label>-<token> ok|miss <what is seen>; sheets {PR}/sheets/<request>-<arm>.jpg, "
        f"difference pages {PR}/diff/<request>-f6-dense-left-<arm>-right-diff.mp4. Smear, a pasted panel, blur or tile seams that "
        "the twin does not show fail; a changed scene is not a miss"
    )
    for kd in KINDS:
        for s in SEEDS:
            for a in OTHERS:
                print(f"look | {what(a, kd, s)} | {clip(a, kd, s)} | {l5(a, kd, s)[1]}")
    print(
        "audio (audio1801.py: task 1781's ebur128 and astats reads and its full-scale count on the decoded track of the export). "
        "A track fails when it is silent (peak under 0.001 of full scale, or loudness at or under -70 LUFS), clipped (a sample at "
        "or over full scale) or cut short (the track over 0.1 s shorter than the video, or over 0.5 s of digital silence at its "
        "end); these figures are the kit's, the rule names the three faults. A different sound is not a miss"
    )
    for kd in KINDS:
        for s in SEEDS:
            for a in A:
                print(f"audio | {what(a, kd, s)} | {l6(a, kd, s)[1]} | {aud_figs(S['aud'].get((a, kd, s)))}")


def word(st):
    return {True: "holds", False: "MISSES", None: "pending", "skip": "-"}[st]


def verdict():
    print("== 8. the lines of RULE-1801.txt per clip and as k of 3 per arm and kind")
    print(HEAD_LUMA)
    print(HEAD_DEV)
    print(
        "(1) VBench at or above the twin's lowest less the scorer's spread | (2) flicker at crf 23 at most 1.2 x the twin's | "
        "(3) background at most 1.10 x the twin's where the still area is 10 % or more | (4) first+last: brightness at frames 8, "
        "24, 120 not lower than the twin's by more than 0.2 grey levels | (5) the look | audio: not silent, clipped or cut short. "
        "An arm holds the lines for a kind only when (1), (2), (3), (5) and audio, and (4) on first+last, hold on 3 of 3 seeds"
    )
    j = judge()
    for kd in KINDS:
        for a in OTHERS:
            for s in SEEDS:
                v = j[(a, kd, s)]
                print(f"{what(a, kd, s)} | " + " | ".join(f"({n}) {word(v[n][0])} [{v[n][1]}]" for n, _ in LINES if not (n == 4 and kd == "text")))  # fmt: skip
    out = {}
    for kd in KINDS:
        for a in A:
            per, state = arm_verdict(a, kd)
            out[(a, kd)] = (per, state)
            if a == TWIN:
                print(f"k of 3 | {a} | {kd} | the twin: the reference of every line | audio {per['audio'][0]}")
                continue
            print(
                f"k of 3 | {a} | {kd} | "
                + " ".join(f"({n}) {w}" for n, (w, st) in per.items() if st != "-")
                + f" | {state}"
            )
    print("FASTEST flash 4-step holding the lines: " + fastest())
    return out


def checks():
    print("== 9. checks")
    rec = S["rec"]
    gone = [what(*k) for k in KEYS if k not in rec]
    print(f"records: {len(rec)} of {len(KEYS)}" + (f" | NOT HERE: {', '.join(gone)}" if gone else " | all here"))
    bad = [f"{what(*k)}: forwards {r.get('forwards')}, {len(r.get('step_t') or [])} forward ends" for k, r in rec.items()
           if r.get("forwards") != FW[k[0]] or len(r.get("step_t") or []) != FW[k[0]]]  # fmt: skip
    print(
        "forwards per clip as the arm says (6 or 4), by the record's forwards and its forward ends: "
        + ("all" if not bad else f"NOT SO: {bad}")
    )
    bad = [f"{what(*k)}: {flags(r)} (want {FLAGS[k[0]]})" for k, r in rec.items() if flags(r) != FLAGS[k[0]]]
    print(
        "dense flags per forward as the arm says ("
        + ", ".join(f"{a} {FLAGS[a]}" for a in A)
        + "): "
        + ("all" if not bad else f"NOT SO: {bad}")
    )
    bad = [what(*k) for k, r in rec.items() if not r.get("sol_dense_ok")]
    print("sol_dense_ok on every record: " + ("yes" if not bad else f"NOT ON: {bad}"))
    bad = [what(*k) for k, r in rec.items() if r.get("warm_up_clip")]
    print("no warm-up clip among the rows: " + ("yes" if not bad else f"A WARM-UP RECORD IS READ: {bad}"))
    same, diff, none = 0, [], 0
    for kd in KINDS:
        for s in SEEDS:
            t = rec.get((TWIN, kd, s))
            for a in OTHERS:
                r = rec.get((a, kd, s))
                if not r or not t or not r.get("noise_sha256") or not t.get("noise_sha256"):
                    none += 1
                elif r["noise_sha256"] == t["noise_sha256"]:
                    same += 1
                else:
                    diff.append(what(a, kd, s))
    print(
        f"start noise the same as the twin's of the same kind and seed by sha256: {same} of {len(KINDS) * len(SEEDS) * len(OTHERS)}"
        + (f" | DIFFERENT: {diff}" if diff else "") + (f" | not compared (no record): {none}" if none else "")
    )  # fmt: skip
    for kd in KINDS:
        pd = sorted({str(r.get("padded")) for k, r in rec.items() if k[1] == kd})
        print(
            f"padded length, {kd}: "
            + ("pending (no record)" if not pd else pd[0] if len(pd) == 1 else "NOT ONE VALUE: " + ", ".join(pd))
        )
    jobs = {kd: sorted({str(r.get("job")) for k, r in rec.items() if k[1] == kd}) for kd in KINDS}
    print(
        "one job a kind: "
        + "; ".join(
            f"{kd} {', '.join(jobs[kd]) or '-'}" + ("" if len(jobs[kd]) <= 1 else " (MORE THAN ONE JOB)")
            for kd in KINDS
        )
    )
    f = S["files"]
    print(
        f"files here: crf 23 clips {f['enc']} of {len(KEYS)} | sheets {f['sheets']} of 24 | pairs {f['pairs']} of 24 | difference pages "
        f"{f['diff']} of 24 | looks {len(S['look'])} of 24 | audio reads {len(S['aud'])} of {len(KEYS)}"
    )
    if S["two"]:
        print("first+last windows with two decimals only (fine.json has no row):", S["two"])
    off = []
    for k, (c, recp, rd) in CONSOLE.items():
        got = S["cons_read"].get(k)
        if c is None or got is None:
            continue
        r4 = round(got, 4) if k[0] == "text" else (round(got[0], 4), round(got[1], 4))
        if r4 != c:
            off.append(f"{k[0]} s{k[1]}: rule {c}, read {r4}")
    print(
        f"Console's figures of the rule against task 1762's reads on record ({len(S['cons_read'])} of 5 found): "
        + ("the same on all that are found" if not off else f"DIFFER: {off}")
    )


def short_look(w):
    """The look's word for a ROWS line: ok or miss, with its borderline or remark part only (the whole line is in LOOK.txt)."""
    w = str(w)
    head = w.split(":", 1)[0].split()[0] if w else w
    for k in ("borderline:", "remark:"):
        if k in w:
            t = w[w.index(k) :]
            return head + " (" + (t if len(t) <= 110 else t[:107] + "...") + ")"
    return w if len(w) <= 12 else head


def tails(st, v):
    j = judge()
    for kd in KINDS:
        parts = []
        tw = (st or {}).get((TWIN, kd))
        for a in A:
            s = (st or {}).get((a, kd))
            per, state = (v or {}).get((a, kd)) or arm_verdict(a, kd)
            sw = "seconds pending" if not s else f"{s['med']:.2f} s ({gap_word(s['med'])}"
            if s and a != TWIN:
                sw += f", x {s['med'] / tw['med']:.3f} of f6-dense" if tw else ""
            if s:
                rw = record_word(a, kd, s["med"])
                sw += (", " + rw if rw else "") + ")"
            if a == TWIN:
                parts.append(f"{a} (the twin) {sw}, flicker {flk_word(a, kd)}, audio {per['audio'][0]}")
                continue
            lk = [(sd, j[(a, kd, sd)][5]) for sd in SEEDS]
            if all(x[0] is None for _, x in lk):
                look = "pending"
            else:
                look = "; ".join(f"s{sd} {short_look(x[1])}" if x[0] is not None else f"s{sd} pending" for sd, x in lk)
            parts.append(
                f"{a} {sw}, flicker {flk_word(a, kd)}, "
                + " ".join(f"({n}) {w}" for n, (w, stt) in per.items() if stt != "-")
                + f": {state}; the look: {look}"
                + ("; " + T2_TEXT_OFF if (a, kd) == ("f6-t2", "text") else "")
            )
        cons = [
            (f"s{s} " + (f"{S['cons_secs'][(kd, s)][0]:.1f} s wall" if (kd, s) in S["cons_secs"] else "no seconds read") + ", flicker "
             + (f"{CONSOLE[(kd, s)][0]:.4f}" if kd == "text" else "%.4f / %.4f" % CONSOLE[(kd, s)][0]))
            if CONSOLE[(kd, s)][0] is not None else f"s{s} none on record"
            for s in SEEDS
        ]  # fmt: skip
        print(
            f"ROWS flash 4-step {kd}: " + (HEAD_LUMA + " | " if kd == "first+last" else "") + FLK_HEAD[kd] + " | " + " | ".join(parts)
            + " | Console LightX2V beside (from the records, decides nothing; wall seconds through its service): " + ", ".join(cons)
        )  # fmt: skip
    print("FASTEST flash 4-step holding the lines: " + fastest())
    f = S["files"]
    print(
        f"PATHS flash 4-step: rows {W}/rows.txt | sheets (frames 8, 60, 120, 180, 240; f6-dense | arm) {PR}/sheets/<request>-<arm>.jpg, "
        f"{f['sheets']} of 24 here | pairs (f6-dense | arm) {PR}/pairs/<request>-f6-dense-left-<arm>-right.mp4, {f['pairs']} of 24 here | "
        f"difference pages (the colour pair on top, each clip's frame-to-frame difference x 8 under it) "
        f"{PR}/diff/<request>-f6-dense-left-<arm>-right-diff.mp4, {f['diff']} of 24 here | <request> = "
        + " ".join(req(kd, s) for kd in KINDS for s in SEEDS) + " | <arm> = " + " ".join(OTHERS)
        + f" | crf 23 clips {E}/<label>-<token>-crf23.mp4 | exports and records {D}/out/<label> | the look {W}/LOOK.txt | "
        f"VBench logs {VD}, {VC}"
    )  # fmt: skip


def report():
    J.clear()
    NEED.clear()
    out = {}
    for part in (head, per_clip, seconds, flicker, background, brightness, vbench, look_audio, verdict, checks):
        try:
            out[part.__name__] = part()
        except Exception as e:  # a part that fails says so; the parts after it still print
            print(f"({part.__name__}: not printed, {type(e).__name__}: {e})")
    try:
        tails(out.get("seconds"), out.get("verdict"))
    except Exception as e:
        for kd in KINDS:
            print(f"ROWS flash 4-step {kd}: pending | the ROWS line failed, {type(e).__name__}: {e}")
        print("FASTEST flash 4-step holding the lines: pending (the ROWS line failed)")
        print(
            f"PATHS flash 4-step: rows {W}/rows.txt | sheets {PR}/sheets | pairs {PR}/pairs | difference pages {PR}/diff"
        )


# ---- the self-test: made-up numbers, no file
def fake_rec(a, kd, s, slow=0.0):
    fl = FLAGS[a]
    dn, sp = (2.03, 1.28) if kd == "text" else (2.17, 1.40)
    m = {"encoder:start": 0.002, "encoder:end": 0.018}
    t = 0.018
    if kd == "first+last":
        m["vae_encode:start"], m["vae_encode:end"] = 0.086, 0.248
        t = 0.248
    m["denoising:start"] = t + 0.003
    t += 0.161 + slow
    fs, st = [], []
    for f in fl:
        fs.append(round(t, 3))
        t += dn if f == "D" else sp
        st.append(round(t, 3))
        t += 0.001
    m["denoising:end"] = round(t + 0.017, 3)
    m["audio:start"] = m["denoising:end"]
    m["audio:end"] = round(m["audio:start"] + 0.059, 3)
    m["vae:start"] = m["audio:end"]
    m["vae:end"] = round(m["vae:start"] + 1.404 + 0.01 * (s - 42), 3)
    return {
        "job": "t1801" + KD[kd]["m"] + "1-000000", "clip": clip(a, kd, s), "forwards": FW[a], "step_t": st, "forward_start_t": fs,
        "marks": m, "call_s": m["vae:end"], "sol_dense_set": [f == "D" for f in fl], "sol_dense_ok": True, "warm_up_clip": False,
        "padded": 77824, "rows": 77690 if kd == "first+last" else 77616, "host": {"load1": 5.0 + 0.1 * (s - 42)},
        "noise_sha256": {"video": f"n{kd}{s}", "audio": f"a{kd}{s}"}, "decode_profile": {"device": 0.70, "readback_join": 0.55},
    }  # fmt: skip


def fake(scn):
    """scn: empty | records | full (f4-s24 misses flicker on text s43; f4-s23 holds) | none (every 4-step arm misses) |
    near (a device score within 0.002 of its bar) | nearcpu (the same with the CPU scores in)"""
    s = empty()
    if scn == "empty":
        return s
    for a, kd, sd in KEYS:
        s["rec"][(a, kd, sd)] = fake_rec(a, kd, sd, slow=0.4 if sd == 42 and a in ("f6-dense", "f4-s23") else 0.0)
    if scn == "records":
        return s
    for a, kd, sd in KEYS:
        key = (a, kd, sd)
        up = {"f6-dense": 1.0, "f6-t2": 1.15, "f4-dense": 0.9, "f4-s23": 1.1, "f4-s24": 1.18}[a]
        if key == ("f4-s24", "text", 43):  # f4-s24 misses line (2) in every scenario with reads
            up = 1.5
        if scn == "none" and a == "f4-s23":
            up = 1.3
        s["flk"][key] = 0.02 * up if kd == "text" else (0.05 * up, 0.04 * up)
        s["aud"][key] = dict(has_audio=True, i_lufs=-16.0, lra_lu=3.0, true_peak_dbfs=-1.5, rms_db=-20.0, noise_floor_db=-55.0,
                             peak_db=-1.6, peak_count=2.0, over=0, near=0, run=0, peak=0.83, samples=651264, channels=2,
                             rate=32000, audio_s=10.176, video_s=10.125, tail_silence_s=0.0)  # fmt: skip
        base = dict(subject_consistency=0.97, background_consistency=0.95, imaging_quality=0.70, motion_smoothness=0.99)
        v = {d: x + 0.001 * (sd - 42) + (0.0 if a == TWIN else 0.004) for d, x in base.items()}
        if scn == "none" and a == "f4-dense" and kd == "first+last":
            v["imaging_quality"] -= 0.03
        if scn in ("near", "nearcpu") and key == ("f4-s23", "text", 43):
            v["imaging_quality"] = base["imaging_quality"] - 0.0009
        s["vb"]["device"][key] = dict(v, backend="device")
        if scn == "nearcpu" and (key == ("f4-s23", "text", 43) or (a == TWIN and kd == "text")):
            s["vb"]["CPU"][key] = dict(
                v, imaging_quality=v["imaging_quality"] + (0.0 if a == TWIN else 0.002), backend="CPU"
            )
        if a == TWIN:
            if kd == "first+last":
                s["luma"][key] = {"change": {"0": -3.2, "8": -1.8, "24": -2.0, "120": -1.9}, "still_pct": 72.0, "last_frame": 242, "last_minus_pic": -3.1}  # fmt: skip
            continue
        s["bg"][key] = {
            "label": tok(*key),
            "valid": True,
            "ratio_own": 1.04,
            "dense": {"mask_frac": 0.8 if kd == "text" else 0.05},
        }
        s["look"][key] = (True, "as the twin")
        if kd == "first+last":
            s["luma"][key] = {"change": {"0": -3.3, "8": -1.9, "24": -2.1, "120": -2.0}, "still_pct": 70.0, "last_frame": 242, "last_minus_pic": -3.3}  # fmt: skip
    r0 = s["vb"]["device"][REP]
    s["rep"]["device"] = (r0, dict(r0, imaging_quality=r0["imaging_quality"] + 0.0002))
    for k, (c, recp, rd) in CONSOLE.items():
        if c is not None:
            s["cons_secs"][k], s["cons_read"][k] = (20.0, 20.4), c
    return s


def selftest():
    global S
    got = {}
    for scn in ("empty", "records", "full", "none", "near", "nearcpu"):
        S = fake(scn)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            report()
        txt = buf.getvalue()
        got[scn] = txt
        assert "not printed" not in txt and "the ROWS line failed" not in txt, f"{scn}: a part failed:\n" + "\n".join(
            ln for ln in txt.splitlines() if "not printed" in ln or "failed" in ln
        )
        for start in ("ROWS flash 4-step text: ", "ROWS flash 4-step first+last: ", "FASTEST flash 4-step holding the lines: ", "PATHS flash 4-step: "):  # fmt: skip
            assert sum(1 for ln in txt.splitlines() if ln.startswith(start)) >= 1, f"{scn}: no line '{start}'"
    last = {scn: [ln for ln in t.splitlines() if ln.startswith("FASTEST ")][-1] for scn, t in got.items()}
    assert "by the lines alone: pending" in last["empty"], last["empty"]
    assert "by the lines alone: pending" in last["records"], last["records"]
    assert "by the lines alone: f4-s23 " in last["full"], last["full"]
    assert "by the lines alone: none (" in last["none"] and "the 4-step grid itself" in last["none"], last["none"]
    assert "sparse forwards 2-3" in last["none"], last["none"]
    assert "CPU-NEED " + tok("f4-s23", "text", 43) in got["near"] and "CPU-NEED " + tok(TWIN, "text", 44) in got["near"]
    assert "by the lines alone: pending" in last["near"] or "not decided yet and faster" in last["near"], last["near"]
    assert "CPU-NEED " not in got["nearcpu"], "nearcpu: a CPU-NEED line is left"
    assert "by the lines alone: f4-s23 " in last["nearcpu"], last["nearcpu"]
    rows_fl = [ln for ln in got["full"].splitlines() if ln.startswith("ROWS flash 4-step first+last: ")][-1]
    assert rows_fl.startswith("ROWS flash 4-step first+last: " + HEAD_LUMA), rows_fl
    assert "f4-s24" in got["full"] and "MISSES (over 1.2 x the twin)" in got["full"]
    # the single rules
    assert ratio_word(0.019, 0.020)[0] is True and "above" not in ratio_word(0.019, 0.020)[1]
    assert ratio_word(0.022, 0.020) == (True, "0.0220 against the twin's 0.0200: x 1.10, holds, above the twin by 10 %")
    assert ratio_word(0.0241, 0.020)[0] is False
    assert counted([(42, 14.4), (43, 13.9), (44, 13.92)]) == ([(43, 13.9), (44, 13.92)], True)
    assert counted([(42, 13.91), (43, 13.9), (44, 13.92)])[1] is False
    assert counted([(42, 14.4), (43, 13.9)])[1] is False
    assert "READS OVER THE RECORD" in record_word("f6-dense", "text", 14.40) and "inside 3 %" in record_word(
        "f6-dense", "text", 14.30
    )
    assert record_word("f4-dense", "text", 9.0) == ""
    assert kof([True, True, True]) == ("3 of 3", "holds") and kof([True, False, None]) == (
        "1 of 3 (1 pending)",
        "MISSES",
    )
    assert kof([None, None, None]) == ("pending", "pending") and kof(["skip"] * 3) == ("-", "-")
    assert kof([True, "skip", True]) == ("2 of 2 (1 not judged)", "holds")
    ok = dict(
        has_audio=True, samples=10, peak=0.5, i_lufs=-20.0, over=0, audio_s=10.17, video_s=10.125, tail_silence_s=0.0
    )
    assert aud_why(ok) == []
    assert aud_why(dict(ok, peak=0.0001))[0].startswith("silent") and aud_why(dict(ok, over=3, run=2))[0].startswith(
        "clipped"
    )
    assert aud_why(dict(ok, audio_s=9.0))[0].startswith("cut short") and aud_why(dict(ok, tail_silence_s=2.0))[
        0
    ].startswith("cut short")
    assert aud_why(dict(has_audio=False)) == ["silent: no sound track"]
    r = fake_rec("f4-s23", "first+last", 43)
    sp = split(r)
    assert len(sp["fw"]) == 4 and sp["fl"] == "DssD" and len(sp["dense"]) == 2 and len(sp["sparse"]) == 2
    tot = sp["enc"] + sp["pic"] + sp["setup"] + sum(sp["fw"]) + sp["tail"] + sp["aud"] + sp["vae"] + sp["rest"]
    assert abs(tot - r["call_s"]) < 1e-9, (tot, r["call_s"])
    S = fake("full")
    J.clear()
    st = stage("f4-s23", "text")
    assert st["dropped"] and st["used"] == 2 and "residue" in reconcile("f4-s23", "text", st)
    assert abs(st["mean"] - (sum(st["m"].values()))) < 1e-6
    if "-v" in sys.argv:
        print(got["full"])
        print(got["none"].splitlines()[-2])
    for scn in ("empty", "records", "full", "none", "near", "nearcpu"):
        print(f"selftest {scn}: {last[scn][:230]}")
    print("SELFTEST OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        S = load()
        report()
