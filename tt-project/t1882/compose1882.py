#!/usr/bin/env python3
# task 1882: compose TABLE.md, notes/<cell>.txt, IDENTITY.tsv and MESSAGE.md from the reads that exist now.
# Run: python3 -I tt-project/t1882/compose1882.py   (stdlib only, re-runnable; labels without reads = "not read yet")
import hashlib, json, os, re, subprocess, sys

T = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(T))
P = "/home/smarton/fasth3/private/flash-sol/nvidia-schedule"
D = "/home/smarton/fasth3/data/flash-sol/nvidia-schedule"
CELLS = [("t1882at-served", "A-text", "atext", "text"), ("t1882bt-served", "B-text", "btext", "text"),
         ("t1882ct-served", "C-text", "ctext", "text"), ("t1882bf-served", "B-fl", "bfl", "fl"),
         ("t1882af-served", "A-fl", "afl", "fl")]
LABELS = [c[0] for c in CELLS]
BOX = "yyz2-d30u08"
COMMIT = "bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae"
BUILD = "a29b7b89691c"
DRV = "610210d7204563f47e3d1710f7ba883dc60f3c465a6b7476dd2e0fd3745c77eb"
JOBSH = "bd8406e30b1c133e2fcdbcd28c513d4431804a026741593cda0d67b782242031"
KEYS = "H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2 T1882_EDGE_LAST=2"
KEYS_C = " MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3 H3_SOL_COUNT_LOWRES=1"
TARGET = 8.0
EDGE = [0, 1, 45, 46]
NRY = "not read yet"
ARMDEF = {"A": ("Flash 6 forwards on NVIDIA's schedule, forwards 1-2 dense, 3-6 sparse", "Flash 6 forwards, 1-2 dense, 3-6 sparse"),
          "B": ("Flash on the card's 4-step grid, forwards 1-2 dense, 3-4 sparse", "Flash 4 forwards, 1-2 dense, 3-4 sparse"),
          "C": ("B with the two-thirds first forward: forward 1 at two-thirds size dense, then dense, sparse, sparse",
                "4 forwards: two-thirds size dense, dense, sparse, sparse")}


def jload(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def f(x, n=2):
    return "-" if x is None else ("%." + str(n) + "f") % x


def rng(vals, n=2, suf=""):
    v = [x for x in vals if x is not None]
    if not v:
        return "-"
    a, b = f(min(v), n), f(max(v), n)
    return (a if a == b else a + "-" + b) + suf


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---- inputs
r = subprocess.run([sys.executable, "-I", os.path.join(T, "secs1882.py"), D] + LABELS,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, cwd=ROOT)
if r.returncode != 0:
    print("secs1882.py failed rc %d: %s" % (r.returncode, r.stderr[-300:]))
SECS = jload(os.path.join(D, "secs1882.json")) or {}
FLICK = {l: jload(os.path.join(P, "reads", l, "flick.json")) for l in LABELS}
LOOK = {l: jload(os.path.join(P, "reads", l, "look.json")) for l in LABELS}
JOBS = {}
try:
    name = None
    for line in open(os.path.join(ROOT, "tt-project/state/runs/7337/chain1882.log")):
        m = re.match(r"== (\w+) sent", line)
        if m:
            name = m.group(1)
        m = re.match(r"JOB (\d+)", line)
        if m and name:
            JOBS.setdefault(name, m.group(1))
except OSError:
    pass
BOXSHA = {}
try:
    for line in open(os.path.join(D, "box-sha256.txt")):
        p = line.split()
        if len(p) == 2:
            BOXSHA[p[1]] = p[0]
except OSError:
    pass

missing = []
for l, cell, _, _ in CELLS:
    miss = [w for w, ok in (("seconds", (l + ":arm") in SECS), ("flicker", bool(FLICK[l])), ("background", bool(LOOK[l]))) if not ok]
    if miss:
        missing.append("%s (%s): %s %s" % (cell, l, ", ".join(miss), NRY))
print("missing: " + ("; ".join(missing) if missing else "none"))


def arm(l):
    return SECS.get(l + ":arm")


def twin(l):
    return SECS.get(l + ":twin")


def clips(l):
    return SECS.get(l) or {}


def role(rec):
    if rec.get("warm"):
        return "warm"
    return "arm" if re.search(r"-d0(-r)?$", rec.get("clip", "")) else "dense twin"


def load_label(l):
    v = [r_.get("load1") for r_ in clips(l).values() if not r_.get("warm") and r_.get("load1") is not None]
    return sum(v) / len(v) if v else None


def blocks_check(l):
    c = clips(l)
    if not c:
        return None
    ok = True
    for rec in c.values():
        want = [EDGE] if role(rec) != "dense twin" else []
        if rec.get("edge_ok") is not True or rec.get("no_request_blocks_on_sparse") != want:
            ok = False
    return ok


def mm(a):
    return "%s (%s-%s)" % (f(a["call_s"]), f(a["call_min"]), f(a["call_max"])) if a else NRY


def gap(a):
    if not a:
        return NRY
    g = a["call_s"] - TARGET
    return "%+.2f s (%s)" % (g, "at or under 8.0 s" if g <= 0 else "over")


def case_label(case, which):   # the label holding 6-step / 4-step dense twins of that case
    return {("text", 6): "t1882at-served", ("text", 4): "t1882bt-served", ("fl", 6): "t1882af-served", ("fl", 4): "t1882bf-served"}[(case, which)]


# ---- flicker
def fl_rows(l):
    d = FLICK[l]
    out = []
    for s in sorted((d or {}).get("seeds", {})):
        out.append((s, d["seeds"][s]))
    return out


_PAIR = {}
SEEDS_READ = ["42", "43", "44"]


def pair(l, s, ref):
    """clips.arm of the per-pair read reads/<label>/f1-s<seed>-<ref>.json: one dict per block set, each with
    ref, clip, ratio and blocks. joint (the tool's 'both') = the 20 % of blocks lowest by the larger of the two
    clips' motion; strict = blocks in the reference's own stillest 20 % and in the arm's own stillest 20 %;
    own = each clip on its own stillest 20 %. Three different sets: never print one's count beside another's ratio."""
    k = (l, str(s), ref)
    if k not in _PAIR:
        _PAIR[k] = (((jload(os.path.join(P, "reads", l, "f1-s%s-%s.json" % (s, ref))) or {}).get("clips") or {}).get("arm") or {})
    return _PAIR[k]


SETKEY = {"joint": "both", "strict": "strict", "own": "own"}


def fl_set(l, ref, which, field="ratio"):
    v = []
    for s, _ in fl_rows(l):
        x = pair(l, s, ref).get(SETKEY[which]) or {}
        if x.get("ratio") is not None:
            v.append(x.get(field))
    return v


def fl_ratio(l, ref, which):
    return fl_set(l, ref, which)


def per_seed(vals, n=2):
    return " / ".join(f(x, n) if isinstance(x, float) else str(x) for x in vals) if vals else NRY


def strict_words(l, ref):   # "1.88 / 1.93 / 2.30 on 601 / 580 / 546 blocks"
    return "%s on %s blocks" % (per_seed(fl_set(l, ref, "strict")), per_seed(fl_set(l, ref, "strict", "blocks")))


def console_count(l, part="f1", key="at_or_under_console_reencoded"):
    yes = n = 0
    for _, sd in fl_rows(l):
        for ref in ("R6", "R4"):
            e = (sd.get("refs") or {}).get(ref)
            if not e:
                continue
            x = e.get("f1") if part == "f1" else e.get("f2_own_mask")
            a = (x or {}).get(key)
            if a in ("yes", "no"):
                n += 1
                yes += a == "yes"
                break
    return yes, n


# ---- background
def refset(l):
    cam, mov, swim = [], [], []
    for sd in ((LOOK[l] or {}).get("seeds") or {}).values():
        for name, o in (sd.get("one") or {}).items():
            if ("R6" in name or "R4" in name) and o and o.get("valid", True):
                if o.get("cam_px") is not None:
                    cam.append(o["cam_px"])
                if o.get("static_frac") is not None:
                    mov.append(1 - o["static_frac"])
                if o.get("swim_mean") is not None:
                    swim.append(o["swim_mean"])
    return cam, mov, swim


def verdict(l, p):
    ro = p.get("ratio_own")
    if not p.get("valid", True) or ro is None:
        return "no verdict: pair not valid (%s)" % p.get("why")
    if ro <= 1.10:
        return "inside the line"
    cam, mov, swim = refset(l)
    a = p.get("arm_own_mask") or {}
    ac, asf, asw, iou = a.get("cam_px"), a.get("static_frac"), a.get("swim_mean"), p.get("mask_iou")
    if None in (ac, asf, asw) or not cam or not mov or not swim:
        return "over 1.10, rule words need figures that are missing"
    if ac > max(cam) or (1 - asf) > max(mov) + 1e-9 or (iou is not None and iou < 0.5):
        return "more motion"
    if asw > max(swim):
        return "swim one would see: check the pair"
    return "over 1.10 with no rule word fitting"


def bg_rows(l):
    out = []
    lk = LOOK[l] or {}
    for s in sorted(lk.get("seeds", {})):
        sd = lk["seeds"][s]
        for name, p in (sd.get("pairs") or {}).items():
            out.append((s, name, p, verdict(l, p), sd))
    return out


def bg_summary(l):
    rows = bg_rows(l)
    if not rows:
        return None
    ros = [p.get("ratio_own") for _, _, p, _, _ in rows]
    words = {}
    for _, _, _, v, _ in rows:
        words[v] = words.get(v, 0) + 1
    seeds = sorted({s for s, _, _, _, _ in rows})
    return {"range": rng(ros), "words": words, "seeds": seeds, "n": len(rows),
            "over": sum(1 for x in ros if x is not None and x > 1.10)}


def bg_words(l, short=False):
    b = bg_summary(l)
    if not b:
        return "background " + NRY
    w = "; ".join("%s (%d of %d pairs)" % (k, v, b["n"]) for k, v in b["words"].items())
    if short:
        return "background ratio_own %s: %s" % (b["range"], w)
    return "background ratio_own %s over seeds %s, %d of %d pairs over the 1.10 line: %s" % (
        b["range"], ", ".join(b["seeds"]), b["over"], b["n"], w)


# ---- TABLE.md
L = []
L.append("# Flash with NVIDIA's Sol schedule, edge blocks dense: seconds, flicker, background")
L.append("")
L.append("Box %s, tree commit %s, build %s. Driver drive1882.py sha256 %s, job script sha256 %s." % (BOX, COMMIT, BUILD, DRV, JOBSH))
L.append("All arms: tau 1.25, blocks 0, 1, 45, 46 of our 47 dense on the sparse forwards (NVIDIA's 0, 1, 48, 49 of 50), prefix sink (910 rows on the text cells, 5,114 on the first + last cells; receipts sol1736.jsonl of t1882bf-served and t1882af-served), Euler, 10 s 1344x768, 243 frames, seeds 42-44.")
L.append("A = Flash 6 forwards, NVIDIA's schedule (forwards 1-2 dense, 3-6 sparse). B = the card's 4-step grid, forwards 1-2 dense, 3-4 sparse. C = B with the two-thirds first forward (forward 1 at two-thirds size, dense; then dense, sparse, sparse).")
L.append("Keys of every job: %s (the driver patch that also keeps the last two blocks dense). B and C arm clips: the driver lifts the tree's rule that Flash at 4 forwards runs dense. C also:%s. Dense twins: same job, same start noise, every forward dense." % (KEYS, KEYS_C))
L.append("Broker jobs: " + ", ".join("%s %s" % (cell, JOBS.get(j, "?")) for _, cell, j, _ in CELLS) + ". No `pre-job:` line is in the broker's logs of these jobs; every job read the chip clock 32x800 MHz (stock) at its start.")
L.append("First + last rows use case ex4's start and end pictures with the kit's plain prompt of the Flash rows on record, not the serving sheet prompt (message id 5289).")
L.append("Not read yet: " + ("; ".join(missing) if missing else "nothing, every label is read") + ".")
L.append("")
L.append("## (a) Seconds per 10 s clip (mean of seeds 42-44, min-max; the warm clip is no row)")
L.append("")
L.append("| cell | arm s | its dense twin s | 6-step dense s | 4-step dense s | dense forward s | sparse forward s | low-res forward s | decode s | set-up s | mean load (arm / twin) | clean | gap to 8.0 s |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for l, cell, _, case in CELLS:
    a, t = arm(l), twin(l)
    if not a:
        L.append("| %s | %s | | | | | | | | | | | |" % (cell, NRY))
        continue
    L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | no | %s |" % (
        cell, mm(a), mm(t), mm(twin(case_label(case, 6))), mm(twin(case_label(case, 4))), f(a.get("dense_fw"), 3), f(a.get("sparse_fw"), 3),
        f(a.get("lowres_fw"), 3), f(a.get("decode"), 3), f(a.get("setup"), 3), f(a.get("load1"), 1), f((t or {}).get("load1"), 1), gap(a)))
L.append("")
L.append("Reconcile (set-up + forwards + between + tail + audio + decode + rest = call), seconds:")
for l, cell, _, _ in CELLS:
    for nm, a in (("arm", arm(l)), ("twin", twin(l))):
        if not a:
            L.append("- %s %s: %s" % (cell, nm, NRY))
            continue
        parts = [a.get(k) or 0.0 for k in ("setup", "fw_sum", "gaps", "tail", "audio", "decode", "resid")]
        L.append("- %s %s: %s = %.3f (call %.3f)" % (cell, nm, " + ".join("%.3f" % x for x in parts), sum(parts), a["call_s"]))
L.append("")
L.append("Seconds rows are NOT clean: host load was above the quiet bar. Mean 1-minute load per label: " + ", ".join(
    "%s %s" % (cell, f(load_label(l), 1) if load_label(l) is not None else NRY) for l, cell, _, _ in CELLS) + ".")
L.append("Blocks check (each sparse forward logs \"4 of 47 blocks hold no request: [0, 1, 45, 46]\"; fields no_request_blocks_on_sparse and edge_ok): " + ", ".join(
    "%s %s" % (cell, {True: "ok", False: "FAILED", None: NRY}[blocks_check(l)]) for l, cell, _, _ in CELLS) + ".")
L.append("Target 8.0 s per 10 s clip. Record for line-up: task 1868 on the same box, 6-step dense 13.95 s text / 14.70 s first + last, 4-step dense 9.79 / 10.27 s; task 1801, 4-step every block sparse 7.46 s text / 8.47 s first + last; task 1581 (blx04, older tree, first + last), NVIDIA's schedule 12.6-12.9 s against 15.1-15.4 s dense, sign-text flicker 1.10x, leaves 1.21x.")
L.append("")
L.append("## (b) Still-area flicker (grey levels of 255 a frame; a cell reads ref / arm (ratio))")
L.append("")
L.append("F1 by block set. The three sets are different blocks and are never mixed: each cell names its own block count.")
L.append("")
L.append("| cell | seed | against | joint set: ref / arm (ratio) [blocks] | strict set: ref / arm (ratio) [blocks] | own stillest: ref / arm (ratio) [blocks each] |")
L.append("|---|---|---|---|---|---|")
for l, cell, _, _ in CELLS:
    for s, sd in fl_rows(l):
        for ref in sorted(sd.get("refs") or {}):
            pr = pair(l, s, ref)

            def cs(which):
                x = pr.get(SETKEY[which]) or {}
                if x.get("ratio") is None:
                    return NRY
                return "%s / %s (%s) [%s]" % (f(x.get("ref"), 3), f(x.get("clip"), 3), f(x.get("ratio"), 3), x.get("blocks"))
            L.append("| %s | %s | %s | %s | %s | %s |" % (cell, s, ref, cs("joint"), cs("strict"), cs("own")))
L.append("")
L.append("Joint set = the 20 % of blocks (754 of 3,772 blocks of 16x16 pixels; the outer ring of blocks is left out) lowest by the larger of the reference's and the arm's motion (the tool's \"still in both\"). Strict set = blocks that are in the reference's own stillest 20 % and in the arm's own stillest 20 % (the count differs per pair). Own stillest = each clip on its own stillest 20 % (754 blocks each, two different sets).")
L.append("")
L.append("Console, pixel measure and pulse (one row per cell and seed):")
L.append("")
L.append("| cell | seed | Console F1 own at crf 23 [as delivered] | at or under Console [as delivered] | F2 own mask: arm, R6, R4, Console at crf 23 [as delivered] (no ratio) | F2 at or under Console [as delivered] | pulse arm, R6, R4 |")
L.append("|---|---|---|---|---|---|---|")
windows = []
for l, cell, _, _ in CELLS:
    rows = fl_rows(l)
    if not rows:
        L.append("| %s | %s | | | | | |" % (cell, NRY))
        continue
    for s, sd in rows:
        refs = sd.get("refs") or {}

        any_ref = refs.get("R6") or refs.get("R4") or {}
        f1, f2 = any_ref.get("f1") or {}, any_ref.get("f2_own_mask") or {}
        con = "%s [%s]" % (f(f1.get("console_own_reencoded"), 3), f(f1.get("console_own"), 3)) if f1.get("console_own") is not None else "no Console clip"
        cyn = "%s [%s]" % (f1.get("at_or_under_console_reencoded"), f1.get("at_or_under_console")) if f1.get("at_or_under_console") else "-"
        f2s = "%s, %s, %s, %s" % (f(f2.get("arm"), 4), f(((refs.get("R6") or {}).get("f2_own_mask") or {}).get("ref"), 4),
                                 f(((refs.get("R4") or {}).get("f2_own_mask") or {}).get("ref"), 4),
                                 "%s [%s]" % (f(f2.get("console_reencoded"), 4), f(f2.get("console"), 4)) if f2.get("console") is not None else "no Console clip")
        f2yn = "%s [%s]" % (f2.get("at_or_under_console_reencoded"), f2.get("at_or_under_console")) if f2.get("at_or_under_console") else "-"
        pu = "%s, %s, %s" % (f((any_ref.get("pulse_still_amp") or {}).get("arm"), 4), f(((refs.get("R6") or {}).get("pulse_still_amp") or {}).get("ref"), 4),
                            f(((refs.get("R4") or {}).get("pulse_still_amp") or {}).get("ref"), 4))
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (cell, s, con, cyn, f2s, f2yn, pu))
        w = sd.get("windows_sign_text_leaves")
        if w:
            windows.append("- %s s%s windows (sign text / leaves, own-mask figures as the read prints them): %s" % (
                cell, s, ", ".join("%s %s" % (k, " / ".join(f(x, 4) if isinstance(x, (int, float)) else str(x) for x in (v if isinstance(v, list) else [v]))) for k, v in w.items())))
L.append("")
L.append("Ratio arm / reference by set (joint and own stillest: min-max over the seeds read; strict: seeds %s in that order, with each pair's block count):" % " / ".join(SEEDS_READ))
for l, cell, _, _ in CELLS:
    if not fl_rows(l):
        L.append("- %s: %s" % (cell, NRY))
        continue
    y, n = console_count(l)
    y2, n2 = console_count(l, "f2")
    L.append("- %s (%d seeds): against R6 joint set [754 blocks] %s, strict set %s, own stillest [754 blocks each] %s; against R4 joint set [754 blocks] %s, strict set %s, own stillest [754 blocks each] %s. At or under Console at crf 23: F1 yes %d of %d seeds with a Console clip, F2 yes %d of %d." % (
        cell, len(fl_rows(l)), rng(fl_ratio(l, "R6", "joint")), strict_words(l, "R6"), rng(fl_ratio(l, "R6", "own")),
        rng(fl_ratio(l, "R4", "joint")), strict_words(l, "R4"), rng(fl_ratio(l, "R4", "own")), y, n, y2, n2))
L += windows
L.append("")
L.append("R6 = 6-step dense, R4 = 4-step dense, same seed and start noise. Equal encode = x264 crf 23 veryfast from the exported mp4 (task 1801's line). Ratios are given on the joint set, on the strict set and on each clip's own stillest blocks, each labelled with its set and block count (correction of message id 5815; an earlier copy of this table printed the strict set's block count in brackets beside the joint set's ratio, which project ltx-rt-mac's review found: the figures themselves have not changed, and nothing was rendered again); F2 is a figure on each clip's own mask and gets no ratio. 3 seeds is a small sample.")
L.append("")
L.append("## (c) Background (bgstab on the raw exports; a cell reads reference > arm in its own mask)")
L.append("")
L.append("| cell | seed | against | ratio_own | swim_mean | swim_p95 | cam_px | static_frac | mask_iou | rule words | PSNR dB / PCC against the twin |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for l, cell, _, _ in CELLS:
    rows = bg_rows(l)
    if not rows:
        L.append("| %s | %s | | | | | | | | | |" % (cell, NRY))
        continue
    for s, name, p, v, sd in rows:
        d_, a_ = p.get("dense") or {}, p.get("arm_own_mask") or {}
        ps = sd.get("psnr") or {}
        pst = "%s (min %s) / %s (min %s)" % (f(ps.get("psnr_mean")), f(ps.get("psnr_min")), f(ps.get("pcc_mean"), 4), f(ps.get("pcc_min"), 4)) if ps and name.startswith("twin") else ("" if ps else NRY)
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            cell, s, name.replace("=", " = "), f(p.get("ratio_own"), 3), "%s > %s" % (f(d_.get("swim_mean"), 4), f(a_.get("swim_mean"), 4)),
            "%s > %s" % (f(d_.get("swim_p95"), 4), f(a_.get("swim_p95"), 4)), "%s > %s" % (f(d_.get("cam_px"), 3), f(a_.get("cam_px"), 3)),
            "%s > %s" % (f(d_.get("static_frac"), 3), f(a_.get("static_frac"), 3)), f(p.get("mask_iou"), 3), v, pst))
    sk = [x for _, sd in sorted(((LOOK[l] or {}).get("seeds") or {}).items()) for x in (sd.get("skipped") or [])]
    notyet = [s for s in ("42", "43", "44") if s not in ((LOOK[l] or {}).get("seeds") or {})]
    if sk or notyet:
        L.append("| %s | %s | %s | | | | | | | | |" % (cell, ", ".join(notyet) or "-", "; ".join(([NRY] if notyet else []) + sk)))
L.append("")
L.append("Rule words follow RULE.txt: ratio_own up to 1.10 = inside the line (the tool's line, a number, no verdict of ours). Over it: \"more motion\" when the arm's cam_px or its moving share (1 - static_frac) is above the largest of the reference set of that label (the R6 and R4 clips read so far), or mask_iou is under 0.5; \"swim one would see: check the pair\" when cam_px and moving share are not above that set and the arm's swim_mean is above its largest. Text arms can be another picture than their twin. PSNR / PCC: luma, per frame, mean over frames.")
L.append("Per cell: " + "; ".join("%s: %s" % (cell, bg_words(l)) for l, cell, _, _ in CELLS) + ".")
L.append("")
L.append("## (d) Paths")
L.append("")
for l, cell, _, _ in CELLS:
    L.append("- %s raw clips: %s/%s/ ; reads: %s/reads/%s/" % (cell, D, l, P, l))
    for s, sd in sorted(((LOOK[l] or {}).get("seeds") or {}).items()):
        fs = sd.get("files") or {}
        if fs:
            snd = (fs.get("pair") or "")[:-4] + "-arm-sound.mp4"
            L.append("  - s%s: " % s + " ; ".join("%s %s" % ("pair (dense clip's sound)" if k == "pair" else k, v) for k, v in fs.items()) +
                     (" ; pair (arm's sound, same picture) %s" % snd if fs.get("pair") and os.path.isfile(snd) else ""))
L.append("- identity of every clip: %s/IDENTITY.tsv ; rule: %s/RULE.txt ; crf 23 copies (measure only): %s/enc23/" % (P, P, D))
L.append("")
L.append("Sound in the pairs: a pair file `...-dense-left-arm-right.mp4` carries the dense clip's sound only, so it cannot be used to judge the arm's sound. The file `...-dense-left-arm-right-arm-sound.mp4` beside it is the same picture (stream copy) with the arm's sound. This page holds no sound measure of the arms: their sound was not scored or listened to here.")
L.append("What was looked at: this task read its figures from every frame of the clips (frames 24-242 for flicker) but judged the look from the six-frame sheets and crops, not from full-rate play. Project ltx-rt-mac's review of the A-text copy looked at frames 0 / 8 / 24 / 60 / 120 / 240 of seeds 42-44 only, not at full-rate swim or sound. VBench was not run.")
L.append("")
L.append("luma lines are read on raw clips; the serving host corrects them for users")
write(os.path.join(P, "TABLE.md"), "\n".join(L) + "\n")

# ---- notes
notes = {}
for l, cell, _, case in CELLS:
    a, t = arm(l), twin(l)
    head = "ROWS flash nvidia sched: %s " % cell
    long_def, short_def = ARMDEF[cell[0]]
    fl = ", first + last pictures of case ex4" if case == "fl" else ", text alone"
    parts = []   # (importance, text, shorter or None); the least important goes first
    parts.append((9, "Box %s." % BOX, None))
    parts.append((6, "%s, blocks 0, 1, 45, 46 dense on the sparse forwards, tau 1.25%s, 10 s 1344x768, seeds 42-44." % (long_def, fl), "%s%s." % (short_def, fl)))
    if a:
        parts.append((10, "Seconds: arm %s against its dense twin %s." % (mm(a).replace(" (", " s (", 1), mm(t).replace(" (", " s (", 1)), None))
        lr = ", low-res forward %s s" % f(a.get("lowres_fw")) if a.get("lowres_fw") is not None else ""
        parts.append((7, "Sparse forward %s s, dense forward %s s%s." % (f(a.get("sparse_fw")), f(a.get("dense_fw")), lr), None))
        parts.append((10, "Gap to 8.0 s: %s. clean: no (load %s)." % (gap(a), f(load_label(l), 1)), None))
    else:
        parts.append((10, "Seconds %s." % NRY, None))
    if fl_rows(l):
        y, n = console_count(l)
        parts.append((9, "Still-area flicker arm / 6-step dense: joint set [754 blocks] %sx, strict set %s, own stillest [754 each] %sx; arm / 4-step dense: joint %sx, strict %s, own %sx (seeds %s, equal crf 23)." % (
            rng(fl_ratio(l, "R6", "joint")), strict_words(l, "R6"), rng(fl_ratio(l, "R6", "own")),
            rng(fl_ratio(l, "R4", "joint")), strict_words(l, "R4"), rng(fl_ratio(l, "R4", "own")), " / ".join(s for s, _ in fl_rows(l))), None))
        y2, n2 = console_count(l, "f2")
        parts.append((8, "At or under Console at the same crf 23: block measure yes %d of %d seeds with a Console clip, pixel measure yes %d of %d." % (y, n, y2, n2),
                      "At or under Console: yes %d of %d." % (y, n)))
    else:
        parts.append((9, "Flicker %s." % NRY, None))
    parts.append((5, bg_words(l)[0].upper() + bg_words(l)[1:] + ".", bg_words(l, True)[0].upper() + bg_words(l, True)[1:] + "."))
    bc = blocks_check(l)
    parts.append((7, "Blocks check %s: no request on 0, 1, 45, 46 on each sparse forward." % {True: "ok", False: "FAILED", None: NRY}[bc],
                  "Blocks check %s." % {True: "ok", False: "FAILED", None: NRY}[bc]))
    parts.append((3, "3 seeds is a small sample.", None))
    parts.append((9, "Raw clips %s/%s/, table %s/TABLE.md." % (D, l, P), None))

    def build(ps):
        return head + " ".join(x[1] for x in ps)
    while len(build(parts)) > 940:
        cand = [i for i, x in enumerate(parts) if x[2] is not None]
        if cand:
            i = min(cand, key=lambda j: parts[j][0])
            parts[i] = (parts[i][0], parts[i][2], None)
        else:
            i = min(range(len(parts)), key=lambda j: parts[j][0])
            del parts[i]
    txt = build(parts)
    assert len(txt) <= 940 and txt.startswith(head) and "\n" not in txt, (cell, len(txt))
    notes[cell] = txt
    write(os.path.join(P, "notes", cell + ".txt"), txt + "\n")

# ---- IDENTITY.tsv
cols = ["cell", "clip file", "role", "seed", "forwards", "kind", "broker job id", "box", "tree commit", "build", "driver sha256", "keys",
        "clip sha256 (box)", "local sha256 match", "sidecar", "start-noise sha256", "frames sha256", "blocks without a request on sparse forwards",
        "NVIDIA block map", "sink"]
I = ["\t".join(cols)]
for l, cell, j, _ in CELLS:
    if not clips(l):
        I.append("\t".join([cell, NRY] + [""] * (len(cols) - 2)))
        continue
    for name, rec in clips(l).items():
        rl = role(rec)
        keys = "ATTN=1 TAU=1.25 DENSE_STEPS=2 DENSE_LAYERS=2 EDGE_LAST=2"
        if cell[0] == "C":
            keys += " LOWRES_STEPS=1 LOWRES_SCALE=2/3 COUNT_LOWRES=1"
        keys += " lift4=%s" % rec.get("lift4") + ("; every forward dense" if rl == "dense twin" else "")
        mp4 = os.path.join(D, l, name + ".mp4")
        bs = BOXSHA.get("%s/%s.mp4" % (l, name))
        match = "missing" if not os.path.isfile(mp4) else ("no box sha" if not bs else ("yes" if sha_file(mp4) == bs else "no"))
        side = os.path.join(D, l, name + ".json")
        nb = rec.get("no_request_blocks_on_sparse") or []
        I.append("\t".join(str(x) for x in [
            cell, name + ".mp4", rl, rec.get("seed"), rec.get("forwards"), rec.get("kind"), JOBS.get(j, "?"), BOX, rec.get("commit") or COMMIT,
            rec.get("build") or BUILD, DRV, keys, bs or "not on the box list", match, side if os.path.isfile(side) else "missing: " + side,
            rec.get("noise"), rec.get("frames_sha"), "; ".join(",".join(str(b) for b in x) for x in nb) if nb else "none (no sparse forward)",
            "0,1,48,49 -> 0,1,45,46", "prefix"]))
write(os.path.join(P, "IDENTITY.tsv"), "\n".join(I) + "\n")

# ---- MESSAGE.md
def sec(l):
    a = arm(l)
    return "%s s" % f(a["call_s"]) if a else NRY


def reach(l):
    a = arm(l)
    if not a:
        return NRY
    return "%s s, %s 8.0 s (%+.2f s)" % (f(a["call_s"]), "reaches" if a["call_s"] <= TARGET else "does not reach", a["call_s"] - TARGET)


M = []
M.append("**Flash with NVIDIA's schedule (first two forwards dense, the rest sparse, first two and last two blocks always dense): seconds, flicker, background**")
M.append("")
M.append("Answer: B (4 forwards) text %s; first + last %s. C (B with a two-thirds first forward) text %s; C was not run on first + last. A (6 forwards) text %s; first + last %s. These seconds are not clean: the host was busy during every run." % (
    reach("t1882bt-served"), reach("t1882bf-served"), reach("t1882ct-served"), reach("t1882at-served"), reach("t1882af-served")))
M.append("")
M.append("Seconds per 10 s clip, 1344x768, mean of seeds 42-44, box %s:" % BOX)
M.append("")
M.append("| | text | first + last |")
M.append("|---|---|---|")
M.append("| A: 6 forwards, NVIDIA's schedule | %s | %s |" % (sec("t1882at-served"), sec("t1882af-served")))
M.append("| B: 4 forwards, 2 dense + 2 sparse | %s | %s |" % (sec("t1882bt-served"), sec("t1882bf-served")))
M.append("| C: B with two-thirds first forward | %s | not run |" % sec("t1882ct-served"))
M.append("| 6-step dense (same jobs) | %s | %s |" % (mm(twin("t1882at-served")), mm(twin("t1882af-served"))))
M.append("| 4-step dense (same jobs) | %s | %s |" % (mm(twin("t1882bt-served")), mm(twin("t1882bf-served"))))
M.append("")
M.append("On record: task 1868, 6-step dense 13.95 / 14.70 s, 4-step dense 9.79 / 10.27 s; task 1801, 4-step every block sparse 7.46 / 8.47 s; task 1581 (older tree, first + last), NVIDIA's schedule 12.6-12.9 s against 15.1-15.4 s dense.")
M.append("")
CON = []
M.append("Still-area flicker, arm / dense (1.00 = same; equal x264 crf 23 encode; block measure):")
M.append("")
M.append("| cell | against | joint set [754 blocks] | strict set (seeds %s) | own stillest [754 blocks each] |" % " / ".join(SEEDS_READ))
M.append("|---|---|---|---|---|")
for l, cell, _, _ in CELLS:
    if not fl_rows(l):
        M.append("| %s | %s | | | |" % (cell, NRY))
        continue
    y, n = console_count(l)
    y2, n2 = console_count(l, "f2")
    CON.append("%s block measure yes %d of %d, pixel measure yes %d of %d" % (cell, y, n, y2, n2))
    for ref, name in (("R6", "6-step dense"), ("R4", "4-step dense")):
        M.append("| %s | %s | %sx | %s | %sx |" % (cell, name, rng(fl_ratio(l, ref, "joint")), strict_words(l, ref), rng(fl_ratio(l, ref, "own"))))
M.append("")
M.append("Joint set = the 754 blocks lowest by the larger of the two clips' motion; strict set = blocks in both clips' own stillest 20 %, with its count per seed; own stillest = each clip on its own 754 stillest blocks. They are three different sets.")
M.append("At or under Console at the same crf 23: " + "; ".join(CON) + ".")
M.append("Console has clips for some seeds only; counts are over those. Three seeds is a small sample. Task 1581 measured 1.10x (sign text) and 1.21x (leaves) for NVIDIA's schedule on the older tree.")
M.append("")
M.append("Background (1.10 is the tool's line, not a verdict of ours):")
for l, cell, _, _ in CELLS:
    M.append("- %s: %s" % (cell, bg_words(l)))
M.append("")
M.append("Not clean: host load was above the quiet bar on every run (mean load " + ", ".join(
    "%s %s" % (cell, f(load_label(l), 1) if load_label(l) is not None else NRY) for l, cell, _, _ in CELLS) + "). Chip clock was stock. First + last used the kit's plain prompt, not the serving sheet prompt.")
bcs = [blocks_check(l) for l in LABELS]
M.append("Blocks check (first two and last two blocks dense on every sparse forward): " + ("ok on every label read" if all(b for b in bcs if b is not None) and any(bcs) else "see the table") +
         (", %d label(s) not read yet" % bcs.count(None) if None in bcs else "") + ".")
if missing:
    M.append("Not read yet: " + "; ".join(re.sub(r" \(t1882\w+-served\)", "", m) for m in missing) + ".")
M.append("")
M.append("Paths: table %s/TABLE.md, clip identity %s/IDENTITY.tsv, sheets %s/sheets/, crops %s/crops/, side-by-side pairs %s/pairs/, raw clips %s/." % (P, P, P, P, P, D))
M.append("Luma lines are read on raw clips; the serving host corrects them for users.")
assert len(M) < 60, len(M)
write(os.path.join(P, "MESSAGE.md"), "\n".join(M) + "\n")

print("wrote %s/TABLE.md (%d lines), IDENTITY.tsv (%d clips), MESSAGE.md (%d lines), notes: %s" % (
    P, len(L), len(I) - 1, len(M), ", ".join("%s %d chars" % (k, len(v)) for k, v in notes.items())))
