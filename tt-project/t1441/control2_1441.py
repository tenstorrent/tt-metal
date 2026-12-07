"""control2_1441.py: task 1441's control2 table (RULE.txt in /home/smarton/fasth3/private/mystic-chili/control2).
Mystic as served on the FreshMart owl start picture, seeds 44, 42, 43: (a) ex1p, the text's two placement sentences
rewritten to the picture, against (b) ex1, the text as written, from the same start noise as task 1418's control;
task 1418's own (b) clips beside; and task 1402's base-model clips of the scene (a side row). Reads rows only."""
import json
import os
import time

D = "/home/smarton/fasth3/data/t1441/out/mys"
D18 = "/home/smarton/fasth3/data/t1418/out/mys"
BASE = "/home/smarton/fasth3/data/t1402/out/lxf"
R = "/home/smarton/fasth3/private/mystic-chili/control2/rows"
R18 = "/home/smarton/fasth3/private/mystic-chili/rows/control"
SEEDS = (44, 42, 43)
os.environ["TZ"] = "America/Los_Angeles"
time.tzset()


def js(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}


def nz(j):
    n = j.get("noise_sha256") or [{}]
    n = n[0] if isinstance(n, list) else n
    return str(n.get("video", ""))[:12] if isinstance(n, dict) else str(n)[:12]


def near(p):
    seen = {}
    if os.path.exists(p):
        for line in open(p):
            try:
                l = json.loads(line)
            except Exception:
                continue
            seen[l.get("name") or os.path.basename(l["path"]).rsplit(".", 1)[0]] = l["whole"]
    return seen


def flick(p):
    try:
        for ln in open(p):
            t = ln.split()
            if "flicker" in t:
                return float(t[t.index("flicker") + 1]), t[t.index("still") + 1]
    except Exception:
        pass
    return None, ""


NC, NC18 = near(f"{R}/nearcopy.jsonl"), near(f"{R18}/nearcopy.jsonl")
H = (f"{'clip':26s} {'k25':>5s} {'k50':>5s} {'k75':>5s} {'k100':>5s} {'kmin':>5s} {'max_d':>6s} {'frame':>5s} {'med':>5s} {'rule':5s}"
     f" {'cam':>5s} {'net':>6s} {'zoom':>5s} {'held':>5s} {'signfl':>6s} {'still':>6s} {'noise':5s} {'prompt':12s} {'crc32':8s} warn render_s")


def row(n, rec_dir, rows, nc, tag=None):
    """one table line; returns 'holds', 'MISS' or None (no clip)"""
    j = js(f"{rec_dir}/{n}.json")
    if not j:
        print(f"{tag or n:26s} not rendered")
        return None
    b, sw, w = js(f"{rows}/{n}.bg.json"), js(f"{rows}/{n}.swim.json"), nc.get(n) or {}
    d = w.get("d") or [float("nan")]
    m = max(d)
    cad = ""
    try:
        t = open(f"{rows}/{n}.cadence.txt").read().split("|")[0].split()
        cad = t[t.index("held") + 1]
    except Exception:
        pass
    fl, st = flick(f"{rows}/{n}.pf-sign.txt")
    seed = int(n.rsplit("-s", 1)[1])
    same = "same" if nz(j) and nz(j) == nz(js(f"{D18}/mys-ex1-10-S-s{seed}.json")) else "NO"
    k = b.get("kept_min")
    v = None if (m != m or k is None) else ("holds" if (m < 10 and k >= 0.50) else "MISS")
    print(f"{tag or n:26s} {b.get('kept_25', ''):>5} {b.get('kept_50', ''):>5} {b.get('kept_75', ''):>5} {b.get('kept_100', ''):>5} {b.get('kept_min', ''):>5}"
          f" {m:6.1f} {d.index(m) + 1 if m == m else 0:5d} {w.get('median', float('nan')):5.2f} {v or '?':5s}"
          f" {sw.get('cam_px_s', ''):>5} {sw.get('cam_net_px', ''):>6} {sw.get('zoom_pct_s', ''):>5} {cad:>5s} {'' if fl is None else format(fl, '.3f'):>6s} {st:>6s}"
          f" {same:5s} {str(j.get('prompt_sha256'))[:12]:12s} {str(j.get('crc32'))[:8]:8s} {len(j.get('warnings') or []):4d} {j.get('render_s')}")
    for x in (j.get("warnings") or [])[:3]:
        print("    warning:", str(x)[:160])
    return v if same == "same" else None


print(f"CONTROL2.txt written {time.strftime('%H:%M PST %m-%d')} by tt-project/t1441/control2_1441.py; rule: ../RULE.txt and")
print("../RULE-ADDENDUM-EULER.txt. Mystic = fused file v1tm025, one pass, 8 forwards, shift 12, text alone at 1344x768,")
print("start-picture job, 10 s, tree ltx-rt f0920c13c067, blx04. Step: res_multistep (serving's wrapper; what the spec and")
print("task 1418's control ran) and Euler (the tree's step; what serving's code runs since ltx-server 84951674c, 11-30).")
print("Rows on the raw export (x264 veryfast crf 17, mbtree=0, no filter) of our lossless frames; max_d (C1, the largest")
print("whole-frame change, holds under 10) on the lossless frames themselves, 'frame' = where it falls. kept_*: bgkept.py,")
print("the top 45% band of frame 0 found again at 25/50/75/100% of the clip (holds at kmin 0.50 or more). rule = both lines.")
print("cam/net/zoom: swim.py (px/s, net px, %/s). signfl/still: perframe.py's flicker of still pixels in the sign window")
print("300,60,660,170 and the share of pixels it counted still. noise 'same' = the start noise sha256 equals task 1418's")
print("control clip of that seed.")
print()


def smp(arm):
    v = sorted({str(js(f"{D}/mys-{c}-10-{arm}-s{s}.json").get("sampler")) for c in ("ex1p", "ex1") for s in SEEDS} - {"None"})
    return "; ".join(v) or "no record yet"


def word(A, Bv, a, b):
    if None in list(A.values()) + list(Bv.values()):
        return "NOT DECIDED by the numbers: a clip is missing, not measured, or its start noise differs"
    bm = [s for s in SEEDS if Bv[s] == "MISS"]
    am = [s for s in SEEDS if A[s] == "MISS"]
    if not bm:
        return f"NOT DECIDED by the numbers: {b} does not miss on any seed" + (f"; {a} misses on {am}" if am else "")
    if not am:
        return f"CONFIRMED by the numbers: {a} holds on all three seeds, {b} misses on seed(s) {bm}"
    if all(x in am for x in bm):
        return f"REFUTED by the numbers: {a} misses on every seed on which {b} misses ({bm}); {a} misses on {am}"
    return f"NOT DECIDED by the numbers: {a} misses on {am}, {b} misses on {bm}"


V = {}
for arm, a, b, what in (("S", "(a)", "(b)", "res_multistep: the pair of RULE.txt"), ("E", "(aE)", "(bE)", "Euler: the pair of the addendum")):
    A, Bv = {}, {}
    print(f"== {a} text matched to the picture (case ex1p), {what}; record's sampler: {smp(arm)} ==")
    print(H)
    for s in SEEDS:
        A[s] = row(f"mys-ex1p-10-{arm}-s{s}", D, R, NC)
    print(f"== {b} text as written (case ex1), {what} ==")
    print(H)
    for s in SEEDS:
        Bv[s] = row(f"mys-ex1-10-{arm}-s{s}", D, R, NC)
    V[arm] = word(A, Bv, a, b)
print("== (b) as task 1418's control rendered it (job 544; rows from task 1418's files, no sign flicker measured there) ==")
print(H)
for s in SEEDS:
    row(f"mys-ex1-10-S-s{s}", D18, R18, NC18, tag=f"1418:mys-ex1-10-S-s{s}")
print("== base H3, LightX2V fused file, two passes 4+3 LCM, text as written, same start noise (task 1402, tree 4357e651603e, 12-06) ==")
print("   r4text = text alone, r4tree = the tree's own keys for the text; a side row: decides nothing")
print(H)
for arm in ("r4text", "r4tree"):
    for s in SEEDS:
        row(f"lxf-ex1-10-{arm}-s{s}", BASE, R, NC)
print()
print("verdict, res_multistep pair (RULE.txt):", V["S"])
print("verdict, Euler pair (addendum):       ", V["E"])
print("(a look can turn a hold into a miss, never the reverse: the looks are in ../look and in the hand-off)")
for s in SEEDS:
    a, b, o = js(f"{D}/mys-ex1p-10-S-s{s}.json"), js(f"{D}/mys-ex1-10-S-s{s}.json"), js(f"{D18}/mys-ex1-10-S-s{s}.json")
    if b and o:
        print(f"seed {s}: (b) crc32 {b.get('crc32')} against task 1418's {o.get('crc32')}: {'the same frames' if b.get('crc32') == o.get('crc32') else 'frames differ'}"
              + (f"; (a) crc32 {a.get('crc32')}" if a else ""))
print()
print("== crisp.py on ex1 (windows sign 500,95,440,130 and owl 590,530,85,65; 1.00 = the start picture) ==")
for f in sorted(os.listdir(R)):
    if f.endswith(".crisp.txt"):
        print(open(f"{R}/{f}").read().rstrip())
