#!/usr/bin/env python3
"""rows1492.py [SP DN]   (default flashp1 flashd1)

Task 1492: the rows of /home/smarton/fasth3/private/flash/RULE-add-1492.txt that qual1492.sh's table does not hold,
for the moving-camera text scene (cams, 10 s 1344x768, 6 forwards) of HyperFlow Flash, arm P (Sol attention) against
dense D:
  a  the six-seed background line: ratio_own of seeds 44, 42, 43 as task 1474 wrote them, and of 45, 46, 47 from this
     task's bgstab.py rows (qual1492.sh made them from the raw exports);
  c  static_frac per seed, and the fine-detail rows at hair scale and edge scale on frames 8, 24, 120, read on each
     job's lossless frames (yuv420p luma), whole frame less a 16 px border.
Detail measure, fixed before any clip of this task was opened: the band's energy (variance), as chat-run/bands.py
does, with the addendum's blurs: hair = luma minus its 3x3 binomial blur, edge = 3x3 binomial blur minus 7x7 binomial
blur. Line: P's three-seed mean not under 0.90 x D's at each frame. Line b (by eye) is not a number and not here.
Writes ROWS-flash-sol-text-1492.txt beside the qual table and rows1492.json in the post folder. CPU only.
"""
import json, os, statistics, sys
import numpy as np

SP, DN = (sys.argv[1:3] + ["flashp1", "flashd1"])[:2] if len(sys.argv) >= 3 else ("flashp1", "flashd1")
OUT = os.environ.get("ROWS1492_OUT", "/home/smarton/fasth3/data/t1492/out")
R = os.environ.get("ROWS1492_R", f"/home/smarton/fasth3/data/t1492/post/{SP}-vs-{DN}")
TAB = os.environ.get("ROWS1492_TAB", "/home/smarton/fasth3/private/flash/timings/ROWS-flash-sol-text-1492.txt")
REQ, W, H, MARGIN = "cams-n243-f6-t", 1344, 768, 16
OLD = {"44": 1.146, "42": 1.011, "43": 1.160}   # task 1474, QUAL-flashp1-vs-flashd1.txt, taken as written
NEW = ("45", "46", "47")
FRAMES = (8, 24, 120)
LINE_MEAN, LINE_DETAIL = 1.100, 0.90


def last_json(path):
    try:
        with open(path) as f:
            rows = [json.loads(x) for x in f if x.strip()]
        return rows[-1] if rows else None
    except (OSError, ValueError):
        return None


def binom(a, taps):
    k = np.asarray(taps, np.float64) / sum(taps)
    r = len(k) // 2
    for axis in (0, 1):
        p = np.pad(a, [(r, r) if i == axis else (0, 0) for i in (0, 1)], mode="edge")
        n = a.shape[axis]
        a = sum(k[j] * np.take(p, range(j, j + n), axis=axis) for j in range(len(k)))
    return a


def detail(label, seed):
    path = f"{OUT}/{label}/frames/{label}-{REQ}-s{seed}.yuv"
    fs = W * H * 3 // 2
    if not os.path.exists(path) or os.path.getsize(path) % fs:
        return None
    m = np.memmap(path, np.uint8, "r")
    out = {}
    for f in FRAMES:
        if (f + 1) * fs > m.size:
            return None
        y = np.asarray(m[f * fs:f * fs + W * H], np.float64).reshape(H, W)
        b3, b7 = binom(y, (1, 2, 1)), binom(y, (1, 6, 15, 20, 15, 6, 1))
        c = (slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN))
        out[f] = {"hair": float(np.var((y - b3)[c])), "edge": float(np.var((b3 - b7)[c]))}
    return out


L, J = [], {"old": OLD, "new": {}, "detail": {}}
say = L.append
say("ROWS flash sol text, task 1492: HyperFlow Flash, text request, moving-camera scene (cams), 10 s 1344x768, 6 forwards")
say(f"P = {SP} (H3_SOL_ATTN=1, forwards 1-2 dense) against D = {DN} (dense), same start noise, tree 5335e68f5e7e.")
say("Rule: /home/smarton/fasth3/private/flash/RULE-add-1492.txt (written before any clip). Line b (by eye) is in the hand-off.")
say("")

# a: background, six seeds
rows = {s: last_json(f"{R}/bg/{REQ}-s{s}.jsonl") for s in NEW}
first = {s: last_json(f"{R}/first/{REQ}-s{s}.json") for s in NEW}
dsw = [r["dense"]["swim_mean"] for r in rows.values() if r and r.get("valid")]
lim = 2 * statistics.stdev(dsw) / (sum(dsw) / len(dsw)) if len(dsw) >= 2 and sum(dsw) > 0 else None
vals, outside, static_bad, why = {}, [], [], []
say("a BACKGROUND ratio_own P/D (bgstab.py; read on the raw exports, x264 crf 17 of each job's lossless frames)")
say("  seed   ratio   swim px a frame P/D   camera px a frame P/D   static_frac P/D   note")
for s, v in OLD.items():
    say(f"  {s}     {v:.3f}   (task 1474's row, taken as written; its frames are deleted)")
for s in NEW:
    r, fp = rows[s], first[s]
    if not r or not r.get("valid") or r.get("ratio_own") is None:
        say(f"  {s}     n/a     no valid bgstab.py row"); why.append(f"s{s}: no valid background row"); continue
    if not (fp or {}).get("noise_equal"):
        say(f"  {s}     n/a     start noise not shown equal in both arms: no row"); why.append(f"s{s}: start noise not equal"); continue
    d, a = r["dense"], r["arm"]
    cd, ca = d.get("cam_px", 0), a.get("own", {}).get("cam_px", a.get("cam_px", 0))
    if not (min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * max(min(cd, ca), 1e-6)):
        say(f"  {s}     {r['ratio_own']:.3f}   the pair does not count (camera {ca:.2f}/{cd:.2f} px a frame)"); why.append(f"s{s}: pair does not count"); continue
    out = lim is not None and r["ratio_own"] - 1 > lim
    sbad = a["static_frac"] < 0.7 * d["static_frac"]
    vals[s] = r["ratio_own"]; outside += [s] if out else []; static_bad += [s] if sbad else []
    J["new"][s] = {"ratio_own": r["ratio_own"], "swim": [a["swim_mean"], d["swim_mean"]], "cam_px": [ca, cd],
                   "static_frac": [a["static_frac"], d["static_frac"]], "outside": out, "static_bad": sbad}
    say(f"  {s}     {r['ratio_own']:.3f}   {a['swim_mean']:.3f}/{d['swim_mean']:.3f}           {ca:.2f}/{cd:.2f}             "
        f"{a['static_frac']:.3f}/{d['static_frac']:.3f}       {'OUTSIDE the bound' if out else ''}{' static_frac under 0.7 x D' if sbad else ''}")
six = list(OLD.values()) + list(vals.values())
mean6 = round(sum(six) / len(six), 3) if len(vals) == 3 else None
mean3 = round(sum(vals.values()) / 3, 3) if len(vals) == 3 else None
bound = f"{1 + lim:.3f}" if lim is not None else "n/a"
a_ok = mean6 is not None and mean6 <= LINE_MEAN and not outside
J.update(mean6=mean6, mean3_new=mean3, bound=bound, outside=outside, static_bad=static_bad, a_ok=a_ok, not_rows=why)
say(f"  six-seed mean {mean6 if mean6 is not None else 'n/a (' + '; '.join(why) + ')'}   line: at most {LINE_MEAN:.3f}   "
    f"(mean of 45, 46, 47 alone: {mean3 if mean3 is not None else 'n/a'}; of 44, 42, 43: {sum(OLD.values()) / 3:.3f})")
say(f"  seed outside if over {bound} (2 x stdev/mean of D's own swim over 45, 46, 47): {', '.join(outside) if outside else 'none'}")
say(f"  a: {'HOLD' if a_ok else 'MISS'}")
say("")

# c: static_frac and fine detail
say(f"c static_frac of P at least 0.7 x D's on each seed: {'HOLD' if len(vals) == 3 and not static_bad else 'MISS' if static_bad else 'n/a'}")
say("")
say("c FINE DETAIL, band energy (variance) of the luma, whole frame less a 16 px border; read on each job's lossless frames")
say("  hair = luma minus its 3x3 binomial blur; edge = 3x3 blur minus 7x7 blur. Cells are P/D. The number rewards grain: crops decide.")
det = {a: {s: detail(a, s) for s in NEW} for a in (SP, DN)}
c_ok, c_seen = True, True
for band in ("hair", "edge"):
    for f in FRAMES:
        cells, pm, dm = [], [], []
        for s in NEW:
            p, d = det[SP][s], det[DN][s]
            if not p or not d:
                cells.append("n/a"); continue
            cells.append(f"{p[f][band]:.2f}/{d[f][band]:.2f}"); pm.append(p[f][band]); dm.append(d[f][band])
        if len(pm) == 3:
            ratio = (sum(pm) / 3) / (sum(dm) / 3)
            ok = ratio >= LINE_DETAIL; c_ok &= ok
            J["detail"][f"{band}{f}"] = {"P": pm, "D": dm, "ratio_of_means": round(ratio, 3), "ok": ok}
            tail = f"mean {sum(pm) / 3:.2f}/{sum(dm) / 3:.2f} = {ratio:.3f}   {'HOLD' if ok else 'MISS'} (line: not under {LINE_DETAIL:.2f})"
        else:
            c_seen = False; tail = "mean n/a (a clip's frames are missing)"
        say(f"  {band} scale frame {f:<4} s45 {cells[0]}   s46 {cells[1]}   s47 {cells[2]}   {tail}")
J["detail_ok"] = c_ok if c_seen else None
say(f"  fine detail: {'HOLD' if c_ok and c_seen else 'MISS' if c_seen else 'n/a'}")
say("")
say("Elsewhere: first pass (luma PSNR, PCC, audio cosine), pulse, seconds a clip: QUAL-" + f"{SP}-vs-{DN}-cams-s45-47.txt and ROWS-port-1492.txt beside this file.")
say("VBench: see the hand-off (only through fasth3-score, when a scoring host answers).")
os.makedirs(R, exist_ok=True)
with open(f"{R}/rows1492.json", "w") as f:
    json.dump(J, f, indent=1)
with open(TAB + ".new", "w") as f:
    f.write("\n".join(L) + "\n")
os.replace(TAB + ".new", TAB)
print("\n".join(L))
