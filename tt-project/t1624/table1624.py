#!/usr/bin/env python3
"""table1624.py [author QUAL] [our QUAL]
Task 1624's table: per rule row of task 1616, the author's branch at 4 / 6 forwards beside ours at 4 / 6, both ratios,
and per row whether a miss is the model's own on this hardware or ours.
Reads only the two QUAL files that task 1616's script wrote (ours: qual1616.sh, the author's: qual1624.sh, the same
script with settable paths, run on yyz2-c31u02). Cells there are arm/base = 4 forwards / 6 forwards per seed; the means
and the rule lines are computed here again from those cells and set against each file's own HOLD/MISS column.
Verdict per row (the task's spec): a row our port misses is "the model's own on this hardware" when the author's branch
shows it too (flicker: its 4-over-6 ratio not more than 5 points under ours; pulse: at 2x or more; other rows: it
breaks the same line), and "ours" when the author's branch holds task 1616's rule at 4 forwards.
"""
import re
import sys

A = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1624/post/QUAL-a4-vs-a6.txt"
O = sys.argv[2] if len(sys.argv) > 2 else "/home/smarton/fasth3/data/t1616/post/QUAL-d4-vs-b6.txt"
SEEDS = (44, 42, 43)

# (row name in the QUAL files, name here, kind, decimals)
ROWS = [
    ("1 FLICKER static_text (method)", "flicker, sign text", "flicker", 3),
    ("1 FLICKER static_leaves (method)", "flicker, leaves", "flicker", 3),
    ("2 PULSE still amp (pulse1432)", "still-area pulse", "pulse", 4),
    ("6 LUMA mean Y frame 0 (dark)", "luma, frame 0", "luma", 1),
    ("6 LUMA mean Y frame 8 (dark)", "luma, frame 8", "luma", 1),
    ("6 LUMA mean Y frame 24 (dark)", "luma, frame 24", "luma", 1),
    ("6 LUMA mean Y frame 120 (dark)", "luma, frame 120", "luma", 1),
    ("4 FUR DETAIL frame 8 (perframe)", "fur detail, frame 8", "fur", 2),
    ("4 FUR DETAIL frame 24 (perframe)", "fur detail, frame 24", "fur", 2),
    ("4 FUR DETAIL frame 120 (perframe)", "fur detail, frame 120", "fur", 2),
    ("5 THIN LINES eyes (crisp c, all)", "eyes (thin lines)", "eyes", 3),
    ("7 LAST FRAME vs last picture dB", "last frame, dB", "psnr", 2),
    ("7 frame 0 vs start picture dB", "frame 0, dB", "psnr", 2),
    ("3 HELD FRAMES % (cadence)", "held frames, %", "held", 1),
    ("KD camera slide: max shift px (sway)", "camera slide, px", "sway", 0),
]
SINGLE = [
    ("BACKGROUND ratio_own (bgstab)", "background repaint, 4 over 6", 3),
    ("first pass: PCC denoised latent", "PCC of the 4-forward latent to the 6-forward one", 4),
]
LINE = {
    "flicker": "4 at most 1.03 x 6 (mean)",
    "pulse": "4 not higher than 6 (mean)",
    "luma": "mean within 1.0 grey of 6; a seed not over 1.0 darker",
    "fur": "4 not lower than 6 by 0.10 or more (mean)",
    "eyes": "each seed not lower than 6 by 0.10 or more",
    "psnr": "4 not over 1.0 dB under 6 (mean)",
    "held": "4 not higher than 6 (mean)",
    "sway": "each seed not over 6's by more than 2 px",
}


def read(path):
    pair, one, verdict = {}, {}, {}
    for line in open(path):
        for name, _, _, _ in ROWS:
            if line.startswith(name):
                c = re.findall(r"(-?[\d.]+)/(-?[\d.]+)\*?", line[len(name):])
                if len(c) >= 3:
                    pair[name] = [(float(a), float(b)) for a, b in c[:3]]
                    verdict[name] = line.split()[-1] if line.split()[-1] in ("HOLD", "MISS") else re.search(r"(HOLD|MISS)", line).group(1)
        for name, _, _ in SINGLE:
            if line.startswith(name):
                c = re.findall(r"(-?\d+\.\d+)\*?", line[len(name):])
                if len(c) >= 3:
                    one[name] = [float(x) for x in c[:3]]
    return pair, one, verdict


def mean(v):
    return sum(v) / len(v)


def judge(kind, cells):
    """the rule line of task 1616 on one branch's three pairs: (misses, seeds outside, 4-forward mean, 6-forward mean)"""
    m4, m6 = mean([a for a, _ in cells]), mean([b for _, b in cells])
    eps = 1e-9
    if kind == "flicker":
        out = [a > 1.03 * b + eps for a, b in cells]
        miss = m4 > 1.03 * m6 + eps
    elif kind in ("pulse", "held"):
        out = [a > b + eps for a, b in cells]
        miss = m4 > m6 + eps
    elif kind == "luma":
        out = [b - a > 1.0 + eps for a, b in cells]          # the known-defect line: a seed over 1.0 grey darker
        miss = abs(m4 - m6) > 1.0 + eps or any(out)          # line 6 on the mean, or the per-seed line
    elif kind == "fur":
        out = [b - a >= 0.10 - eps for a, b in cells]
        miss = m6 - m4 >= 0.10 - eps
    elif kind == "eyes":
        out = [b - a >= 0.10 - eps for a, b in cells]
        miss = any(out)
    elif kind == "psnr":
        out = [b - a > 1.0 + eps for a, b in cells]
        miss = m6 - m4 > 1.0 + eps
    else:  # sway
        out = [a - b > 2 + eps for a, b in cells]
        miss = any(out)
    return miss, sum(out), m4, m6


def ratio(kind, m4, m6):
    if kind == "flicker":
        return f"{(m4 / m6 - 1) * 100:+.1f} %"
    if kind in ("pulse",):
        return f"{m4 / m6:.2f}x"
    if kind == "held":
        return f"{m4 - m6:+.1f}"
    if kind == "luma":
        return f"{m4 - m6:+.2f} grey"
    if kind == "psnr":
        return f"{m4 - m6:+.2f} dB"
    return f"{m4 - m6:+.3f}".rstrip("0").rstrip(".") if kind != "sway" else f"{m4 - m6:+.0f} px"


def verdict(kind, a, o):
    (am, aout, a4, a6), (om, oout, o4, o6) = a, o
    if not om and not am:
        return "no miss: both branches hold the line"
    if not om and am:
        return f"no miss of ours: the author's branch alone breaks the line ({aout} of 3 seeds)"
    own = "THE MODEL'S OWN on this hardware"
    if kind == "flicker":
        pa, po = (a4 / a6 - 1) * 100, (o4 / o6 - 1) * 100
        if not am:
            return f"OURS: the author's branch holds the line ({pa:+.1f} %)"
        if pa >= po - 5:
            how = "within 5 points of ours" if abs(pa - po) <= 5 else f"{pa - po:.1f} points more than ours"
            return f"{own}: the author's branch shows it too, {pa:+.1f} % against our {po:+.1f} % ({how})"
        return f"IN BOTH, {po - pa:.1f} points less in the author's branch ({pa:+.1f} % against our {po:+.1f} %): that part may be ours"
    if kind == "pulse":
        ra, ro = a4 / a6, o4 / o6
        if not am:
            return f"OURS: the author's branch holds the line ({ra:.2f}x)"
        if ra >= 2:
            return f"{own}: the author's branch pulses {ra:.2f}x its 6-forward clip (2x or more), ours {ro:.2f}x"
        return f"IN BOTH, under 2x in the author's branch ({ra:.2f}x against our {ro:.2f}x): the part over it may be ours"
    if kind == "luma":
        if not am:
            return f"OURS: the author's branch holds the line ({a4 - a6:+.2f} grey)"
        return (f"{own}: the author's branch is {a6 - a4:.2f} grey darker at 4 than at 6 ({aout} of 3 seeds over 1.0), "
                f"ours {o6 - o4:.2f} ({oout} of 3)")
    if not am:
        return "OURS: the author's branch holds the line"
    return f"{own}: the author's branch breaks the same line"


def cell(c, d):
    return "/".join(f"{x:.{d}f}" for x in c)


ap, a1, av = read(A)
op, o1, ov = read(O)
W = 124
print("TABLE of task 1624: HyperFlow Flash at 4 forwards against 6, the author's branch beside our port, on task 1616's rule rows")
print("=" * W)
print("""Request (the same for every clip): hedgehog ex4, first + last picture, 243 frames (10 s), 1344x768, seeds 44, 42, 43, the card's
4- and 6-forward sigma grids, one start noise per seed (sha256 equal between the two branches and within each pair).
AUTHOR = Parshwa Shah's tt-metal branch origin/pshah/hyperflow-flash at commit 4bf18ea1f1538661292cdb6167b1870b8fb50eb4,
  rendered on blx04 by task 1445 (6 forwards: job 632; 4 forwards: job 644 for seed 44, job 654 for seeds 42 and 43).
OURS   = the ltx-rt port, tree ba296b215de6, rendered on lane yyz2-c21u08 by task 1616 (its QUAL-d4-vs-b6.txt).
Encode: every clip is the raw export of the one export line (measure1345.py export --arms raw: x264 veryfast, crf 17, mbtree=0).
Measure: task 1616's own script on both pairs (the author's pair on yyz2-c31u02's host CPUs, 2026-12-09 03:55 EST; nothing on blx04's CPUs).
Cells are 4 forwards / 6 forwards. 'line' = task 1616's rule (RULE-add-1616.txt) applied to that branch's own pair.""")
print("=" * W)
print(f"{'row':<22}{'branch':<8}{'seed 44':>15}{'seed 42':>15}{'seed 43':>15}{'mean 4/6':>16}{'4 against 6':>13}  {'line':<5} rule line")
bad = []
summary = []
for name, short, kind, d in ROWS:
    if name not in ap or name not in op:
        print(f"{short:<22}n/a: the row is missing in {'the author file' if name not in ap else 'our file'}")
        bad.append(name)
        continue
    ja, jo = judge(kind, ap[name]), judge(kind, op[name])
    for tag, cells, j, v in (("author", ap[name], ja, av.get(name)), ("ours", op[name], jo, ov.get(name))):
        hm = "MISS" if j[0] else "HOLD"
        print(f"{short if tag == 'author' else '':<22}{tag:<8}" + "".join(f"{cell(c, d):>15}" for c in cells)
              + f"{cell((j[2], j[3]), d):>16}{ratio(kind, j[2], j[3]):>13}  {hm:<5} {LINE[kind] if tag == 'author' else ''}")
        # the QUAL file's own column: line 6 of the luma rows reads the mean only, its per-seed line is the KD row there
        if kind != "luma" and v and v != hm:
            bad.append(f"{name} ({tag}): this table {hm}, the QUAL file {v}")
    vd = verdict(kind, ja, jo)
    print(f"{'':<22}-> {vd}")
    summary.append((short, kind, ja, jo, vd))
print("-" * W)
for name, short, d in SINGLE:
    if name in a1 and name in o1:
        print(f"{short:<50} author " + " ".join(f"{x:.{d}f}" for x in a1[name]) + f"  mean {mean(a1[name]):.{d}f}"
              + "   | ours " + " ".join(f"{x:.{d}f}" for x in o1[name]) + f"  mean {mean(o1[name]):.{d}f}")
print("  (background line of the rule: three-seed mean at most 1.100; both hold. The PCC row decides nothing: it says the 4-forward")
print("   clip sits as far from its 6-forward clip in the author's branch as in ours.)")
print("=" * W)
missed = [s for s in summary if s[3][0]]
own = [s for s in missed if s[4].startswith("THE MODEL'S OWN")]
ours = [s for s in missed if s[4].startswith("OURS")]
part = [s for s in missed if s[4].startswith("IN BOTH")]
print(f"Rows our port misses at 4 forwards: {len(missed)} ({', '.join(s[0] for s in missed)}).")
print(f"  the model's own on this hardware: {len(own)} ({', '.join(s[0] for s in own) or 'none'})")
print(f"  ours: {len(ours)} ({', '.join(s[0] for s in ours) or 'none'})")
print(f"  in both, less in the author's branch: {len(part)} ({', '.join(s[0] for s in part) or 'none'})")
extra = [s for s in summary if s[2][0] and not s[3][0]]
if extra:
    print(f"Rows the author's branch misses and ours holds: {', '.join(s[0] for s in extra)}.")
if bad:
    print("CHECK: " + "; ".join(bad))
    sys.exit(1)
print("Check: every HOLD/MISS above (but the luma rows, which add the rule's per-seed line) equals the column of the QUAL file it was read from.")
