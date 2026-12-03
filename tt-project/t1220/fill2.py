#!/usr/bin/env python3
"""fill2.py: pass 2 over REPORT.new.md (task #1220, run 4455): the blx04 rows, P, the stale sentences. Reads look.json beside it."""
import json, os, re, subprocess, sys
R = "/home/smarton/fasth3/private/lx-chain-runaway/"
T = "/home/smarton/fasth3/tt-metal/tt-project/t1220/"
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.insert(0, T)
from rows1220 import tone_fail
src = sys.argv[1] if len(sys.argv) > 1 else R + "REPORT.new.md"
dst = sys.argv[2] if len(sys.argv) > 2 else HERE + "REPORT.pass2.md"
s = open(src).read()
rows = json.load(open(R + "t1205/rows.json"))
tone = json.load(open(R + "t1205/tone.json"))
look = json.load(open(HERE + "look.json"))
NOW = look["time"]


def rep(a, b):
    global s
    assert a in s, "missing: " + a[:70]
    s = s.replace(a, b)


def cut(start, end, new):
    """replace from the line starting with `start` up to (not including) the line starting with `end`"""
    global s
    i = s.index("\n" + start) + 1
    j = s.index("\n" + end, i) + 1
    s = s[:i] + new + s[j:]


f2 = lambda v: " ".join(f"{x:.2f}" for x in v)


def arm(a):
    r, t = rows[a], tone["blx04-" + a]
    n = min(len(r["d_last"]), len(t))
    d = r["d_last"][:n]
    o = dict(n=n, d=d, D=f2(d), mid=r["d_mid"][:n], first=r["first25"][:n], grey=r["grey_last"][:n], join=r["join"][:n - 1], t=t[:n], tf=tone_fail(t[:n]))
    o["tone"] = (f"luma mean {t[0]['luma_mean']:.0f} -> {t[n-1]['luma_mean']:.0f}, spread {t[0]['luma_spread']:.1f} -> {t[n-1]['luma_spread']:.1f}, saturation {t[0]['saturation']:.0f} -> {t[n-1]['saturation']:.0f}, "
                 f"under 24 {t[0]['dark_share']*100:.1f}% -> {t[n-1]['dark_share']*100:.1f}%, over 232 {t[0]['bright_share']*100:.1f}% -> {t[n-1]['bright_share']*100:.1f}%")
    o["spreads"] = " ".join(f"{x['luma_spread']:.1f}" for x in t[:n])
    o["sats"] = " ".join(f"{x['saturation']:.0f}" for x in t[:n])
    return o


A, L, ML, M = arm("a"), arm("lev085"), arm("mlev085"), arm("m")
d = ML["d"]
ok = dict(a=min(d) >= 0.8 and max(d) <= 1.6, b=d[-1] <= 1.25 * d[0], c=abs(ML["grey"][-1] - ML["grey"][0]) <= 8, d=min(ML["mid"]) >= 0.8,
          f=max(ML["join"]) <= 2.01, g=not ML["tf"], coord=0.8 <= d[-1] / d[0] <= 1.25 and max(d) <= 1.6)
passed = [k for k in "abcdfg" if ok[k]]
failed = [k for k in "abcdfg" if not ok[k]]
full = ML["n"] >= 8
settled = full and not failed and look["mlev085_ok"]
print("mlev085:", ML["n"], "clips", ML["D"], "passes", passed, "fails", failed, "settled", settled)

# title and headings
rep("@@TIME@@", NOW)

# P head
if settled:
    head = ("**The pick: on each fed-back frame, match luma mean, spread and saturation to the stream's first picture, then level its detail to 0.85 of the\n"
            "first picture's (task #1205's arm mlev085), on the picture that conditions the model, with the frame-0 pin left as the client sent it.**\n"
            "It is the only arm that holds both drifts over the 8 clips, and each half alone fails. Nothing else in the order's list holds.\n")
else:
    head = ("**Not settled. The candidate is: on each fed-back frame, match luma mean, spread and saturation to the stream's first picture, then level its\n"
            "detail to 0.85 of the first picture's (task #1205's arm mlev085), on the picture that conditions the model, with the frame-0 pin left as sent.**\n"
            + look["unsettled_why"] + "\n")
head += (f"- mlev085, blx04, {ML['n']} clips: D {ML['D']} (last/first {d[-1]/d[0]:.2f}, highest {max(d):.2f}; the limits are 0.8-1.25 and 1.6); mid-clip\n"
         f"  {f2(ML['mid'])}; {ML['tone']};\n"
         f"  joins {min(ML['join']):.2f}-{max(ML['join']):.2f} (as served {min(A['join']):.2f}-{max(A['join']):.2f}). By RULE.txt it passes "
         + ", ".join(f"({k})" for k in passed) + (" and fails " + ", ".join(f"({k})" for k in failed) if failed else "") + f" ((g) = the tone clause).\n  The look (e): {look['mlev085']}\n"
         f"- Detail levelled alone (lev085, blx04, {L['n']} clips): D {L['D']}: level through clip 7, {L['d'][-1]:.2f} at clip 8 (over 1.6: fails (a)), and\n"
         f"  contrast and colour climb as served's do ({L['tone']}): not level. {look['lev085']}\n"
         f"- Match alone (m, blx04, {M['n']} clips): D {M['D']}: {look['m_verdict']} The match does not slow the detail climb;\n"
         f"  {M['tone']}. {look['m']}\n"
         f"- As served (blx04, {A['n']} clips): D {A['D']} (x{A['d'][3]/A['d'][0]:.2f} by clip 4: runs away); {A['tone']}.\n"
         "Two drifts run along the chain, detail and contrast/colour. Levelling moves only the band above 3 px, the match moves only the whole-frame\n"
         "figures: that is why each fixes one drift and the pick needs both.\n"
         "What the pick costs: one picture step a clip on one 1344x768 frame (CPU, not timed here), no tree change, and forwards, shift and strength\n"
         "stay as served. It needs the stream's first picture, or four numbers from it (luma mean, spread, saturation, detail figure), so it lives in the\n"
         "stream client, or in serving with a new request field (see \"Where each candidate can live\").\n"
         "Limits of this evidence: one start picture (ex4), one seed list (44-51), 8 clips, one render of each arm. " + look["limits"] + "\n")
cut("**No arm rendered so far", "- What is confirmed where:", head)

# what is confirmed where
nclips = sum(len(v.get("d_last", [])) - (1 if k != "a" and v.get("d_last") and v["d_last"][0] == rows["a"]["d_last"][0] else 0) for k, v in rows.items())
conf = ("- What is confirmed where:\n"
        f"  - blx04 (task #1205's own chain through blx04's broker, {nclips} clips, an arm whose clip 1 is as served's shares it; lossless frames kept; each fed-back frame as a client gets it; measured here on\n"
        "    the client exports): the runaway as served over 8 clips; mlev085 over " + str(ML["n"]) + " clips; lev085 over 8; m over " + str(M["n"]) + "; softened start frames (8, 8 and 4 clips);\n"
        "    strength 0.95 and 0.85 (4 clips each); 8 forwards (" + str(len(rows["d"]["d_last"])) + " clips); shift 9.0 and 3.0 (" + str(len(rows["e9"]["d_last"])) + " and " + str(len(rows["e3"]["d_last"])) + " clips).\n"
        "    Levelling and matching were applied to what conditions the model, the pin as sent: that variant only.\n"
        "  - blx04, task #1216: the HyperFlow 8 chain, 8 clips.\n"
        "  - front door only (served mp4, fed-back frame cut from the mp4; rendered before 02:48 PST): level 1.0, four bands, the chat's blur, the HyperFlow\n"
        "    front-door chain, and the variant where the client levels its own upload (level 0.85, detail only): its join step is measured there only.\n"
        "  - re-encoded on the CPU from front-door frames, never rendered or streamed: the ramp row. Computed only: level 0.85 + ramp.\n"
        "  - shown nowhere: the pick inside serving or a stream client; the pick with the client matching and levelling its own upload (the pin then shows\n"
        "    the changed picture: a step at each join, measured only for level 0.85 alone); another start picture; more than 8 clips.\n")
cut("- What is confirmed where:", "- The order's other candidates", conf)

D_, E9, E3 = rows["d"], rows["e9"], rows["e3"]
rep("  - 8 forwards, shift 9.0 and 3.0: no clip yet (task #1205's job 405 waits in blx04's line).\n",
    f"  - 8 forwards: worse. {f2(D_['d_last'])} over {len(D_['d_last'])} clips (as served {f2(A['d'][:len(D_['d_last'])])}), at twice the denoise.\n"
    f"  - Shift: not level either way. 9.0: {f2(E9['d_last'])}: a softer clip 1 and the same climb (x{E9['d_last'][-1]/E9['d_last'][0]:.2f} by clip {len(E9['d_last'])}; as served x{A['d'][len(E9['d_last'])-1]/A['d'][0]:.2f}).\n"
    f"    3.0: {f2(E3['d_last'])}: worse.\n")

# P item list of the old text is gone with the head; the join bullet
rep("mlem", "mlem") if False else None
rep("No step at the cut: join 1.30-1.33, the same as as served. The detail glides down inside the\n    clip's first half second instead: D 1.27-1.45 at frame 0, 0.83-1.10 at frame 12 (dip.txt).",
    f"No step at the cut: join {min(L['join'] + ML['join']):.2f}-{max(L['join'] + ML['join']):.2f}, the same as as served. The detail glides down inside the\n    clip's first half second instead: " + look["dip"])

# T: blx04 rows
out = subprocess.run([sys.executable, "-I", T + "rows1220.py"], capture_output=True, text=True, check=True).stdout
tab, clause = out.split("\n\n", 1)
hf = [l for l in open(HERE + "hf1216.row").read().splitlines() if l.strip()]
rep("@@BLX04ROWS@@", tab.strip() + "\n" + hf[0])
rep(" @@BLX04TONE@@", "") if "@@BLX04TONE@@" in s else None
rep("The two as-served chains agree within 2-4% in D (blx04 1.45 2.08 2.66 3.38, front door 1.40 2.02 2.62 3.31): blx04 reproduces the runaway.\nMean grey of all task #1205's clips 121-128; joins 1.28-1.35.",
    f"The two as-served chains agree within 2-4% in D through clip 7 (blx04 {A['D']}, front door 1.40 2.02 2.62 3.31 3.84 4.52 4.67 5.24;\nclip 8: blx04 10% lower): blx04 reproduces the runaway. "
    f"Mean grey of all task #1205's clips {min(min(v['grey_last']) for v in rows.values() if v.get('grey_last')):.0f}-{max(max(v['grey_last']) for v in rows.values() if v.get('grey_last')):.0f}; "
    f"joins {min(min(v['join']) for v in rows.values() if v.get('join')):.2f}-{max(max(v['join']) for v in rows.values() if v.get('join')):.2f}.\n"
    "Every clip's contrast and colour figures: t1205/tone.txt. A verdict in bold holds both rules on the clips that exist.")

# RULE.txt clause table: blx04 rows
cl = clause.strip().splitlines()
lk = {"(a)": "over-sharp, not soft", "(lev085)": look["lev085_short"], "(mlev085)": look["mlev085_short"], "(m)": look["m_short"]}
cl2 = []
for l in cl:
    for k, v in lk.items():
        if k + " |" in l:
            l = l.replace("| LOOK |", "| " + v + " |")
    cl2.append(l.replace("| LOOK |", "| not looked |"))
rep("| HyperFlow 8 as served | yes (1.01-1.46) | no (1.45) |", "\n".join(cl2) + "\n| HyperFlow 8 as served (front door) | yes (1.01-1.46) | no (1.45) |")
rep("| as served | no (5.24)", "| as served (front door) | no (5.24)")
rep("| level 1.0, sigma 3 | no (1.68", "| level 1.0, sigma 3 (front door) | no (1.68")
rep("| level 0.85, sigma 3 | yes (1.20-1.54)", "| level 0.85, sigma 3 (front door; the client levels its upload) | yes (1.20-1.54)")

# where each candidate can live
rep("twice the denoise on every LightX2V clip | no clip yet |", f"twice the denoise on every LightX2V clip | worse than as served ({f2(D_['d_last'])}) |")
rep("| per-box setting; every LightX2V clip | no clip yet |", f"| per-box setting; every LightX2V clip | not level (9.0: {f2(E9['d_last'])}; 3.0: {f2(E3['d_last'])}) |")
rep("@@LEVSTATE@@", f"alone not level: detail holds to clip 7 ({L['d'][-1]:.2f} at clip 8), contrast and colour climb. Half of the pick")
rep("@@MATCHSTATE@@", f"alone runs away in detail ({M['D']}). With the levelling: " + ("**the pick** (blx04, variant (2) only)" if settled else "the candidate (blx04, variant (2) only)"))
rep("that moves to a darker scene would be pulled back towards the first picture. Task #1205's stills of mlev085 and m are looked at for it.",
    "that moves to a darker scene would be pulled back towards the first picture. " + look["risk"])

# flicker
fl = {}
for l in open(R + "t1205/flick.txt"):
    p = l.split()
    if len(p) > 2:
        fl.setdefault(p[0], {})[p[1]] = " ".join(p[2:])
names = [("a", "as served"), ("lev085", "detail levelled 0.85"), ("mlev085", "match + level 0.85"), ("m", "match only"), ("b06", "blur 0.6"), ("b09", "blur 0.9"),
         ("bf06", "blur 0.6 fed-back only"), ("c95", "strength 0.95"), ("c85", "strength 0.85"), ("d", "8 forwards"), ("e9", "shift 9.0"), ("e3", "shift 3.0")]
flt = "blx04 chains of task #1205 (every clip that exists; t1205/flick.txt):\n" + "\n".join(
    f"{n} sign {fl[k]['sign']}, leaves {fl[k]['leaves']};" for k, n in names if k in fl and len(fl[k]["sign"].split()) > 1) + "\n" + look["flick"] + "\n"
cut("blx04 chains of task #1205 (clips 1-4", "\nPairs (side by side", flt)

rep("D of the frames around each join, four chains: dip.txt", "D of the frames around each join, six chains: dip.txt")
rep("t1205/flick.txt, sheets/t1205-soften-4.jpg, sheets/t1205-strength-3.jpg.", "t1205/flick.txt, sheets/t1205-soften-4.jpg, sheets/t1205-strength-3.jpg, sheets/t1205-match-crops.jpg, sheets/t1205-match-whole.jpg,\nsheets/ramp-reencoded-crops.jpg, dip.txt, t1216-stat.txt, t1216-flick.txt. The table rows: tt-project/t1220/rows1220.py.")
rep("@@LINE@@", look["line_time"])
rep("@@W@@", look["W"])
left = sorted(set(re.findall(r"@@[A-Z0-9]+@@", s)))
print("placeholders left:", left)
open(dst, "w").write(s)
print("wrote", dst, len(s.splitlines()), "lines")
