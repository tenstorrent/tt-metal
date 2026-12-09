#!/usr/bin/env python3
"""Task 1622: the per-shape table of the four first + last pairs (table floor ON against OFF, seed 44).

Reads the four QUAL-<cell>.txt tables (qual1622.sh), the clip JSONs of the lane jobs (seconds) and the
VBench logs (fasth3-score), and writes one table in the row style of task 1584's TABLE.txt.
The by-eye lines, the job seconds (from tt-project/state/runs/6121/lane1622b.log) and the audio levels
(ffmpeg volumedetect / silencedetect on each arm's mp4) are written here by hand.

  python3 -I table1622.py <out file>
"""
import datetime
import glob
import json
import re
import sys
import zoneinfo

PAIRS = "/home/smarton/fasth3/private/flash/firstlast-rung-shapes"
OUT = "/home/smarton/fasth3/data/t1622/out"
VB = "/home/smarton/fasth3/data/t1622/post/vb"
CELLS = ["fl10-1536x672", "fl10-768x1344", "fl15-1536x672", "fl15-768x1344"]
FRAMES = {"fl10": 243, "fl15": 362}
RUNG = {"fl10": (77824, 82688), "fl15": (113664, 120320)}
AUTHOR = {"fl10": 15.22, "fl15": 27.77}  # the author's first + last rows at 1344x768

# from tt-project/state/runs/6121/lane1622b.log: job, whole-job seconds, 1-minute load at the job's start; the hold (EST)
JOBS = {
    "fl10-1536x672": (("t1622-on-093154", 127, 33.51), ("t1622-off-093154", 139, 37.31), "04:32-04:36 EST, 289 s"),
    "fl10-768x1344": (("t1622-on-100826", 131, 38.70), ("t1622-off-100826", 123, 35.79), "05:08-05:12 EST, 257 s"),
    "fl15-1536x672": (("t1622-on-111619", 225, 29.78), ("t1622-off-111619", 154, 33.63),
                      "06:16-06:22 EST, 389 s (a first try at 06:15 EST ended after 1 s, lock busy)"),
    "fl15-768x1344": (("t1622-on-113316", 145, 30.31), ("t1622-off-113316", 147, 30.32), "06:33-06:38 EST, 299 s"),
}
# ffmpeg volumedetect + silencedetect (-50 dB, 0.5 s) on each arm's mp4: mean dB, peak dB, seconds of silence
AUDIO = {
    "fl10-1536x672": ((-26.2, -8.1, 1.33), (-26.0, -7.2, 1.34)),
    "fl10-768x1344": ((-14.8, -0.0, 1.27), (-15.6, -0.1, 0.00)),
    "fl15-1536x672": ((-27.9, -8.7, 2.77), (-28.0, -9.1, 2.76)),
    "fl15-768x1344": ((-21.0, -4.3, 0.62), (-22.1, -4.7, 1.15)),
}
EYE = {
    "fl10-1536x672": [
        "same scene and same motion in both arms; ON minus OFF shows only on the moving animals, the background",
        "difference is faint; eye and fur crops alike. No new artifact, no swim seen (0.068 / 0.083 px a frame, both",
        "tiny: the ratio 1.223 is over a tiny denominator). No darkening (frame 120 minus frame 0: -2.0 both arms).",
    ],
    "fl10-768x1344": [
        "frames 0, 8, 24 alike. At frames 60, 120, 180 OFF keeps the green shop-sign wall behind the rabbit and the",
        "hose reel; ON REPAINTS THE BACKGROUND into flower shelves (the sign is gone). Both arms are back on the start",
        "scene by frames 223 / 242. The rows say the same (kept_min 0.634 -> 0.212, swim 0.19 -> 0.73 px a frame).",
        "At frame 120 the fixed fur window is not on the hedgehog's chest in either arm: that fur row reads no fur.",
    ],
    "fl15-1536x672": [
        "same scene and same motion in both arms; chest crops alike; no new artifact with the rung on. BOTH ARMS",
        "DARKEN: mean Y 130.8 at frame 0, 122 at frame 8, 103 at 24, 93 at 60, held to frame 300 (OFF 92.7, ON 93.0),",
        "back to 128.9 at the last frame, with some contrast loss (std 50.5 -> 45.9). A defect of both arms, not of",
        "the rung (rule A8); on record at 1344x768, seed 44 as well (task 1488: 124.5 -> 87.2 / 85.7 by frame 120).",
    ],
    "fl15-768x1344": [
        "BOTH ARMS CUT mid-clip (frames 120, 180) to another, darker scene (shelves, lamp, hose reel, rabbit) and come",
        "back to the hedgehog and the sign at the end. OFF keeps the background as badly as ON (kept_min 0.040 / 0.132).",
        "The three MISS rows are read inside that cut, where the arms show different content: they do not show ON",
        "worse to the eye. The cut is a defect of both arms. Fur at frames 8 and 24 alike; frame 120's window: no fur.",
    ],
}
CONCL = {
    "fl10-1536x672": "NOT A HOLD by the written lines (one line out: background ratio 1.223 against 1.10); by eye the rung on "
                     "shows the picture of the rung off.",
    "fl10-768x1344": "MISS: with the rung on the background is repainted mid-clip; the rung off keeps it.",
    "fl15-1536x672": "NOT A HOLD by the written lines (flicker text and leaves out by 0.007 and 0.012); by eye the rung on "
                     "shows the picture of the rung off. Both arms darken about 37 grey levels.",
    "fl15-768x1344": "NOT A HOLD by the written lines (three rows out), but both arms cut to another scene mid-clip, so "
                     "the rows cannot say that the rung is worse; the clip is bad in both arms.",
}

NUM = re.compile(r"^(n/a|[+-]?\d[\d.]*(\s\([\d.]+\))?|[0-9a-f]{12})$")
SHORT = [
    ("1 FLICKER static_text", "1 flicker, static text"),
    ("1 FLICKER static_leaves", "1 flicker, static leaves"),
    ("2 PULSE still amp", "2 pulse, still pixels"),
    ("3 HELD FRAMES %", "3 held frames %"),
    ("4 FUR DETAIL frame 8 ", "4 fur detail f8"),
    ("4 FUR DETAIL frame 24 ", "4 fur detail f24"),
    ("4 FUR DETAIL frame 120 ", "4 fur detail f120"),
    ("5 THIN LINES eyes", "5 thin lines, eyes"),
    ("6 LUMA mean Y frame 0 ", "6 luma mean Y f0"),
    ("6 LUMA mean Y frame 8 ", "6 luma mean Y f8"),
    ("6 LUMA mean Y frame 24 ", "6 luma mean Y f24"),
    ("6 LUMA mean Y frame 120 ", "6 luma mean Y f120"),
    ("7 LAST FRAME vs last picture dB", "7 last frame vs last picture dB"),
    ("7 frame 0 vs start picture dB", "7 frame 0 vs start picture dB"),
    ("BACKGROUND kept_min", "bg kept_min"),
    ("BACKGROUND kept_50", "bg kept_50"),
    ("BACKGROUND kept_100", "bg kept_100"),
    ("BACKGROUND ratio_own", "bg swim ratio ON/OFF (<= 1.10)"),
]
BESIDE = [
    ("6 beside: mean Y frame 120 minus frame 0", "luma f120 minus f0 (darkening)"),
    ("beside: swim px a frame", "swim px a frame (own mask)"),
    ("beside: static_frac", "static fraction of the frame"),
]
FIRST = [
    ("first pass: luma PSNR dB (min)", "luma PSNR dB (min frame)"),
    ("first pass: PCC denoised latent", "PCC denoised latent"),
    ("first pass: PCC frames", "PCC frames"),
    ("first pass: audio cosine", "audio cosine"),
]


def qual(cell):
    rows = {}
    for line in open(f"{PAIRS}/QUAL-{cell}.txt"):
        f = re.split(r"\s{2,}", line.strip())
        if len(f) < 3:
            continue
        k = 1
        while k < len(f) and NUM.match(f[k]):
            k += 1
        verdict = next((x for x in f[k:] if re.match(r"(HOLD|TOLERATED MISS|MISS)\b", x)), "-")
        note = next((x for x in f[k:] if x.startswith("[")), "")
        rows[f[0]] = {"v": f[1:k], "verdict": verdict.split(" (")[0], "note": note}
    return rows


def find(rows, prefix):
    for name, r in rows.items():
        if name.startswith(prefix.strip()) and (not prefix.endswith(" ") or name[len(prefix.strip()):][:1] == " "):
            return r
    return None


def clip(cell, arm):
    (p,) = [x for x in glob.glob(f"{OUT}/flash{arm}-t1622-{cell}/flash{arm}-t1622-{cell}-*.json")
            if "/noise/" not in x]
    j = json.load(open(p))
    m, st = j["marks"], j["step_t"]

    def span(name):
        return m[f"{name}:end"] - m[f"{name}:start"]

    fwd = (st[-1] - st[0]) / (len(st) - 1)
    d = {
        "call": j["call_s"], "fwd": fwd, "n": len(st),
        "setup": st[0] - m["denoising:start"] - fwd,
        "enc": span("encoder"), "vaeenc": span("vae_encode"), "audio": span("audio"), "vaedec": span("vae"),
        "export": j.get("export_s"), "load1": (j.get("host") or {}).get("load1"),
        "job": j.get("job"), "tree": j.get("tree"), "bucket": j.get("bucket"),
        "noise": (j.get("noise_sha256") or {}).get("video", "")[:12],
    }
    d["other"] = d["call"] - (d["n"] * fwd + d["setup"] + d["enc"] + d["vaeenc"] + d["audio"] + d["vaedec"])
    return d


def vbench(cell, arm):
    for line in open(f"{VB}/{cell}-{arm}.log"):
        if line.startswith("VB {"):
            return json.loads(line[3:])
    return {}


def cellfmt(r):
    if r is None:
        return "not in the table"
    v = r["v"]
    word = {"HOLD": "in", "TOLERATED MISS": "tol", "MISS": "OUT", "-": ""}[r["verdict"]]
    if len(v) >= 2:
        body = "n/a" if v[0] == v[1] == "n/a" else f"{v[0]}/{v[1]}"
    elif v:
        body = v[0]
    else:
        body = "n/a"
    return f"{body} {word}".strip()


def main(out):
    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Toronto"))
    Q = {c: qual(c) for c in CELLS}
    C = {c: {a: clip(c, a) for a in ("off", "on")} for c in CELLS}
    V = {c: {a: vbench(c, a) for a in ("off", "on")} for c in CELLS}
    trees = sorted({C[c][a]["tree"] for c in CELLS for a in ("off", "on")})
    L = []
    w = L.append
    w("FLASH FIRST + LAST, TABLE-FLOOR RUNGS 77824 (10 s) AND 113664 (15 s) AT 1536x672 AND 768x1344: ON AGAINST OFF, SEED 44")
    w(f"Task 1622, order o569. Written {now:%Y-%m-%d %H:%M} EST by tt-project/t1622/table1622.py.")
    w(f"Box: lane yyz2-c21u08 (bh-glx-803-c21u08), build of serve commit a29b7b89691c, tree {', '.join(trees)} (the serve")
    w("commit plus test-only changes). Rendered 2026-12-09 04:32-06:38 EST, one hold of the box per shape, both arms in it.")
    w("ON  = as served: the first + last rung taken by token count (10 s: 77824, 15 s: 113664).")
    w("OFF = MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load (10 s: 82688, 15 s: 120320). It removes every rung together.")
    w("Model HyperFlow Flash (fl2va_bf16), 6 forwards, 24 fps, seed 44, hedgehog ex4 prompt, start and last picture fitted")
    w("to each canvas. Every pair is valid: the expected rung in each arm, and the same start noise in both arms.")
    w("Rule, written before any clip was opened: tt-project/t1622/RULE-add-1622.txt and its addendum of 12-09.")
    w("ONE SEED: the lines were written for three-seed means (task 1488); here each row is seed 44 alone.")
    w("")
    w("1. ANSWER PER SHAPE (does the rung on hold the picture of the rung off, seed 44)")
    for c in CELLS:
        rows = [r for n, r in Q[c].items() if r["verdict"] in ("HOLD", "TOLERATED MISS", "MISS") and not n.startswith("valid")]
        nm = sum(r["verdict"] == "MISS" for r in rows)
        nt = sum(r["verdict"] == "TOLERATED MISS" for r in rows)
        w(f"   {c:<14} {FRAMES[c[:4]]} frames  {len(rows)} judged rows: {len(rows) - nm - nt} in, {nt} tolerated miss, {nm} MISS.")
        w(f"   {'':<14} {CONCL[c]}")
    w("   A shape holds only when every judged row holds, so none of the four is called a hold. What the eye sees")
    w("   differs: section 5. Not known: seeds 42 and 43, and any other prompt, at all four shapes.")
    w("")
    w("2. SECONDS (the call = 6 x fwd + set-up + enc + VAE enc + audio + VAE dec + other; export apart; kept clip of each job)")
    w(f"   {'shape':<14} {'arm':<4} {'call':>7} {'fwd':>6} {'set-up':>7} {'enc':>5} {'VAEenc':>6} {'audio':>6} {'VAEdec':>6} {'other':>6} {'export':>6} {'load1':>6}   job, whole job s (load1 at its start)")
    for c in CELLS:
        on_job, off_job, hold = JOBS[c]
        for a, jb in (("off", off_job), ("on", on_job)):
            d = C[c][a]
            w(f"   {c:<14} {a.upper():<4} {d['call']:7.3f} {d['fwd']:6.3f} {d['setup']:7.3f} {d['enc']:5.2f} {d['vaeenc']:6.2f} "
              f"{d['audio']:6.2f} {d['vaedec']:6.2f} {d['other']:6.3f} {d['export']:6.2f} {d['load1']:6.1f}   "
              f"{jb[0]} {jb[1]} s ({jb[2]:.2f})")
        on, off = C[c]["on"], C[c]["off"]
        w(f"   {'':<14} ON - OFF: call {on['call'] - off['call']:+.3f} s, a forward {on['fwd'] - off['fwd']:+.3f} s "
          f"(x 6 = {6 * (on['fwd'] - off['fwd']):+.3f} s). Hold of the box: {hold}.")
    w("   reconcile: fwd = (end of forward 6 - end of forward 1) / 5; set-up = end of forward 1 - start of denoising - fwd;")
    w("     other = the call minus the named parts: the gaps between the stage marks and the tail after forward 6. The")
    w("     rows add up to the call by construction; 'other' is the residue, 0.1-0.2 s in every clip. A whole job also")
    w("     holds the model load (42-44 s) and a warm-up clip before the kept clip.")
    w("   gap: beside the author's first + last rows at 1344x768 (10 s 15.22 s, 15 s 27.77 s; the same pixel count as these")
    w("     canvases) and the 8.0 s stream target for the 10 s clip:")
    for c in CELLS:
        on, off = C[c]["on"]["call"], C[c]["off"]["call"]
        a = AUTHOR[c[:4]]
        t = f"; against 8.0 s: ON {on - 8.0:+.2f} s" if c.startswith("fl10") else ""
        w(f"     {c:<14} ON {on:.2f} s ({on - a:+.2f} s against {a:.2f}), OFF {off:.2f} s ({off - a:+.2f} s){t}")
    w("     The portrait canvas spends more in the VAE decode, the same in both arms (10 s: 2.16-2.18 s against 1.38 s at")
    w("     1536x672; 15 s: 3.21-3.23 s against 2.04-2.07 s): that is most of its distance from the 1344x768 rows.")
    w("     The box ran under a 1-minute load of 30-46 during these jobs, so these are not clean speed reads and they claim")
    w("     no cut. Open cuts and the gap after each: /home/smarton/fasth3/private/flash-cuts/FLASH-CUTS-1606.txt (section 3:")
    w("     nothing that held the picture so far brings the 10 s clip under 10.7 s).")
    w("")
    w("3. THE LOOK, BY THE WRITTEN LINES (each cell OFF/ON; in = inside its line, tol = outside by no more than the spread")
    w("   of rule A7 (told, not a hold), OUT = MISS)")
    hdr = f"   {'row':<34}" + "".join(f"{c:<24}" for c in CELLS)
    w(hdr)
    for key, short in SHORT:
        w(f"   {short:<34}" + "".join(f"{cellfmt(find(Q[c], key)):<24}" for c in CELLS))
    w("   beside the rows (no line of their own):")
    for key, short in BESIDE:
        w(f"   {short:<34}" + "".join(f"{cellfmt(find(Q[c], key)):<24}" for c in CELLS))
    w("   How far outside, as the QUAL tables print it:")
    for c in CELLS:
        for n, r in Q[c].items():
            if r["verdict"] in ("MISS", "TOLERATED MISS"):
                w(f"     {c:<14} {r['verdict']:<14} {n}: {'/'.join(r['v'][:2])}  {r['note'][:150]}")
    w("   pulse at 15 s: n/a (under 2000 still pixels in the window, as the tool requires).")
    w("   background: the arm against OFF (the dense table) on the background measure stands beside the seconds of section 2.")
    w("   A cell that swims does not land: fl10-768x1344 swims with the rung on (ratio 3.862, the sign wall repainted).")
    w("")
    w("4. FIRST PASS, VBENCH, AUDIO (first pass and VBench are posted, they decide nothing alone)")
    w(f"   {'ON against OFF':<34}" + "".join(f"{c:<24}" for c in CELLS))
    for key, short in FIRST:
        cells = []
        for c in CELLS:
            r = find(Q[c], key)
            cells.append("n/a" if not (r and r["v"]) else r["v"][1] if len(r["v"]) == 3 else r["v"][0])
        w(f"   {short:<34}" + "".join(f"{x:<24}" for x in cells))
    w("   VBench, seed 44, scored on yyz2-c21u08's CPUs through fasth3-score (OFF/ON; the line asks ON not below OFF")
    w("   on three-seed means, so one seed cannot decide it):")
    for dim in ("subject_consistency", "background_consistency", "imaging_quality"):
        cells = []
        for c in CELLS:
            o, n = V[c]["off"].get(dim), V[c]["on"].get(dim)
            cells.append(f"{o:.4f}/{n:.4f} ({n - o:+.4f})")
        w(f"   {dim:<34}" + "".join(f"{x:<24}" for x in cells))
    w("   Audio of each arm on its own (no listen; mean dB / peak dB / seconds of silence under -50 dB), OFF then ON:")
    for c in CELLS:
        o, n = AUDIO[c]
        w(f"   {c:<14} OFF {o[0]:.1f} / {o[1]:.1f} / {o[2]:.2f} s    ON {n[0]:.1f} / {n[1]:.1f} / {n[2]:.2f} s")
    w("   The two arms are alike in level at every shape. Both portrait 10 s arms peak at 0 dB (possible clipping, both arms).")
    w("   The low PSNR and PCC of the portrait shapes say the two arms drift apart as clips, which section 5 shows.")
    w("")
    w("5. BY EYE (side-by-side, ON minus OFF, frame-difference videos and crops, opened before any number was quoted)")
    for c in CELLS:
        w(f"   {c}:")
        for line in EYE[c]:
            w(f"     {line}")
    w("")
    w("6. CONCLUSION (box yyz2-c21u08, build a29b7b89691c, seed 44, one pair per shape)")
    for c in CELLS:
        size = c.split("-")[1]
        on, off = RUNG[c[:4]]
        w(f"   {size}, {FRAMES[c[:4]]} frames, rung {on} against {off}: {CONCL[c]}")
    w("   Not known: whether seed 44 speaks for other seeds (42 and 43 were not rendered at these canvases) or prompts;")
    w("   whether the rung causes the 10 s portrait repaint or tips a clip that is unstable anyway (the 15 s portrait")
    w("   clip cuts scene with the rung off too). No key removes one rung or one canvas alone today.")
    w("")
    w("7. FILES (all in " + PAIRS + ")")
    w("   <shape>-off-on.mp4        OFF left, ON right, labelled, the frame-difference strip under each")
    w("                             (1536x672: 1280 px wide; 768x1344: 768 px wide, two 384 px halves)")
    w("   <shape>-off-on-1280.mp4   the 768x1344 pairs once more at 1280 px wide (OFF left, ON right, labelled,")
    w("                             640x1120 each, no difference strip)")
    w("   <shape>-on-minus-off.mp4  |ON - OFF| x 8")
    w("   <shape>-crops-{quills,eyes,chest}.png, QUAL-<shape>.txt (every row with its line; times there are PST)")
    w("   flash{on,off}-t1622-<shape>-<clip>-raw.mp4, -raw-over-diff.mp4, -raw.txt (render date, box, commit)")
    w("   Clip JSONs, run logs: /home/smarton/fasth3/data/t1622/out/. VBench logs: /home/smarton/fasth3/data/t1622/post/vb/.")
    open(out, "w").write("\n".join(L) + "\n")
    print(f"wrote {out}: {len(L)} lines")


if __name__ == "__main__":
    main(sys.argv[1])
