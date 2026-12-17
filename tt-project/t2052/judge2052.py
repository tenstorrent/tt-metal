"""judge2052.py [data folder]: the quality rows of task 2052's floor-line pairs, read by RULE-2052.txt as written.

Two cells, each as served against the arm (the same job with the block table's floor at 79872), seeds 42 43 44:
voice (c against d) and sheet (cs against ds). Per cell, per line, per seed: the as-served value, the arm's value and
pass or miss; a line is missed for the cell on 2 or 3 seeds (line 3: on any seed); lines 1, 6, 8 and 9 are read on
the three seeds together, as the rule words them. The thresholds are the rule's; each row quotes its line.

Reads (default folder /home/smarton/fasth3/data/flash-ref-overhead):
  line 1        out/tree-13e7d49f9579/<arm>/results.jsonl, wall_s of the rows of kind "timed"
  lines 2 to 5  measures.jsonl (post2052.sh: h3_clip_measures, h3_bg_stability, last1713f.py)
  line 6        vb/logs/t2052-<arm>-s<seed>.log, the line that starts with "VB " and holds JSON
  line 7        audio.jsonl (post2052.sh: audio1713k.py)
  line 8        snd/t2052-voice/measures.jsonl, sA of the rows c-s<seed> and d-s<seed>
  lines 9, 10   looks.json: {"voice": {"10": {"42": "pass", ..}}, "sheet": {"9": {"as_served": {"42": "held", ..},
                "arm": {..}}, "10": {..}}}
A read that is not there prints as "not read yet" and leaves the cell open.
Writes <folder>/ROWS-floor.md and prints the VERDICT lines. Python's standard library only; changes nothing else."""
import json
import os
import sys
import time

D = "/home/smarton/fasth3/data/t2052/judge"
TREE = "tree-pair0000000"
SEEDS = (42, 43, 44, 52)
CELLS = (("voice", "voice-served", "voice-pins"),)
NRY = "not read yet"
FOOT = "luma lines are read on raw clips; the serving host corrects them for users"
RULE = {  # the lines of RULE-2052.txt, word for word
    1: "seconds: the arm's three-seed mean clip time is at least 0.3 s under as served.",
    2: "still-pixel flicker (h3_clip_measures.still_flicker): arm at most 1.10 x as served.",
    3: "background stability (h3_bg_stability, pair as served / arm, ratio_mean): at most 1.10 on EACH seed. A cell that swims does not land.",
    4: "start picture at frames 0 / 8 / 24 / 120 (h3_clip_measures.picture_offsets): luma within 2.0 grey levels of as served, detail at least 90% of as served.",
    5: "last frame: PSNR against the last picture not more than 1.0 dB under as served.",
    6: "VBench (fasth3-score): three-seed mean imaging_quality not more than 0.004 under as served, motion_smoothness not more than 0.001 under.",
    7: "the sound's own quality: full length, speech or sound present (not silent, not noise only), level (rms, dB) within 1.0 dB of as served, share of clipped samples not more than 0.05 percentage points over as served.",
    8: "voice cell: the voice is held as task 1793's line V reads it (ECAPA cosine against the reference voice at least 0.68, tt-project/t1735/measure1735.py) on as many seeds as as served, and the three-seed mean cosine is not lower than as served's by more than as served's own seed spread (max - min).",
    9: "sheet cell: the sheet is held as task 1793's line P reads it (the look of tt-project/t1789/RULE-sheet-novel.txt: the sheet's character with its coat in the clip, frames 8 / 24 / 60 / 120 / 180 / 235) on as many seeds as as served.",
    10: "the look, side by side (as served | arm) at frames 8 / 60 / 120 / 180 / 240: a miss when the arm shows a defect as served does not: a smeared or blurred subject, a broken or doubled shape, bands or blocks, a colour cast, a background that slides or is repainted.",
}
NOTE7 = (
    "line 7 as read here: full length = the arm's track is not shorter than its video or not shorter than as served's "
    "track (the rule gives no number); sound present = the arm has a 50 ms window at or over audio1713k.py's silence "
    "floor; 'not noise only' has no measure in audio.jsonl and is not judged here (the floor figure is beside)"
)


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def jsonl(path):
    out = []
    try:
        with open(path, errors="replace") as f:
            for ln in f:
                try:
                    j = json.loads(ln)
                except Exception:
                    continue
                if isinstance(j, dict):
                    out.append(j)
    except OSError:
        pass
    return out


def vb_line(path):
    """The first line of a VBench log that starts with "VB " and holds a JSON object."""
    try:
        with open(path, errors="replace") as f:
            for ln in f:
                if ln.startswith("VB "):
                    try:
                        j = json.loads(ln[3:])
                    except Exception:
                        continue
                    if isinstance(j, dict):
                        return j
    except OSError:
        pass
    return None


def load(d):
    s = dict(m={}, errs=[], aud={}, sec={}, vb={}, snd={}, looks={})
    for j in jsonl(d + "/measures.jsonl"):
        if "ERR" in j:
            s["errs"].append("measures.jsonl: %s, %s, rc %s" % (j.get("ERR"), j.get("pair"), j.get("rc")))
        elif "measure" in j and "clip" in j:
            s["m"][(os.path.basename(str(j["clip"])), j["measure"])] = j
        elif "arm_clip" in j:
            s["m"][(os.path.basename(str(j["arm_clip"])), "bg")] = j
    for j in jsonl(d + "/audio.jsonl"):
        if "ERR" in j:
            s["errs"].append("audio.jsonl: %s, %s, rc %s" % (j.get("ERR"), j.get("pair"), j.get("rc")))
        elif "clip" in j:
            s["aud"][os.path.basename(str(j["clip"]))] = j
    for _, a, b in CELLS:
        for arm in (a, b):
            s["sec"][arm] = {}
            for r in jsonl("%s/out/%s/%s/results.jsonl" % (d, TREE, arm)):
                if r.get("kind") == "timed" and r.get("seed") in SEEDS and num(r.get("wall_s")):
                    s["sec"][arm][r["seed"]] = r  # a seed timed twice: the later row
            for seed in SEEDS:
                v = vb_line("%s/vb/logs/t2052-%s-s%d.log" % (d, arm, seed))
                if v:
                    s["vb"][(arm, seed)] = v
    for j in jsonl(d + "/snd/t2052-voice/measures.jsonl"):
        if "name" in j:
            s["snd"][str(j["name"])] = j
    try:
        with open(d + "/looks.json") as f:
            j = json.load(f)
        s["looks"] = j if isinstance(j, dict) else {}
    except Exception:
        pass
    return s


def pm(ok):
    return NRY if ok is None else "pass" if ok else "miss"


def mean(v):
    return sum(v) / len(v)


def fmt(x, f):
    return f % x if num(x) else NRY


def clip(arm, seed):
    return "%s-s%d.mp4" % (arm, seed)


def per_seed(states, any_seed=False):
    """A line read on each seed: missed on 2 or 3 seeds (any_seed: on one); a seed not read leaves it open."""
    k = sum(1 for x in states if x is False)
    if k >= (1 if any_seed else 2):
        return False
    return None if None in states else True


def line1(S, a, b):
    ra, rb = S["sec"].get(a, {}), S["sec"].get(b, {})
    rows = [
        (s, fmt((ra.get(s) or {}).get("wall_s"), "%.2f s"), fmt((rb.get(s) or {}).get("wall_s"), "%.2f s"), "-")
        for s in SEEDS
    ]
    if not all(s in ra and s in rb for s in SEEDS):
        return rows + [("mean", NRY, NRY, NRY)], None
    ma, mb = mean([ra[s]["wall_s"] for s in SEEDS]), mean([rb[s]["wall_s"] for s in SEEDS])
    ok = round(ma - mb, 3) >= 0.3
    return rows + [("mean", "%.2f s" % ma, "%.2f s" % mb, "%s: arm %+.2f s" % (pm(ok), mb - ma))], ok


def line2(S, a, b):
    rows, st = [], []
    for s in SEEDS:
        fa, fb = ((S["m"].get((clip(x, s), "still_flicker")) or {}).get("flicker") for x in (a, b))
        ok = fb <= 1.10 * fa if num(fa) and num(fb) else None
        st.append(ok)
        rows.append(
            (
                s,
                fmt(fa, "%.4f"),
                fmt(fb, "%.4f"),
                pm(ok) + (": %.1f%% of as served" % (100 * fb / fa) if ok is not None and fa > 0 else ""),
            )
        )
    return rows, per_seed(st)


def line3(S, a, b):
    rows, st = [], []
    for s in SEEDS:
        bg = S["m"].get((clip(b, s), "bg"))
        ratio = (bg or {}).get("ratio_mean")
        ok = ratio <= 1.10 if num(ratio) else None
        st.append(ok)
        sw = [fmt(((bg or {}).get(k) or {}).get("swim_mean"), "swim %.4f px a frame") for k in ("dense", "arm")]
        why = ""
        if bg and ok is None:
            why = " (the pair has no valid read: %s)" % (
                bg.get("why")
                or (bg.get("dense") or {}).get("why")
                or (bg.get("arm") or {}).get("why")
                or "no ratio_mean"
            )
        rows.append((s, sw[0], sw[1], pm(ok) + (": ratio_mean %.3f" % ratio if ok is not None else why)))
    return rows, per_seed(st, any_seed=True)


def line4(S, a, b):
    rows, st = [], []
    for s in SEEDS:
        pa, pb = (S["m"].get((clip(x, s), "picture_offsets")) for x in (a, b))
        ok, ta, tb, tr = None, NRY, NRY, NRY
        try:
            if pa and pb:
                ta, tb, tr, ok = [], [], [], True
                for f in (0, 8, 24, 120):
                    ia, ib = pa["frames"].index(f), pb["frames"].index(f)
                    la, lb, da, db = pa["luma"][ia], pb["luma"][ib], pa["detail"][ia], pb["detail"][ib]
                    dl, dq = lb - la, db / max(da, 1e-9)
                    hold = abs(dl) <= 2.0 and dq >= 0.90
                    ok = ok and hold
                    ta.append("f%d luma %+.2f detail %.3f" % (f, la, da))
                    tb.append("f%d luma %+.2f detail %.3f" % (f, lb, db))
                    tr.append("f%d luma %+.2f detail %.0f%%%s" % (f, dl, 100 * dq, "" if hold else " MISS"))
                ta, tb, tr = "; ".join(ta), "; ".join(tb), pm(ok) + ", arm against as served: " + "; ".join(tr)
        except Exception:  # a frame of the four or a figure is not in the row
            ok, ta, tb, tr = None, NRY, NRY, NRY + " (a frame of 0 / 8 / 24 / 120 is not in the row)"
        st.append(ok)
        rows.append((s, ta, tb, tr))
    return rows, per_seed(st)


def line5(S, a, b):
    rows, st = [], []
    for s in SEEDS:
        la, lb = ((S["m"].get((clip(x, s), "last_frame_psnr")) or {}).get("psnr_db") for x in (a, b))
        ok = round(la - lb, 3) <= 1.0 if num(la) and num(lb) else None
        st.append(ok)
        rows.append(
            (
                s,
                fmt(la, "%.2f dB"),
                fmt(lb, "%.2f dB"),
                pm(ok) + (": arm %+.2f dB" % (lb - la) if ok is not None else ""),
            )
        )
    return rows, per_seed(st)


def line6(S, a, b):
    keys = ("imaging_quality", "motion_smoothness")

    def txt(v):
        return "imaging_quality %.4f, motion_smoothness %.4f" % (v[keys[0]], v[keys[1]]) if v else NRY

    va, vb = ([S["vb"].get((x, s)) for s in SEEDS] for x in (a, b))
    va, vb = ([v if v and all(num(v.get(k)) for k in keys) else None for v in vs] for vs in (va, vb))
    rows = [(s, txt(x), txt(y), "-") for s, x, y in zip(SEEDS, va, vb)]
    if None in va or None in vb:
        return rows + [("mean", NRY, NRY, NRY)], None
    ma, mb = ({k: mean([v[k] for v in vs]) for k in keys} for vs in (va, vb))
    d = [mb[k] - ma[k] for k in keys]
    ok = round(-d[0], 6) <= 0.004 and round(-d[1], 6) <= 0.001
    return (
        rows
        + [("mean", txt(ma), txt(mb), "%s: arm imaging_quality %+.4f, motion_smoothness %+.4f" % (pm(ok), d[0], d[1]))],
        ok,
    )


def share(r):
    """Clipped samples as a percent of the track's samples (audio1713k.py counts them over every channel)."""
    if num(r.get("clipped")) and num(r.get("samples")) and num(r.get("channels")) and r["samples"] * r["channels"] > 0:
        return 100.0 * r["clipped"] / (r["samples"] * r["channels"])
    return None


def aud_txt(r):
    if not r:
        return NRY
    if not r.get("has_track"):
        return "no sound track"
    return "track %s of %s video, rms %s, clipped %s, silent windows %s, last sound at %s, quiet floor %s" % (
        fmt(r.get("track_s"), "%.3f s"),
        fmt(r.get("video_s"), "%.3f s"),
        fmt(r.get("rms_db"), "%.2f dB"),
        fmt(share(r), "%.4f%%"),
        fmt(r.get("silent_windows_pct"), "%.1f%%"),
        fmt(r.get("last_sound_s"), "%.2f s"),
        fmt(r.get("quiet_floor_db"), "%.1f dB"),
    )


def line7(S, a, b):
    rows, st = [], []
    for s in SEEDS:
        xa, xb = S["aud"].get(clip(a, s)), S["aud"].get(clip(b, s))
        ok, tr = None, NRY
        if xa and xb:
            tb, vb, ta = xb.get("track_s"), xb.get("video_s"), xa.get("track_s")
            full = bool(xb.get("has_track")) and num(tb) and ((num(vb) and tb >= vb) or (num(ta) and tb >= ta))
            sound = bool(xb.get("has_track")) and num(xb.get("last_sound_s")) and xb["last_sound_s"] > 0
            ra, rb, ca, cb = xa.get("rms_db"), xb.get("rms_db"), share(xa), share(xb)
            level = round(abs(rb - ra), 2) <= 1.0 if num(ra) and num(rb) else None
            clipped = round(cb - ca, 6) <= 0.05 if ca is not None and cb is not None else None
            parts = [("full length", full, ""), ("sound present", sound, ""),
                     ("level", level, " %+.2f dB" % (rb - ra) if level is not None else ""),
                     ("clipped", clipped, " %+.4f points" % (cb - ca) if clipped is not None else "")]  # fmt: skip
            ok = (
                False if any(p is False for _, p, _ in parts) else None if any(p is None for _, p, _ in parts) else True
            )
            tr = (
                pm(ok)
                + ": "
                + ", ".join(
                    "%s%s %s" % (n, t, "not read" if p is None else "holds" if p else "MISS") for n, p, t in parts
                )
            )
        st.append(ok)
        rows.append((s, aud_txt(xa), aud_txt(xb), tr))
    return rows, per_seed(st)


def line8(S, a, b):
    sa, sb = ([(S["snd"].get("%s-s%d" % (x, s)) or {}).get("sA") for s in SEEDS] for x in (a, b))

    def txt(v):
        return "%.4f (%s)" % (v, "held" if v >= 0.68 else "not held") if num(v) else NRY

    rows = [(s, txt(x), txt(y), "-") for s, x, y in zip(SEEDS, sa, sb)]
    if not all(num(v) for v in sa + sb):
        return rows + [("three seeds", NRY, NRY, NRY)], None
    ha, hb = (sum(1 for v in vs if v >= 0.68) for vs in (sa, sb))
    ma, mb, spread = mean(sa), mean(sb), max(sa) - min(sa)
    ok = hb >= ha and round(ma - mb, 6) <= round(spread, 6)
    return rows + [("three seeds", "held on %d of 3, mean %.4f, spread (max - min) %.4f" % (ha, ma, spread), "held on %d of 3, mean %.4f" % (hb, mb),
                    "%s: arm held on %d against %d, mean %+.4f" % (pm(ok), hb, ha, mb - ma))], ok  # fmt: skip


def look(S, cell, n):
    v = (S["looks"].get(cell) or {}).get(str(n))
    return v if isinstance(v, dict) else {}


def line9(S, cell):
    lk = look(S, cell, 9)
    va, vb = (
        [(lk.get(k) or {}).get(str(s)) if isinstance(lk.get(k), dict) else None for s in SEEDS]
        for k in ("as_served", "arm")
    )
    rows = [
        (s, x if isinstance(x, str) else NRY, y if isinstance(y, str) else NRY, "-") for s, x, y in zip(SEEDS, va, vb)
    ]
    if not all(isinstance(v, str) for v in va + vb):
        return rows + [("three seeds", NRY, NRY, NRY)], None
    ha, hb = (sum(1 for v in vs if v.strip().lower() == "held") for vs in (va, vb))
    ok = hb >= ha
    return (
        rows
        + [
            (
                "three seeds",
                "held on %d of 3" % ha,
                "held on %d of 3" % hb,
                "%s: arm held on %d against %d" % (pm(ok), hb, ha),
            )
        ],
        ok,
    )


def line10(S, cell):
    lk = look(S, cell, 10)
    rows, st = [], []
    for s in SEEDS:
        v = lk.get(str(s))
        w = v.strip().lower() if isinstance(v, str) else ""
        ok = True if w.startswith("pass") else False if w.startswith("miss") else None
        st.append(ok)
        rows.append((s, "-", "-", v.strip() if ok is not None else NRY))
    return rows, per_seed(st)


def first_pass(S, a, b):
    """The pair PSNR and the sound's cosine of the job's own record: reported, never a line of the rule."""
    rows = []
    for s in SEEDS:
        g = (((S["sec"].get(b) or {}).get(s) or {}).get("against") or {}).get("base_" + a) or {}
        rows.append(
            (
                s,
                "-",
                "pair PSNR %s, sound cosine %s"
                % (fmt(g.get("psnr_y"), "%.2f dB"), fmt((g.get("sound") or {}).get("cos"), "%.3f")),
                "-",
            )
        )
    return rows


def cell_lines(S, cell, a, b):
    """[(line, rows, state)] of a cell: state True passes, False misses, None is not read yet."""
    out = [(1, line1), (2, line2), (3, line3), (4, line4), (5, line5), (6, line6), (7, line7)]
    out = [(n, *f(S, a, b)) for n, f in out]
    if cell == "voice":
        out.append((8, *line8(S, a, b)))
    if cell == "sheet":
        out.append((9, *line9(S, cell)))
    out.append((10, *line10(S, cell)))
    return out


def verdict(lines):
    miss = [str(n) for n, _, st in lines if st is False]
    wait = [str(n) for n, _, st in lines if st is None]
    if miss:
        return "miss", "miss (lines %s)" % ", ".join(miss), wait
    if wait:
        return "open", "open (lines %s)" % ", ".join(wait), wait
    return "pass", "pass", wait


def esc(x):
    return str(x).replace("|", "\\|")


def main(d=D):
    S = load(d)
    md, verdicts, states = [], [], []
    md.append("# ROWS-floor: task 2052, the block table's floor at 79872 against as served, by RULE-2052.txt")
    md.append("")
    md.append("Written %s by tt-project/t2052/judge2052.py from %s. Tree %s, seeds %s, clips clips/%s/<arm>-s<seed>.mp4." % (
        time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(time.time() - 8 * 3600)), d, TREE[5:], ", ".join(str(s) for s in SEEDS), TREE))  # fmt: skip
    md.append(
        "A line read per seed is missed on 2 or 3 seeds (line 3: on any seed); lines 1, 6, 8 and 9 are read on the three seeds together."
    )
    for cell, a, b in CELLS:
        lines = cell_lines(S, cell, a, b)
        md += ["", "## %s: %s (as served) against %s (arm)" % (cell, a, b), ""]
        md.append("| line | RULE-2052.txt | seed | as served (%s) | arm (%s) | read | line |" % (a, b))
        md.append("|---|---|---|---|---|---|---|")
        for n, rows, st in lines:
            for i, (seed, ta, tb, tr) in enumerate(rows):
                md.append(
                    "| %d | %s | %s | %s | %s | %s | %s |"
                    % (n, esc(RULE[n]) if i == 0 else "", seed, esc(ta), esc(tb), esc(tr), pm(st))
                )
        for i, (seed, ta, tb, tr) in enumerate(first_pass(S, a, b)):
            md.append(
                "| - | %s | %s | %s | %s | %s | - |"
                % ("first pass: reported, never a line of this rule" if i == 0 else "", seed, ta, esc(tb), tr)
            )
        state, words, wait = verdict(lines)
        states.append(state)
        verdicts.append("VERDICT %s: %s" % (cell, words))
        md += ["", verdicts[-1]]
        if state == "miss" and wait:
            md.append("%s, lines not read yet: %s" % (cell, ", ".join(wait)))
    table = "does not land" if "miss" in states else "open" if "open" in states else "lands"
    verdicts.append("VERDICT table line: %s" % table)
    md += ["", verdicts[-1], "", NOTE7]
    if S["errs"]:
        md += ["", "calls that failed in post2052.sh: " + "; ".join(S["errs"])]
    md += ["", FOOT, ""]
    tmp = d + "/ROWS-floor.md.tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(md))
    os.replace(tmp, d + "/ROWS-floor.md")
    print("\n".join(verdicts))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
