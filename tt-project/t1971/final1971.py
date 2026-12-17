#!/usr/bin/env python3
"""final1971.py [--sound F] [--clips F] [--out DIR] [--result RESULT_JSON]

The mechanical end of task 1971 once the chain has the sound rows of lane job j21 (tx10, seeds 45-50).
Applies the tx10 sound line that NOTES.md wrote before the clips (mean of on minus off within +-1 LU, at most 1 of 6
seeds past 1 LU, none at 1.5 LU or more, no clipping in the on arm that the off arm lacks) and writes into --out:
  j21-verdict.txt   the note 'VERDICT tx10 sound 45-50: ...'
  TABLE.md          TABLE-draft.md with its placeholders filled
  message-final.md  MESSAGE-draft.md filled (msg1971.py)
and, with --result, the hand-off (status done).
Exit 0 done; 3 a part needs a judgment (borderline value, both arms clip, an arm's flag is wrong): it says which;
4 the j21 rows are not in or not complete.
"""
import argparse, datetime, glob, json, os, re, subprocess, sys

R = "/home/smarton/fasth3/tt-metal"
T = R + "/tt-project/t1971"
D = "/home/smarton/fasth3/data/t1971"
ap = argparse.ArgumentParser()
ap.add_argument("--sound", default=D + "/c21-j21.sound.txt")
ap.add_argument("--clips", default=D + "/out/c21-j21/clips.jsonl")
ap.add_argument("--out", default=D + "/msg")
ap.add_argument("--result")
a = ap.parse_args()


def link(sha12, full):
    return "[%s](https://github.com/tenstorrent/tt-metal/commit/%s)" % (sha12, full)


now = (datetime.datetime.utcnow() - datetime.timedelta(hours=8)).strftime("%H:%M")
if not os.path.exists(a.sound):
    print("final1971: no %s yet" % a.sound)
    sys.exit(4)
m = re.search(r"^ROWS (tx10\w*): seeds ([\d ]+); gated LUFS on - off a seed: ([-+\d. ]+);(.*)$", open(a.sound).read(), re.M)
if not m:
    print("final1971: no 'ROWS tx10...' line in %s" % a.sound)
    sys.exit(4)
seeds = [int(x) for x in m.group(2).split()]
d = [float(x) for x in m.group(3).split()]
if seeds != [45, 46, 47, 48, 49, 50] or len(d) != 6:
    print("final1971: seeds %s, %d values: not the six seeds 45-50" % (seeds, len(d)))
    sys.exit(4)
cm = re.search(r"clip share max off ([\d.e+-]+), on ([\d.e+-]+)", m.group(4))
pk = re.search(r"peak max off ([\d.]+), on ([\d.]+)", m.group(4))
if not cm or not pk:
    print("final1971: no peak or clip share in the row")
    sys.exit(3)
off_c, on_c = float(cm.group(1)), float(cm.group(2))

n = {"off": 0, "on": 0}
bad = []
for l in open(a.clips):
    r = json.loads(l)
    if r.get("row") != "clip" or r.get("kind") != "timed" or not str(r.get("cell", "")).startswith("tx10"):
        continue
    side, f = r.get("side"), r.get("lcm_on_device")
    if side not in n:
        continue
    n[side] += 1
    if not (isinstance(f, list) and f and all(x is (side == "on") for x in f)):
        bad.append("%s s%s %s" % (side, r.get("seed"), f))
judge = []
if bad or n["on"] != 6 or n["off"] != 6:
    judge.append("lcm_on_device flags: timed clips off %d, on %d, wrong %s" % (n["off"], n["on"], bad))
mean = sum(d) / 6
if any(abs(abs(x) - b) < 0.005 for x in d for b in (1.0, 1.5)) or abs(abs(mean) - 1.0) < 0.005:
    judge.append("a value sits on a bar: %s, mean %+.3f" % (d, mean))
if on_c > off_c > 0:
    judge.append("both arms clip: clip share max off %g, on %g" % (off_c, on_c))
if judge:
    print("final1971: a judgment is needed: " + "; ".join(judge))
    sys.exit(3)

past = [(s, x) for s, x in zip(seeds, d) if abs(x) > 1.0]
big = [(s, x) for s, x in zip(seeds, d) if abs(x) >= 1.5]
clip_miss = on_c > 0 and off_c == 0
ok = abs(mean) <= 1.0 and len(past) <= 1 and not big and not clip_miss
v = "pass" if ok else "miss"
per = ", ".join("s%d %+.2f" % (s, x) for s, x in zip(seeds, d))
row = " ".join("%+.2f" % x for x in d)
worst_s, worst = max(zip(seeds, d), key=lambda t: abs(t[1]))
pasttxt = "%d of 6 seeds past 1 LU (1 allowed)" % len(past) + ("".join(": " if i == 0 else ", " for i in [0][: len(past)]) + ", ".join("s%d %+.2f" % p for p in past) if past else "")
bigtxt = ("%d at 1.5 LU or more (none allowed)" % len(big)) if big else "none at 1.5 LU or more"
cliptxt = "clip share max off %.1e, on %.1e (peak %s off, %s on)%s" % (
    off_c, on_c, pk.group(1), pk.group(2), ": clipping in the on arm that the off arm lacks" if clip_miss else "")
nine = 1 + len(past)
note = ("VERDICT tx10 sound 45-50: %s (read %s PST, lane job j21 on yyz2-c21u08, switch on against off from the same noise). "
        "Gated loudness on minus off a seed, bar 1 LU: %s; mean %+.2f (must be within +-1 LU), %s, %s; %s; the on arm ran the "
        "device step on all 6 timed clips, the off arm on none. With seeds 42-44 (+0.75 +0.04 -1.90) that is %d of 9 seeds past the bar. "
        % (v, now, per, mean, pasttxt, bigtxt, cliptxt, nine))
if ok:
    note += ("The seed 44 miss of seeds 42-44 (1.9 times the bar) stands as written; on the six new seeds the worst is %+.2f LU "
             "(seed %d), under the bar. tx10 is on by default on ltx-rt; I change no table entry." % (worst, worst_s))
    tx_j21 = "%s: pass (mean %+.2f, worst %+.2f on seed %d)" % (row, mean, worst, worst_s)
    tx_v = "picture lines pass; sound: seed 44 misses at 1.9 times the bar, the seeds 45-50 line passes (worst %+.2f LU on seed %d, under the bar 1 LU)" % (worst, worst_s)
    tx_head = "one sound miss (seed 44, 1.9 times the bar) and a pass of its seeds 45-50 sound line"
    tx_tablev = "'VERDICT tx10 sound 45-50: pass' (%s PST; %s; mean %+.2f)" % (now, row, mean)
else:
    pairs = []
    for s, _ in (past or [(worst_s, worst)]):
        pairs += sorted(glob.glob(os.path.dirname(a.clips) + "/clip-tx10*-s%d.mp4" % s))
    note += ("The line misses. tx10 is on by default on ltx-rt; I change no table entry. Track pairs (off and on clip of each seed "
             "past the bar): %s" % (" ".join(pairs) or os.path.dirname(a.clips)))
    why = []
    if abs(mean) > 1.0:
        why.append("mean %+.2f" % mean)
    if len(past) > 1:
        why.append("%d of 6 seeds past 1 LU" % len(past))
    if big:
        why.append(", ".join("seed %d at %+.2f" % p for p in big))
    if clip_miss:
        why.append("clipping in the on arm only")
    tx_j21 = "%s: miss (%s)" % (row, "; ".join(why))
    tx_v = "picture lines pass; sound: miss on seed 44 (1.9 times the bar) and the seeds 45-50 line misses too (%s)" % "; ".join(why)
    tx_head = "its sound line missed on seed 44 and again on seeds 45-50 (%s)" % "; ".join(why)
    tx_tablev = "'VERDICT tx10 sound 45-50: miss' (%s PST; %s; %s)" % (now, row, "; ".join(why))

os.makedirs(a.out, exist_ok=True)
open(a.out + "/j21-verdict.txt", "w").write(note + "\n")

t = open(T + "/TABLE-draft.md").read()
for k, val in (("TX10_J21_NOTE", note), ("TX10_J21_V", tx_tablev), ("TX10_J21", row), ("TIME", now)):
    if "{{%s}}" % k not in t:
        sys.exit("final1971: {{%s}} is not in TABLE-draft.md" % k)
    t = t.replace("{{%s}}" % k, val)
if re.search(r"\{\{[A-Z0-9_]+\}\}|`pending`", t):
    sys.exit("final1971: a placeholder or a `pending` mark is left in the table")
open(a.out + "/TABLE.md", "w").write(t)

fill = {
    "TIME": now,
    "HEADLINE": ("All reads are in. On by default with a pass: fl10, st10, st5, tx5, fl15 and st6 (its hair line passes on seeds 45-50). "
                 "fl10p4 is on by default, but its flicker line misses on seeds 45-50 (mean +0.0068 against +0.004, 4 of 6 seeds past the bar): "
                 "by the rule of message id 6880 ('if either line still misses there, take that cell off by default') it comes off by default; "
                 "that commit is the coordinator's. tx10 is on by default with " + tx_head + ". Off and staying off: fl5, fl6, st10p4, st5p4, "
                 "tx10p4, fl5p4. No seed of a cell that is on by default is past the background bar 1.25 (seeds 42-44, and seeds 45-50 of st6 and fl10p4)."),
    "TX10_J21": tx_j21,
    "TX10_V": tx_v,
    "ST6_J20": ("pass: the hair line passes on seeds 45-50 (on minus off -0.004 +0.048 -0.013 -0.033 +0.083 +0.026, mean +0.018, no seed past "
                "the bar 0.034), so the cell stays on (message id 6880). Seeds 42-44 passed by the coordinator's go of 11:03 PST with hair share "
                "at frame 120 on seed 43 at -0.070"),
    "FL10P4_J20": ("miss: still-quarter flicker on seeds 45-50, on minus off -0.0090 +0.0045 +0.0130 +0.0246 +0.0063 +0.0016 (bar +0.004): mean "
                   "+0.0068, 4 of 6 seeds past the bar (1 allowed), seeds 47 and 48 past twice the bar. Seed 43 had +0.011 before. By message id "
                   "6880 the cell comes off by default. Pairs, off left, on right: "
                   "/home/smarton/fasth3/private/lcm-device-step-picker/fl10p4-flicker-45-50-pairs/"),
    "FL10P4_DEFAULT": "to come off (message id 6880), by a commit the coordinator queues",
    "OPEN": "- fl10p4's entry in the table on ltx-rt: this task changes no entry; the commit that takes it out is the coordinator's.",
}
json.dump(fill, open(a.out + "/fill-final.json", "w"), indent=1)
msg = subprocess.run([sys.executable, T + "/msg1971.py", a.out + "/fill-final.json"], capture_output=True, text=True)
if msg.returncode:
    sys.exit("final1971: msg1971.py: " + msg.stderr.strip()[:300])
open(a.out + "/message-final.md", "w").write(msg.stdout)
print(note)
print("final1971: tx10 sound 45-50 %s; wrote %s/{j21-verdict.txt,TABLE.md,message-final.md}" % (v, a.out))

if a.result:
    res = {
        "status": "done",
        "summary": (
            "Task 1971 is at its end: every cell serving sends with the LCM sampler that got a job has its rows and a verdict, and the table is "
            "committed (tt-project/t1971/TABLE.md). On by default on ltx-rt with a pass: fl10, st10, st5, tx5, fl15, st6 (hair line on seeds 45-50 "
            "passes, mean +0.018). fl10p4 is on by default but its still-quarter flicker misses on seeds 45-50 (mean +0.0068 against +0.004, 4 of 6 "
            "seeds past the bar): by message id 6880 it comes off by default, by a commit the coordinator queues. tx10 is on by default; its sound "
            "missed on seed 44 (-1.90 LU against 1 LU) and its seeds 45-50 sound line reads '%s' (%s, mean %+.2f). Off and staying off: fl5, fl6, "
            "st10p4, st5p4, tx10p4, fl5p4. No seed of a cell that is on by default is past the background bar 1.25. For order o1102 (task 2027's) I "
            "changed nothing; for order o1103 (message id 6938) I posted the background rows of the landed cells, made the blind seed 47 pair of "
            "st10p4 (two notes to ltx-rt-mac: the ask, then that it is no longer needed), answered the re-render from lane job j19-c2's identical "
            "frames with no new device job, posted 'CELL st10p4: stays off' and dropped fl5p4's rescore, look and pairs. This task turned nothing "
            "on, sent nothing to sulphur and handed over no key. Not done: 109 CPU VBench lines (the route was down until about 17:35 PST); a "
            "follow-up carries them. Writes outside the task folder: /home/smarton/fasth3/data/t1971/ (clips, rows, msg/, look/, score/ lists), "
            "/home/smarton/fasth3/private/lcm-device-step-cells/ (sheets, the <cell>x/ folders), /home/smarton/fasth3/private/lcm-device-step-picker/ "
            "(st10p4-seed47-blind/, st5p4-pairs/, fl10p4-flicker-45-50-pairs/, the luma direction files) and the lane folder "
            "/mnt/raid/smarton/fasth3-c21u08/t1971 on yyz2-c21u08." % (v, row, mean)),
        "message": msg.stdout,
        "no_push": "rows, drivers and sheets only; no code lands from this task",
        "outcome": "kept",
        "artifacts": ["tt-project/t1971/TABLE.md", "tt-project/t1971/NOTES.md", a.out + "/message-final.md", a.out + "/j21-verdict.txt",
                      D + "/c21-j20.verdict.txt", a.sound,
                      "/home/smarton/fasth3/private/lcm-device-step-picker/fl10p4-flicker-45-50-pairs/README.md",
                      "/home/smarton/fasth3/private/lcm-device-step-picker/st5p4-pairs/README.md",
                      "/home/smarton/fasth3/private/lcm-device-step-cells/"],
        "metrics": {"cells_with_rows": 14, "cells_on_by_default": 8, "cells_on_with_a_miss_on_45_50": "fl10p4 (flicker)" + ("" if ok else ", tx10 (sound)"),
                    "cells_off": 6, "fl10p4_flicker_45_50_mean": 0.0068, "st6_hair_45_50_mean": 0.018,
                    "tx10_sound_45_50": v, "tx10_sound_45_50_mean_lu": round(mean, 2), "tx10_sound_45_50_worst_lu": worst,
                    "landed_cells_seeds_past_background_1.25": 0, "cpu_vbench_lines_not_scored": 109},
        "tried": [
            {"title": "fl10p4 (picker 4 + 3 LCM, first + last, 10 s) on by default", "outcome": "rejected",
             "result": "seeds 45-50: still-quarter flicker mean +0.0068 against +0.004, 4 of 6 seeds past the bar, 2 past twice the bar; comes off by default (message id 6880), commit by the coordinator"},
            {"title": "st6 (8 + 3 LCM, start picture, 6 s) on by default", "outcome": "kept",
             "result": "seeds 45-50: hair share f120 mean +0.018, no seed past -0.034; background 0.94-1.14; saves 0.78-0.80 s a clip"},
            {"title": "tx10 (8 + 3 LCM, text, 10 s) on by default", "outcome": "kept" if ok else "shelved",
             "result": "sound seeds 42-44: -1.90 LU on seed 44 (bar 1 LU); seeds 45-50: %s, %s; saves 0.72-0.82 s a clip; the call on its default is the coordinator's" % (v, row)},
            {"title": "st10p4, st5p4, tx10p4, fl5p4 (picker 4 + 3 LCM cells) on by default", "outcome": "rejected",
             "result": "st10p4 background seed 47 1.298; st5p4 head shift 4 of 9 seeds; tx10p4 sound +2.31 and +1.77 LU; fl5p4 background seed 44 1.604: all stay off"},
            {"title": "fl5 and fl6 (8 + 3 LCM, first + last, 5 s and 6 s) on by default", "outcome": "rejected",
             "result": "fl5 background seeds 42 and 44 at 2.08 and 2.53; fl6 sound seed 49 +2.73 LU: both stay off"}],
        "context_gaps": [],
        "followups": [{
            "title": "task 1971's 109 CPU VBench lines: score them and add the rows to its table",
            "kind": "work",
            "spec": ("Score the 109 CPU VBench lines that task 1971 could not run (the CPU scoring route was down until about 17:35 PST 12-16): "
                     "`ttp detach <name> --idle-ok \"waits on the scoring host\" -- tt-project/harness/bin/fasth3-score --list "
                     "/home/smarton/fasth3/data/t1971/score/list-exabox-b.txt` (never on blx04, never a scoring process by hand), hand off "
                     "`waiting` on it, then add the CPU rows beside the device rows in /home/smarton/fasth3/tt-metal/tt-project/t1971/TABLE.md "
                     "(tp-commit). The lines are the near lines of tx10, fl6 and the picker cells and tx10p4's nine-seed CPU background line. "
                     "Every cell they belong to is off or already judged on another line, so no verdict waits on them: report only a CPU row that "
                     "contradicts its device row. No device job, no code change, nothing to sulphur; `no_push`. No landing waits on this: the "
                     "coordinator may drop it under the 'ship, don't study' limit.")}],
    }
    tmp = a.result + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, a.result)
    print("final1971: wrote %s (status done)" % a.result)
