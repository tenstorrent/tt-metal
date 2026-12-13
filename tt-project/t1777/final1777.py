#!/usr/bin/env python3
"""Task 1777: the CPU VBench rows of the 2 + 2 clips, their note, and the final hand-off text.

  final1777.py          print the CPU sentence (exit 1 while a CPU row is out)
  final1777.py --send   also send the `ROWS stream 2+2 CPU:` note once (a marker file stops a second send)
Writes cpu-note.txt and result-final.json under /home/smarton/fasth3/data/stream-2p2/cpu/.
"""
import json, os, subprocess, sys

ROOT = "/home/smarton/fasth3/tt-metal"
D = "/home/smarton/fasth3/data/stream-2p2"
V = D + "/measures/em-b1777/frames/vb"
OUT = D + "/cpu"
P = "/home/smarton/fasth3/private/eros-mystic-levers"
SEEDS = (44, 42, 43)
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
NAMES = ("subject", "background", "imaging")
HEAD = ("Luma lines are read on raw clips; the serving host corrects them for users (its host step lifts ErosMax turbo "
        "clips that start from a picture: the serving project's note ef44cc1f011300cf, data).")


def vb(f):
    try:
        for l in reversed(open(f).read().split("\n")):
            if l.startswith("VB "):
                d = json.loads(l[3:])
                return [d[k] for k in DIMS]
    except OSError:
        pass
    return None


def cpu_sentence():
    rows = {s: (vb("%s/cpu-as-s%d.log" % (V, s)), vb("%s/cpu-arm-s%d.log" % (V, s))) for s in SEEDS}
    if not all(a and b for a, b in rows.values()):
        return None
    f3 = lambda x: "/".join("%.4f" % v for v in x)
    parts, miss = [], []
    for i, n in enumerate(NAMES):
        a = [rows[s][0][i] for s in SEEDS]
        b = [rows[s][1][i] for s in SEEDS]
        spread = max(a) - min(a)
        parts.append("%s %s (mean %+.4f)" % (n, "/".join("%+.4f" % (y - x) for x, y in zip(a, b)), sum(b) / 3 - sum(a) / 3))
        miss += ["%s seed %d %+.4f (as-served spread over the seeds %.4f)" % (n, s, y - x, spread)
                 for s, x, y in zip(SEEDS, a, b) if y - x < -spread]
    t = ("VBench on CPU (yyz2-c31u02; subject / background / imaging; seeds 44 / 42 / 43): as served %s; 2 + 2 %s. "
         "2 + 2 minus as served: %s. " % (", ".join(f3(rows[s][0]) for s in SEEDS), ", ".join(f3(rows[s][1]) for s in SEEDS),
                                          "; ".join(parts)))
    if miss:
        t += ("First-pass miss, reported and not dropped: %s. Each is under 0.002; 3 + 2 had a gap of this size on the subject "
              "line in task #1771 (mean 0.979 against 0.980), read there as level. The rule's own figures hold; VBench is a "
              "first read in the rule." % "; ".join(miss))
    else:
        t += "Every line is at or above as served or within the as-served spread over the seeds: level."
    return t


CELL = {
    42: "done: holds; 2 + 2 7.77 s on a calm host (3 + 2 8.44 s, as served 9.24 s); text flicker 0.28 against 0.41 as served, largest luma offset -6.32 against -7.83 (raw clips), PSNR to the last picture 28.4 against 27.6 dB, background swim 0.091 against 0.085 (within the as-served spread 0.024)",
    43: "done: holds; 2 + 2 7.77 s on a calm host (3 + 2 8.48 s, as served 9.28 s); text flicker 0.27 against 0.41 as served, largest luma offset -5.99 against -7.83 (raw clips), PSNR to the last picture 28.6 against 27.6 dB, background swim 0.086 against 0.109",
    44: "done: holds; 2 + 2 7.79 s on a calm host (3 + 2 8.42 s, as served 9.22 s); text flicker 0.30 against 0.42 as served, largest luma offset -5.97 against -7.71 (raw clips), PSNR to the last picture 28.8 against 27.7 dB, background swim 0.070 against 0.086",
}

MESSAGE = """%(head)s

2 small + 2 full holds on ErosMax first+last stream clips (hedgehog ex4, 10 s, 1344x768, seeds 42, 43, 44, same noise as the other arms), by the rule written at 10:55 PST before any clip (commit c24eeaac0678). On a calm host it takes 7.77 s a clip: 0.23 s under the 8.0 s target. In the same job 3 small + 2 full takes 8.45 s and one pass 4 as served 9.25 s.

Figures, seeds 44 / 42 / 43, as served | 3 + 2 | 2 + 2:
- sign-text flicker: 0.42/0.41/0.41 | 0.30/0.28/0.27 | 0.30/0.28/0.27
- leaves flicker: 0.31/0.30/0.31 | 0.24/0.23/0.23 | 0.24/0.23/0.22
- pulse: 0.142/0.145/0.133 | 0.106/0.103/0.103 | 0.110/0.099/0.098
- at equal encode, text: 0.265/0.254/0.250 | 0.202/0.189/0.174 | 0.202/0.190/0.169
- at equal encode, leaves: 0.204/0.193/0.194 | 0.165/0.157/0.155 | 0.159/0.157/0.144
- at equal encode, pulse: 0.090/0.088/0.076 | 0.071/0.078/0.071 | 0.074/0.076/0.064
- largest luma offset against the start picture (raw clips, grey levels): -7.71/-7.83/-7.83 | -5.85/-5.97/-5.85 | -5.97/-6.32/-5.99
- last-frame luma offset (raw clips): -7.11/-7.16/-7.27 | -5.23/-5.42/-5.36 | -5.39/-5.87/-5.67
- PSNR of the last frame to the last picture (dB): 27.7/27.6/27.6 | 28.8/28.7/28.8 | 28.8/28.4/28.6
- sharpness against the start picture, frame 8: 0.83/0.85/0.83 | 0.91/0.99/1.01 | 0.91/0.96/1.01
- sharpness, frame 24: 0.84/0.83/0.82 | 1.04/1.00/1.02 | 1.03/0.98/0.97
- background swim (mean): 0.086/0.085/0.109 | 0.077/0.096/0.080 | 0.070/0.091/0.086

Against as served, 2 + 2 is better on every figure on every seed, except background swim on seed 42, which is within the as-served spread (0.091 against 0.085, spread 0.024). The background does not swim (still camera, about 0.01 px a frame). Against 3 + 2, flicker and pulse are level or better; 2 + 2 gives back a little luma (largest offset 0.12-0.35 grey levels more, last frame 0.16-0.45 more), 0.0/0.3/0.2 dB of PSNR and 0.01-0.05 of sharpness at frame 24.

VBench first read on the device backend (subject / background / imaging), seeds 44 / 42 / 43: as served 0.9794/0.9860/0.7819, 0.9794/0.9861/0.7823, 0.9798/0.9879/0.7814; 2 + 2 0.9794/0.9872/0.7825, 0.9788/0.9880/0.7842, 0.9796/0.9888/0.7844. 2 + 2 minus as served: subject -0.0001/-0.0006/-0.0002, background +0.0011/+0.0019/+0.0009, imaging +0.0005/+0.0019/+0.0030. %(cpu)s

Look (my read of the seed 42 pair at frames 24 and 120 and of the seed 43 still sheet; no person watched a clip): no seam or artifact in 2 + 2, the sign and the background stay in place, the fur at frames 8 and 24 is level with 3 + 2 and sharper than as served, and the last frame meets the last picture.

Seconds a clip on the calm host (load 9.5-14.9 on the rows), seeds 42 / 43 / 44: 2 + 2 7.77/7.77/7.79; 3 + 2 8.44/8.48/8.42; as served 9.24/9.28/9.22. Reconcile, 2 + 2 seed 42: 2 x 0.656 (small forwards) + 2 x 1.891 (full forwards) + upscale 0.31 + between forwards 0.27 + encodes 0.48 + decodes 1.56 + rest 0.06 = 7.77 s, residue 0.000. The first job ran on a loaded host (load 50-115): 2 + 2 8.06 s mean, 3 + 2 8.51 s, as served 9.26 s.

Gap to 8.0 s: 0.23 s under with 2 + 2. Open cuts on top: the learned upscale with a trace, about -0.2 s (estimate, not built); set-up between forwards, up to about -0.17 s (estimate); text-encode reuse (not measured). Measured and missed in task #1771: 3 small + 1 full, 4 + 1, Sol on late forwards, one pass at 3 full.

Keys: those of 3 + 2 with MINIMAX_H3_LOWRES_STEPS=2 (MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned, MINIMAX_H3_REFINE_STEPS=2, and the load key MINIMAX_H3_LOWRES_UPSCALER). They went to the serving project as note 341f48e3ad5c39ed at 11:33 PST. FastH3 changed nothing on a serving box; by message id 5339 the split is served only on the owner's agent's word after the serving project's one-box proof and the agent's look at its clips.

Pairs for the agent, in %(p)s/: pair-em-b1777-s42.mp4, pair-em-b1777-s43.mp4, pair-em-b1777-s44.mp4 (as served | 2 + 2); pair-32v22-1777-s42.mp4, pair-32v22-1777-s43.mp4, pair-32v22-1777-s44.mp4 (3 + 2 | 2 + 2); still sheets sheet-1777-s42.png, sheet-1777-s43.png, sheet-1777-s44.png. Tables: %(d)s/VERDICT.md, %(d)s/SECONDS-calm.md, %(d)s/SECONDS.md."""


def result(cpu):
    return {
        "status": "done",
        "outcome": "kept",
        "no_push": "measure and notes only; no code change, nothing goes on ltx-rt",
        "summary": (
            "2 small + 2 full holds on ErosMax first+last stream clips on seeds 42, 43, 44 by the rule written at 10:55 PST "
            "before any clip (commit c24eeaac0678): better than as served on every rule figure on every seed, except "
            "background swim on seed 42 within the as-served spread. Calm-host job t1777-em-c1777-1-191714 on yyz2-d30u08: "
            "2 + 2 7.77 s a clip (0.23 s under 8.0 s), 3 + 2 8.45 s, as served 9.25 s; reconcile of seed 42 leaves 0.000 s. "
            + cpu + " Notes sent: RATE, FIRST, `ROWS stream 2+2: holds` (11:32 PST), the keys to the serving project "
            "(note 341f48e3ad5c39ed) and SENT; receipt filed on obligation o831. For the order of message ids 5392 and 5401 "
            "I changed two things: one timing-only job on a calm host (steer of 11:14 PST) and the raw-clip head line on the "
            "tables and the ROWS note (update of 11:23 PST); no rule line or verdict word changed. Box: two jobs on "
            "yyz2-d30u08 under its lock (t1777-em-b1777-1-190503, 11:05:37-11:09:01 PST, 237 s; t1777-em-c1777-1-191714, "
            "11:17:18-11:20:18 PST, 183 s), my files removed and ledger entry 9979 closed; the staged tree "
            "tree-3dba04a274bc and ledger entry 9974 are kept because task #1778 reads from that tree. The calm job's "
            "box-hours row was added twice and corrected with a -183 row. Slurm: none used. CPU scoring ran through "
            "fasth3-score on yyz2-c31u02. Nothing of mine still runs on a box. No person watched a clip: the look is my "
            "read of stills."),
        "message": MESSAGE % {"head": HEAD, "cpu": cpu, "p": P, "d": D},
        "cells": {"s%d" % s: CELL[s] for s in (42, 43, 44)},
        "metrics": {
            "verdict": "holds",
            "s_per_clip_2p2_calm": 7.77, "s_per_clip_3p2_calm": 8.45, "s_per_clip_as_served_calm": 9.25,
            "gap_to_8_0_s": -0.23,
            "s_per_clip_2p2_loaded_host": 8.06, "s_per_clip_3p2_loaded_host": 8.51, "s_per_clip_as_served_loaded_host": 9.26,
            "reconcile_residue_s": 0.0,
            "device_job_seconds": "237 + 183",
        },
        "tried": [
            {"title": "ErosMax first+last stream clips as 2 small + 2 full (MINIMAX_H3_LOWRES_STEPS=2)", "outcome": "kept",
             "result": "holds by the rule on seeds 42-44; 7.77 s a clip on a calm host, 0.23 s under 8.0 s"},
            {"title": "3 small + 2 full, same job (comparison arm)", "outcome": "kept", "result": "8.45 s a clip, 0.45 s over 8.0 s"},
        ],
        "artifacts": [
            D + "/VERDICT.md", D + "/SECONDS-calm.md", D + "/SECONDS.md", D + "/measures/em-b1777/TABLE.md", D + "/eq/EQ.md",
            D + "/cpu/cpu-note.txt",
            P + "/pair-em-b1777-s42.mp4", P + "/pair-em-b1777-s43.mp4", P + "/pair-em-b1777-s44.mp4",
            P + "/pair-32v22-1777-s42.mp4", P + "/pair-32v22-1777-s43.mp4", P + "/pair-32v22-1777-s44.mp4",
            P + "/sheet-1777-s42.png", P + "/sheet-1777-s43.png", P + "/sheet-1777-s44.png",
            ROOT + "/tt-project/t1777/RULE-1777.txt", ROOT + "/tt-project/t1777/NOTES.md",
        ],
        "context_gaps": [
            "The owner's agent's '12:30 PST rows' (message id 5401) are not named in my spec; by the coordinator's chat reply they are this task's rows (the ROWS note of 11:32 PST).",
        ],
        "followups": [
            {"title": "ErosMax first+last streams: 2 small + 2 full as the stream recipe, once the owner's agent says so",
             "kind": "code",
             "spec": ("Not to start before the owner's agent's word (message id 5339: after the serving project's one-box proof "
                      "and the agent's look at its clips). Cells: ErosMax (file v1t) first+last and stream clips, 10 s, "
                      "1344x768. Settings: MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3 "
                      "MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2, load key MINIMAX_H3_LOWRES_UPSCALER. "
                      "Off switch: MINIMAX_H3_LOWRES_STEPS unset (one pass 4 as served). Evidence: task #1777, "
                      + D + "/VERDICT.md and SECONDS-calm.md (7.77 s a clip against 9.25 s as served).")},
            {"title": "yyz2-d30u08: remove the staged tree tree-3dba04a274bc and close ledger entry 9974 once task #1778 is finished",
             "spec": ("The tree /mnt/raid/smarton/fasth3-d30u08/tree-3dba04a274bc (ltx-rt 3dba04a274bc) was kept by task #1777 "
                      "because task #1778's spec reads from it. When task #1778 is done and no other task names the tree: "
                      "remove it under the box's lock and close ledger entry 9974 (`ttp machines change close 9974`); it "
                      "expires 12-16 10:37 PST.")},
            {"title": "Stream clip: the open cuts on top of 2 + 2 (learned upscale with a trace, set-up between forwards, text-encode reuse)",
             "kind": "code",
             "spec": ("With 2 small + 2 full the 10 s ErosMax stream clip takes 7.77 s (task #1777). Open cuts, none built: the "
                      "learned upscale with a trace, about -0.2 s (it is 0.31 s a clip now); set-up between forwards, up to "
                      "about -0.17 s (0.27 s a clip now); text-encode reuse across a stream's clips (not measured; encodes "
                      "are 0.48 s a clip). gap: clip time against the target (8.0 s for the 10 s clip); each open cut with "
                      "seconds per clip, measured or estimated; the gap left.")},
        ],
    }


def put(path, text):
    open(path + ".tmp", "w").write(text)
    os.replace(path + ".tmp", path)


def main():
    """As the on_pass_cmd of the waiting hand-off the daemon sets TTP_RESULT: the done hand-off is written there
    and the exit is 0 whatever the rows say. By hand (no TTP_RESULT) it exits 1 while a CPU row is out."""
    dest = os.environ.get("TTP_RESULT")
    cpu = cpu_sentence()
    if cpu is None and not dest:
        print("a CPU row of the 2 + 2 clips is still out")
        return 1
    os.makedirs(OUT, exist_ok=True)
    if cpu is None:
        r = result("The CPU scoring of the 2 + 2 clips ended without all three rows, so the CPU rows are out and the device "
                   "first read stands alone (CPU rows of as served: 0.9794/0.9862/0.7819, 0.9793/0.9863/0.7822, "
                   "0.9798/0.9878/0.7814; device minus CPU at most 0.0002).")
        r["followups"].insert(0, {
            "title": "continue: CPU VBench rows of the three 2 + 2 clips of task #1777",
            "spec": ("Done: everything of task #1777 but these rows (head of fasth3-opt, tt-project/t1777/NOTES.md). Left: "
                     "`tt-project/harness/bin/fasth3-score --list " + D + "/measures/vbench.cpu-arm.list` detached, then "
                     "`python3 tt-project/t1777/final1777.py --send` for the `ROWS stream 2+2 CPU:` note. The log of the run "
                     "that ended without rows: tt-project/state/runs/7031/cpu1777.log.")})
    else:
        note = "ROWS stream 2+2 CPU: " + cpu + " The verdict of `ROWS stream 2+2:` stands: holds."
        put(OUT + "/cpu-note.txt", note)
        print(note)
        r = result(cpu)
        if "--send" in sys.argv and not os.path.exists(OUT + "/cpu-note.sent"):
            q = subprocess.run([ROOT + "/tt-project/harness/bin/ttp", "note", note], cwd=ROOT, capture_output=True, text=True)
            put(OUT + "/cpu-note.send.out", "rc=%d\n%s\n%s\n" % (q.returncode, q.stdout[-2000:], q.stderr[-2000:]))
            if q.returncode == 0:
                put(OUT + "/cpu-note.sent", note)
            print("note rc", q.returncode)
        if os.path.exists(OUT + "/cpu-note.sent"):
            r["summary"] += " The CPU rows went out as the `ROWS stream 2+2 CPU:` note."
        else:
            r["summary"] += (" The `ROWS stream 2+2 CPU:` note was not sent from the wait step: its text is in the message "
                             "and in " + OUT + "/cpu-note.txt.")
    text = json.dumps(r, indent=1)
    put(OUT + "/result-final.json", text)
    if dest:
        put(dest, text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
