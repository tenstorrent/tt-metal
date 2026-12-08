#!/usr/bin/env python3
"""Task 1508: build the hand-off and the VBENCH section of PROPOSAL.txt.

The hand-off goes to $TTP_RESULT when the daemon sets it (the on-pass run, vbdone1508.sh), else to result.json in
$TTP_RUN_DIR (a worker run).

  python3 tt-project/t1508/handoff1508.py vb          print the VBench block (means, differences to dense and S)
  python3 tt-project/t1508/handoff1508.py proposal    append the VBENCH section to PROPOSAL.txt (once)
  python3 tt-project/t1508/handoff1508.py result      write the hand-off (status done)
  python3 tt-project/t1508/handoff1508.py result waiting   the same with status waiting on the scoring list

A clip is 'not worse than dense' on a dimension when its three-seed mean is not more than TOL below the mean of the
49-forward dense clip (TOL = 0.005, about twice the dense clip's own seed-to-seed spread of 0.0013-0.0033).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vbtable1508 as vt  # noqa: E402

R = "/home/smarton/fasth3/private/eros-adapters/round2"
RC = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/5655/score1508.rc"   # there once the scoring list ended
TOL = 0.005
SHORT = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging quality",
         "motion_smoothness": "motion smoothness"}
NEW = ["2pLs3", "2pL3", "ML", "ML3", "L4s"]


def means():
    out = {}
    for arm, folder, pat in vt.ARMS:
        rows = [vt.read(folder, pat.format(s)) for s in vt.SEEDS]
        m = {}
        for d in vt.DIMS:
            v = [r[d] for r in rows if d in r]
            if v:
                m[d] = (sum(v) / len(v), len(v))
        out[arm] = m
    return out


def vb_block():
    m = means()
    lines, missing, worse = [], [], []
    head = f"{'arm':6} " + " ".join(f"{SHORT[d]:>17}" for d in vt.DIMS)
    lines.append(head)
    for arm in ["50", "S"] + NEW:
        cells = []
        for d in vt.DIMS:
            if d in m.get(arm, {}):
                v, n = m[arm][d]
                if arm == "50":
                    cells.append(f"{v:.4f} ({n})".rjust(17))
                else:
                    diff = v - m["50"][d][0]
                    cells.append(f"{v:.4f} {diff:+.4f}".rjust(17))
                    if arm in NEW and diff < -TOL:
                        worse.append(f"{arm} {SHORT[d]} {diff:+.4f}")
            else:
                cells.append("-".rjust(17))
                if arm in NEW and not (d == "motion_smoothness" and arm in ("ML", "ML3", "L4s")):
                    missing.append(f"{arm} {SHORT[d]}")
        lines.append(f"{'dense' if arm == '50' else arm:6} " + " ".join(cells))
    return lines, missing, worse


def vb_text():
    lines, missing, worse = vb_block()
    t = ["VBench through fasth3-score on the Beanfield host (raw export of every clip). Means over the seeds, and the",
         "difference to the 49-forward dense clip (n seeds in brackets on its row). L4s: seed 43 only. Motion smoothness",
         "was scored for the two-pass arms only."] + lines
    if missing:
        t.append("Not scored at the time of writing: " + ", ".join(missing) + ". Logs: vb/; table: tt-project/t1508/vbtable1508.py.")
    if worse:
        t.append(f"More than {TOL} below dense: " + "; ".join(worse) + ".")
    elif not missing:
        t.append(f"No arm is more than {TOL} below dense on any scored dimension (the served clip S is within {TOL} too).")
    return t, missing, worse


def vb_sentence():
    lines, missing, worse = vb_block()
    m = means()
    if all(not m.get(a) for a in NEW) and os.path.exists(RC):
        return ("the scoring list (19 rows, Beanfield host) ended, but its logs in round2/vb/ hold no row (its own log: "
                "tt-project/state/runs/5655/score1508.log). No landing waits for it, since no arm passed the first pass. "
                "VBench is owed for whichever arm you pick.")
    if all(not m.get(a) for a in NEW):
        return ("the scoring list (19 rows, Beanfield host, started 10:14 EST) had not ended at the hand-off. No landing waits for it, "
                "since no arm passed the first pass; the rows land in round2/vb/ and print with tt-project/t1508/vbtable1508.py. "
                "VBench is owed for whichever arm you pick.")
    parts = []
    for arm in NEW:
        if not m.get(arm):
            continue
        parts.append(arm + " " + ", ".join(f"{SHORT[d]} {m[arm][d][0] - m['50'][d][0]:+.4f}" for d in vt.DIMS if d in m[arm]))
    s = "difference of the three-seed mean to the 49-forward dense clip: " + "; ".join(parts) + ". "
    s += (f"More than {TOL} below dense: " + "; ".join(worse) + "." if worse
          else f"No arm is more than {TOL} below dense on a scored dimension (served S: subject -0.0006, background -0.0020, imaging quality +0.0003, motion smoothness +0.0009).")
    if missing:
        s += " Not scored at the hand-off: " + ", ".join(missing) + "."
    return s


TABLE = """arm    s/clip  sign fl  leaves fl  pulse/S  eyes f120       luma f120  bg kept  lines missed
S      10.18   0.55     0.40       1.00     1.35            -6.9       0.755    (baseline)
ML      9.76   0.24     0.21       0.56     1.29 (-4.2 %)   -4.5       0.756    R3 (eyes -4.2 %, quills -6.6 %)
ML3     7.95   0.25     0.22       0.62     1.21 (-9.7 %)   -4.9       0.758    R2, R3, R7 (ghost ears)
2pL3   11.09   0.31     0.27       0.21     1.10 (-18.1 %)  -1.2       0.756    R3; seed 42 alone also R1
2pLs3  12.51   0.20     0.16       0.12     1.23 (-8.2 %)   -1.5       0.759    R3 (eyes at f120 only)
L4s    11.24   0.19     0.13       0.34     1.28 (-4.9 %)   -4.3       0.758    R3 (eyes at f120 only)
L       9.74   0.29     0.19       0.46     1.30 (-3.6 %)   -3.5       0.757    R3 (clips of task #1442)
L3      7.95   0.25     0.20       0.58     1.24 (-8.0 %)   -4.3       0.755    R3, and R7 by this read (ghost ears)"""

MESSAGE = """Eros and Mystic under LightX2V, round 2 (task #1508; orders o423 and o408)

Answer: no arm holds every rule line on three seeds. Each one misses the eye-detail line at frame 120 (not more than 3 % under the served clip) on the three-seed mean. So nothing went to sulphur as ready. For your choice there are side-by-side pairs (served left, arm right) and a per-seed table on blx04 in /home/smarton/fasth3/private/eros-adapters/round2/ : PROPOSAL.txt, TABLE.txt, pairs/. I name no further round.

Closest is 2pLs3: 4 small forwards at 896x512, the learned upscaler, then 3 full forwards with the sharper attention setting (hifi2). Its only miss is eye detail at frame 120 (-8.2 %), and by eye that is a blink on seeds 44 and 43 and a turned head on seed 42, not blur. Flicker on sign and leaves is 60-64 % under the served clip, pulse 88 % under, luma closest to the pictures, least background movement, no ghosting. It costs 12.51 s a clip (served: 10.18 s).

Clip: hedgehog ex4, first and last picture, 10 s, 1344x768, seeds 44, 42 and 43, same start noise as the clips of task #1442, tree 74d30a3909cd. Three-seed means:
```
@TABLE@
```
S = the served low-step ErosMax file, 4 forwards. L, L3 = ErosMax 50-step file + LightX2V at 1.0, 4 and 3 forwards. ML, ML3 = the same with Mystic 0.25 fused in. 2pL3, 2pLs3 = the two-pass recipe in front of 3 full forwards (2pLs3 with hifi2 attention). L4s = 4 forwards with hifi2 attention in every forward. Lines: R1 flicker, R2 pulse, R3 detail, R7 no new artifact. luma = grey levels against the given pictures. bg kept = the background-kept measure; no arm repaints the background.

Seconds, read from the render jobs' own logs (warm clips, no timing job), seed 42 of each arm:
- ML 9.766 = 4 forwards x 1.875 + 0.132 other denoise terms + prompt 0.426 + picture encode 0.162 + audio 0.361 + decode 1.103 + 0.082 outside the stages.
- ML3 7.924 = 3 forwards x 1.880 + 0.126 + prompt 0.411 + picture encode 0.164 + audio 0.392 + decode 1.101 + 0.090 outside the stages.
- 2pL3 11.113 = 4 small forwards x 0.636 + 0.195 first-forward extra + upscaler 0.305 + 3 full forwards x 1.883 + 0.191 first-forward extra + prompt 0.356 + picture encode 0.289 + audio 0.388 + decode 1.115 + 0.081 outside the stages.
- 2pLs3 12.488 = 4 x 0.715 + 0.207 + upscaler 0.298 + 3 x 2.246 + 0.158 + prompt 0.379 + picture encode 0.281 + audio 0.379 + decode 1.106 + 0.082 outside the stages.
- Against the 8.0 s line: ML3 0.05 s under; ML +1.76 s, 2pL3 +3.09 s, L4s +3.24 s, 2pLs3 +4.51 s.

Mystic on against off (ML beside L, ML3 beside L3; same noise, same keys):
- Darkening is gone: luma at frame 120 is 0.97 (ML) and 0.63 (ML3) grey levels below the twin without Mystic, inside the 1-level line.
- Fur: detail on the head fur is about 10 % lower at frame 8 (ML -9.6 %, ML3 -10.0 %), and for ML 4.6 % lower at frame 120; frame 24 is level. By the 3 % line the fur loss remains, but it is too small to see on the sheets.
- Flicker, pulse and background are level with the twins. Mystic at 0.25 behaves like the Eros file under LightX2V: what it misses, the twin without it misses too.

Would I serve it:
- 2pLs3: the one to pick if you want an Eros option under LightX2V now. Not ready by the rule, but its miss is a blink and a turned head, and it is clearly steadier than the served clip. Price: 12.5 s a clip.
- 2pL3: no. 1.4 s cheaper, but more flicker (seed 42 misses the flicker line) and the largest eye miss.
- L4s: no. Only the eye line misses (-4.9 %), but it is 1 s slower than served for less gain than two passes give.
- ML (Mystic, 4 forwards): the Mystic option if you want one at today's speed (9.76 s). Less flicker and pulse than served, no darkening, no new artifact; it misses eye and quill detail at frame 120 by 4-7 %. Not ready by the rule.
- ML3 (Mystic, 3 forwards): no. Ghost ears on the rabbit at frames 120 and 180 on seeds 44 and 43, and the pulse and detail lines miss.

Also:
- L3 has the same ghost ears (clear on seed 43, faint on seed 44); the read of task #1442 did not name them. L3 went to sulphur on 12-07 as the stream candidate inside 8.0 s, so I sent sulphur a note asking it to check the ears before serving L3. Every 4-forward arm and both two-pass arms are clean, so the ghosting goes with 3 forwards from noise, not with Mystic.
- Cell Lh (hifi2 attention in the last forward only) cannot be built without a code change: the setting is fixed when the module is built and held in the warm trace. L4s is the most it could give.
- HyperFlow arm: not built. Task #1442 rendered it on the 50-step file (8 forwards, 22.81 s a clip, misses the pulse line) and rejected it. A Mystic two-pass arm was not in this task's cells and was not rendered.
- Background movement against the 49-forward dense clip (0.059): S 0.091, ML 0.083, ML3 0.088, 2pL3 0.062, 2pLs3 0.048, L4s 0.076. No arm swims more than served.
- Model cards: 10Eros-Max asks for 8 steps (6-12), shift 12/3, Euler/simple or Er/SGM, and says an upscale pass is still optimal; Mystic's card asks for strength 0.5-0.9; LightX2V's card gives no settings. The arms run 3-4 LightX2V forwards (the order), shift 6.0/3.0 (serving's LightX2V value), Euler, and Mystic at 0.25 (what is served; 0.75 was the arm of task #1418); the two-pass arms test the upscale pass. The whole table is in PROPOSAL.txt.
- Method: 'Model accuracy method' parts 1-3, 5 and 6; part 4's tt-metal main and CPU arms were out of scope. Crops, sheets and difference pictures were read before numbers were quoted.
- VBench: @VB@
- Jobs: blx04 broker jobs 109, 112, 115 and 122 (4 of 4, about 40 box-minutes, each at most 600 s). Jobs 112, 115 and 122 were submitted inside the coordinator's hold of 08:50-09:25 EST, because that update reached the run late."""


def result(waiting=False):
    # The on-pass run has $TTP_RESULT and no $TTP_RUN_DIR; a worker run has $TTP_RUN_DIR.
    path = (not waiting and os.environ.get("TTP_RESULT")) or os.path.join(os.environ["TTP_RUN_DIR"], "result.json")
    ended = os.path.exists(RC)
    msg = MESSAGE.replace("@TABLE@", TABLE).replace("@VB@", vb_sentence())
    lines, missing, worse = vb_block()
    m = means()
    vb_in = all(m.get(a) for a in NEW)
    summary = (
        "No arm holds every rule line on three seeds: each misses R3's eye-detail line at frame 120 on the three-seed mean, so nothing "
        "was sent to sulphur as ready and no further round is named. Closest is 2pLs3 (two passes, hifi2 attention): its only miss is "
        "eyes at frame 120 (-8.2 %, a blink or turned head by eye), flicker 60-64 % and pulse 88 % under the served clip, 12.51 s a clip. "
        "ML (Mystic 0.25, 4 forwards, 9.76 s) misses eye and quill detail by 4-7 %; ML3 and task #1442's L3 show ghost rabbit ears at 3 "
        "forwards (R7), which I told sulphur about because L3 had gone to it as a stream candidate. Mystic on against off: darkening gone "
        "(0.97 and 0.63 grey levels), fur detail about 10 % lower at frame 8. Pairs, per-seed table and the proposal are in "
        "/home/smarton/fasth3/private/eros-adapters/round2/ (PROPOSAL.txt). "
        + ("VBench rows of all five arms are in the proposal." if vb_in else ("The VBench list ended with rows not scored (" + ", ".join(missing) + "); they are owed for the picked arm." if ended else
              "VBench rows were still being scored at the hand-off (not needed for a verdict; owed for the picked arm)."))
    )
    d = {
        "status": "done",
        "summary": summary,
        "message": msg,
        "no_push": "renders, rows and a recipe note only; no product code",
        "outcome": "kept",
        "cells": {
            "Lh": "not buildable without product code (attention fidelity is fixed at module build and held in the warm trace); L4s rendered as its upper bound: eyes f120 -4.9 % (R3 miss), sign 0.19, leaves 0.13, pulse 0.34 of S, about 11.24 s",
            "2pL3": "three seeds: R3 miss (eyes f120 -18.1 %), seed 42 also R1; sign 0.31, leaves 0.27, pulse 0.21 of S, luma -1.2, kept 0.756; 11.09 s",
            "2pLs3": "three seeds: only miss R3 eyes f120 -8.2 % (blink on seeds 44 and 43, turned head on 42); sign 0.20, leaves 0.16, pulse 0.12 of S, luma -1.5, kept 0.759; 12.51 s; closest arm",
            "eyes-42-43": "read from disk: eyes f120 against S: L -3.6 %, L3 -8.0 %, Ls3 -10.1 % (all miss R3; seeds 44 and 42 under S, seed 43 above); round2/EYES-42-43.txt",
            "ML": "three seeds: R3 miss (eyes -4.2 %, quills -6.6 % at f120); sign 0.24, leaves 0.21, pulse 0.56 of S, luma -4.5, kept 0.756; 9.76 s; against L: fur f8 -9.6 %, f120 -4.6 %, luma 0.97 levels lower",
            "ML3": "three seeds: R2 (pulse 0.62 of S), R3 (eyes -9.7 %) and R7 (ghost rabbit ears, seeds 44 and 43) miss; sign 0.25, leaves 0.22, luma -4.9, kept 0.758; 7.95 s",
        },
        "cells_unrunnable": {"Lh": "no per-forward switch for the attention matmul fidelity; by the spec no product code is written; L4s is its upper bound"},
        "tried": [
            {"title": "2pLs3: two passes (4 small + upscaler + 3 full), hifi2 attention", "outcome": "shelved", "result": "closest; only miss eyes f120 -8.2 %; 12.51 s a clip (+4.51 s over 8.0 s)"},
            {"title": "2pL3: two passes, lofi attention", "outcome": "rejected", "result": "eyes f120 -18.1 %, seed 42 misses R1; 11.09 s"},
            {"title": "ML: Mystic 0.25 fuse + LightX2V, 4 forwards", "outcome": "shelved", "result": "R3 miss (eyes -4.2 %, quills -6.6 %); darkening gone; 9.76 s"},
            {"title": "ML3: Mystic 0.25 fuse + LightX2V, 3 forwards", "outcome": "rejected", "result": "ghost ears (R7), pulse 0.62 of S (R2), eyes -9.7 % (R3); 7.95 s"},
            {"title": "L4s: 4 forwards, hifi2 in every forward (upper bound of Lh)", "outcome": "shelved", "result": "only miss eyes f120 -4.9 %; about 11.24 s"},
            {"title": "Lh: hifi2 in the last forward only", "outcome": "shelved", "result": "not buildable without product code"},
        ],
        "metrics": {
            "arms_holding_every_line": 0,
            "s_per_clip": {"S": 10.18, "ML": 9.76, "ML3": 7.95, "2pL3": 11.09, "2pLs3": 12.51, "L4s": 11.24},
            "eyes_f120_vs_S_pct": {"ML": -4.2, "ML3": -9.7, "2pL3": -18.1, "2pLs3": -8.2, "L4s": -4.9, "L": -3.6, "L3": -8.0},
            "sign_flicker": {"S": 0.55, "ML": 0.24, "ML3": 0.25, "2pL3": 0.31, "2pLs3": 0.20, "L4s": 0.19},
            "pulse_of_S": {"ML": 0.56, "ML3": 0.62, "2pL3": 0.21, "2pLs3": 0.12, "L4s": 0.34},
            "blx04_jobs": "109, 112, 115, 122 (4 of 4, about 40 box-minutes)",
            "vbench_scored_arms": [a for a in NEW if m.get(a)],
            "vbench_more_than_0.005_below_dense": worse,
        },
        "artifacts": [
            R + "/PROPOSAL.txt", R + "/TABLE.txt", R + "/TIMES.txt", R + "/BGSTAB.txt", R + "/EYES-42-43.txt", R + "/ENDSNAP.txt",
            R + "/pairs/", R + "/look/ears/", R + "/vb/",
            "tt-project/t1508/NOTES.md", "tt-project/t1508/note-sulphur-L3-ears.txt", "tt-project/t1508/handoff1508.py",
        ],
        "context_gaps": [],
        "followups": [],
        "notes": (
            "Note to sulphur 95807c1c5d0dbb95 (queued 10:21 EST): ghost ears in L3, the stream candidate of note d26b61c5e5d44065; it calls no arm ready. "
            "Jobs 112, 115 and 122 were submitted inside the coordinator's 08:50-09:25 EST hold (the update reached run 5597 late). "
            "Scoring ran only on the Beanfield route (fasth3-score --bean); nothing on exabox, nothing on blx04. "
            "Machine change ledger: #8161 (data folder /home/smarton/fasth3/data/t1508) and #8162 (results folder round2); 7831, 7832, 7947, 7963 end 12-12 12:00. "
            "Obligations o408 and o423: receipts posted with the proposal's path."
        ),
    }
    if waiting:
        d["status"] = "waiting"
        d["waiting_for"] = ("the VBench list of the five arms (19 rows, Beanfield host yyz2-d26u02 through fasth3-score --bean, detached as "
                            "score1508 at 10:14 EST 12-08; its logs come back when the list ends; 15 of 19 rows were done at 10:35 EST, so about 10:40-10:55 EST). Everything else is done: "
                            "the summary and the message already hold the whole answer.")
        d["retry_when"] = "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5655/score1508.rc"
        d["retry_after_s"] = 900
        d["wake_tier"] = "light"
        d["on_pass_cmd"] = "/home/smarton/fasth3/tt-metal/tt-project/t1508/vbdone1508.sh"
        d["next_step"] = ("None for a model: when the probe passes, vbdone1508.sh appends the VBENCH section to round2/PROPOSAL.txt (once) "
                          "and writes the done hand-off, with the VBench rows in its message, to $TTP_RESULT. Only if the probe wakes as "
                          "broken (the list failed): run `python3 -B tt-project/t1508/handoff1508.py proposal` and then "
                          "`python3 -B tt-project/t1508/handoff1508.py result` in the project root; the script names the rows not scored "
                          "as owed. No judging is needed either way.")
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    print("wrote", path, "message chars", len(msg), "vbench in:", vb_in, "missing:", len(missing), "worse:", worse)


def proposal():
    p = os.environ.get("T1508_PROPOSAL") or R + "/PROPOSAL.txt"   # the variable is for a test on a copy
    text = open(p).read()
    if "\nVBENCH\n" in text:
        print("VBENCH section already there")
        return
    t, missing, worse = vb_text()
    marker = "\nRECOMMENDATION PER ARM"
    i = text.index(marker)
    new = text[:i] + "\nVBENCH\n" + "\n".join(t) + "\n" + text[i:]
    tmp = p + ".tmp"
    open(tmp, "w").write(new)
    os.replace(tmp, p)
    print("VBENCH section written,", len(t), "lines; missing:", missing, "worse:", worse)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "vb"
    if what == "vb":
        print("\n".join(vb_text()[0]))
    elif what == "proposal":
        proposal()
    elif what == "result":
        result(waiting=len(sys.argv) > 2 and sys.argv[2] == "waiting")
    else:
        sys.exit("usage: handoff1508.py vb | proposal | result")
