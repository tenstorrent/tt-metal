"""task 1388: fills MESSAGE.md's VBench bullet from the score logs and writes the run's result.json.

Usage: handoff1388.py <run dir> <spend so far in this run, USD>
"""
import glob
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
TW = "/home/smarton/fasth3/private/blur-olderos/twopass"
COMMIT = "https://github.com/tenstorrent/tt-metal/commit/8f7435b421881cebe048b541a5cf432f2ea2b7d3"
SEEDS = (42, 43, 44)
PICT = ("subject_consistency", "background_consistency", "imaging_quality")
FOUR = PICT + ("motion_smoothness",)
DD = "dynamic_degree"


def scores():
    got = {}
    for p in sorted(glob.glob(TW + "/vb/q7a-ex4fl-10-*-raw.*log")):
        for line in open(p, errors="replace"):
            if line.startswith("VB "):
                r = json.loads(line[3:])
                got.setdefault(r["tag"], {}).update({k: v for k, v in r.items() if k != "tag"})
    return got


GOT = scores()


def val(arm, seed, dim):
    return GOT.get(f"q7a-ex4fl-10-{arm}-s{seed}-raw", {}).get(dim)


def delta(arm, dim):
    """(mean arm - served over the seeds the arm has, seeds it has)."""
    have = [s for s in SEEDS if val(arm, s, dim) is not None]
    if not have:
        return None, have
    return sum(val(arm, s, dim) - val("sv", s, dim) for s in have) / len(have), have


def within(arms, dims):
    worst = max(abs(delta(a, d)[0]) for a in arms for d in dims if delta(a, d)[0] is not None)
    return math.ceil(worst * 1000 - 1e-9) / 1000


def mean(arm, dim):
    have = [val(arm, s, dim) for s in SEEDS if val(arm, s, dim) is not None]
    return sum(have) / len(have)


def vbench_text(now):
    for a in ("a31", "b41", "tx", "a31t"):
        assert all(len(delta(a, d)[1]) == 3 for d in FOUR + (DD,)), a
    assert all(len(delta("sv", d)[1]) == 3 for d in FOUR + (DD,))
    for a in ("a31t", "f24", "f24t"):  # no score may put a resting arm under the rule's lines unseen
        for d in FOUR:
            m = delta(a, d)[0]
            assert m is None or m >= -0.01, (a, d, m)
    dd = {a: mean(a, DD) for a in ("sv", "a31", "b41", "tx", "a31t")}
    assert round(dd["a31"] - dd["sv"], 2) == -0.33
    t = (
        "A, B, C and D are scored on all five dimensions on all 3 clips. Subject, background, imaging quality and "
        f"motion smoothness are within {within(('a31', 'b41', 'tx', 'a31t'), FOUR):.3f} of served for all four; "
        f"dynamic_degree reads A {dd['a31']:.2f}, B {dd['b41']:.2f}, C {dd['tx']:.2f} and D {dd['a31t']:.2f} against "
        f"served {dd['sv']:.2f}, so A also misses there (0.33 lower; the rule allows 0.10). "
    )
    open_rows = []
    f_pict = delta("f24", PICT[0])[1]
    f_dd = delta("f24", DD)
    assert len(delta("f24", "motion_smoothness")[1]) == 3 and len(f_dd[1]) == 3
    assert f_dd[0] >= -0.10
    if len(f_pict) == 3:
        t += (
            f"F is scored in full as well: the four dimensions within {within(('f24',), FOUR):.3f} of served, "
            f"dynamic_degree {mean('f24', DD):.2f}. "
        )
    else:
        open_rows.append("F seed 42: subject, background, imaging quality")
        t += (
            f"F has motion smoothness and dynamic_degree ({mean('f24', DD):.2f}) on all 3 clips, both as served; its "
            f"three picture dimensions are in on seeds {' and '.join(map(str, f_pict))} (within "
            f"{within(('f24',), PICT):.3f} of served) and seed 42's were being rescored at {now} PST. "
        )
    g_dd = delta("f24t", DD)[1]
    assert all(len(delta("f24t", d)[1]) == 3 for d in FOUR)
    if len(g_dd) == 3:
        assert delta("f24t", DD)[0] >= -0.10
        t += (
            f"G is scored in full: the four dimensions within {within(('f24t',), FOUR):.3f} of served, "
            f"dynamic_degree {mean('f24t', DD):.2f}. "
        )
    else:
        assert g_dd == [42, 44] and mean("f24t", DD) == 1.0
        open_rows.append("G seed 43: dynamic_degree")
        t += (
            f"G has the four dimensions on all 3 clips (within {within(('f24t',), FOUR):.3f} of served) and "
            f"dynamic_degree 1.00 on seeds 42 and 44; seed 43 was still scoring at {now} PST and cannot bring G's "
            "mean under served's 0.67. "
        )
    t += (
        "No score puts D, F or G under served by more than the rule allows (0.01, and 0.10 for dynamic_degree); "
        "these arms miss on flicker and the pose jump. The three 3-forward arms were not scored: none met the "
        "conditions."
    )
    return t, open_rows


def main():
    run = Path(sys.argv[1])
    spend_run = float(sys.argv[2])
    now = subprocess.run(
        ["date", "+%H:%M"], env={"TZ": "America/Los_Angeles"}, capture_output=True, text=True, check=True
    ).stdout.strip()
    vb, open_rows = vbench_text(now)
    msg_path = HERE / "MESSAGE.md"
    msg = msg_path.read_text()
    if "<VBENCH>" in msg:
        msg = msg.replace("<VBENCH>", vb)
    old = "I started no job for it because this order allowed one."
    if old in msg:
        msg = msg.replace(old, "I started no job for it because the cut arm was allowed one job.")
    assert "<VBENCH>" not in msg and "<FILL" not in msg
    msg_path.write_text(msg)
    spend = round(58.38 + spend_run, 1)
    vb_state = (
        "VBench is in for A, B, C and D on all five dimensions"
        + (
            "; still open at " + now + " PST: " + "; ".join(open_rows) + " (neither can change a verdict)"
            if open_rows
            else ", and for F and G as well"
        )
        + "."
    )
    cut_spec = (
        "Old Eros (served model h3-10eros; weights /home/smarton/models/10eros-max/"
        "10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors, a file with PDD heads) on the 10 s first+last-frame clip: "
        "1344x768, 243 frames, hedgehog ex4 start + last picture, seeds 42/43/44. Served is one pass of 4 Euler "
        "forwards on nodes 0 8 16 24 32 of 32 at shift 12: 8.83 s on a quiet host against the order's 8.0 s or less "
        "on the device (user msg #3131, order o497). task #1388 ran three 3-forward grids against served from the "
        "same noise in blx04 job 227: nodes 0 10 21 32 (7.58 s), 0 12 24 32 (8.02 s), 0 14 28 32 (7.64 s). Each "
        "misses the pose-jump row on seed 44 (Q 0.41, 0.61, 0.59 against the line 0.40; served 0.38); 0 14 28 32 "
        "misses nothing else (flicker 0.88 / 0.82 / 0.76 of served's, background swim 0.81). A reading of those "
        "rows, not a result: the pose jump grows with the first node (8: 0.38, 10: 0.41, 12: 0.61, 14: 0.59) and "
        "leaves and sign-text flicker fall as the last node moves later (21: 1.06 / 1.07, 24: 0.97 / 0.97, 28: "
        "0.82 / 0.76). Do: (1) premise, capped reads: no table under /home/smarton/fasth3/private/blur-olderos/"
        "twopass/ has the grids below. (2) Before any clip, append the new arms' lines to /home/smarton/fasth3/"
        "private/blur-olderos/RULE-2P.txt (its six conditions unchanged; existing lines are never rewritten). (3) "
        "One blx04 broker job (device-lint first, preemptable, 600 s, resumes from its checkpoint, never on a box "
        "serving users): served again plus grids 0 8 22 32, 0 8 24 32 and 0 10 26 32, same noise, seeds 42/43/44, "
        "with task #1388's scripts in tt-project/t1388/ (drive_t1388.py sets the nodes through main_pdd_nodes; "
        "measure1388.py and post1388.sh build the tables; arms as blocks, each arm's first clip untimed, the "
        "fasth3_ab.py split). (4) Rows per arm: seconds a clip with the split; head-window fur detail (perframe.py "
        "BOX=100,330,320,240 MARGIN=16) raw and as served at frames 8 / 24 / 120 and 6 / 12 / 24 against the blur "
        "line 2.09 / 2.15 / 2.01; flicker ratios (fur, leaves, sign text) on the raw export; pose jump; head duck; "
        "background swim ratio; last-frame PSNR; 2x crops and same-noise pairs. (5) If a grid holds all six "
        "conditions: a request key for the nodes in the tree (serving has none) with its CPU test, the 10-seed "
        "job (seeds 42-51) with VBench through tt-project/harness/bin/fasth3-score, an independent review, the "
        "landing on ltx-rt and the recipe note to sulphur. If none holds: post the rows and stop. "
        "gap: clip time against the target (8.0 s on the device for this stream clip, user msg #3131): served "
        "8.83 s, gap 0.83 s; open cuts: 3 forwards about 2.5 s a clip measured in job 227 (fails the pose-jump "
        "row), the decode overlap 0.17 s measured; the gap left with a passing grid: none (about 7.5 to 7.6 s). "
        "No LTX work; nothing changes on a serving box."
    )
    overlap_spec = (
        "Wait with this until a task puts a 3-forward or two-pass old Eros request into serving: no arm of "
        "task #1388 qualified, so today it would speed up nothing that is served. Finding (blx04 jobs 179, 209, "
        "227 of task #1388): every arm that is not served's one pass with 4 forwards decodes in 1.28 to 1.29 s "
        "against served's 1.11 s, because `vae_tile_overlap` (models/tt_dit/pipelines/minimax_h3/policy.py, list "
        "`VAE_TILE_OVERLAP_32`) lists first+last-frame jobs by weights and forward count, and a job after a low-res "
        "stage or refine pass passes forwards=None (`_set_decode_tile_overlap` in pipeline_minimax_h3.py). Do, "
        "with the task that ships such a request: add its cell to `VAE_TILE_OVERLAP_32` (the warm-up "
        "`_warm_vae_decode_overlap_32` then builds it), a CPU test beside the policy's tests, one blx04 broker job "
        "(device-lint first, preemptable, 600 s) with the request with and without the cell from the same noise: "
        "decode device seconds apart from joining (fasth3_ab.py), and the flicker and chunk-join rows the 32 px "
        "overlap was passed on for the served job; an independent review and the landing on ltx-rt. "
        "gap: clip time against the target (8.0 s on the device for this stream clip, user msg #3131): the "
        "3-forward clip reads 7.58 to 7.64 s; this cut 0.17 s measured (decode 1.28 against 1.11 s); with it about "
        "7.4 to 7.5 s."
    )
    upstream_spec = (
        "In task #1388 the code landed as 8f7435b42188 on origin/ltx-rt and notes commits sit on top of it on the "
        'task branch (by rule they stay off the push branch). `ttp note "landed: 8f7435b42188 ..."` then recorded '
        "the landing as not landed: it compares the task branch head with the push branch instead of the sha the "
        "note names. Fix: take the sha from the note and check `git merge-base --is-ancestor <sha> origin/<push "
        "branch>`; add a test with a notes commit on top of a landed sha."
    )
    result = {
        "status": "done",
        "outcome": "landed",
        "no_push": "this run added notes and a read-only script only; the task's code landed earlier as "
        "8f7435b42188 on origin/ltx-rt",
        "summary": (
            "Old Eros (h3-10eros) 10 s first+last-frame clip: nine arms ran against served from the same noise on "
            "seeds 42/43/44 (blx04 jobs 179, 209, 227); none reaches the blur line (every arm 0.7 to 1.0 under "
            "2.09 / 2.15 / 2.01) and none holds all six conditions of RULE-2P.txt, so no 10-seed job ran, no recipe "
            "went to sulphur and nothing served changed. The cut arm (one pass, 3 full-size forwards) reads 7.58 s "
            "(nodes 0 10 21 32), 8.02 s (0 12 24 32) and 7.64 s (0 14 28 32) against served's 10.10 s in the same "
            "job at host load about 113 (8.83 s on a quiet host); nodes 0 14 28 32 misses only the pose jump, which "
            "shows on seed 44. Two-pass arms A, B, D, F, G read 6.2 to 7.1 s but add flicker and a pose jump; "
            "text-only arm C is closed. The enabling code landed earlier as " + COMMIT + " (off unless a request "
            "asks for it); this run posted `ROWS olderos-cut-arm` and `ROWS outside-writes`, filed milestone "
            "receipts on o496 and o497 and added notes plus the read-only tt-project/t1388/vb-final.sh. "
            + vb_state
            + f" Spend about ${spend} of $100; `message` holds the chat answer."
        ),
        "message": msg,
        "cells": [
            "premise",
            "code",
            "cpu-tests",
            "rule-first",
            "arm-3p1-3seeds",
            "arm-4p1-3seeds",
            "arm-textonly-3seeds",
            "textonly-motion",
            "textonly-note-sulphur",
            "arms2-3seeds",
            "vbench",
            "pairs",
            "pairs2",
            "cuts-list",
            "cut-arm",
            "outside-writes",
            "landed",
            "landed-note-sulphur",
            "hand-off",
        ],
        "cells_unrunnable": [
            "best-arm-10seeds: no arm holds the six conditions on seeds 42/43/44 (two-pass arms A, B, D, F, G and "
            "the 3-forward arms on nodes 0 10 21 32, 0 12 24 32, 0 14 28 32), and the rule runs 10 seeds only for "
            "an arm that holds them"
        ],
        "cells_notes": {
            "vbench": vb,
            "textonly-note-sulphur": "shape note 4a479f16b76345ae sent about 23:41 PST 12-05; the 00:05 PST update "
            "then closed text-only (no tree default, no further reply)",
            "landed-note-sulphur": "note ff434fb0edb51947, about 22:29 PST 12-05",
            "cut-arm": "blx04 broker job 227, the one job the 23:00 PST addition allowed; no further device job",
        },
        "vbench_open": open_rows,
        "metrics": {
            "target_s": 8.0,
            "served_clip_s_job227_load113": 10.10,
            "served_clip_s_job179": 9.33,
            "served_clip_s_quiet_host": 8.83,
            "cut_nodes_0_10_21_32_clip_s": 7.58,
            "cut_nodes_0_12_24_32_clip_s": 8.02,
            "cut_nodes_0_14_28_32_clip_s": 7.64,
            "two_pass_clip_s_A_B_D_F_G": "6.75 / 7.09 / 6.34 / 6.49 / 6.16",
            "textonly_C_clip_s": 9.12,
            "fur_detail_f8_f24_f120_served": "1.18 / 1.45 / 1.14",
            "fur_detail_f8_f24_f120_nodes_0_10_21_32": "1.13 / 1.31 / 1.38",
            "fur_detail_f8_f24_f120_nodes_0_12_24_32": "1.11 / 1.29 / 1.16",
            "fur_detail_f8_f24_f120_nodes_0_14_28_32": "1.26 / 1.34 / 1.06",
            "fur_detail_f8_f24_f120_tt_console": "2.39 / 2.45 / 2.31",
            "blur_line_f8_f24_f120": "2.09 / 2.15 / 2.01",
            "flicker_fur_leaves_text_nodes_0_10_21_32": "0.96 / 1.06 / 1.07",
            "flicker_fur_leaves_text_nodes_0_12_24_32": "0.98 / 0.97 / 0.97",
            "flicker_fur_leaves_text_nodes_0_14_28_32": "0.88 / 0.82 / 0.76",
            "pose_jump_q_served_and_cut_arms": "0.38 / 0.41 / 0.61 / 0.59 (line 0.40)",
            "bgstab_ratio_cut_arms": "0.96 / 0.89 / 0.81",
            "last_frame_psnr_db_served_and_cut_arms": "31.9 / 31.8 / 32.0 / 32.6",
            "arms_meeting_all_six_conditions": 0,
            "spend_usd_about": spend,
        },
        "tried": [
            {
                "title": "A: two passes, 3 small + 1 full from sigma 0.28",
                "outcome": "rejected",
                "result": "6.75 s; fur 1.21 / 1.46 / 1.13 (served 1.18 / 1.45 / 1.14); fur flicker 1.08, leaves 1.20 "
                "of served's; pose jump on seed 44; dynamic_degree 0.33 against 0.67",
            },
            {
                "title": "B: two passes, 4 small + 1 full",
                "outcome": "rejected",
                "result": "7.09 s; fur 1.11 / 1.38 / 1.07; flicker 1.07 / 1.14; head ducks on 3 of 3 seeds; pose jump "
                "on seed 44",
            },
            {
                "title": "C: one pass as served, prompt as text alone",
                "outcome": "shelved",
                "result": "9.12 s (0.21 s saved); fur 1.34 / 1.41 / 1.33; fur flicker 0.76; no head duck; misses fur "
                "at frame 24 by 0.04; shape note sent to sulphur, then closed by the 00:05 PST update",
            },
            {
                "title": "D: arm A with the text-only prompt",
                "outcome": "rejected",
                "result": "6.34 s; fur 1.08 / 1.53 / 1.15; flicker 1.05 / 1.16; head ducks on 3 of 3; pose jump on "
                "seed 44",
            },
            {
                "title": "F: two passes, 3 small + 1 full from node 24",
                "outcome": "rejected",
                "result": "6.49 s; fur 1.14 / 1.33 / 1.11; flicker 1.09 / 1.15, sign text 1.33; background swim up "
                "to 1.06; pose jump on seed 44",
            },
            {
                "title": "G: arm F with the text-only prompt",
                "outcome": "rejected",
                "result": "6.16 s; fur 1.18 / 1.46 / 1.25; flicker 1.04 / 1.09, sign text 1.12; background swim up "
                "to 1.15; pose jump on seeds 42, 44",
            },
            {
                "title": "one pass, 3 forwards on nodes 0 10 21 32 (the tree's own plan)",
                "outcome": "rejected",
                "result": "7.58 s; fur 1.13 / 1.31 / 1.38; leaves and sign-text flicker 1.06 / 1.07; pose jump "
                "marginal on seed 44 (0.41 against 0.40); head travels further on 2 seeds",
            },
            {
                "title": "one pass, 3 forwards on nodes 0 12 24 32",
                "outcome": "rejected",
                "result": "8.02 s (0.02 over the target); fur 1.11 / 1.29 / 1.16; flicker 0.98 / 0.97 / 0.97; pose "
                "jump on seed 44 (0.61); head duck 24 px against 12",
            },
            {
                "title": "one pass, 3 forwards on nodes 0 14 28 32",
                "outcome": "shelved",
                "result": "7.64 s; fur 1.26 / 1.34 / 1.06; flicker 0.88 / 0.82 / 0.76; background swim 0.81; misses "
                "only the pose jump (0.59 on seed 44, visible in the frames)",
            },
        ],
        "self_check": (
            "new test test_the_refine_pass_of_a_file_with_pdd_heads_steps_through_its_own_nodes fails on base "
            "2e9396fa9340 with `ValueError: MINIMAX_H3_REFINE_STEPS: no refine pass for a file with PDD heads or "
            "step endpoints` (1 failed in 0.63s) and 5 pass on the head (state/runs/4994/out/clip-4.log); `ttp "
            "checks --target origin/ltx-rt`: 4 checks passed on 8f7435b42188; ponytail pass on that head. Helpers "
            "reused: comfy_h3.pdd_plan, refine_sigmas. why this size: +31/-6 code, +36/-6 tests."
        ),
        "verdict": (
            "No arm passes. First pass against served (two-pass arms): A 23.3 dB / PCC 0.925, B 23.0 / 0.920, C "
            "24.6 / 0.943: a miss, reported (another step grid; C another prompt). VBench: see cells_notes.vbench. "
            "The look at frames, crops and pairs is an AI's."
        ),
        "background": (
            "bgstab ratio arm / served: A 0.857 (max 0.950), B 0.839 (0.908), C 0.966 (1.001), F up to 1.06, G up "
            "to 1.15 (both over the 1.03 line); 3-forward arms 0.96, 0.89, 0.81: none swims."
        ),
        "export": "x264 veryfast crf 17 mbtree=0 from lossless frames (raw), and as served beside it; same BOX and "
        "MARGIN for every arm",
        "rule_first": (
            "/home/smarton/fasth3/private/blur-olderos/RULE-2P.txt written 20:48 PST 12-05 before any clip; arm C's "
            "line added 21:27 PST before its numbers; the cut arm's lines added 23:35 PST before job 227's clips; "
            "sha256 5f58fa9f93cb8d9ad117a6e0f012c216e4c5276d4e78921799992cce7f817838. No rule file was rewritten."
        ),
        "reconcile": [
            "forwards + set-up + text + picture + sound + decode + rest = clip",
            "job 227 served: 4 x 2.025 = 8.10 + 0.02 + 0.21 + 0.17 + 0.40 + 1.11 + 0.09 = 10.10",
            "job 227 nodes 0 10 21 32: 3 x 1.889 = 5.67 + 0.02 + 0.02 + 0.17 + 0.38 + 1.28 + 0.06 = 7.58",
            "job 227 nodes 0 14 28 32: 3 x 1.892 = 5.68 + 0.02 + 0.02 + 0.17 + 0.41 + 1.28 + 0.06 = 7.64",
            "job 179 served: 4 x 1.888 = 7.55 + 0.02 + 0.02 + 0.17 + 0.38 + 1.11 + 0.09 = 9.33",
            "A: 3 x 0.675 + 2.442 = 4.47 + 0.02 + 0.22 + 0.30 + 0.38 + 1.28 + 0.08 = 6.75",
            "B: 4 x 0.666 + 2.360 = 5.02 + 0.02 + 0.02 + 0.29 + 0.40 + 1.28 + 0.06 = 7.09",
            "C: 4 x 1.830 = 7.32 + 0.02 + 0.10 + 0.17 + 0.35 + 1.11 + 0.06 = 9.12",
            "D: 3 x 0.655 + 2.255 = 4.22 + 0.01 + 0.10 + 0.28 + 0.37 + 1.28 + 0.08 = 6.34",
            "F: 3 x 0.661 + 2.258 = 4.24 + 0.02 + 0.21 + 0.28 + 0.37 + 1.29 + 0.07 = 6.49",
            "G: 3 x 0.629 + 2.246 = 4.13 + 0.02 + 0.00 + 0.28 + 0.39 + 1.28 + 0.06 = 6.16",
        ],
        "gap": (
            "served 8.83 s on a quiet host (10.10 s in job 227 at host load about 113) against the order's 8.0 s: "
            "+0.83 s. Open cuts: one pass with 3 forwards about 2.5 s a clip measured in job 227 (7.58 to 7.64 s; "
            "fails the pose-jump row on every grid tried); decode overlap for such requests 0.17 s measured (1.28 "
            "against 1.11 s); two passes 2.2 to 3.2 s measured (fail the quality rows); text-only prompt 0.21 s "
            "measured (closed). Gap left: 0.83 s, since nothing served got faster; no fasth3-gap-row."
        ),
        "model_card": (
            "old Eros's contract is 8 Euler steps on nodes 0 4 ... 32 at shift 12; serving runs 4 (nodes 0 8 16 24 "
            "32); the refine forward steps node 31 -> 32 (sigma 0.279) of the same grid."
        ),
        "sources": (
            "blx04 broker jobs 179, 183, 185, 209, 227; tables under " + TW + "; task #1315 (the card's 8-step row); "
            "task #1357 (served latents equal: s42 f072d254ebf698ac, s43 f00be2e40b5193c4, s44 9ec7b600811ffa21); "
            "notes `ROWS olderos-cut-arm` and `ROWS outside-writes` (texts in this run's folder)."
        ),
        "artifacts": [
            COMMIT,
            str(HERE / "MESSAGE.md"),
            str(HERE / "NOTES.md"),
            str(run / "note-cut-arm.txt"),
            str(run / "note-outside.txt"),
            "/home/smarton/fasth3/private/blur-olderos/RULE-2P.txt",
            TW + "/TABLE-h3t.txt",
            TW + "/TABLE-h3a.txt",
            TW + "/TABLE-h3b.txt",
            TW + "/TABLE-a31.txt",
            TW + "/TABLE-b41.txt",
            TW + "/TABLE-tx.txt",
            TW + "/TABLE-a31t.txt",
            TW + "/TABLE-f24.txt",
            TW + "/TABLE-f24t.txt",
            TW + "/pairs/",
            TW + "/crops/",
            "/home/smarton/fasth3/tt-metal/tt-project/t1388/vb-final.sh",
        ],
        "context_gaps": [
            "MINIMAX_H3_REFINE_DENOISE must be 0.1 to start the full forward at sigma 0.28 (the default 0.3 picks "
            "node 26, sigma 0.73).",
            "Serving's /home/sulphur/models/q7/q7a.safetensors is gone since 12-05 18:02 PST; the same weights "
            "were loaded from /home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors "
            "(equal served latents prove it).",
            "The decode changed since task #1357's tree (97b1dfc1ca7c), so served was rendered again in each job.",
            "The 32 px decode overlap list does not match a two-pass or 3-forward request (0.17 s a clip).",
            "Serving has no request key for the step nodes; the cut arms set them through the driver's "
            "main_pdd_nodes.",
            "User order 3429 names fur crops at frames 6, 12, 24; this task's rule (written first) judges frames 8, "
            "24, 120. The tables print both.",
            "Orders o496 and o497 have many owner tasks and their targets are not reached in what is served, so "
            "this task filed milestone receipts (keys t1388-olderos-rows, t1388-olderos-cuts) and left both open.",
            "`ttp task FastH3 show 1388` shows no spend; the figure here is the task's $100 less this run's budget "
            "left.",
        ],
        "followups": [
            {
                "title": "Old Eros 10 s first+last clip: one job of 3-forward grids with a small first step and a "
                "late last node (0 8 22 32, 0 8 24 32, 0 10 26 32)",
                "kind": "code",
                "spec": cut_spec,
            },
            {
                "title": "Old Eros 3-forward and two-pass requests: decode at the 32 px tile overlap (0.17 s a "
                "clip), with the task that ships such a request",
                "kind": "code",
                "spec": overlap_spec,
            },
            {
                "title": 'upstream: `ttp note "landed: <sha>"` checks the task branch head, not the sha it names',
                "spec": upstream_spec,
            },
        ],
    }
    if open_rows:
        result["next_step"] = (
            "Nothing for this task. The scoring lists end by themselves and run 5010's detached post step "
            "rewrites the (g) blocks of TABLE-a31t.txt, TABLE-f24.txt and TABLE-f24t.txt; "
            "`sh tt-project/t1388/vb-final.sh` prints them (exit 1 while they score)."
        )
    out = run / "result.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", out, "message chars", len(msg), "open", open_rows)
    print(vb)


if __name__ == "__main__":
    main()
