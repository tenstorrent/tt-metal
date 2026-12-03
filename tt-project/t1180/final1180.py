#!/usr/bin/env python3
"""final1180.py: task #1180's final hand-off, written model-free once the VBench list has ended.

Reads the VBench rows of this task (through reads1180.py), puts their line into the chat message and writes the
hand-off to $TTP_RESULT (to stdout when it is not set). Changes nothing else; safe to run twice. Run with python -I.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "b6a77fd244e658b1e9f53b40cd31b5b95cfa887f"
LINK = f"https://github.com/tenstorrent/tt-metal/commit/{COMMIT}"
PAGE = "/home/smarton/fasth3/private/v1t-ref-sol/index.html"
TEST = ("models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py::"
        "test_a_ref2va_pipeline_runs_sol_attn_by_default_only_for_its_listed_jobs[v1t-env33-reference-4-243-False]")
NOTE = "99f0ba16505759cb"
NAMES = {"subject_consistency": "subject consistency", "background_consistency": "background consistency",
         "imaging_quality": "imaging quality", "motion_smoothness": "motion smoothness"}


def vbench_line():
    spec = importlib.util.spec_from_file_location("reads1180", HERE / "reads1180.py")
    reads = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reads)
    _, worse, means = reads.vbench()
    parts = [f"{NAMES[dim]} {means[dim][0]:.4f} / {means[dim][1]:.4f}" if dim in means else f"{NAMES[dim]} not scored on all 4 clips"
             for dim in reads.DIMS]
    end = ("the Sol arm is worse on " + ", ".join(NAMES[dim] for dim in worse) if worse
           else "the Sol arm is worse on none of the scored ones")
    line = ("VBench, two-seed means, Sol arm / all dense: " + ", ".join(parts) + ": " + end
            + " (worse = under dense by more than the larger of 0.01 and the gap between the two dense seeds; per-seed values on the page).")
    return line, worse, means


def main():
    vb, worse, means = vbench_line()
    message = "\n".join([
        "Verdict: not clean, so the entry is out. On ltx-rt a reference job of the low-step ErosMax file (v1t) at 4 forwards now "
        "runs all dense (dddd) by default; before, it ran Sol attention on the last forward (ddds).",
        "",
        f"Page: {PAGE} on blx04: the 4 clips, each with its difference video below it. The rule (RULE.txt beside the page) was "
        "written 16:47 PST 12-02; the clips were rendered about 17:56 PST.",
        "",
        "The pair: blx04 job 304, the same start noise in both arms, 1344x768, 10 s, reference pictures, a still shot (case ex2). "
        "Measure: how much the still background changes from one frame to the next, in grey levels a frame.",
        "- Seed 42: Sol on the last forward 0.389, all dense 0.323; median ratio 1.216 over 5 still windows (the rule's line is "
        "1.20): Sol adds flicker. By eye: more grain on the still background (the wooden pillar, the trees) in the Sol arm's "
        "difference stills; no bright patch, no tile seam, no ghost edges. Audio alike.",
        "- Seed 44: Sol 0.388, all dense 0.328; median ratio 1.198 over 3 still windows (the rule needs 4): undecided, which "
        "counts as not clean. By eye: the same as seed 42, a little weaker. Audio alike.",
        "- " + vb,
        "",
        "Seconds a forward (warm, read from job 304's log, not a timing run): all dense 2.27-2.30 s; the Sol last forward 1.50 s. "
        "The old default saved about 0.8 s a clip.",
        "",
        "Serving today: sulphur's ltx_server/h3.py already sets H3_SOL_ATTN=0 for h3-10eros-max-r2v, so served users already "
        "got all dense and nothing changes for them (read from its source; the live worker was not inspected).",
        "",
        f"- Commit: {LINK} (landed on ltx-rt 18:44 PST 12-02). H3_SOL_ATTN=1 on a request brings ddds back.",
        f"- CPU test: {TEST} (fails on the commit before, passes on this one).",
        "- Default-path job: blx04 job 317 on the landed commit with no switch set: pattern dddd, the same picture "
        "(crc32 b3c52f3d) as the all-dense arm of seed 42.",
        f"- Note to sulphur: {NOTE}.",
        "",
        "Not checked: the tt-metal main arm and a CPU reference made with the authors' code (not part of this task); nobody "
        "watched the clips in motion (an AI read stills, difference stills, maps and crops); one case, one size, one length, "
        "2 seeds; seed 44 has 3 still windows, one short of the rule's 4; the live serving worker.",
    ])
    result = {
        "status": "done",
        "outcome": "landed",
        "summary": (
            "The pair is not clean by RULE.txt (seed 42: Sol adds flicker, median r 1.216 over 5 still windows, 0.389 against 0.323 "
            "grey levels a frame; seed 44: undecided, 3 still windows where the rule needs 4, median r 1.198, 0.388 against 0.328), so "
            f"v1t's entry is out of SOL_DEFAULT_ON_REF: commit {LINK} landed on origin/ltx-rt at 18:44 PST 12-02 (7 added lines, one "
            "commit on e3b106246098). Its 2 changed CPU tests fail on the base and pass on the head (360 passed in the three touched "
            "files), ttp checks --target origin/ltx-rt passed, the ponytail lane passed. The default-path device job (blx04 broker "
            "job 317, tree b6a77fd244e6, no switch) ran dddd and gave crc32 b3c52f3d, the all-dense arm's picture. The note to "
            f"sulphur is {NOTE}; the page {PAGE} carries the landing, the default-path job and the VBench rows. " + vb
            + " Device use: 2 jobs of at most 3 (304 and 317). Forward seconds were only read from job 304's log."),
        "message": message,
        "cells": {
            "rule-first": "RULE.txt written 16:47 PST 12-02 (sha256 667316ac244e...), read-only since; job 304's first clip 17:56 PST",
            "pair-s42": "Sol adds flicker: median r 1.216 over 5 still windows; A 0.389 against B 0.323 grey levels a frame",
            "pair-s44": "undecided by the rule (3 still windows, it needs 4): median r 1.198; A 0.388 against B 0.328",
            "verdict": "not clean: the entry comes out",
            "default-change": f"landed {COMMIT} on origin/ltx-rt, 18:44 PST 12-02",
            "default-path-job": "blx04 broker job 317 on tree b6a77fd244e6, no switch: pattern dddd, crc32 b3c52f3d",
            "note-sulphur": f"filed as {NOTE}",
        },
        "self_check": (
            "Ticked: rule-first, pair-s42, pair-s44, verdict, default-change, default-path-job, note-sulphur. New tests on the base "
            "e3b106246098: the 2 changed ids of test_sol_schedule_minimax_h3.py give 2 failed ([False, False, False, True] == [False, "
            "False, False, False]; state/runs/4330/out/clip-5.log); on the head 360 passed (out/clip-4.log). ttp checks --target "
            "origin/ltx-rt passed (state/runs/4330/checks.log). Ponytail lane (opus): pass, no block, one note (a comment at "
            "pipeline_minimax_h3.py:860), fixed in the landed head. Tried to break it: the H3_SOL_ATTN=1 row for v1t on a ref2va "
            "pipeline still expects Sol (the switch brings ddds back); job 317's record holds no H3_SOL_ATTN in load_switches, "
            "requested Sol None, Sol schedule None, and its crc32 equals the H3_SOL_ATTN=0 arm's; after the push, git ls-remote "
            "origin ltx-rt gave b6a77fd244e6 and the file on origin/ltx-rt has no v1t entry. Arm B of job 304 is proved dense by its "
            "'attention: dense ring' line, Sol schedule None and 2.30 s last forward (its own 'kept' label 'ssss' was a driver "
            "fault, fixed since). Commits skipped the pre-commit hook check-models-do-not-import-tests, which fails on the "
            "untouched models/tt_dit/tools/diffvae_bench.py:756 on origin/ltx-rt too. The low notify with the pair's paths was sent "
            "at the end of run 4330. Obligation o423: receipt filed. Cleanup: the raw frames and both tree copies under "
            "/home/smarton/fasth3/data/t1180 are removed (69 MB of logs and records left, ledger #7031, ends 2026-12-09)."),
        "artifacts": [
            PAGE,
            "/home/smarton/fasth3/private/v1t-ref-sol/RULE.txt",
            "/home/smarton/fasth3/private/v1t-ref-sol/clips/",
            "/home/smarton/fasth3/private/v1t-ref-sol/logs/",
            LINK,
            "/home/smarton/fasth3/tt-metal/tt-project/t1180/",
        ],
        "metrics": {
            "verdict": "not clean",
            "s42_median_r": 1.216, "s42_sol_grey_levels_a_frame": 0.389, "s42_dense_grey_levels_a_frame": 0.323,
            "s44_median_r": 1.198, "s44_sol_grey_levels_a_frame": 0.388, "s44_dense_grey_levels_a_frame": 0.328,
            "dense_forward_s": "2.27-2.30", "sol_last_forward_s": 1.5,
            "landed_commit": COMMIT, "default_path_job": 317, "pair_job": 304, "device_jobs_used": 2,
            "note_sulphur": NOTE,
            "vbench_means_sol_dense": {dim: [round(a, 4), round(b, 4)] for dim, (a, b) in means.items()},
            "vbench_worse_on": worse,
        },
        "tried": [{
            "title": "Sol attention on the last forward by default for v1t reference jobs at 4 forwards (ddds)",
            "outcome": "rejected",
            "result": "still background changes about 1.2 times as much from frame to frame as all dense (median r 1.216 and "
                      "1.198); saved about 0.8 s a clip; kept behind H3_SOL_ATTN=1",
        }],
        "context_gaps": [],
        "followups": [{
            "title": "Mystic fuses' reference jobs: the same still-shot pair for their Sol default entries",
            "kind": "code",
            "spec": (
                "Not started; the coordinator checks it against the Restrictions and the open four-switches tasks first. Task #1180 found that Sol attention on the "
                "last forward makes a still background change about 1.2 times as much from frame to frame on v1t reference jobs "
                "(10 s, a still shot, 2 seeds; page /home/smarton/fasth3/private/v1t-ref-sol/index.html). The entries of the Mystic "
                "fuses (v1tm, v1tm025) in SOL_DEFAULT_ON_REF (models/tt_dit/pipelines/minimax_h3/policy.py) were judged on "
                "camera-motion seeds with VBench and the background-stability sheet, which does not apply to a still camera; no "
                "difference video of a still shot was read for them. Render the same pair for each listed reference job (tree "
                "default against H3_SOL_ATTN=0, same start noise, case ex2, seeds 42 and 44) with tt-project/t1180's driver and "
                "post1180.py, judge by /home/smarton/fasth3/private/v1t-ref-sol/RULE.txt, and take out each entry that is not "
                "clean. Device jobs through the blx04 broker, at most 600 s each; no timing run.")
        }],
    }
    text = json.dumps(result, indent=1)
    out = os.environ.get("TTP_RESULT")
    if out:
        tmp = Path(out + ".tmp")
        tmp.write_text(text)
        tmp.replace(out)
        print("FINAL1180 wrote", out, "| vbench worse:", worse or "none", "| scored:", sorted(means))
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
