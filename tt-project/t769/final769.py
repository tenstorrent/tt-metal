#!/usr/bin/env python3
# t769: the last step, once the VBench scores of the ex1 clips are in. Judges balanced (stage 1) and lofi (stage 2)
# against base by vbsum769's rule (4 dimensions, t2v ex1, seeds 0-4) and prints the task's `done` hand-off when both
# pass. Writes vbench_<arm>.txt and .json in the vb dir on the way (vbsum769's files).
# Usage: final769.py <vb dir> <exabox parity dir> <branch head>     the hand-off JSON goes to stdout, the rest to stderr
# exit 0: both arms pass. 3: scores missing. 4: an arm has a dimension "lower" outside the spread (a worker decides,
# NOTES.md "Final wake" step 3). 5: one clip scored on two machines got different scores (they do not mix).
import json, sys
from pathlib import Path

T = Path(__file__).resolve().parent
sys.path[:0] = [str(T), str(T.parent / "t707")]  # vbsum769 takes its loader and rule from t707/vbsum707.py
from vbsum769 import DIMS, compare, load

SEEDS, TOL = (0, 1, 2, 3, 4), 1e-4
D = "/home/smarton/fasth3/data/t769"
BRANCH = "ttp/t769-10eros-max-non-attention-matmuls-user-97"
TESTS = "models/tt_dit/tests/unit/test_minimax_h3_agmm_pins.py models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py"
OFF = "MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_QKV_MM_FIDELITY=hifi2"
STAGE1 = "6416a68287ed, 5664d0bbdea5, b113066194dd"
STAGE2 = "4b78db4b90bf, 7c2275e0acbe, 833ca7edf4e3, 9fc5df0709c0, 920286a01ad8"

SPEED = """| clip | setting | ms/step | denoising s | e2e s | gain against the row it builds on |
|---|---|---|---|---|---|
| 10 s | today (accurate pins, HiFi2) | 2115 | 17.03 | 18.79 | |
| 10 s | stage 1: balanced pins | 2023 | 16.29 | 18.04 | -92 ms/step, -0.73 s e2e |
| 10 s | stage 1 + FF up LoFi | 1955 | 15.74 | 17.49 | -69 ms/step, -0.55 s |
| 10 s | stage 1 + to_qkv LoFi | 1980 | 15.94 | 17.70 | -43 ms/step, -0.34 s |
| 10 s | stage 2: stage 1 + both LoFi | 1942 | 15.63 | 17.40 | -99 ms/step, -0.78 s |
| 6 s | today | 1203 | 9.74 | 10.95 | |
| 6 s | stage 1: balanced pins | 1133 | 9.14 | 10.33 | -69 ms/step, -0.55 s |
| 6 s | stage 2: stage 1 + both LoFi | 1057 | 8.58 | 9.76 | -71 ms/step, -0.57 s |"""

RECON = """| clip | setting | 8 x ms/step | rest of the denoise loop | outside the denoise | e2e s |
|---|---|---|---|---|---|
| 10 s | today | 16.92 | 0.11 | 1.76 | 18.79 |
| 10 s | after both stages | 15.54 | 0.09 | 1.77 | 17.40 |
| 6 s | today | 9.62 | 0.12 | 1.21 | 10.95 |
| 6 s | after both stages | 8.46 | 0.12 | 1.18 | 9.76 |"""

LEFT = """| op | today | after stage 2 |
|---|---|---|
| FF down | 168 | 172 |
| FF up | 174 | 119 |
| to_qkv | 133 | 97 |
| to_out | 88 | 87 |
| 8 small others | 31 | 31 |
| all | 595 | 505 |"""


def log(*a):
    print(*a, file=sys.stderr)


def two_machines(vb_dir, chk_dir, vb):
    """Largest score difference of a clip that was scored twice: the parity clip (base s0 again, on exabox) against
    blx04's base s0, and every log that holds more than one VB line."""
    worst, n = 0.0, 0
    chk = load(chk_dir).get("chk_t2v_ex1_s0")
    pairs = [(chk, vb.get("base_t2v_ex1_s0"))] if chk else []
    for p in sorted(Path(vb_dir).glob("*.log")):
        rows = [json.loads(l[3:]) for l in p.read_text(errors="replace").splitlines() if l.startswith("VB ")]
        pairs += [(rows[0], r) for r in rows[1:]]
    for a, b in pairs:
        if a and b:
            n += 1
            worst = max(worst, max(abs(a[d] - b[d]) for d in DIMS))
    return n, worst


def main():
    vb_dir, chk_dir, head = sys.argv[1], sys.argv[2], sys.argv[3]
    vb = load(vb_dir)
    need = [f"{a}_t2v_ex1_s{s}" for a in ("base", "balanced", "lofi") for s in SEEDS]
    missing = [t for t in need if t not in vb or any(d not in vb[t] for d in DIMS)]
    if missing:
        log(f"[t769] scores missing for {len(missing)} clips: {' '.join(missing)}")
        return 3
    arms = ["balanced", "lofi"] + (["rail"] if all(f"rail_t2v_ex1_s{s}" in vb for s in SEEDS) else [])
    res = {}
    for arm in arms:
        res[arm], _, lines = compare(vb, "base", arm)  # its "missing" lists the ex2 and fl2v clips, never made here
        text = "\n".join([f"t769 VBench: {arm} against base, 10Eros-Max 10 s clips, t2v ex1 x seeds 0-4 (5 clips per arm)"]
                         + lines[1:2 + len(DIMS)]) + "\n"
        Path(vb_dir, f"vbench_{arm}.json").write_text(json.dumps({"summary": res[arm]}, indent=1))
        Path(vb_dir, f"vbench_{arm}.txt").write_text(text)
        log(text)
    n2, worst = two_machines(vb_dir, chk_dir, vb)
    log(f"[t769] clips scored twice: {n2}, largest score difference {worst:.2e}")
    if worst > TOL:
        log(f"[t769] the same clip scored {worst:.2e} apart on two machines (over {TOL}): a worker decides")
        return 5
    lower = [f"{arm} {dim}" for arm in ("balanced", "lofi") for dim in DIMS
             if res[arm][f"t2v_{dim}"]["n"] != len(SEEDS) or res[arm][f"t2v_{dim}"]["verdict"] == "lower"]
    if lower:
        log(f"[t769] not a pass: {'; '.join(lower)}")
        return 4

    def cell(arm, dim):
        r = res[arm][f"t2v_{dim}"]
        return f"{r[arm]:.4f} | {r['verdict']}"

    vbt = ["| dimension | today | seed sd | stage 1 | verdict | stage 2 | verdict |", "|---|---|---|---|---|---|---|"]
    for dim in DIMS:
        r = res["balanced"][f"t2v_{dim}"]
        vbt.append(f"| {dim} | {r['base']:.4f} | {r['seed_sd']:.4f} | {cell('balanced', dim)} | {cell('lofi', dim)} |")
    vbt = "\n".join(vbt)
    parity = (f"{n2} clip(s) scored on both blx04 and an exabox node agree to {worst:.1e}" if n2 else
              "no clip was scored on both machines (#819 found the two equal on 18 scores)")
    verdicts = {arm: {dim: res[arm][f"t2v_{dim}"]["verdict"] for dim in DIMS} for arm in arms}

    message = f"""#769, 10Eros-Max cross-chip matmuls (8 steps, 1344x768, one Blackhole Galaxy 4x8): both stages pass on speed and on quality. Verdict: keep stage 1 and stage 2. The code is not on ltx-rt yet: it goes through its review and one e2e on the landing head first.

Speed (each gain is a pair of clips from the same job on the same exabox node):

{SPEED}

Both stages together: 10 s clip 18.79 -> 17.40 s e2e (-1.39 s), 6 s clip 10.95 -> 9.76 s (-1.19 s). Against NVIDIA's 3.7 s for the 10 s clip, 13.7 s is left on this node.

Reconciled, in seconds (8 x ms/step + rest of the loop + outside the denoise = e2e):

{RECON}

"Rest of the denoise loop" is the first step's extra time over the other seven plus the loop's own overhead (ms/step is a warm step). "Outside the denoise" is the VAE decode and the other pipeline sections; the two stages do not touch it and these runs did not split it further.

How solid: at 6 s there are 2-3 pairs per comparison (spread 3-6 ms/step). At 10 s there is one warm pair per comparison, because each job reloaded the model; the averages over unpaired clips agree (-81, -69, -44 ms/step for both, FF up, to_qkv). These nodes run about 12% slower per step than blx04, so compare only inside this table. Both stages and both LoFi families clear the 38 ms/step bar at 10 s.

Quality (5 seeds, 10 s clips, against today's default output; VBench by #707's rule, a stage fails if a dimension is lower by more than the seed-to-seed spread and 2 standard errors):

{vbt}

No dimension of either stage is lower outside the spread. Frame check: motion and sharpness of both stages are within the seed spread. I looked at the side-by-side strips of all 5 seeds for both stages: same scene and layout, sharp text, no seams or artifacts; small details differ the way they do between seeds (for example the logo on the car). PSNR is 16-17 dB for every arm, which is seed-like drift and decides nothing. ({parity}.)
One difference to know: in the stage 2 quality clips the token refiner's to_qkv ran at LoFi too. The delivered code keeps the refiner at HiFi2 (today's setting), so it changes less than what was scored; the e2e on the landing head runs the delivered code.
Scores: {D}/vb/vbench_balanced.txt, vbench_lofi.txt. Frame check: {D}/q/cmp/table.txt, strips {D}/q/cmp/strip_<arm>_t2v_ex1_s<seed>.png. Stills: {D}/q/still_balanced_ex1_s0.png, still_lofi_ex1_s0.png. Videos: {D}/q/out_balanced_f243/t2v_ex1_s0.mp4, {D}/q/out_lofi_f243/t2v_ex1_s0.mp4.

Cross-chip matmul time left per step after stage 2, in ms (6 s clip, timers on; no 10 s split was captured). FF down and to_out are not this task's:

{LEFT}

Not kept: HiFi2 on the first 2 and last 3 blocks (NVIDIA's recipe) cost about 6 ms/step and looked no closer to today's output than LoFi in every block, so it is out of the code.

Code: branch {BRANCH}, code head 920286a01ad8, not landed. Both settings are the default for pruned 10Eros checkpoints on Blackhole. Off switches: MINIMAX_H3_AGMM_MODE=accurate restores today's pins; MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 and MINIMAX_H3_QKV_MM_FIDELITY=hifi2 restore HiFi2. 36 CPU tests pass in the two test files.
Next: the landing follow-up (review, one e2e on the exact head, fast-forward to ltx-rt, a note to sulphur with the switches), then one draft PR to main per gain."""

    landing = f"""Goal: land task #769's two stages on ltx-rt so sulphur can deploy them (user #971, order o93; user #308: "yes always push all improvements to ltx-rt!!").
Source: branch {BRANCH}, code head 920286a01ad8, fork point b6a4576a6e21. On a new branch from origin/ltx-rt take only #769's code commits, squashed to one commit per stage:
- stage 1 (Blackhole BALANCED all-gather matmul pins for to_qkv and FF up, bucketed path only): {STAGE1}
- stage 2 (FF up and to_qkv matmuls at LoFi by default for pruned checkpoints on Blackhole; flags MINIMAX_H3_FF_UP_MM_FIDELITY and MINIMAX_H3_QKV_MM_FIDELITY): {STAGE2}
Never take #774's fbdc36cd1a9f (step cache, same branch) or the notes commits. Against origin/ltx-rt db64696263a a test merge of the whole branch conflicts in one place only, and that is #774's commit (pipeline_minimax_h3.py, `_step_cache` beside `_set_sol_attention`); #769's commits were not test-picked alone.
Steps:
1. Pick and squash. Each commit message ends with "Co-Authored-By: Claude <noreply@anthropic.com>".
2. CPU tests by exact path, from the worktree, with the root's python_env (TT_METAL_HOME=$W LD_LIBRARY_PATH=$W/build_Release/lib PYTHONPATH=$W:$W/ttnn:$W/tools): python -m pytest --rootdir=. --confcutdir=. {TESTS} (36 passed on 920286a01ad8). Then `ttp checks` (`--target origin/ltx-rt` if the task has no worktree of its own; on #769's head 7 tests of models/tt_dit/tests/unit/test_ltx_dit_trace_reload.py failed the same way on the base: not this change's).
3. One e2e on the exact landing head through a broker (blx04's, after `ttp occupancy blx04 --step test`, or an exabox node through tt-project/exabox/submit.sh), preemptable, timeout at most 600 s: 10Eros-Max, 8 steps, 1344x768, 243 frames, default settings, a warm clip; in the same job one warm clip with {OFF}. #769's drivers do this (tt-project/t769/run769.sh `arm`, exa769.sh; see their headers). Expected: the default clip about 170 ms/step and 1.4 s e2e below the off-switch clip (#769: 2115 -> 1942 ms/step, 18.79 -> 17.40 s on an exabox node at b6a4576a6e21). This is the first run of the delivered code, where the token refiner's to_qkv stays HiFi2 (#769's stage 2 clips ran it at LoFi), and the first on today's ltx-rt. Look at the default clip's frames: no seams or artifacts. A gain under 38 ms/step for a stage, or a visible artifact: do not land, hand back with the numbers.
4. The daemon's independent review of the two commits, then fast-forward ltx-rt with `ttp push` (never a raw git push; ltx-rt takes fast-forwards only).
5. `ttp note --to sulphur`: "FastH3 #769 is on ltx-rt (<sha>): pruned 10Eros checkpoints on Blackhole now run balanced all-gather matmul pins and LoFi FF up and to_qkv matmuls by default, about 170 ms/step faster on the 10 s clip (18.79 -> 17.40 s e2e on an exabox node); VBench and the frame check are within the seed spread on 5 seeds. Off switches: MINIMAX_H3_AGMM_MODE=accurate; MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2; MINIMAX_H3_QKV_MM_FIDELITY=hifi2."
Evidence: {D}/readout/readout.md, {D}/vb/vbench_balanced.txt, {D}/vb/vbench_lofi.txt, {D}/q/cmp/table.txt.
Rules: no 1200 setting anywhere; nothing on blx06; device jobs only through a broker; H3 only, no LTX work."""

    prs = f"""Goal: user #494 (verbatim): "They should all be pred to main." Port #769's two measured gains to tt-metal main as draft PRs, one per gain, once they are on ltx-rt (wait for the landing task of #769).
origin/main (3b0a44ec7dc, 2026-11-27) already has models/tt_dit/models/transformers/minimax_h3/agmm_config.py.
Per gain, on a branch from origin/main, port the squashed ltx-rt commit:
- gain 1: Blackhole BALANCED all-gather matmul pins for to_qkv and FF up on the bucketed path; off switch MINIMAX_H3_AGMM_MODE=accurate; test models/tt_dit/tests/unit/test_minimax_h3_agmm_pins.py.
- gain 2: FF up and to_qkv matmuls at LoFi by default for pruned checkpoints on Blackhole; MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 and MINIMAX_H3_QKV_MM_FIDELITY=hifi2 restore HiFi2; test models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py. Its branch builds on gain 1's if it needs it.
If main's minimax_h3 lacks what a gain stands on (the pruned-checkpoint path, the bucketed path), stop and report what main needs first.
CPU build and those exact test files only: no device jobs, no speed measurement or profiling (the #494 port exception). The PR description quotes #769's table (exabox Blackhole Galaxy 4x8, 8 steps, 1344x768; 10 s clip 2115 -> 2023 -> 1942 ms/step and 18.79 -> 18.04 -> 17.40 s e2e; 6 s clip 1203 -> 1133 -> 1057 ms/step and 10.95 -> 10.33 -> 9.76 s) and the quality check (VBench and frame check within the seed spread on 5 seeds), and ends with "🤖 Generated with [Claude Code](https://claude.com/claude-code)". Draft only: request no reviewers, never take it out of draft, only the user merges. An independent review comes before the ask for the user's yes to leave draft."""

    out = {
        "status": "done",
        "outcome": "kept",
        "summary": (
            "Both stages are kept. Stage 1 (Blackhole balanced all-gather matmul pins for to_qkv and FF up) and stage 2 "
            "(FF up and to_qkv matmuls at LoFi by default for pruned checkpoints on Blackhole) cut the 10 s clip from "
            "2115 to 2023 to 1942 ms/step and 18.79 to 18.04 to 17.40 s e2e, and the 6 s clip from 1203 to 1133 to 1057 "
            "ms/step and 10.95 to 10.33 to 9.76 s, on an exabox Blackhole Galaxy 4x8, paired in the same job. Quality on "
            "5 seeds against today's default output: no VBench dimension of either stage is lower outside the seed spread "
            f"({vb_dir}/vbench_balanced.txt, vbench_lofi.txt), the frame check is within the spread and the strips of all "
            "5 seeds show no seams or artifacts. Code head 920286a01ad8 on " + BRANCH + f" (tip {head}); 36 CPU tests "
            "pass in the task's two test files and ttp checks passed on that head. Nothing is landed: the landing spec "
            "and the draft-PR spec are in followups. The final scoring ran on an exabox node's CPUs (Slurm job 241570, "
            "bh-glx-120-a07u02, at most 30 min) because blx04's scoring places took 18-24 min a clip.\n"
            "why this size: the branch also carries #774's step cache commit fbdc36cd1a9f (340 added lines, its own task "
            "and review; it does not land with this one). #769's own commits add about 389 lines, about 235 of them the "
            "two device-free test files."
        ),
        "message": message,
        "no_push": "lands on ltx-rt by its own landing step after review (fast-forward only), never on "
                   "ttp/t48-ltx25-integrated; the branch also carries #774's step cache commit fbdc36cd1a9f, which does "
                   "not land with this task",
        "cells": ["base_10s", "base_6s", "balanced_10s", "balanced_6s", "ffup_lofi_10s", "qkv_lofi_10s", "lofi_6s",
                  "quality_5seeds"],
        "self_check": (
            f"CPU on 920286a01ad8, exact files: {TESTS}: 36 passed (2026-11-27 08:47 PST); with #774's "
            "test_minimax_h3_step_cache.py 53 passed. test_minimax_h3_mm_fidelity.py on the base's model code "
            "(b6a4576a6e21): 14 failed, 3 passed. ttp checks on 920286a01ad8 against its fork point b6a4576a6e21: 3 checks passed "
            "(/home/smarton/fasth3/tt-metal/tt-project/state/runs/3125/checks.log; 7 tests of test_ltx_dit_trace_reload.py "
            "fail the same way on the base; the rerun of the 19 added tests was skipped because ltx-unit-tests.sh collects "
            "none of them, so the 36 above are the direct run). Ponytail review (opus, fresh context): no block findings. "
            "ttp slop --diff b6a4576a6e21..HEAD: magic +6 (the pin tuples). VBench judged by tt-project/t769/final769.py "
            f"with vbsum769's rule; {parity}. Not checked: the delivered head on a device (runs X and Y ran the commit "
            "before 833ca7edf4e3, where the token refiner's to_qkv was LoFi too); the 10 s rows have one warm pair each."
        ),
        "artifacts": [
            f"{D}/readout/readout.md", f"{D}/readout/have.txt", f"{D}/vb/vbench_balanced.txt", f"{D}/vb/vbench_lofi.txt",
            f"{D}/q/cmp/table.txt", f"{D}/q/still_balanced_ex1_s0.png", f"{D}/q/still_lofi_ex1_s0.png",
            f"{D}/q/out_balanced_f243/t2v_ex1_s0.mp4", f"{D}/q/out_lofi_f243/t2v_ex1_s0.mp4",
            f"branch {BRANCH} head {head} (code head 920286a01ad8)",
            "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t769/NOTES.md",
        ],
        "metrics": {
            "stage1_10s_ms_per_step": -92.0, "stage1_6s_ms_per_step": -69.4, "stage2_10s_ms_per_step": -98.6,
            "stage2_6s_ms_per_step": -71.1, "ffup_lofi_10s_ms_per_step": -68.9, "qkv_lofi_10s_ms_per_step": -43.0,
            "e2e_10s_base_s": 18.79, "e2e_10s_after_s": 17.40, "e2e_6s_base_s": 10.95, "e2e_6s_after_s": 9.76,
            "gap_to_nvidia_3p7s_10s": 13.7, "cpu_tests_passed": 36, "vbench_verdicts": verdicts,
            "vbench_two_machine_max_diff": worst,
            "blx04_broker_jobs": "725 and 741 (op sweeps), 744 (balanced 10 s clips), 729 (failed on run769.sh's own guard)",
            "exabox_jobs": "X 240166,240215,240455,240623,240684,240781 (build 240141, bh-glx-120-a07u08); "
                           "Y 240298,240577,240612,240657,240695,240788 (build 240180, bh-glx-120-a07u02); "
                           "scoring 241570 (CPU only, bh-glx-120-a07u02)",
        },
        "tried": [
            {"title": "Stage 1: Blackhole BALANCED all-gather matmul pins for FF up and to_qkv", "outcome": "kept",
             "result": "-92.0 ms/step at 10 s (1 pair), -69.4 at 6 s (2 pairs, se 2.9); VBench and frame check within "
                       "the seed spread"},
            {"title": "Stage 2: LoFi FF up alone", "outcome": "kept", "result": "-68.9 ms/step at 10 s (1 pair)"},
            {"title": "Stage 2: LoFi to_qkv alone", "outcome": "kept", "result": "-43.0 ms/step at 10 s (1 pair)"},
            {"title": "Stage 2: LoFi FF up and to_qkv together", "outcome": "kept",
             "result": "-98.6 ms/step at 10 s (1 pair), -71.1 at 6 s (3 pairs, se 5.6); VBench and frame check within "
                       "the seed spread"},
            {"title": "HiFi2 on the first 2 and last 3 blocks (MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS=2,3)",
             "outcome": "rejected",
             "result": "-92.0 at 10 s, -65.5 at 6 s against balanced: about 6 ms/step slower than plain LoFi, frame "
                       "check no closer to base; code removed in 9fc5df0709c0"},
        ],
        "context_gaps": [
            "Runs X and Y gave one warm pair per comparison at 10 s (each of the 6 jobs per run reloaded the model); the "
            "10 s per-op split was never captured (#791 and #806 profile those ops).",
        ],
        "followups": [
            {"title": "Land #769 on ltx-rt: 10Eros-Max balanced pins and LoFi FF up/to_qkv (user #971, #308)",
             "spec": landing},
            {"title": "Draft PRs to main for #769's two gains (user #494)", "spec": prs},
        ],
    }
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
