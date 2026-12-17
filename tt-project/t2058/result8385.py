#!/usr/bin/env python3
"""Hand-off of task 2058: `result8385.py <result.json> [--status done|waiting]`.

The single-clip rows are fixed (jobs 371-398, read in runs 8370-8385: `table2058.py`, `rows2058.py`); the 10 at once
rows are read from the batch jobs through `b10rows2058.py --json`. A batch cell that is not in is said so in its line.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
PAIRS = "/home/smarton/fasth3/private/t2058/pairs"
PROXY = "proxy; Console deployed identity unverified"
NAMES = {"bf": "Flash", "bh": "HyperFlow"}
KIND = {"bt": "text", "be": "first + last"}
ARMS = {"served": "as served (dense)", "hissol": "his Sol settings"}
BETWEEN = (
    "'Between calls' is my driver's own host work from one call to the next (a copy of the frames, the load, memory "
    "and chip clock read, the row write), not pipeline or device time."
)


def batch(arm, phase):
    out = subprocess.run([PY, str(HERE / "b10rows2058.py"), arm, phase, "--json"], capture_output=True, text=True)
    last = [line for line in out.stdout.splitlines() if line.startswith("[")]
    return json.loads(last[-1]) if last else []


def batch_line(arm, phase, row):
    gap = ", ".join(f"{k} {v:+.2f}" for k, v in row["gap_by_stage"].items() if abs(v) >= 0.005)
    same = row["same_frames"]
    return (
        f"- {NAMES[arm]} {KIND[phase]}, {ARMS[row['arm'].split('-')[1]]}, job {row['job']}, {row['n']} requests: "
        f"{row['dev_per_clip_s']:.2f} s a clip to the end of device work, {row['ready_per_clip_s']:.2f} s to the last "
        f"finished file; single clip {row['single_s']:.2f} s (job {row['single_job']}); gap {row['gap_s']:+.2f} s: "
        f"{gap}; {row['forward_s']:.3f} s a forward; export {row['export_s']:.2f} s a clip on a host thread; frames "
        f"equal to the single clips of the same seeds: {same[0]} of {same[1]}; host load {row['load1']:.0f}."
    )


def main():
    path = Path(sys.argv[1])
    status = sys.argv[sys.argv.index("--status") + 1] if "--status" in sys.argv else "done"
    lines, missing, b10 = [], [], {}
    for arm, phase in (("bf", "bt"), ("bh", "bt"), ("bf", "be"), ("bh", "be")):
        rows = batch(arm, phase)
        if len(rows) < 2:
            missing.append(f"{NAMES[arm]} {KIND[phase]}")
            continue
        for row in rows:
            lines.append(batch_line(arm, phase, row))
            b10[f"{arm}-{phase}-{row['arm'].split('-')[1]}"] = row
    final = "--final" in sys.argv
    if missing:
        why = "job queued on the blx04 broker; its rows follow" if status == "waiting" else "no job of it completed"
        lines.append("- not in: " + ", ".join(missing) + f" ({why}).")

    message = f"""Parshwa's Sol stack beside our tree: same box (blx04, through its broker), 10 s 1344x768, seeds 42-44, same start noise, seconds of the pipeline call. His tree is tt-metal main a1a797985f28 with the switches his server change 5712 sets; every number of his tree here is: {PROXY}.

Your questions
"didn't parshwa ship sparse attention? both sol and flash?? Are his results bad? Or are you bad at code?"
- He shipped it in the tree for both models. His server change 5712 turns it on only for Flash first + last and Flash reference.
- His results are not bad: his stack reproduces his tracker rows in our box, and beats most. HyperFlow Sol 13.55 s text / 15.52 s first + last (tracker 14.0 / 18.1); HyperFlow dense 20.19 / 21.87 s (tracker 20.1 / 25.0); Flash Sol 10.31 / 12.07 s (tracker 12.1 / 16.8).
- Our code is not slower. With his Sol settings our tree gives HyperFlow 13.14 / 14.56 s and Flash 9.49 / 11.21 s, 0.4 to 1.0 s under his tree on each case. What we serve is slow because of a switch: serving runs H3_SOL_ATTN=0, dense.
"Hyperflow at 20s sounds crazy slow. Wasn't parshwa's faster?"
- With Sol, yes: 13.55 s against our served 19.87 s (text), 15.52 s against 23.25 s (first + last). His dense HyperFlow is as slow as ours: 20.19 and 21.87 s.

Is his dense like ours? Text: yes (HyperFlow 20.19 his / 19.87 ours; Flash 15.11 / 14.11). First + last: Flash 16.35 / 15.14; HyperFlow 21.87 / 23.25, ours 1.38 s slower, all in the forwards (8 x 2.622 s against 8 x 2.342 s). Cause not isolated: no per-op split run starts without ltx-rt-mac's plan.

What his Sol does that ours does not
1. It is on, at tau 1.25, sparse on every forward and every block. Ours as served is off; switched on, our HyperFlow preset keeps the first 3 forwards and the first 2 blocks dense (the card: 2 and 2, tau 1.0).
2. It keeps the rows in front of the video (text, condition, audio) exact for every query. Our Flash does the same; our HyperFlow preset does not (the card has none) and has no key for it.
3. With Sol on he drops the traced denoise and the dynamic length; ours keeps its trace.
His sparse forward is not faster than ours. Seconds a forward, his / ours with his settings: HyperFlow text 1.382 / 1.402, first + last 1.619 / 1.526; Flash text 1.298 / 1.267, first + last 1.521 / 1.489. Our decode is 1.43 s against his 1.65 to 2.06 s.

What it takes for our tree to run Sol as he does: four request keys, no code change: H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0 H3_SOL_DENSE_LAYERS=0. They are read per request (job 401 ran dense and Sol on one model load). For Flash that is his schedule. For HyperFlow point 2 stays different until the preset gets a key. I give no picture verdict and give up no arm: the pair folders below are for your eye.

New rows since 04:27 PST (mean of seeds 42-44, each seed in brackets)
- His HyperFlow Sol, first + last, same job as ours (job 395, {PROXY}): 15.99 s (15.89 / 15.99 / 16.07) = 8 x 1.619 forwards + 0.30 set-up + text 0.40 + decode 2.06 + audio 0.06 + rest 0.21.
- Ours HyperFlow with his Sol settings, first + last (job 395): 14.52 s (14.51 / 14.54 / 14.50) = 8 x 1.524 + 0.20 + text 0.41 + decode 1.43 + audio 0.06 + rest 0.22.
- His Flash dense (job 397, {PROXY}): text 15.11 s (15.08 / 14.88 / 15.38) = 6 x 2.026 + 0.24 + text 0.17 + decode 1.95 + audio 0.55 + rest 0.06; first + last 16.35 s (16.07 / 16.39 / 16.59) = 6 x 2.196 + 0.23 + text 0.36 + decode 1.92 + audio 0.44 + rest 0.21.
- Ours Flash as served, dense (job 398): text 14.11 s (14.07 / 14.14 / 14.14) = 6 x 2.043 + 0.14 + text 0.20 + decode 1.43 + audio 0.07 + rest 0.01; first + last 15.14 s (15.19 / 15.12 / 15.11) = 6 x 2.161 + 0.12 + text 0.37 + decode 1.42 + audio 0.06 + rest 0.21.
'Rest' is the part of the call outside the timed sections; it is 0.2 s with first + last in both trees.

Card set-up row, split (ours HyperFlow, tau 1.0, forwards 1-2 dense, 3-8 sparse, job 391)
- Text 15.36 s = forward 1 dense 2.365 (0.13 s of it set-up) + forward 2 dense 2.236 + forwards 3-8 sparse 6 x 1.505 (9.030) = denoise 13.63, + text 0.21 + decode 1.44 + audio 0.07 + rest 0.02.
- First + last 17.45 s = forward 1 dense 2.759 (0.13 set-up) + forward 2 dense 2.616 + forwards 3-8 sparse 6 x 1.662 (9.970) = denoise 15.34, + text 0.38 + decode 1.44 + audio 0.06 + rest 0.22.
So the 3.36 s outside 8 x 1.504 was the two dense forwards (1.59 s over two sparse ones), not stage time.

10 at once (our tree, one model load a job, both arms in the same job; the requests are queued at once and one worker calls the pipeline back to back; first submit to last end, divided by the count; no server)
{chr(10).join(lines)}
{BETWEEN} The device starts the next clip as soon as the call returns; the export runs behind it on the host and does not hold the device.
- His tree: not measured at 10 at once. His runner in the tree is a one-clip test, and his server runner (5712) takes only Flash first + last and reference and would need a server set-up of ours.

Gap to 8.0 s a clip (single clip)
- Ours as served: HyperFlow +11.87 text / +15.25 first + last; Flash +6.11 / +7.14.
- Open cut 1, measured: his Sol settings on our tree. HyperFlow -6.73 / -8.69 s, Flash -4.62 / -3.93 s. Gap left: HyperFlow +5.14 / +6.56, Flash +1.49 / +3.21.
- Open cut 2, measured: the card set-up on HyperFlow, -4.51 / -5.80 s. Gap left +7.36 / +9.45.
- After cut 1, Flash text is 6 x 1.267 forwards + 1.88 s of set-up, text, decode and audio. 8.0 s needs 1.02 s a forward, or the same 1.49 s out of the decode (1.42 s) and the forwards together. No measured cut covers it yet.

Settings, each difference
- His tree: Sol by MINIMAX_H3_SOL_ATTN=1, tau default 1.0, every forward and block sparse, front rows exact, no dense forwards or blocks to set, trace and dynamic length off under Sol. Main's tip also has 346b2cce69d6, not in my build.
- Server change 5712: Flash first + last and reference only; MINIMAX_H3_TOPOLOGY=ring MINIMAX_H3_SOL_ATTN=1 MINIMAX_H3_SOL_TAU=1.25 MINIMAX_H3_SOL_LENGTH_TENSOR=1, export preset superfast, yuv420. I ran his Sol arms with these, his dense arms with the ring switch only.
- Cards: HyperFlow's authors run 2 dense forwards, blocks 0-1 dense, tau 1.0, no front rows; Flash's card gives no sparse set-up (its card arm is the dense one).
- Ours (ltx-rt 0f426385c2fe): as served H3_SOL_ATTN=0, MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_LOWRES_STEPS=0, traced; HyperFlow preset 3 dense forwards, 2 dense blocks, tau 1.0, no front rows.

Open: his tree's own conditioning guard stopped Sol first + last twice when text clips had run before in the same process (jobs 374 and 386: 578 and 615 of 2016 conditioning rows changed); first + last alone passed (jobs 377, 388, 395). Cause not found; it is a follow-up (a read of his tree and one job that prints the rows), nothing goes to him.

Renders, same noise, his dense as the base: {PAIRS}/hyperflow-st1-n243-t-s42, hyperflow-ex4-n243-e-s42, flash-st1-n243-t-s42, flash-ex4-n243-e-s42; same-submit pairs with the captured Console clip beside: {PAIRS}/same-submit-*-s42..44."""

    if final:
        # The answer, the table and the text rows went to the chat with the waiting hand-off: only the newer rows.
        late = [line for line in lines if "first + last" in line.split(",")[0] or line.startswith("- not in")]
        message = (
            "10 at once, first + last (our tree on blx04, one model load a job, both arms in the same job, the "
            "requests queued at once, first submit to last end divided by the count). The answer and the other rows "
            "stand as posted.\n" + "\n".join(late) + "\n" + BETWEEN + "\n- His tree: not measured at 10 at once."
        )

    cells = {
        "his-hf-text": f"{PROXY}. Dense (job 371): 20.19 s (20.31/20.15/20.11) = 8 x 2.162 + set-up 0.21 + text 0.16 + decode 1.97 + audio 0.50 + rest 0.06; tracker 20.1; gap to 8.0 s +12.19. Sol tau 1.25 (job 374): 13.55 s (13.50/13.60/13.54) = 8 x 1.382 + 0.35 + text 0.18 + decode 1.82 + audio 0.07 + rest 0.07; tracker 14.0; gap +5.55. Same-submit pair (job 384): 13.74 s (13.62/13.65/13.95), 8 x 1.385, decode 2.02. Not measured at 10 at once.",
        "his-hf-fl": f"{PROXY}. Dense (job 371): 21.87 s (22.12/21.78/21.71) = 8 x 2.342 + 0.23 + text 0.37 + decode 1.91 + audio 0.43 + rest 0.19; tracker 25.0; gap +13.87. Sol (job 377): 15.52 s (seeds 43, 44: 15.50/15.54; seed 42 untimed 15.46) = 8 x 1.619 + 0.28 + text 0.38 + decode 1.65 + audio 0.06 + rest 0.21; tracker 18.1; gap +7.52. Same-submit pair (job 395): 15.99 s (15.89/15.99/16.07) = 8 x 1.619 + 0.30 + text 0.40 + decode 2.06 + audio 0.06 + rest 0.21. Job 374 stopped on his conditioning guard (578 of 2016 rows) after four text clips in the process. Not measured at 10 at once.",
        "his-flash-text": f"{PROXY}. Dense (job 397): 15.11 s (15.08/14.88/15.38) = 6 x 2.026 + 0.24 + text 0.17 + decode 1.95 + audio 0.55 + rest 0.06; gap +7.11. Sol tau 1.25 (job 386): 10.31 s (10.25/10.38/10.30) = 6 x 1.298 + 0.30 + text 0.20 + decode 1.89 + audio 0.07 + rest 0.06; tracker 12.1; gap +2.31. Not measured at 10 at once.",
        "his-flash-fl": f"{PROXY}. Dense (job 397): 16.35 s (16.07/16.39/16.59) = 6 x 2.196 + 0.23 + text 0.36 + decode 1.92 + audio 0.44 + rest 0.21; gap +8.35. Sol (job 388): 12.07 s (seeds 43, 44: 12.17/11.97) = 6 x 1.521 + 0.26 + text 0.42 + decode 1.97 + audio 0.07 + rest 0.23; tracker 16.8; gap +4.07. Job 386 stopped on his conditioning guard (615 of 2016 rows) after text clips in the process. Not measured at 10 at once.",
        "ours-hf-text": "As served, dense (job 393): 19.87 s (19.78/19.85/20.00) = 8 x 2.247 + set-up 0.12 + text 0.26 + decode 1.44 + audio 0.07 + rest 0.01; gap +11.87. His Sol settings (job 383): 13.14 s (13.14/13.15/13.14) = 8 x 1.402 + 0.20 + text 0.21 + decode 1.43 + audio 0.07 + rest 0.01; gap +5.14; same-submit pair (job 384) 13.14 s (13.12/13.12/13.17). Card set-up: see card-sparse-40s.",
        "ours-hf-fl": "As served, dense (job 393): 23.25 s (23.27/23.25/23.24) = 8 x 2.622 + 0.14 + text 0.41 + decode 1.44 + audio 0.06 + rest 0.22; gap +15.25. His Sol settings (job 383): 14.56 s (14.61/14.55/14.52) = 8 x 1.526 + 0.22 + text 0.44 + decode 1.43 + audio 0.07 + rest 0.20; gap +6.56; same-submit pair (job 395) 14.52 s (14.51/14.54/14.50) = 8 x 1.524 + 0.20 + text 0.41 + decode 1.43 + audio 0.06 + rest 0.22.",
        "ours-flash-text": "As served, dense (job 398): 14.11 s (14.07/14.14/14.14) = 6 x 2.043 + 0.14 + text 0.20 + decode 1.43 + audio 0.07 + rest 0.01; gap +6.11. His Sol settings (job 390): 9.49 s (9.48/9.48/9.50) = 6 x 1.267 + 0.17 + text 0.21 + decode 1.42 + audio 0.07 + rest 0.01; gap +1.49.",
        "ours-flash-fl": "As served, dense (job 398): 15.14 s (15.19/15.12/15.11) = 6 x 2.161 + 0.12 + text 0.37 + decode 1.42 + audio 0.06 + rest 0.21; gap +7.14. His Sol settings (job 390): 11.21 s (11.27/11.17/11.19) = 6 x 1.489 + 0.17 + text 0.41 + decode 1.43 + audio 0.06 + rest 0.21; gap +3.21.",
        "card-sparse-40s": "No 40 s stage exists (update 7085): the card's own sparse set-up ran as one more arm on our tree, HyperFlow only (job 391; tau 1.0, forwards 1-2 dense, blocks 0-1 dense, no front rows). Text 15.36 s (15.31/15.39/15.39) = forward 1 dense 2.365 (0.13 set-up) + forward 2 dense 2.236 + forwards 3-8 sparse 6 x 1.505 + text 0.21 + decode 1.44 + audio 0.07 + rest 0.02; gap +7.36. First + last 17.45 s (17.42/17.48/17.43) = 2.759 + 2.616 + 6 x 1.662 + text 0.38 + decode 1.44 + audio 0.06 + rest 0.22; gap +9.45. Flash's card gives no sparse set-up: its card arm is the dense one.",
    }
    cells["card-sparse"] = cells["card-sparse-40s"]
    for key, row in b10.items():
        arm, phase, which = key.split("-")
        cell = f"ours-{'flash' if arm == 'bf' else 'hf'}-{'text' if phase == 'bt' else 'fl'}"
        cells[cell] += (
            f" 10 at once, {ARMS[which]} (job {row['job']}, {row['n']} requests): {row['dev_per_clip_s']:.2f} s a clip "
            f"to device end, {row['ready_per_clip_s']:.2f} s to the last file."
        )

    result = {
        "status": status,
        "summary": (
            "All nine single-clip arms and both same-submit pairs are measured on blx04 (jobs 371-398), and the 10 at "
            "once rows of our tree ran in this run (one model load a job, both arms in a job). His tree reproduces his "
            "tracker rows in our box (HyperFlow Sol 13.55 / 15.52 s, Flash Sol 10.31 / 12.07 s); our tree with his Sol "
            "settings is 0.4 to 1.0 s under his on each case (HyperFlow 13.14 / 14.56 s, Flash 9.49 / 11.21 s); as "
            "served ours is dense (HyperFlow 19.87 / 23.25 s, Flash 14.11 / 15.14 s). The card set-up row is split by "
            "forward. No picture verdict is given and no arm is given up; nothing landed and nothing changed on a "
            "serving box." + (" Not in: " + ", ".join(missing) + " at 10 at once." if missing else "")
        ),
        "message": message,
        "no_push": "measurement and notes only",
        "outcome": "kept",
        "cells": cells,
        "artifacts": [
            f"{PAIRS}/hyperflow-st1-n243-t-s42",
            f"{PAIRS}/hyperflow-ex4-n243-e-s42",
            f"{PAIRS}/flash-st1-n243-t-s42",
            f"{PAIRS}/flash-ex4-n243-e-s42",
            f"{PAIRS}/same-submit-st1-n243-t-s42",
            f"{PAIRS}/same-submit-ex4-n243-e-s42",
            "/home/smarton/fasth3/data/t2058/out",
            "/home/smarton/fasth3/tt-metal/tt-project/t2058/NOTES.md",
            "/home/smarton/fasth3/tt-metal/tt-project/t2058/table2058.py",
            "/home/smarton/fasth3/tt-metal/tt-project/t2058/b10rows2058.py",
        ],
        "metrics": {
            "his_hf_dense_text_s": 20.19,
            "his_hf_dense_fl_s": 21.87,
            "his_hf_sol_text_s": 13.55,
            "his_hf_sol_fl_s": 15.52,
            "his_flash_dense_text_s": 15.11,
            "his_flash_dense_fl_s": 16.35,
            "his_flash_sol_text_s": 10.31,
            "his_flash_sol_fl_s": 12.07,
            "ours_hf_served_text_s": 19.87,
            "ours_hf_served_fl_s": 23.25,
            "ours_hf_hissol_text_s": 13.14,
            "ours_hf_hissol_fl_s": 14.56,
            "ours_hf_card_text_s": 15.36,
            "ours_hf_card_fl_s": 17.45,
            "ours_flash_served_text_s": 14.11,
            "ours_flash_served_fl_s": 15.14,
            "ours_flash_hissol_text_s": 9.49,
            "ours_flash_hissol_fl_s": 11.21,
            "gap_to_8s_best_text_s": 1.49,
            "gap_to_8s_best_fl_s": 3.21,
        }
        | {f"b10_{k.replace('-', '_')}_dev_per_clip_s": v["dev_per_clip_s"] for k, v in b10.items()},
        "tried": [
            {
                "title": "the proxy's Sol settings on our tree (tau 1.25, every forward and block sparse)",
                "outcome": "kept",
                "result": "HyperFlow 13.14 / 14.56 s, Flash 9.49 / 11.21 s a 10 s clip; picture not judged here",
            },
            {
                "title": "the HyperFlow card's sparse set-up on our tree (2 dense forwards, tau 1.0)",
                "outcome": "kept",
                "result": "15.36 s text, 17.45 s first + last; picture not judged here",
            },
            {
                "title": "our tree as served (dense)",
                "outcome": "kept",
                "result": "HyperFlow 19.87 / 23.25 s, Flash 14.11 / 15.14 s",
            },
            {
                "title": "the proxy tree at 10 at once",
                "outcome": "shelved",
                "result": "not measured: his tree runner is a one-clip test, his server runner would need a server set-up of ours",
            },
        ],
        "context_gaps": [
            "Console's deployed identity for HyperFlow and Flash is unverified (sulphur run 36420 found no deployment fields): every row of his tree stays a proxy row.",
            "Whether serving wants the front rows exact on HyperFlow under Sol (our preset has them off, the proxy has them on): no key exists, and no order covers adding one.",
        ],
        "followups": [
            {
                "title": "Cause of the proxy tree's conditioning guard stop under Sol (first + last after text clips in one process)",
                "spec": "Read only toward Parshwa: nothing goes on his changes or to him. In the build of tt-metal main a1a797985f28 on blx04 (/home/smarton/fasth3/data/builds/1494da6f215e), read the guard that raised in jobs 374 and 386 of task 2058 ('578 of 2016 video conditioning rows changed during denoising'; logs /home/smarton/fasth3/data/t2058/out/hhs and out/hfs, run-p10-*.log), then one blx04 broker job (blx04 reason: the build of his tree and its caches are on blx04 only) with tt-project/t2058/drive2058.py that runs four text clips and then one first + last clip with Sol on and prints which conditioning rows changed and by how much, beside the same order with Sol off. Say whether the write mask or a stale buffer from the text clips is the cause, and whether our tree can hit it (it did not in jobs 383, 390, 395).",
                "kind": "work",
            },
            {
                "title": "HyperFlow under Sol: a request key for the exact front rows (sinks), so our tree can run the proxy's schedule",
                "spec": "ltx-rt, models/tt_dit/pipelines/minimax_h3/policy.py: `sol_schedule` reads H3_SOL_TAU, H3_SOL_DENSE_STEPS, H3_SOL_DENSE_LAYERS and H3_SOL_DENSE_BLOCKS but no key for `sinks`; the hyperflow preset has sinks=False (line 97), the proxy tree keeps the rows in front of the video exact. Add H3_SOL_SINKS (0/1, default the preset's), a CPU test of the parse beside the existing ones, then one blx04 job with tt-project/t2058/drive2058.py (arm ohc with and without the key, 10 s text and first + last, seed 42) for seconds and a same-noise pair. Needs an order that covers the code change; default stays as it is.",
                "kind": "code",
            },
            {
                "title": "Our dense HyperFlow first + last forward is 0.28 s longer than the proxy's (2.622 s against 2.342 s): find the cause",
                "spec": "Task 2058 jobs 393 (ours, as served) and 371 (proxy, dense) on blx04, 10 s 1344x768 first + last: 8 x 2.622 s against 8 x 2.342 s; text 2.247 against 2.162 s; Flash shows no such gap (2.161 against 2.196 s). One listed difference: MINIMAX_H3_DYNAMIC_LENGTH=0 in our served switches against his dense default. Starts only with ltx-rt-mac's plan for a per-op split (coordinator update 03:34 PST 12-17). ab-check: each bucket beside the earlier A/B of the same stage (task, saving per step); profiler overhead a bucket; a gap is reconciled or named. gap: clip time against the target (8.0 s for the 10 s clip); each open cut with seconds per clip, measured or estimated; the gap left.",
                "kind": "work",
            },
        ],
    }
    if status == "waiting":
        rc = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/8385/chain2058d.rc"
        result |= {
            "waiting_for": "the 10 at once jobs of the chain on the blx04 broker",
            "retry_after_s": 900,
            "retry_when": f"/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check {rc}",
            "wake_tier": "standard",
            "next_step": "python_env/bin/python tt-project/t2058/result8385.py $TTP_RUN_DIR/result.json (add --final when this hand-off's message is in the chat already: then only the first + last 10 at once rows go out), check its 10 at once lines against b10rows2058.py bf be and bh be, then the obligation receipts o1128 and o1129",
        }
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}: status {status}, message {len(message)} chars, batch rows {len(b10)}, missing {missing}")


if __name__ == "__main__":
    main()
