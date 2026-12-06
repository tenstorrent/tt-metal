#!/usr/bin/env python3
"""final1402.py <waiting|done> [--partial] (task 1402): writes the hand-off $TTP_RUN_DIR/result.json.

waiting  the verdicts of both scenes are final, VBench on scene A (vb1402.sh, detached) still runs.
done     after R/vb-A.done exists: the same hand-off with the VBench rows of R/vbench-A.json and the exabox job rows
         of tt-project/exabox/JOBS.md. Fewer than 12 scores: exits 3 and writes nothing, unless --partial (then the
         cell vbench-A is named as not runnable with the count).
Every figure in the text is copied from R/ROWS-A.txt, R/ROWS-B.txt and R/s43/ROWS-s43.txt (read on 12-06).
"""
import json
import os
import subprocess
import sys
import time

ROOT = "/home/smarton/fasth3/tt-metal"
R = "/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/scene2"
RUN = os.environ.get("TTP_RUN_DIR", "")
TREE = "https://github.com/tenstorrent/tt-metal/commit/4357e651603e"
SHA_FULL = "7215ea7012f317e646888da6ef4422fb51161505b03a5987120c60cc097811fc"
SHA_LX = "97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b"
SHA_UP = "e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9"
LX = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
UP = "/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors"
RC = ROOT + "/tt-project/state/runs/5043/vb1402.rc"

MESSAGE = """**Mystic full-file recipe on two more scenes: it holds on neither.** No note went to sulphur, and I do not recommend an A/B of it as it is. (task #1402, {now})

Arms: 10 s, 1344x768, seeds 42 / 43 / 44, same noise per seed, both on tree {tree}, read on the as-served export.
- served: Mystic v1tm025, 8 small + 3 full forwards LCM, text-only (blx04 job 252)
- recipe: v1nm025 (Mystic 0.25 on the full ErosMax file) + LightX2V v1.3 at 1.0, 4 small + 3 full forwards LCM, the tree's start-picture request (blx04 job 253)
- third (rows only): the recipe, text-only

**Scene A, woman and yak, prompted camera orbit: MISSES line (a) brightness.**
- Whole-frame luma against the start picture at frame 120: served -6.19, recipe -25.91 grey levels; 0 of 3 seeds pass (-12.5 / -23.6, -0.8 / -38.3, -5.3 / -15.9).
- Subject window at frame 24: -2.65 / -4.75. At frame 120: -35.05 / -24.63, fine on the mean but on 1 of 3 seeds only.
- Passes: detail at frames 8 / 24 / 120 (served 1.199 / 1.093 / 1.147, recipe 1.054 / 0.881 / 1.020), flicker (subject -4.1%, whole frame -0.2%), background kept (0.182 / 0.242), motion (+4.4% whole frame, -2.7% subject).
- Look (read by an AI): served keeps the hut, the yak and the orbit on all seeds. The recipe loses the scene in the second half: seed 42 the yak's body dissolves into cloud-like fur from frame 180; seed 43 darker from mid-clip, blue streaks on the fur, a second face beside the woman at the end; seed 44 the hut is gone and the background turns into dark mountains.
- The third arm fails the same line (whole frame at 120: -24.25), so the picture in the prompt request is not the cause.

**Scene B, FreshMart store front with the owl, still camera: MISSES lines (a) brightness, (b) detail, (d) background kept.**
- Owl-window luma: frame 8 served -2.23 / recipe -7.20, frame 24 -2.03 / -7.53 (recipe seed 43: -20.3 and -19.4).
- Owl detail (share of the picture's) at frames 8 / 24 / 120: served 1.457 / 1.350 / 1.873, recipe 1.067 / 0.950 / 0.633.
- Background kept (kept_min): 0.979 / 0.890 (seed 43: 0.958 / 0.750).
- Passes: whole-frame luma, flicker (owl window -35.8%, whole frame -2.4%), motion (+3.0%, -2.0%).
- Look (AI): served keeps store and sign on all seeds; the owl spreads its wings and blinks as prompted. Recipe seed 43 is a broken clip, a double exposure from frame 60 to the end. Seed 42: the owl grows to about 3x its height and a dark figure appears behind it. Seed 44: the car changes into another model twice. The third arm shows the same faults (double exposure on seed 43, a man behind the owl on seed 42).

**Hedgehog seed 43** (the recipe's darkening seen before): no scene change and no even drop. Whole frame against the picture: +0.1 at frame 8, -1.9 at 24, -4.35 at 120, -5.2 at 192. It sits on the hedgehog (head window -9.9, served -5.7) and the counter (-7.4 to -8.1); sign and wall hold (-0.6 to -3.8). Seeds 42 and 44: -1.8 and -1.9 at frame 120.

**Seconds per clip** (steady clips, each job's own record): scene A served 14.77, recipe 11.72; scene B served 14.17, recipe 11.63. Recipe = 4 small x 0.72 + 3 full x 1.89 + set-up of the two passes with the upscale 0.74-1.07 + text encoder, picture encode, audio and decode; 0.06-0.07 s not assigned. Served = 8 small x 0.70 + 3 full x 1.90 + the same parts; 0.06-0.08 s not assigned, except one scene A clip (seed 43) with 1.09 s not assigned. So the recipe is 2.5-3.0 s shorter and pays for it with the faults above.

**What serving would load and send to run the recipe** (for the record; not sent to sulphur):
- Transformer: an H3 folder built on CPU from `/home/sulphur/models/v1/v1nm025.safetensors` (sha256 `{sha_full}`, 40,222,982,264 bytes), given as `MINIMAX_H3_MODEL_PATH`. Ours: `/home/smarton/fasth3/data/t1372/h3-layout/v1nm025`.
- LightX2V v1.3: `{lx}` (sha256 `{sha_lx}`), with `MINIMAX_H3_LORA_PATH`, `MINIMAX_H3_LORA_STRENGTH=1.0`, `MINIMAX_H3_VIDEO_SHIFT=6`, `MINIMAX_H3_AUDIO_SHIFT=3`.
- Upscaler, the same as served: `MINIMAX_H3_LOWRES_UPSCALER={up}` (sha256 `{sha_up}`).
- Load keys as served: `H3_SOL_ATTN=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi`.
- Request keys: `MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_STEPS=4 MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=3 MINIMAX_H3_PROMPT_REUSE=0 H3_SOL_DENSE_JOB=1 MINIMAX_H3_PROMPT_KEYFRAMES=1`.
- Tree: no change needed, the Turbo pipeline of the tree above reads these keys. Serving would need a mode of its own: its code derives the adapter path from the base weights.

Not the author's setup: the Mystic card's workflow is base H3 + LightX2V v0.1 at 0.75 + the Mystic V5 LoRA at 1.0, 12 forwards in one pass, no start picture. Neither arm runs it.

Limits: 3 seeds a scene; the looks are read by an AI. On A the tracked fur window is off the fur at frame 120 in every arm (the whole-frame miss does not depend on it). On B the owl moves and grows in every arm, so the fixed owl window at frame 120 no longer holds the same thing (the cells at frames 8 and 24, kept_min and the look do not depend on it). No TT Console clip of these two pictures is on disk. The raw x264 export misses as well on both scenes.

{vbench}

Tables: `{R}/ROWS-A.txt`, `ROWS-B.txt`, `s43/ROWS-s43.txt`, the rule `RULE-SCENE2.txt` (written 01:52 PST, before any clip). Side-by-side clips: `{R}/pairs/`.

Proposed next step (follow-up filed, the coordinator decides): on the two worst clips, change one thing at a time (8 small forwards; LightX2V below 1.0) to see which one brings the darkening and the repainting."""

SUMMARY = (
    "The Mystic full-file recipe (v1nm025 + LightX2V v1.3 at 1.0, 4 small + 3 full LCM) holds on neither new scene "
    "against served Mystic (v1tm025, 8+3 LCM, text-only); both arms on tree 4357e651603e, 3 seeds, same noise, "
    "as-served export, rule written first. Scene A (ex6, orbit) MISSES line (a): whole-frame luma at frame 120 "
    "-6.19 served against -25.91 recipe, 0 of 3 seeds. Scene B (ex1, still camera) MISSES lines (a), (b), (d): owl "
    "detail at frame 120 1.873 against 0.633, kept_min 0.979 against 0.890, recipe seed 43 a double exposure. The "
    "third arm (recipe text-only) fails the same way. By the rule's end condition no note went to sulphur and no "
    "further arm ran. The recipe is 2.5-3.0 s a clip shorter (A 14.77 / 11.72 s, B 14.17 / 11.63 s). The tree "
    "needs no change to run it; serving would need a mode of its own. Obligation o497 receipt filed about 03:12 PST. "
)

CELLS = {
    "rule-first": "valid: %s/RULE-SCENE2.txt written 01:52 PST before any clip, with its .sha256" % R,
    "renders-served": "valid: blx04 job 252, exit 0, 6 clips, tree 4357e651603e, /home/smarton/fasth3/data/t1402/out/mys",
    "renders-recipe": "valid: blx04 job 253, exit 0, 12 clips (recipe and third arm), tree 4357e651603e, /home/smarton/fasth3/data/t1402/out/lxf",
    "asserved-export": "valid: %s/clips/*-asserved.mp4 and *-raw.mp4 for all 18 clips, %s/export.jsonl, serving steps %s/serving-steps.json" % (R, R, R),
    "rows-A": "valid: %s/ROWS-A.txt line 73, VERDICT MISSES, line (a) brightness; note ROWS mystic-scene2 A posted 02:58 PST" % R,
    "rows-B": "valid: %s/ROWS-B.txt line 67, VERDICT MISSES, lines (a), (b), (d); note ROWS mystic-scene2 B posted 03:10 PST" % R,
    "look-pairs": "valid: 6 pairs with difference videos in %s/pairs, crop sheets in %s/crops, strips in %s/look; read by an AI" % (R, R, R),
    "s43-read": "valid: %s/s43/ROWS-s43.txt; note ROWS mystic-scene2 s43 posted 02:42 PST" % R,
    "hand-off": "valid: this file; obligation o497 receipt filed about 03:12 PST",
}
UNRUNNABLE = {
    "note-sulphur": "the rule's end condition: both scenes miss their rule, so no note goes to sulphur and no further "
                    "arm is run; the coordinator decides",
}
FOLLOWUP = {
    "title": "Mystic full-file recipe: which change brings the darkening and repainting after the anchor",
    "kind": "work",
    "spec": (
        "Proposal, the coordinator decides (order o497, message id 3131; no arm of it was run). Task 1402 found that "
        "the Mystic full-file recipe (H3 folder /home/smarton/fasth3/data/t1372/h3-layout/v1nm025 + LightX2V v1.3 "
        "merged at 1.0, 4 small + 3 full forwards LCM) misses its rule beside served Mystic (v1tm025, 8 small + 3 "
        "full LCM, text-only) on two scenes: ex6 darkens and loses the scene after the anchor (whole-frame luma at "
        "frame 120 -25.91 against -6.19), ex1 seed 43 is a double exposure and the owl is redrawn larger and softer "
        "(tables %s/ROWS-A.txt and ROWS-B.txt, rule RULE-SCENE2.txt). The recipe's text-only arm fails the same way, "
        "so the picture in the prompt request is not the cause. Rule first, then on the two worst clips (ex6 seed 43 "
        "and ex1 seed 43, 10 s, 1344x768, same noise, cases and start pictures in /home/smarton/fasth3/data/t1402) "
        "change one thing at a time against the recipe: (1) MINIMAX_H3_LOWRES_STEPS=8, (2) LightX2V merged at 0.75 "
        "and at 0.5 (merge on CPU before the job, never inside it), (3) the full file v1nm025 with no LightX2V at 8 "
        "small + 3 full. Read task 1402's lines (a), (b), (d) on the as-served export (tt-project/t1402/post1402.sh "
        "and measure1402.py do it per scene) and look at the strips. blx04 broker only, --preemptable, 600 s, one "
        "model load a job; load and request keys in tt-project/t1402/run1402.sh and drive_t1402.py. Say which change "
        "removes the fault and what it costs in seconds per clip; no note to sulphur unless an arm meets the rule on "
        "both scenes and three seeds." % R
    ),
}
TRIED = [
    {"title": "recipe arm (v1nm025 + LightX2V 1.0, 4+3 LCM, tree request) on scene A, ex6 orbit", "outcome": "rejected",
     "result": "MISSES line (a): whole-frame luma at frame 120 -25.91 against served -6.19, 0 of 3 seeds; subject f24 -4.75 against -2.65"},
    {"title": "recipe arm on scene B, ex1 still camera", "outcome": "rejected",
     "result": "MISSES lines (a), (b), (d): owl luma f8 -7.20 against -2.23; owl detail f120 0.633 against 1.873; kept_min 0.890 against 0.979; seed 43 a double exposure"},
    {"title": "third arm (recipe with MINIMAX_H3_PROMPT_KEYFRAMES=0), rows only", "outcome": "rejected",
     "result": "fails like the recipe: scene A whole frame at 120 -24.25; scene B kept_min 0.966 / 0.720 / 0.961, seed 43 a double exposure"},
]
ARTIFACTS = [
    R + "/RULE-SCENE2.txt", R + "/ROWS-A.txt", R + "/ROWS-B.txt", R + "/s43/ROWS-s43.txt", R + "/ROWS-A-vbench.txt",
    R + "/NOTE-A.txt", R + "/NOTE-B.txt", R + "/pairs/", R + "/crops/", R + "/look/",
    "/home/smarton/fasth3/data/t1402/out/", ROOT + "/tt-project/t1402/STATE.md",
]
METRICS = {
    "verdict_A": "MISSES (a)", "verdict_B": "MISSES (a), (b), (d)",
    "A_whole_luma_f120_served": -6.19, "A_whole_luma_f120_recipe": -25.91,
    "B_owl_detail_f120_served": 1.873, "B_owl_detail_f120_recipe": 0.633,
    "B_kept_min_served": 0.979, "B_kept_min_recipe": 0.890,
    "A_seconds_served": 14.77, "A_seconds_recipe": 11.72, "B_seconds_served": 14.17, "B_seconds_recipe": 11.63,
    "blx04_jobs": "252 (served), 253 (recipe and third)", "tree": "4357e651603e",
}
NO_PUSH = "look-only work: renders, measures, pairs and notes; nothing in the tree changed"


def now():
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    return time.strftime("%H:%M PST %m-%d")


def jobs_rows():
    rows = []
    try:
        for line in open(ROOT + "/tt-project/exabox/JOBS.md", errors="replace"):
            if "t1402" in line:
                rows.append(" ".join(line.strip().strip("|").split())[:260])
    except OSError:
        pass
    return rows


def base(vbench):
    msg = MESSAGE.format(now=now(), tree=TREE, sha_full=SHA_FULL, sha_lx=SHA_LX, sha_up=SHA_UP, lx=LX, up=UP, R=R,
                         vbench=vbench)
    return {"message": msg, "no_push": NO_PUSH, "outcome": "rejected", "tried": TRIED, "artifacts": ARTIFACTS,
            "followups": [FOLLOWUP], "cells_unrunnable": UNRUNNABLE,
            "context_gaps": ["the spec did not say whether the chat message of a waiting hand-off is posted; this "
                             "hand-off carries the whole message both times"]}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    partial = "--partial" in sys.argv
    if not RUN or not os.path.isdir(RUN):
        sys.exit("TTP_RUN_DIR is not set to a folder")
    rows = jobs_rows()
    if mode == "waiting":
        d = base("VBench on scene A (dynamic degree, motion smoothness) is still running on the exabox CPUs; its rows "
                 "decide nothing in the rule and follow in a note.")
        d.update({
            "status": "waiting",
            "summary": SUMMARY + "Still running detached: VBench on scene A (vb1402), 0 of 12 scores at 03:10 PST.",
            "waiting_for": "VBench on scene A's 6 clips (detached job vb1402 of run 5043: exabox Slurm CPU jobs "
                           "259587, 259596, 259598, 259608 and blx04's 4 scoring places); likely 03:50 PST, "
                           "conservative 04:30 PST",
            "eta": "likely 03:50 PST, conservative 04:30 PST (12-06)",
            "wait_kind": "cpu scoring",
            "retry_after_s": 1800,
            "retry_when": ROOT + "/tt-project/harness/bin/ttp detach --check " + RC,
            "wake_tier": "light",
            "next_step": "cd %s && python_env/bin/python -I -B tt-project/t1402/final1402.py done (writes "
                         "$TTP_RUN_DIR/result.json with the VBench rows and the exabox job rows and posts the job "
                         "note; exit 3 = fewer than 12 scores: run `ttp detach vb1402 --idle-ok \"waits on exabox "
                         "Slurm jobs\" -- bash tt-project/t1402/vb1402.sh` once more and hand off waiting again, or "
                         "after a second miss rerun with --partial). Then `tail -c 1500 $TTP_RUN_DIR/result.json`, "
                         "set the done line in tt-project/t1402/STATE.md, tp-commit it, tp-commit --check." % ROOT,
            "cells": [k for k in CELLS if k != "hand-off"],
            "cells_open": ["vbench-A: vb1402 running, exabox jobs queued or running", "hand-off"],
            "metrics": dict(METRICS, exabox_jobs="; ".join(rows)),
        })
    elif mode == "done":
        if not os.path.exists(R + "/vb-A.done"):
            sys.exit("no %s/vb-A.done yet" % R)
        done = open(R + "/vb-A.done").read().strip()
        try:
            vb = json.load(open(R + "/vbench-A.json"))
        except (OSError, ValueError):
            vb = {}
        n = sum(v.get("n", 0) for v in vb.values())
        if n < 12 and not partial:
            print("only %d of 12 scores (%s): %s" % (n, done, {k: v.get("seeds") for k, v in vb.items()}))
            sys.exit(3)

        def f(k):
            v = vb.get(k, {})
            m = v.get("mean")
            s = " / ".join("none" if x is None else "%.4f" % x for x in v.get("seeds", []))
            return ("%.4f" % m if m is not None else "none") + " (" + s + ")"
        line = ("VBench on scene A, as served, 3-seed mean (seeds 42 / 43 / 44): dynamic degree served %s, recipe %s; "
                "motion smoothness served %s, recipe %s. These rows decide nothing in the rule (%d of 12 scores)."
                % (f("served_dd"), f("recipe_dd"), f("served_ms"), f("recipe_ms"), n))
        d = base(line)
        cells = dict(CELLS)
        unr = dict(UNRUNNABLE)
        if n == 12:
            cells["vbench-A"] = "valid: %s/ROWS-A-vbench.txt, 12 of 12 scores (%s); decides nothing in the rule" % (R, done)
        else:
            unr["vbench-A"] = "%d of 12 scores after the reruns (%s); the rows on disk are in %s/ROWS-A-vbench.txt" % (n, done, R)
        open_jobs = [r for r in rows if "RUNNING" in r or "PENDING" in r]
        d.update({
            "status": "done",
            "summary": SUMMARY + line + " Exabox Slurm CPU jobs of the scoring: " + ("; ".join(rows) or "none on record")
                       + (". Still open there: %d." % len(open_jobs) if open_jobs else ". None of them still runs."),
            "cells": cells, "cells_unrunnable": unr,
            "metrics": dict(METRICS, vbench_A=vb, vbench_scores=n, exabox_jobs="; ".join(rows)),
        })
        if rows and not os.path.exists(R + "/slurm.posted"):
            note = ("exabox Slurm jobs of task #1402 (CPU-only VBench scoring of scene A through fasth3-score; job, "
                    "node, partition, kind, start, end, state): " + "; ".join(rows)
                    + (" Still open: %d." % len(open_jobs) if open_jobs else " None still runs."))
            if subprocess.call([ROOT + "/tt-project/harness/bin/ttp", "note", note[:3900]]) == 0:
                open(R + "/slurm.posted", "w").write(now() + "\n")
    else:
        sys.exit(__doc__)
    tmp = RUN + "/result.json.tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, RUN + "/result.json")
    print("wrote %s/result.json: status %s, message %d characters" % (RUN, d["status"], len(d["message"])))


main()
