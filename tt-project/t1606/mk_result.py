#!/usr/bin/env python3
"""Writes the hand-off of plan task 1606 (result.json) into the run folder given as argv[1]."""
import json
import os
import sys

TABLE = "/home/smarton/fasth3/private/flash-cuts/FLASH-CUTS-1606.txt"
C_RUNG = "[632e733c6260](https://github.com/tenstorrent/tt-metal/commit/632e733c626087492d717b6d6af0542bfe0d98a1)"
C_DEC = "[ba296b215de6](https://github.com/tenstorrent/tt-metal/commit/ba296b215de653fbed0076d0a75e3e1915e176db)"

URGENT = (
    "urgent: the user's Flash perf order of message id 4406 (01:40 EST 12-09); a row of the ranked plan of task #1606, "
    "table " + TABLE + "\n"
)

CTX = """Context:
- user's words (verbatim, message id 4406): "urgent: is sol/sparse attention as good as flash? maybe you should refocus on flash to extract more perf. And you can pass everything without my word!"
- user's words (verbatim, message id 3970): 'did you match parshwa's timings on flash yet?'; (verbatim, message id 3131): 'Target for the 10 s clip: 8.0 s or less on the device.'
- The plan: task #1606; its table (ranked rows, the gap per shape, reconcile lines, buckets beside earlier A/Bs, sources) is """ + TABLE + """; its notes are tt-project/t1606/NOTES.md.
- Where Flash stands and the author's rows: /home/smarton/fasth3/private/flash/timings/GAP-after-landings.txt, ROWS-author.md and CONCLUSION-author.md (same folder).
- Flash on ltx-rt: models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py (6 dense forwards by default, the vendor's grids for 4, 6 and 8 forwards only). Read the current code with `git show origin/ltx-rt:<path>` or in your own worktree, never by moving the root's HEAD.
- Picture rule: /home/smarton/fasth3/private/flash/RULE.txt lines 1-7 and the background line 1.100 of RULE-port-add-1526.txt (same folder); compared clips under one encode (raw x264 veryfast crf 17 mbtree=0).
- Restrictions that bind: never 1200 (user msg 945); a device job is at most 600 s (give it a 570 s budget), preemptable, and never runs on a box that is actively serving; scoring only through tt-project/harness/bin/fasth3-score, never on blx04; no row waits on VBench scores (the scoring host is down, task #1610): judge on the picture rule's rows; no pull request; LTX work is stopped.
"""

BOX = """Box: the first lane of tt-project/harness/bin/fasth3-lanes.txt whose READY file exists (yyz2-d30u08, yyz2-c21u08, yyz2-d26u08; none was READY at 02:10 EST 12-09, tasks #1594 and #1597 set lanes up; f201 once task #1597 reports READY and while it is not actively serving), each job under `ttp lock <lane>`, with the job pattern of tt-project/t1588/job1588.sh: `ttp lock <lane> -- ssh -o BatchMode=yes <lane> <lane folder>/bin/job1588.sh flash <tag> <budget s, at most 570> <label> <plan> [<file under tasks/ with KEY=VALUE lines>]`. Plan tokens are comma-separated (tt-project/t1588/drive_flash1588.py: w = untimed warm-up, n243 = 10 s, n362 = 15 s, f4/f6 = forwards, e = first + last, a = first keyframe, t = text, s = seed); `T1588_TREE=tree-<12 hex>` picks a tree staged with stage1588.sh; exit 7 = send the job again. Driver model on the blx04 side: tt-project/t1573/lane1573.sh and lanego1573.sh. Lane seconds are never set beside blx04's rows: the base arm is rendered in the same job on the same box. blx04 last.
blx04 reason: only when no lane has READY at the task's start: one job of at most 570 s at a time for an urgent row of the user's Flash order (message id 4406); then tt-project/t1510/blx04-submit.sh is the template, FASTH3_BLX04_REASON is set and tt-project/harness/templates/device-lint.sh runs first.
Timing: tt-project/harness/bin/fasth3_ab.py (copy it beside your driver): arms as blocks, the first clip of each block untimed, set-up and decode apart from the per-forward time, the 1-minute host load and free memory beside each seconds row; a block whose timed clips saw a load over 16 is taken again.
"""


def lines(verdict_extra, gap_extra):
    return (
        "background: the arm against dense full-resolution steps on the same seeds on the background-stability measure, beside the speed; a cell that swims does not land\n"
        "verdict: written before any clip is opened, in /home/smarton/fasth3/private/flash/RULE-add-<this task>.txt with its .sha256, never rewritten: seeds 42, 43 and 44, the arm against the base arm's clip of the same seed, on lines 1-7 of RULE.txt and the background line 1.100; a miss on 2 of 3 seeds ends the arm. "
        + verdict_extra
        + " Report per arm and seed, beside the base arm, Flash's two known defects: the camera slide on seeds 42 and 43 (owner task #1608) and luma against the start picture (frame 0 on text clips) at frames 8 / 24 / 120 (base -2.5 / -4.0 / -5.7 grey, the model's own by the CPU row of task #1605; /home/smarton/fasth3/private/sol-vs-flash/TABLE.txt); an arm that makes either worse than its base on 2 of 3 seeds does not land."
        + "\n"
        "gap: clip time against the author's row of the cell and 8.0 s for the 10 s clip; each open cut with seconds per clip, measured or estimated; the gap left. "
        + gap_extra
        + "\n"
        "reconcile: forwards x seconds a forward + set-up + encodes + decode + rest = the clip, the residue named; `fasth3_ab.py table <results.jsonl> --reconcile <base arm> <arm> <the parts the arm changes> | tt-project/harness/bin/fasth3-reconcile`\n"
    )


LAND = """Landing: one cell per commit with its off value, on a branch from origin/ltx-rt, with CPU tests and an independent review, through `ttp push`; then `ttp note "landed: <sha> <what>"` and tt-project/harness/bin/fasth3-gap-row for the row. Notes and drivers stay in tt-project/t<N>/ in their own commits. A hand-off that reports an arm passing lands its default or names the default-on change as a follow-up.
"""

SPEC_A = (
    URGENT
    + """differs from #1591: Flash weights at 6 forwards on the vendor's grid, not HyperFlow 8-step or LightX2V.
Goal: say with measured rows whether one low-resolution first forward makes Flash faster while holding its picture, and land it as a default for each cell that holds. Cells, in this order: 10 s first + last (the stream cell), 10 s text, 15 s text; then 10 s and 15 s first keyframe if the first three hold. All 1344x768, 6 forwards.
Why: plan row 4. It is the largest cut that was never run on Flash: estimated -0.9 to -1.8 s a 10 s clip and -2.0 to -3.5 s a 15 s clip (one of six forwards at a quarter to 4/9 of the tokens, less the upscale and the stage's set-up). It would take 10 s text (14.34 s against the author's 13.54 s, 13.86 s under lighter load) and 15 s text (about 26.9 s against 24.58 s) under the author's rows.
"""
    + CTX
    + """- Earlier findings: the low-res stage was never run on Flash (task #1575, /home/smarton/fasth3/private/flash/timings/GAP-10s-first-last-vs-8s-1575.txt). On HyperFlow its defaults were removed under the background rule (tasks #998 and #1129). Tonight task #1591 measured low-res alone on HyperFlow 8-step at 0.96x / 0.84x flicker and -2.9 s a clip (tt-project/t1591/).
- Code: models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py: MINIMAX_H3_LOWRES_STEPS, MINIMAX_H3_LOWRES_SCALE (default 1/2), the upscaler key, the table LOWRES_DEFAULTS keyed (weights digest, latent frames, latent h, latent w, total forwards), and the stage function (about lines 4340-4375), which refuses with a logged reason when the steps leave no full-size forward, the scale misses the patch grid or the learned upscaler cannot share the low latent over the mesh. The Flash pipeline's `_lowres_weights()` returns the Flash digest. The keys are read per call.
Steps:
1. On paper first: read the stage and say whether it runs on Flash's grid (first interval 1.0 to 0.825217), which upscaler takes it, and how the first and last keyframes are anchored at low resolution. If the stage refuses on Flash, the logged reason is the finding; a small fix is in scope.
2. One device job per cell: blocks in one process, base (MINIMAX_H3_LOWRES_STEPS=0), then MINIMAX_H3_LOWRES_STEPS=1 at scale 1/2, then at 2/3; each block a warm-up clip and seeds 44, 42, 43 (for the stream cell: `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43`). Your copy of the driver switches the keys between blocks. Count the AdaLN rows of the arms together with `fasth3_ab.py rows`; if a job does not fit 570 s, run the base with one arm per job.
3. Rows per arm and seed: seconds (call, forwards, set-up, decode apart) with host load, the picture rule's lines, the background measure, and a side-by-side page under /home/smarton/fasth3/private/flash-cuts/.
4. Land each cell that holds as one LOWRES_DEFAULTS row on the Flash digest, one commit per cell; off value MINIMAX_H3_LOWRES_STEPS=0.
"""
    + BOX
    + lines(
        "An arm lands only with at least 0.3 s saved a clip in its cell.",
        "Expected after this row: 10 s text about 12.5-13.4 s against 13.54 s, 15 s text about 23.4-24.9 s against 24.58 s, 10 s first + last about 13.4-14.3 s against 8.0 s.",
    )
    + "ab-check: no earlier A/B of this stage on Flash is on record; set your seconds beside task #1591's HyperFlow row (-2.9 s at 8 steps) and explain the difference by tokens and forwards.\n"
    + LAND
)

SPEC_B = (
    URGENT
    + """differs from #1465: today's head (block-table floor, speed defaults, the new decoder default), one encode for every compared clip, the 6-forward base in the same job, and the low-resolution arms.
This is follow-up 16440 (spike S2 of task #1575), folded into the plan of task #1606 by the coordinator at 02:03 EST 12-09.
Goal: measured rows for Flash 10 s first + last 1344x768 at the card's 4-forward grid on today's head: (1) 4 dense forwards, (2) 4 forwards with the first at low resolution, (3) 4 forwards with the first two at low resolution, each against 6 dense forwards from the same noise. The outcome is a stream option with its seconds and its picture rows, not a default: FLASH_DEFAULT_FORWARDS stays 6.
Why: plan rows 2 and 3. Four forwards is the card's own speed mode ("4 for speed, 6 balanced, 8 for quality"). Estimated: 4 dense forwards about 10.7 s a clip (-4.45 s; -4.9 s was measured on the older base, task #1465); with one low-res forward 8.9-9.8 s; with two 7.1-8.0 s. These are the only dense paths that reach the 8.0 s stream target on paper.
"""
    + CTX
    + """- Earlier findings: on the older base the 4-forward clips missed the pulse line (0.109 against 0.102), luma by 2.1-2.6 grey and the last frame (33.6 against 35.9 dB); against our 6-forward clips pulse was 0.109 against 0.040 and flicker 1.25-1.34x (task #1465; table row 2). Six dense forwards end at 12.0-13.5 s whatever else lands (task #1575, /home/smarton/fasth3/private/flash/timings/GAP-10s-first-last-vs-8s-1575.txt).
- Code: FLASH_SIGMA_GRIDS (4: 1.0, 0.681872, 0.205019, 0.036496, 0.0) and FLASH_DEFAULT_FORWARDS in pipeline_minimax_h3_flash.py; the plan token f4 asks for 4 forwards; confirm the request value serving would send for 4 forwards (num_inference_steps=5 on the head read for the plan). Low-res keys: MINIMAX_H3_LOWRES_STEPS and MINIMAX_H3_LOWRES_SCALE in pipeline_minimax_h3.py, read per call; a LOWRES_DEFAULTS row is keyed by the total forwards, so a row for 4 does not touch 6-forward clips.
- The sibling task for one low-res forward at 6 forwards (spec A of the plan) reads the same stage; neither waits on the other.
Steps:
1. Job 1 (about 105 s of clips): `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43,wex4s-n243-f4-e-s44,ex4s-n243-f4-e-s44,ex4s-n243-f4-e-s42,ex4s-n243-f4-e-s43` (54 + 36 = 90 AdaLN rows, under 128).
2. Job 2: the 4-forward dense block again as the base, then MINIMAX_H3_LOWRES_STEPS=1 and MINIMAX_H3_LOWRES_STEPS=2 at scale 1/2 as blocks in the same process (your copy of the driver switches the keys between blocks; count the rows with `fasth3_ab.py rows` first). If the stage refuses, the logged reason is the finding.
3. Rows per arm and seed: seconds (call, forwards, set-up, decode apart) with host load, each line of the picture rule against the 6-forward base and, for the low-res arms, against the dense 4-forward arm too, the background measure, and a side-by-side page under /home/smarton/fasth3/private/flash-cuts/.
4. Hand-off: per arm the seconds against 8.0 s and each line as pass or miss with the amount. If an arm is offered, send sulphur the request recipe with `ttp note --to sulphur` (the request value for 4 forwards, the low-res keys) as an option, not a default; the coordinator decides whether streams take it (the user: "you can pass everything without my word!"). A low-res arm that holds against the dense 4-forward arm lands as one LOWRES_DEFAULTS row for total forwards 4, off value MINIMAX_H3_LOWRES_STEPS=0.
"""
    + BOX
    + lines(
        "Two readings, both written before the clips are opened: against the 6-forward base (expected to miss lines 1, 2, 6 and 7 as on the older base: so no default changes), and, for the low-res arms, against the dense 4-forward arm (this one decides a LOWRES_DEFAULTS row for 4 forwards).",
        "Against 8.0 s: 4 dense forwards about 10.7 s e, with one low-res forward 8.9-9.8 s e, with two 7.1-8.0 s e; say what is left to 8.0 s per arm.",
    )
    + "ab-check: set the measured 4-forward saving beside task #1465's -4.9 s on the older base and explain any difference by the per-forward time of the two heads.\n"
    + LAND
)

SPEC_D = (
    URGENT
    + """differs from #914: Flash weights and today's decoder, not 10Eros or Mystic. differs from #1491: the to_qkv and feed-forward-up keys, not the attention (SDPA) matmul.
Goal: measured seconds and picture rows on Flash 10 s first + last 1344x768, 6 forwards, for three key arms that need no code: (O) H3_VAE_TILE_OVERLAP=32 in the video decode, (Q) MINIMAX_H3_QKV_MM_FIDELITY at low fidelity, (F) MINIMAX_H3_FF_UP_MM_FIDELITY at low fidelity; land the cell of each arm that holds.
Why: plan rows 11 and 12. Overlap 32 saved 0.17 s a clip on Mystic (task #914) and is unmeasured on Flash. Low fidelity on the to_qkv and feed-forward-up matmuls is estimated at -0.4 to -1.0 s a 10 s clip and was never run; expect a miss: low fidelity on the attention matmul missed on 3 of 3 seeds (task #1491) and the feed-forward adds about twice the attention's error (task #1577). A measured miss closes the row.
"""
    + CTX
    + """- Code: models/tt_dit/pipelines/minimax_h3/policy.py: VAE_TILE_OVERLAP_ENV = "H3_VAE_TILE_OVERLAP", the table VAE_TILE_OVERLAP_32 and vae_tile_overlap(env, weights, keyframe_anchors, num_latent_frames, width, height, forwards); read the table's key shape there. The overlap key is read per call. The two fidelity keys are process-wide and read when the pipeline is built (their off value in serving's old key list is hifi4; read the accepted low-fidelity spelling in the code).
- The first + last decode keeps the earlier decoder fidelity; tonight's HiFi4 decoder default (commit ba296b215de653fbed0076d0a75e3e1915e176db) covers the other tasks. Task #1592 owns the decoder's attention-only fidelity: do not touch H3_VAE_DECODER_MM_FIDELITY here.
Steps:
1. Job 1: one process, a base block (overlap 64) and a block with H3_VAE_TILE_OVERLAP=32, each a warm-up clip and seeds 44, 42, 43 (`wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43`); report the decode's device time and its joining apart and drop the first two decodes of the process.
2. Jobs 2 and 3: one job script with two processes, base and arm Q (then base and arm F), same plan; if two loads and eight clips do not fit 570 s, the job takes the warm-up and seeds 44 and 42 of both arms and a second job of the same form takes seed 43. Run Q and F together only after each passed alone.
3. Rows per arm and seed: seconds (call, forwards, set-up, decode apart) with host load, the picture rule's lines, the background measure.
4. Land: arm O as one VAE_TILE_OVERLAP_32 row for the Flash digest's 10 s first + last cell, off value H3_VAE_TILE_OVERLAP=64; arm Q or F as a default change for Flash only with the hifi4 off value. One commit per cell.
"""
    + BOX
    + lines(
        "Arm O lands only with at least 0.1 s saved a clip, arms Q and F only with at least 0.3 s.",
        "Expected: arm O about -0.17 s, arms Q and F -0.4 to -1.0 s if they held; none of them reaches the author's row or 8.0 s alone.",
    )
    + "ab-check: set arm O beside task #914's -0.17 s on Mystic, and arms Q and F beside task #1491's attention-matmul arm (seconds and flicker), and explain any gap.\n"
    + LAND
)

SPEC_E = (
    URGENT
    + """differs from #1511: rebuild from origin/ltx-rt with a layout that fits L1 and the review's seven findings (review task #1564).
This is follow-up 16366, a row of the plan of task #1606.
Goal: the lazy rescale of the dense ring attention kernel in a layout that fits the chip's L1 memory, proven on paper first, then built, checked byte-for-byte with its switch off, and measured on Flash 15 s first + last and 10 s first + last; land it if it holds the picture and saves at least 0.25 s a 15 s clip.
Why: plan row 10. The first lazy build saved 0.12 s a 10 s clip and 0.44 s a 15 s clip (task #1511) but missed the picture in bf16 (flicker 2.0x / 2.9x). The Float32 kernel matches on replay (job 275) and in the unit test (job 291), and with the switch off it is byte-equal (job 279 against 209), but its static buffers end at 1,550,400 B where an L1 buffer starts at 1,494,016 B: 56,384 B over (job 285).
"""
    + CTX
    + """- Code and records: branch of task #1511 (find it with `git branch -a --contains 45006ebb8720`; kernel commit 30b8fc80a370, head 45006ebb8720), tt-project/t1511/, the review of task #1564 (`ttp task FastH3 show 1564`).
- This is kernel work under the exception of message id 3970 (match the author's Flash timings). Tree builds go through tt-project/harness/bin/fasth3-build.
Steps:
1. On paper, no device job: list the kernel's static buffers with their sizes and the L1 map of the program, and write the layout that frees at least 56,384 B (a smaller chunk, a shared buffer, a narrower accumulator, or another placement), with the cost of each choice in ms a forward. If no layout fits, hand off with that table and stop.
1b. On paper too: the K-wait relay of the same kernel (plan row 14; /home/smarton/fasth3/private/flash/timings/GAP-after-landings.txt section 3 row 5: -0.1 to -0.2 s a clip, up to -0.3 s at 15 s, estimated, 2+ days). Size it in ms a forward beside the rescale; build it, as a second switch in a commit of its own, only if rescale and relay together pass 0.3 s a 10 s clip.
2. Rebuild from origin/ltx-rt with that layout and the seven review findings; CPU and unit tests; with the switch off the output is byte-equal to today's.
3. Device: one job per cell, both arms (switch off, switch on) in one job, 15 s first + last first (`wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44,ex4s-n362-f6-e-s42,ex4s-n362-f6-e-s43` per arm), then 10 s first + last.
4. Land as one switch with its off value, default on per cell that holds.
"""
    + BOX
    + lines(
        "Stop and close the row when the arm saves under 0.25 s a 15 s clip or misses a picture line on 2 of 3 seeds.",
        "Expected: -0.44 s a 15 s clip and -0.12 s a 10 s clip (measured on the first build); 15 s first + last would go from 28.5-28.8 s to about 28.1-28.4 s against the author's 27.77 s.",
    )
    + "ab-check: each bucket beside the earlier A/B of the same stage (task, saving per step); profiler overhead a bucket; a gap is reconciled or named. The open pair: the profile's rescale bucket is 114.7 ms a forward at 10 s and 249.1 ms at 15 s, the first lazy build saved 25 and 80 ms a forward (task #1511); check it with `tt-project/harness/bin/fasth3-reconcile bucket` and say which number is wrong and why.\n"
    + LAND
)

SPEC_F = (
    URGENT
    + """needs symbol: FLOOR_RUNG_SDPA_EXTRA_CORES and the flag MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES of task #1561 (land head dda3df31bb44, models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py or where that commit puts them; find the file with `git show --stat`), on origin/ltx-rt.
differs from #1561: the 15 s text rung (109568 tokens, 13696 rows a device) and the 15 s first-keyframe rung (111616 tokens, 13952 rows a device), not 15 s first + last (14208 rows).
Goal: give the attention kernel's idle worker cores work at the two other 15 s Flash rungs, as task #1561 did at 14208 rows with `{14208: (256, 512, 2)}`, and land one table row per rung that saves at least 0.3 s a clip.
Why: plan row 6. At 15 s first + last the idle SDPA cores cost 339.6 ms a forward; tasks #1510 and #1540 won back 196.6 ms and task #1561 measured a further 0.74-0.84 s a clip. 15 s text is at about 26.9 s against the author's 24.58 s and 15 s first keyframe at 29.0-29.3 s against 25.17 s. Estimate: up to 0.8 s a clip each; the two rungs are not profiled.
"""
    + CTX
    + """- Task #1561's comment: "At 14208 rows Q 256 has 784 chunks = 7 x 112, so with two more cores each of 112 takes 7 chunks". Unchecked arithmetic of the plan, on the same counting: 13696 rows at Q 256 gives 756 chunks and at Q 192 1008 = 9 x 112; 13952 rows at Q 256 gives 770 = 7 x 110, which may already split evenly, so the first-keyframe rung may gain nothing.
- Task #1573 owns the 15 s first-keyframe rung choice (arms with rung 111360 and 111872 still to run). Take the rung that is on ltx-rt when you start; do not wait for it.
- Rungs: FLASH_TEXT_RUNGS and FLASH_TABLE_FLOOR_RUNGS in pipeline_minimax_h3_flash.py; the text rung landed as commit 632e733c626087492d717b6d6af0542bfe0d98a1.
Steps:
1. On paper: per rung the rows a device, the chunk count for the Q and K chunk in use, the cores of the grid, and the (Q chunk, K chunk, extra cores) that splits the chunks evenly. A rung that already splits evenly is closed with that line.
2. One device job per rung, both arms (flag off, flag on with the new row) in one job; say whether the flag is read per call or when the pipeline is built (then two processes in one job script). Plan per arm for text: `wex4s-n362-f6-t-s44,ex4s-n362-f6-t-s44,ex4s-n362-f6-t-s42,ex4s-n362-f6-t-s43`; first keyframe: the same with `-a-`.
3. The output with the flag on must be byte-equal to the flag off, as checked in task #1561; then the picture rule holds by identity and the row is seconds only.
4. Land one FLOOR_RUNG_SDPA_EXTRA_CORES row per commit; off value: the flag set to 0.
"""
    + BOX
    + lines(
        "If the bytes are equal on and off the picture lines hold by identity; if they differ, the full rule applies. A rung lands only with at least 0.3 s saved a clip.",
        "Expected: 15 s text about 26.9 to about 26.1 s against 24.58 s; 15 s first keyframe 29.0-29.3 to about 28.3 s against 25.17 s (task #1573's rows come on top).",
    )
    + "ab-check: each bucket beside the earlier A/B of the same stage (task, saving per step); profiler overhead a bucket; a gap is reconciled or named. Idle SDPA cores at 15 s first + last: 339.6 ms a forward in the profile against 196.6 ms saved (tasks #1510 + #1540), 143 ms left; set your saving per forward beside task #1561's.\n"
    + LAND
)

SPEC_G = (
    URGENT
    + """differs from #1554: that task told sulphur the keys stay dropped; this one reads whether they are, and gives the cost of each key that is still sent.
"""
    + CTX
    + """- Plan row 1. After task #1509 sulphur was told to send eight speed-defaults-off keys on HyperFlow Flash text requests; task #1554 found the defaults do not make the background swim and told sulphur to drop them (note 492163c2585f9f74 and tt-project/t1554/sulphur-note-2.txt, which lists the keys). The plan's question to sulphur (note f16c88bfd549e1d1: are any of the eight still sent today, on which boxes) had no answer on record at 02:35 EST 12-09.
- The keys: MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_DECODER_MM_FIDELITY=hifi4 MINIMAX_H3_PROMPT_REUSE=0.
- Cost on record: the eight together 21.5-21.7 s against 14.1-14.3 s on a 10 s text clip (task #1525, measured): 7.5 s a clip. No record splits it by key. H3_VAE_DECODER_MM_FIDELITY=hifi4 is free on text and first-keyframe clips since the default of ba296b215de6.
Steps:
1. Read sulphur's answer (`ttp task FastH3 list --all`, the notes records, tt-project/t1554/). No answer: send one re-ask with `ttp note --to sulphur` (question first, under 4,000 characters, ending `[Authored by AI]`) and go on; never wait on it.
2. If the answer says no box sends any of the eight: write that in the table (section 9.1 of the plan's table) and close; no device job.
3. Else, or with no answer: time each key alone on Flash 10 s text (n243, 6 forwards, seed 44, today's origin/ltx-rt): the base and the per-request keys as arms of one process, one warm clip and two timed clips an arm, arms as blocks; a key read at load time gets a job of its own with the base arm in it. Each job at most 600 s; split the arms over jobs so each fits. Timing only: no picture arm (task #1554 judged the picture).
4. Send sulphur the table by key (seconds a clip each, the sum against 7.5 s) with the keys to drop first, and add it to the plan's table.
"""
    + BOX
    + lines(
        "This task opens no clip for a picture verdict; it writes the rule file with the one line 'timing only'.",
        "Expected: the eight sum to about 7.5 s a 10 s text clip; served Flash text goes from 21.6 s to 14.3 s once every key is dropped.",
    )
    + "Landing: no code. The result is the note to sulphur and the table by key; hand off with `no_push`.\n"
)


MESSAGE = (
    "Flash speed from here (a plan; no device job run). Full table: " + TABLE + "\n\n"
    "Where Flash stands (6 dense forwards, blx04, seconds a clip against Parshwa's table):\n"
    "- 5 s, all three shapes: matched.\n"
    "- 10 s: text 14.34 against 13.54 after tonight's rung [6922546cce57](https://github.com/tenstorrent/tt-metal/commit/6922546cce577d660645746e0c2615bc3dc90017) (13.86 when the box is less loaded); first keyframe about 15.4 against 14.20; first + last 15.2 against 15.22 (matched).\n"
    "- 15 s: text about 26.9 against 24.58 (after tonight's rung " + C_RUNG + "); first keyframe 29.0-29.3 against 25.17; "
    "first + last 28.5-28.8 against 27.77 (27.7-27.8 once task #1561 lands).\n"
    "- Tonight's HiFi4 decoder default (" + C_DEC + ") costs text and first-keyframe clips 0.4 s at 10 s and about 0.6 s at 15 s; that is inside these numbers.\n"
    "- Against 8.0 s: every 10 s clip is at 14.3-15.5 s.\n"
    "- Sparse attention on Flash itself is closed: Sol-Attn saved 2.5 s and flickered on 3 of 3 seeds (task #1581). Task #1605 owns the HyperFlow-against-Flash table.\n\n"
    "Ranked cuts (m measured, e estimated):\n"
    "1. Serving drops the eight speed-off keys on Flash text requests: 7.5 s m on a served 10 s text clip for the eight together (21.6 against 14.2 s); no record splits it by key. Not confirmed dropped: we told sulphur twice to drop them, and my question to sulphur has no answer yet. No code; a task reads the answer and times each key alone if any stays.\n"
    "2. The card's 4-forward grid (\"4 for speed\"; follow-up 16440): -4.5 s e, 10 s first + last to about 10.7 s; with one or two low-resolution first forwards 8.9-9.8 / 7.1-8.0 s e, the only dense path to 8.0 s on paper. Risk medium to high: on the older base 4 forwards missed pulse, luma by 2.1-2.6 grey and the last frame. Two 5-minute jobs. Go, as a stream option, not a default.\n"
    "3. One low-resolution first forward at 6 forwards: -0.9 to -1.8 s e at 10 s, -2.0 to -3.5 s e at 15 s. Never run on Flash; on HyperFlow 8-step tonight it held flicker and saved 2.9 s (task #1591). Risk medium (background). It would put 10 s and 15 s text under Parshwa's rows. Go.\n"
    "4. Extra attention worker cores: 15 s first + last -0.74 to -0.84 s m (task #1561, landing); the same at the 15 s text and first-keyframe rungs, up to -0.8 s e each, risk low: a new task once task #1561 lands.\n"
    "5. 15 s first keyframe, the port's 1.46 s in the forwards: task #1573.\n"
    "6. HiFi4 decoder on attention only, wins back up to 0.4 s (10 s) / 0.6 s e (15 s): task #1592.\n"
    "7. 10 s text rung 73728: landed tonight ([6922546cce57](https://github.com/tenstorrent/tt-metal/commit/6922546cce577d660645746e0c2615bc3dc90017)), -0.39 s m; it passed its spread arm and VBench (task #1574). The first-keyframe rung 75776 is left out: 0.09 s m, and its seed 43 cuts to a close-up.\n"
    "8. Lazy rescale in a layout that fits chip memory (follow-up 16366): -0.12 s m at 10 s, -0.44 s m at 15 s. The first build missed the picture and the fix is 56 KB over. Paper first. Go. The K-wait relay (-0.1 to -0.2 s e, 2+ days of kernel work) is sized in the same task and built only if the two together pass 0.3 s at 10 s.\n"
    "9. Decode overlap 32, and LoFi on the QKV and feed-forward matmuls, 10 s first + last: -0.17 s (m on Mystic) and -0.4 to -1.0 s e. Risk medium / high. No code. Go as a spike.\n"
    "10. 4 forwards with VSA 0.9 (follow-up 16439): 7.6 s e, under 8.0 s on paper. No-go: each half missed the picture alone on 3 seeds, VSA is not the vendor's on these weights, and sparse attention brought 2.4-3.4x flicker tonight. The one job, if wanted anyway: about 3 minutes on blx04.\n\n"
    "Flash's two known picture defects: the camera slide on seeds 42 and 43 (task #1608 tests the cause) and the darkening after the start picture (2.5 / 4.0 / 5.7 grey at frames 8 / 24 / 120). The darkening is the model's own: the authors' code on CPU darkens 2.6 / 3.7 / 4.6 grey and the device no more (task #1605), so it gets no task. Rows 2, 3 and 10 (4 forwards, low-res first forward) can touch both, row 9's LoFi arm too; row 4 (byte-equal) and the decode rows touch neither; a rung can change the layout, not the brightness; the rescale sits where task #1608 tests the slide. Every new task reports both beside its base.\n"
    "gap: after every open cut, 10 s text ends at about 13.8 (+0.3), 10 s first keyframe 14.7 (+0.5), 15 s text 24.9 (+0.3), 15 s first keyframe 25.7 (+0.5); what is left is the box (160 W limit; his own code runs 8-11 % over his table on a quiet box). Row 3 would take each under his row. Against 8.0 s: 6 dense forwards end at 12.0-13.5 s, 4 forwards at 10.7 s; only row 2's low-res arms and row 10 reach 8 s, neither with the picture proven. Beyond the list: LoFi on the first forwards only, the paused Sol-H3-VAE decoder (-0.9 s e), 190 W (refused), more chips (NVIDIA: 8.8 s on 4 GB200, 4.7 s on 8, with Sol-Attn).\n"
    "reconcile: 10 s first + last: 6 x 2.225 + set-up 0.11 + encodes 0.19 + audio 0.06 + video decode 1.31 + rest 0.11 = 15.13 s, residue 0.00. The other shapes' sums are in section 4 of the table.\n"
    "sources: the Flash card and repo (schedule.py, cli.py) and NVIDIA's SOL-H3 HyperFlow-Flash page with VALIDATION.md, read tonight; no paper is linked.\n"
    "model card: 4 / 6 (default) / 8 steps, no CFG, 1344x768, 24 fps, dense attention, stock VAE. We run the same at 6; 4 is row 2; the low-res and decode rows are ours, not the card's; the card's INT8 weights have no path on our device.\n"
    "conclusion: six tasks are queued; row 1's reads sulphur's answer first. Rows 2, 3 and 9 start on the first lane that is ready (none of the three yyz2 lanes was ready at 02:10 EST; blx04 last), row 8 starts on paper, row 4's new part starts when task #1561 lands. "
    "Left out: VSA and Sol on Flash, LoFi attention on every forward, row-parallel to_out (all missed the picture), 190 W (refused), the Sol-H3-VAE decoder (paused), 3 / 5 / 7 forwards (the vendor's code refuses them)."
)

SUMMARY = (
    "Plan written from records, code and the model's sources; no device job run. Table: " + TABLE + " (13 rows; five follow-up specs; follow-up 16440 is a go as a stream option, follow-up 16439 a no-go). "
    "sources: the Flash card https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash, its repo https://github.com/Video-Rebirth/hyperflow-h3-flash (README, schedule.py, cli.py) and NVIDIA's SOL-H3 page https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3/HyperFlow-Flash (README, VALIDATION.md), read 2026-12-09 about 02:00 EST; no paper is linked. "
    "model card: 4 / 6 (default) / 8 forwards on fixed grids, no CFG, 1344x768 at 24 fps, dense attention, stock VAE: we run it at 6; 4 forwards is row 2; the low-res, rung and decode rows are ours and not the card's. "
    "gap: against Parshwa's rows 10 s text is at 14.34 s against 13.54 (13.86 under lighter load), 10 s first keyframe about 15.4 against 14.20, 15 s text about 26.9 against 24.58, 15 s first keyframe 29.0-29.3 against 25.17, the first + last cells matched or within 1 s; after every open cut +0.3 to +0.5 s is left per cell (the box), and one low-res first forward would close it; against 8.0 s 6 dense forwards end at 12.0-13.5 s, 4 forwards at 10.7 s e, 4 forwards with low-res first forwards at 7.1-9.8 s e, picture unproven. "
    "reconcile: 10 s first + last 6 x 2.2248 + set-up 0.113 + text 0.021 + picture encode 0.164 + audio 0.059 + video decode 1.311 + rest 0.110 = 15.127 s, residue 0.000 (job 135 of task #1510); the other five shapes in section 4 of the table. "
    "conclusion: ten ranked rows are in the chat message; four tasks start tonight on the first READY lane or on paper (none of the three yyz2 lanes was READY at 02:10 EST, blx04 last), the extra-cores task waits on task #1561; left out are VSA and Sol on Flash, LoFi attention on every forward, row-parallel to_out, 190 W, the Sol-H3-VAE decoder and 3 / 5 / 7 forwards, each with its reason in section 6 of the table. "
    "no_push: a plan and notes only"
)

FINDINGS = [
    {"fact": "Flash darkens after the start picture (2.5 / 4.0 / 5.7 grey at frames 8 / 24 / 120) because the model does: the authors' code on CPU darkens 2.6 / 3.7 / 4.6 grey at frames 8 / 24 / 96 and the device clip no more. No owner task is needed; the camera slide on seeds 42 and 43 is with task #1608.", "source": "/home/smarton/fasth3/private/sol-vs-flash/TABLE.txt lines 85-95 (task #1605, 02:33 EST 12-09)"},
    {"fact": "Whether serving still sends the eight speed-off keys on Flash text requests is not confirmed: two notes told sulphur to drop them, no answer is on record, the plan's question f16c88bfd549e1d1 was in the outbox at 02:35 EST. The eight together cost 7.5 s a 10 s text clip (task #1525); no record splits it by key.", "source": "/home/smarton/fasth3/private/flash/timings/GAP-after-landings.txt lines 100-106; tt-project/t1554/sulphur-note-2.txt; tt-project/state/notes-outbox.jsonl"},
    {"fact": "Flash at the tip of ltx-rt against the author's table (6 dense forwards, blx04): 5 s cells matched; 10 s text 14.34 s against 13.54 after rung 73728 (6922546cce57; 13.86 s under lighter load); 10 s first keyframe about 15.4 s (estimated) against 14.20; 10 s first + last 15.16-15.23 s against 15.22; 15 s text about 26.9 s (estimated) against 24.58; 15 s first keyframe 29.26 s (measured at host load 58-60) against 25.17; 15 s first + last 28.54-28.83 s against 27.77.",
     "source": "/home/smarton/fasth3/private/flash/timings/GAP-after-landings.txt; tasks #1574, #1573, #1561; " + TABLE + " section 1"},
    {"fact": "Four forwards is the card's own speed mode with a fixed grid; on the older base it saved 4.9 s a 10 s clip and missed pulse (0.109 against 0.102), luma by 2.1-2.6 grey and the last frame (33.6 against 35.9 dB). It was not rerun on today's head.",
     "source": "https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash; task #1465"},
    {"fact": "The low-resolution first-forward stage has never been run on Flash; the keys are read per call and a default is one LOWRES_DEFAULTS row keyed by weights digest, latent shape and total forwards. On HyperFlow 8-step it held flicker (0.96x / 0.84x) and saved 2.9 s tonight.",
     "source": "origin/ltx-rt models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py; tasks #1575, #1591"},
    {"fact": "With 6 dense forwards the 10 s first + last clip ends at 12.0-13.5 s after every known cut; 8.0 s needs fewer forwards plus low-res or sparse attention, and no such arm has held the picture so far.",
     "source": "/home/smarton/fasth3/private/flash/timings/GAP-10s-first-last-vs-8s-1575.txt (task #1575)"},
    {"fact": "Sparse attention and low-fidelity attention matmuls on Flash missed the picture: VSA 0.9 and Sol-Attn on 3 of 3 seeds (Sol saved 2.5 s), LoFi on the SDPA matmul on 3 of 3 seeds.",
     "source": "tasks #1474, #1581, #1491"},
    {"fact": "The author's own code runs 8-11 % over his table on the quiet box yyz2-d35u08, ours 4-9 %; his box, clock and host load are not known, so +0.3 to +0.5 s a cell is treated as the box's.",
     "source": "task #1486; /home/smarton/fasth3/private/flash/timings/CONCLUSION-author.md"},
    {"fact": "Lazy rescale: the Float32 kernel matches on replay and in the unit test but its static buffers end 56,384 B past the start of an L1 buffer (1,550,400 against 1,494,016 B); the first build saved 0.12 s at 10 s and 0.44 s at 15 s.",
     "source": "task #1511 (jobs 275, 279, 285, 291), review task #1564, branch head 45006ebb8720"},
    {"fact": "Idle SDPA worker cores cost 339.6 ms a forward at 15 s first + last; 196.6 ms were won back, task #1561 measured a further 0.74-0.84 s a clip with two extra cores at 14208 rows; the 15 s text (13696 rows) and first-keyframe (13952 rows) rungs have no such row.",
     "source": "tasks #1510, #1540, #1561 (land head dda3df31bb44)"},
    {"fact": "Serving's eight speed-off keys cost a served 10 s Flash text clip about 7.5 s (21.5-21.7 s against 14.1-14.3 s); note f16c88bfd549e1d1 to sulphur (queued 12-09) asks whether every box dropped them.",
     "source": "tt-project/t1554/sulphur-note-2.txt; tasks #1509, #1554"},
    {"fact": "No lane of tt-project/harness/bin/fasth3-lanes.txt had its READY file at about 02:10 EST 12-09 (yyz2-d30u08, yyz2-c21u08, yyz2-d26u08); until one has, the new device rows fall to blx04, one job at a time.",
     "source": "tt-project/harness/bin/fasth3-lanes.txt; tasks #1594, #1597"},
    {"fact": "Follow-up 16439 (4 forwards with VSA 0.9, about 7.6 s estimated) is a no-go in the plan: each half missed the picture alone and VSA is not the vendor's on these weights; follow-up 16440 (the card's 4-forward grid on today's head) is a go as a stream option and became a follow-up of this plan.",
     "source": TABLE + " rows 2 and 13; coordinator update of 02:03 EST 12-09"},
]

FOLLOWUPS = [
    {"title": "Flash: one low-resolution first forward at 6 forwards (10 s first + last, 10 s text, 15 s text): seconds and picture rows, then a default per cell that holds",
     "spec": SPEC_A, "depends_on": []},
    {"title": "Flash 10 s first + last at the card's 4-forward grid on today's head: dense and with one or two low-resolution first forwards, against 8.0 s (follow-up 16440)",
     "spec": SPEC_B, "depends_on": []},
    {"title": "Flash 10 s first + last: decode tile overlap 32, and LoFi on the to_qkv and feed-forward-up matmuls: no-code key arms, seconds and picture rows",
     "spec": SPEC_D, "depends_on": []},
    {"title": "Flash lazy rescale in a layout that fits L1, on paper first, then built and measured (follow-up 16366)",
     "spec": SPEC_E, "depends_on": []},
    {"title": "Flash 15 s text and 15 s first keyframe: the extra SDPA worker cores of task 1561 at 13696 and 13952 rows a device",
     "spec": SPEC_F, "depends_on": [1561]},
    {"title": "Flash text in serving: are the eight speed-off keys still sent (sulphur's answer), and the seconds each key costs alone",
     "spec": SPEC_G, "depends_on": []},
]

RESULT = {
    "status": "done",
    "summary": SUMMARY,
    "message": MESSAGE,
    "findings": FINDINGS,
    "followups": FOLLOWUPS,
    "gate": {
        "depends_on": [],
        "start_when": "",
        "why": "urgent goal of message id 4406: every follow-up starts at once; only the extra-cores task waits, on task #1561's landing, for the symbol it needs",
    },
    "enable_plugins": [],
    "no_push": "a plan and notes only",
    "outcome": "kept",
    "artifacts": [TABLE, "tt-project/t1606/NOTES.md", "tt-project/t1606/mk_result.py"],
    "metrics": {"ranked_rows": 14, "followups": 6, "device_jobs": 0},
    "context_gaps": [
        "The exact title and text of follow-ups 16366, 16439 and 16440 were not in the spec; the plan worked from the coordinator's update and memory lines.",
        "Which lane boxes would be READY tonight: none was at 02:10 EST, so the specs name the lanes file and blx04 last.",
    ],
}

if __name__ == "__main__":
    run_dir = sys.argv[1]
    out = os.path.join(run_dir, "result.json")
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(RESULT, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, out)
    print("message chars", len(MESSAGE), "summary chars", len(SUMMARY))
    for fu in FOLLOWUPS:
        print(len(fu["spec"]), fu["title"][:70])
