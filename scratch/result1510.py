#!/usr/bin/env python3
"""Writes task 1510's hand-off (run 5670). Usage: result1510.py <result.json> <head10 line> <vbench line> <checks line>"""
import json, os, sys, tempfile

out, head10, vbench, checks = sys.argv[1:5]
PROBE = "bash /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1510/tt-project/t1510/probe1510.sh"

message = f"""Flash timings, the attention Q-deal part (task #1510): one cell is 0.26-0.34 s closer to the author's table, the others cannot gain from the deal. Nothing is on ltx-rt yet: the change waits for task #1488's 15 s floor rung.

Measured on blx04 (Flash dense, first + last, 1344x768, 6 forwards, seeds 44/42/43 from the same start noise, warm clip dropped, means of 3 clips; times EST 12-08):

| length | Q, K chunk | job | time | s a forward | denoise s | clip s | clip bytes |
|---|---|---|---|---|---|---|---|
| 10 s | 256, 512 (today) | 135 | 10:01 | 2.223 | 13.45 | 15.23 | base |
| 10 s | 96, 512 | 139 | 10:11 | 2.921 | 17.63 | 19.41 | differ |
| 15 s | 256, 512 (today) | 142 | 10:18 | 4.416 | 26.62 | 29.09 | base |
| 15 s | 256, 512 again | 151 | 10:47 | 4.422 | 26.65 | 29.10 | equal to job 142 |
| 15 s | 192, 512 | 145 | 10:30 | 4.359 | 26.26 | 28.83 | differ |
| 15 s | 320, 384 | 154 | 10:56 | 4.373 | 26.33 | 28.81 | differ |
| 15 s | 192, 512 from the code | 157 | 11:11 | 4.371 | 26.32 | 28.76 | equal to job 145 |

What it says:
- Only the 15 s first + last cell deals Q unevenly: its busiest core gets 64 tile rows against 56.5 for an even deal. The 10 s cells (40 against 38.2-38.7) and the 15 s text and first-keyframe cells (56 against 55.5) are already within 5% of even, so no chunk size gains there. Smaller chunks cost more than they give: Q 96 at 10 s is 4.2 s a clip slower.
- 15 s first + last with Q 192: 0.29-0.35 s less denoise, 0.26-0.34 s less a clip (29.09 s to 28.83 and 28.76 s; author 27.77 s; about 1.0 s left).
- Q 192 moves the chunk edges, so the clip's bytes change. Judged by the rule written before the clips were opened (seeds 44/42/43): every picture line holds, the background row holds, and by eye there is no new artifact.
- Step 3 of the plan (an even split by tile rows that keeps the output bit-equal) cannot be built in the program factory alone: the Q chunk size is a compile-time constant of the kernels and the output bits depend on the chunk edges. It needs a kernel change, where the lazy-rescale task works now. Its upper bound, not measured: about 0.9 s a 15 s first + last clip and 0.26 s a 10 s clip.

gap: per cell, ours / author's. 10 s first + last 15.23 / 15.22 s: matched (7.2 s over the 8.0 s target for the 10 s clip). 15 s first + last 29.09, with this change 28.76-28.83 / 27.77 s: about 1.0 s left. Not measured here, from the table of 12-07: 10 s text 14.14 / 13.54 (0.60 s over), 15 s text 26.63 / 24.58 (2.05 s over), 15 s first keyframe 27.48 / 25.17 (2.31 s over); their Q deal is already even, so they need another cut. Open cuts: the kernel-level even split (estimate up to 0.9 s a 15 s first + last clip, 0.26 s a 10 s clip, not measured); the lazy rescale in the compute kernel (its own task).
ab-check: task #1501 put the idle attention cores at 339.6 ms a forward at 15 s and 45.5 ms at 10 s. This A/B saved 45-58 ms a forward at 15 s and 0 ms at 10 s. The two agree: Q 192 moves the busiest core only from 64 to 60 tile rows (even would be 56.5), a bound of about 181 ms; of that 45-58 ms arrive, the rest goes to the cost of more, smaller chunks (74 against 56 a head). No profiler ran in this task, so there is no profiler overhead bucket.
reconcile: 15 s, Q 192, job 145: first forward 4.447 s + 5 x 4.3585 s = 26.24 s against 26.26 s denoise (0.02 s over); clip 28.83 s = denoise 26.26 + decode 2.02 + 0.54 s of the rest (set-up, encode of the two pictures, export).
verdict: Q 192 against Q 256 at 15 s first + last, three-seed means (192 / 256): flicker text 0.167 / 0.167 and leaves 0.148 / 0.155; pulse 0.0303 / 0.0313; held frames 2.3 / 3.3; fur detail at frames 8, 24, 120: 2.07 / 1.97, 1.72 / 1.71, 2.13 / 2.19; thin lines 1.813 / 1.810; luma at frames 0, 8, 24, 120: 123.8 / 123.8, 120.6 / 120.6, 114.3 / 114.3, 112.2 / 111.5; last frame against the last picture 34.71 / 34.76 dB. All hold, no tolerated miss used. By eye (stills at frames 8, 24, 120, 240, 361 of all three seeds, 2x fur crops, difference stills): no new artifact; the two clips differ in the animals' pose, as two runs of slightly different arithmetic do. {vbench}
background: share of the background kept at the clip's end, three-seed mean: 0.7583 with Q 192 against 0.7587 with Q 256 (line: at most 0.01 lower). Holds; sign and leaves stay in place.
conclusion: an even Q deal gains 0.26-0.34 s a clip on Flash's 15 s first + last cell and nothing on the other cells. The clips of that cell are not byte-equal with it (pictures hold); every other cell and model keeps its bytes ({head10}). On ltx-rt: nothing yet.

State of the change: a table entry that gives Flash's 15 s first + last floor rung the pair (192, 512), with the off switch MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0. It is read only when Flash is loaded with MINIMAX_H3_DYNAMIC_LENGTH=0 (as in the timing jobs) and with the block-table floor on. Commits 1451d26c0d95, 8976856587c6, 30b6eb81cc64 and 205a293e535a on the task branch (not pushed, so no link), reviewed: pass. {checks} It is keyed on the 15 s floor rung of task #1488, which is not on ltx-rt yet (its estimate: about 13:12 EST); once it is, this task lands the change with a device job on the exact head and tells sulphur."""

summary = (
    "Chunk-size A/B of Flash dense first + last on blx04 (jobs 135, 139, 142, 145, 151, 154, 157): only the 15 s first + last cell "
    "deals Q unevenly to the 110 attention cores, and there the pair (192, 512) saves 0.29-0.35 s of denoise and 0.26-0.34 s a clip "
    "(29.09 s to 28.76-28.83 s, author 27.77 s); at 10 s no size gains (15.23 s against the author's 15.22 s; Q 96 is 4.2 s slower). "
    "The changed pair moves the clip's bytes; by the rule written before the clips every picture line and the background row hold on seeds 44/42/43, and by eye there is no new artifact. "
    "A bit-equal even split by tile rows is not buildable in the program factory alone (the Q chunk size is compile-time in the kernels), so cell split-change did not run. "
    "The change (table entry for Flash's 15 s floor rung, off switch MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0; commits 1451d26c0d95, 8976856587c6, 30b6eb81cc64, 205a293e535a) is reviewed (pass) and waits for task #1488's 15 s floor rung on origin/ltx-rt before it can land; nothing is on ltx-rt yet. "
    f"{head10} {checks} Code commits were made with SKIP=check-models-do-not-import-tests: that hook fails on models/tt_dit/tools/diffvae_bench.py:756, a file this task does not touch, the same on origin/ltx-rt."
)

result = {
    "status": "waiting",
    "summary": summary,
    "message": message,
    "waiting_for": "task #1488's 15 s Flash floor rung (113664 tokens) on origin/ltx-rt, which the table entry is keyed on; and the end of head-check chain1510c on the blx04 broker",
    "retry_after_s": 6600,
    "retry_when": PROBE,
    "wake_tier": "standard",
    "next_step": "read NOTES.md; land branch from origin/ltx-rt with the four code commits squashed into one; CPU tests; exact-head job with tt-project/t1510/chain1510c.sh; ttp checks --target origin/ltx-rt; ponytail on the land head; ttp push; note to sulphur; landed note; bin/fasth3-gap-row. If task 1488 ended without the 15 s floor: no landing, say so and name the floor-off A/B at 15040 rows.",
    "no_push": "the branch holds notes and drivers beside the code and is based on task 1488's unlanded head; the code lands later from a land branch off origin/ltx-rt through this task's own ttp push",
    "outcome": "kept",
    "cells": ["chunk-ab-10s", "chunk-ab-15s"],
    "cells_unrunnable": {
        "split-change": "a bit-equal even split by tile rows is not buildable in the program factory alone: Sq_chunk_t is a compile-time constant of the SDPA kernels and the output bits depend on the Q chunk edges; it needs a kernel change, the sibling lazy-rescale task's area",
    },
    "cells_pending": {
        "landing": "waits for task 1488's 15 s floor rung on origin/ltx-rt; this task's own wake lands it"
    },
    "self_check": "rows read from the job logs by scratch/read1510.py; byte checks by frame hashes (job 151 = job 142; job 157 = job 145); the quality rule's sha256 d728b764... was fixed before any changed-arm clip was opened; the 1501 bucket was set beside the A/B and the gap explained; nothing was pushed",
    "artifacts": [
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1510/NOTES.md",
        "/home/smarton/fasth3/data/t1510/RESULT2.txt",
        "/home/smarton/fasth3/data/t1510/RESULT3.txt",
        "/home/smarton/fasth3/tt-metal/tt-project/t1510/chain1510.results",
        "/home/smarton/fasth3/tt-metal/tt-project/t1510/chain1510b.results",
        "/home/smarton/fasth3/tt-metal/tt-project/t1510/chain1510c.results",
        "/home/smarton/fasth3/private/flash/RULE-add-1510.txt",
        "/home/smarton/fasth3/private/flash/timings/QUAL-flashq192_15-vs-flashq256_15-n362.txt",
        "/home/smarton/fasth3/data/t1510/post/flashq192_15-vs-flashq256_15/look1510/",
        "/home/smarton/fasth3/tt-metal/tt-project/state/runs/5670/bgkept1510.log",
        "/home/smarton/fasth3/tt-metal/tt-project/state/runs/5670/ponytail.json",
    ],
    "metrics": {
        "blx04_jobs": "135, 139, 142, 145, 151, 154, 157 (126 and 150 cancelled in the queue; head10 and served-base jobs of chain1510c in RESULT3.txt)",
        "clip_s_10s_first_last_q256": 15.228,
        "clip_s_10s_first_last_q96": 19.405,
        "clip_s_15s_first_last_q256": 29.088,
        "clip_s_15s_first_last_q192": 28.826,
        "clip_s_15s_first_last_q192_code_head": 28.756,
        "clip_s_15s_first_last_q320k384": 28.812,
        "forward_s_15s_q256": 4.4161,
        "forward_s_15s_q192": 4.3585,
        "denoise_s_15s_q256": 26.615,
        "denoise_s_15s_q192": 26.263,
        "gap_left_s_15s_first_last_vs_author": 1.0,
        "gap_left_s_10s_first_last_vs_author": 0.01,
        "code_commits": "1451d26c0d95, 8976856587c6, 30b6eb81cc64, 205a293e535a (branch ttp/t1510-flash-dense-attention-deal-q-evenly-to-t, not pushed)",
        "bgkept_end_on_off": "0.7583 / 0.7587",
    },
    "tried": [
        {
            "title": "Q 96 at 10 s first + last (job 139)",
            "outcome": "rejected",
            "result": "4.2 s a clip slower (19.41 against 15.23 s)",
        },
        {
            "title": "Q 96 at 15 s (job 150)",
            "outcome": "rejected",
            "result": "cancelled in the queue after the 10 s result",
        },
        {
            "title": "Q 192, K 512 at 15 s first + last (jobs 145, 157)",
            "outcome": "kept",
            "result": "0.26-0.34 s a clip, 0.29-0.35 s of denoise; pictures hold",
        },
        {
            "title": "Q 320, K 384 at 15 s first + last (job 154)",
            "outcome": "shelved",
            "result": "0.28 s a clip, 0.32 s of denoise: less denoise gain than Q 192",
        },
        {
            "title": "bit-equal even split by tile rows in the program factory",
            "outcome": "rejected",
            "result": "not buildable without a kernel change; estimate up to 0.9 s a 15 s first + last clip, not measured",
        },
    ],
    "context_gaps": [
        "whether serving loads Flash with MINIMAX_H3_DYNAMIC_LENGTH=0: with it on, the ring pair is fixed at construction and the table entry is not read",
    ],
    "followups": [
        {
            "title": "default-on: Flash 15 s first + last takes the SDPA pair (192, 512) (lands in task 1510's own wake; no new task unless 1510 does not resume)",
            "kind": "code",
            "spec": "Default-on change that passed its quality verdict in task 1510: cell Flash dense 15 s first + last (floor rung 14208 rows a device, 113664 tokens on a 4x8 mesh), setting FLOOR_RUNG_SDPA_CHUNKS = {14208: (192, 512)} in models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py, off switch MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0 (also off with MINIMAX_H3_AGMM_TABLE_FLOOR=0; read only with MINIMAX_H3_DYNAMIC_LENGTH=0). Task 1510 waits on task 1488's 15 s floor rung on origin/ltx-rt and lands it itself (probe tt-project/t1510/probe1510.sh). Start this as a task only if task 1510 is closed without that landing: branch ttp/t1510-flash-dense-attention-deal-q-evenly-to-t, code commits 1451d26c0d95, 8976856587c6, 30b6eb81cc64, 205a293e535a, steps in its NOTES.md.",
        },
        {
            "title": "Flash dense SDPA: even Q split by tile rows in the kernels, after the lazy-rescale task lands",
            "kind": "code",
            "spec": "Order o569, Flash timing (user msg 3970: 'did you match parshwa's timings on flash yet?'). Task 1510 found that chunk sizes cannot make the Q deal even: at 15 s first + last the busiest SDPA core takes 60 tile rows with Q 192 (64 with Q 256) against 56.5 for an even deal; at 10 s 40 against 38.2-38.7. A split by tile rows needs the ring joint SDPA kernels to take the Q chunk size at run time (Sq_chunk_t is compile-time today) and changes the output bits (chunk edges move), so it is judged by picture rows on seeds 44/42/43 with a rule written first. Estimated upper bound, not measured: about 158 ms a forward at 15 s first + last (0.9 s a clip), 45 ms at 10 s (0.26 s a clip). Start only after the sibling lazy-rescale kernel task has landed, on its head. ab-check: each bucket beside the earlier A/B of the same stage (task 1501: idle cores 45.5 / 339.6 ms a forward; task 1510: 45-58 ms a forward saved by Q 192 at 15 s); profiler overhead a bucket; a gap is reconciled or named. gap: clip time against the target (8.0 s for the 10 s clip) and the author's table per cell; each open cut with seconds per clip, measured or estimated; the gap left. Device jobs through the blx04 broker, at most 600 s each, never on a box serving users. No Eros, ErosMax or Mystic clip.",
        },
    ],
}
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out))
os.write(fd, json.dumps(result, indent=1).encode())
os.close(fd)
os.rename(tmp, out)
print("wrote", out, "message chars", len(message), "summary chars", len(summary))
