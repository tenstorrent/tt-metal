# Task 1968: low-res start rows (and start noise) on the host thread for text and reference requests

Base a4828ebf596f (task 1962). Code 0fde3bc76deb, tests 46d127a38cd9 (branch ttp/t1968-h3-low-res-start-rows-on-the-host-thread).

## Form table (draw 1 = start noise ~0.032 s, draw 2 = low-res rows ~0.066 s; "before" = a4828ebf596f)
| request form | before | where the shape / stage size is known | now |
|---|---|---|---|
| text (no pictures) | noise on thread, rows in line (`lowres` was False without keyframes) | `_lowres_stage` is host-only: stage known before the encode; no condition rows | both on the thread |
| first + last pictures (stream) | both on thread only when the request names the stage by env | same | unchanged |
| reference pictures, anchored (first/last) | both in line after the reference encode | shape (1, lh, lw) known before the prompt encode | both on thread, shape guard after the encode (mismatch -> in line) |
| voice only | both in line | no condition noise (shapes ()) | both on thread |
| voice + first + last (served) | both in line | as anchored pictures | both on thread |
| free picture / video reference | in line | shape only after `encode_references` | stays in line (cannot overlap the encode) |

Tests: `test_the_request_noise_is_drawn_on_the_host_while_the_prompt_is_encoded[text|voice+first+last]` fail on a4828ebf596f (`[False] == [True]`), pass on the head; full lowres file 196 passed; host-test set 785 passed, 3 skipped.
`ttp checks --tests <file>` gave "no verdict" (the project's pytest check is the fixed multi-file h3-host-tests.sh), so the narrowed run used `$TTP_RUN_DIR/narrow.sh` (project python_env, --noconftest, the two fasth3 plugins).

## Device kit (tt-project/t1968/, copy of task 1962's): drive1968.py (T1968_FORM text|voice), run1968.sh, chain1968.sh, blx04-submit.sh, env1968.yaml
Data: /home/smarton/fasth3/data/t1968 (job/, tree-head = a4828ebf596f's tree + head's two files). Arm `main` = tree before the cut:
text -> `_draw_request_noise_beside` called with no low-res stage; voice -> `h3_request_noise` executor runs in line. MINIMAX_H3_PROMPT_REUSE=0 so every clip encodes.
Blocks main/thread/thread/main, seeds 42-44, first clip of a block untimed (15 clips).

## Status (14:10 PST 12-16)
Ponytail lane (opus, fresh) on a4828ebf596f..46d127a38cd9: verdict pass, 4 notes, no block (double "is ignored" warning for text with LOWRES_SCALE and no LOWRES_STEPS; duplicated in-line draw call; no test of the shape-mismatch fallback). ponytail.json is written for the land head after the cherry-pick.
Chain `ttp detach t1968-chain` (log state/runs/7895/t1968-chain.log; rc file next to it) runs `bash data/t1968/job/chain1968.sh g1 text:1 voice:1`: waits at blx04-submit.sh (device-lint refuses while another FastH3 job (task 1965 or 1967) runs or waits there). Rows: data/t1968/out/<form>-1/rows.jsonl.
## Next
1. When the chain ends: pairs (group timed clips by (round, seed); sha and audio_sha equal across arms), mean wall_s per arm, 1-minute load; `fasth3_ab.py table rows.jsonl --reconcile main thread <parts>`; box hours `bin/fasth3-box-hours add blx04 1968 <s> <what>`.
2. Pass line >=0.05 s/clip and all pairs identical. Then land branch (cherry-pick 0fde3bc76deb, 46d127a38cd9 onto origin/ltx-rt), ponytail.json, ttp push --detach, landed note, sulphur FYI, fasth3-gap-row, ROWS note, ttp checks, result.json.

## Status (07:10 PST 12-16, run 7920)
Landed on ltx-rt: 02551066d492 (code e85f6193fbb8, tests 38047888c4d6, docstrings 02551066d492). Notes filed: landed, ROWS, sulphur FYI f4bce953e9c25b8c (served tree c43101b15110 lacks it). Gap row beyond-list +0.075 s, reference scope (gap left 6.94 s).
Rows (jobs 042 text, 047 voice+first+last; 6 timed clips an arm; pairs byte-identical 6/6 and 6/6):
- text: whole clip 7.83 -> 7.83 s (-0.006 s, noise); first step end 0.88 -> 0.83 s (0.059 s moved).
- voice: raw 8.97 -> 8.90 s; with the picture-encode reuse term removed 0.075 s (0.107 0.132 0.133 0.119 0.026 -0.070); first step end 0.054 s.
Box hours booked (241 s + 332 s).
## Left
Base proof of the new test: `ttp checks --tests ... --base` gives "no verdict"; detached `basetest.sh` in the run dir (git worktree of a4828ebf596f + head's test file, narrow.sh) waits at the occupancy gate on blx04 (sulphur's live stream). Put its command and failing result in self_check, remove the worktree `$TTP_RUN_DIR/basewt` (git worktree remove --force), then result.json with no_push (code reached ltx-rt through its own push; kit is notes/drivers).

## Base proof (07:15 PST 12-16, run 7925)
Detached run state/runs/7920/basetest.sh (worktree of a4828ebf596f + head's test file, narrow.sh, -k drawn_on_the_host_while_the_prompt): rc=1, 2 failed (text, voice+first+last: `assert [False] == [True]`, test file line 933), 2 passed (first, first+last). Base worktree removed.
