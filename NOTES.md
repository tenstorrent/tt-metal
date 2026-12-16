# Task 1954 notes (ErosMax plain fast first + last, 10 s: the 0.5 s left to 8.0 s)

Run 7846 started 03:11 PST 2026-12-16. Nothing landed yet. No device job sent yet.

## Pass line (written before any A/B job, never rewritten)

A cut passes when it saves 0.05 s a clip or more on the clean clips, with picture and sound
byte-identical; or else the verdict and background lines hold. A missed line where my own
recommendation is to go ahead and the change is one small commit a revert undoes: go ahead and tell
the numbers (message id 3135).

## Split from job 241's logs (task 1951, rung 79872, seed 43, wall 8.643 s; box not clean)

Source: `/home/smarton/fasth3/data/t1951/out/t1/off/rows.jsonl`.
`step_end_s` counts from the denoising section's start, not the clip's start.

| part | s |
|---|---|
| text encode | 0.351 |
| picture encode | 0.279 |
| low-res set-up (packed sequence, low-res noise rows) | 0.06 |
| small stage preamble | 0.098 |
| small forwards 1 / 2 / 3 | 0.744 / 0.744 / 0.654 |
| learned upscale | 0.290 |
| after the upscale, before the refine line | 0.052 |
| full stage preamble | 0.094 |
| full forwards 1 / 2 | 2.033 / 1.918 |
| audio | 0.056 |
| decode (device-bound, dispatch 0.52 s, blend 0.01 s) | 1.201 |
| outside the stages | 0.053 |

Program cache misses 0 in every stage. AdaLN tables resident.

Pattern: a non-last LCM step costs about 0.09 s (small) / 0.115 s (full) more than the last step.
The last step skips the noise draw and the re-upload of latents and levels. It is not a
"first forward" cost.

## Code reads

- The refine noise is already drawn in a host thread beside the low-res stage
  (pipeline_minimax_h3.py 3521-3525). No cut there.
- CORRECTION (03:30 PST): the 4x8 denoise forward is eager, not a blocking trace (`trace_denoise` is
  quad-only, pipeline line 631; job 241's load row shows serving's ladder, which only applies untraced).
  `transformer(**inputs)` returns after host dispatch; `local_device_to_torch(velocity)` blocks until the
  device is done. So the host is free in between: cut A is a reorder, no thread needed.
- The middle 0-step `_denoise` returns at once (pipeline 5109-5110).
- Draw time on yyz2-c21u08's host (load 9.9, nice 19): `torch.randn` (32256, 128) 18.5 ms,
  (72576, 128) 42 ms (single-threaded), audio 0.1 ms. Cut A estimate: 2 x 18.5 + 42 = 0.079 s a clip.
- Other `lcm_step` callers: only tests/models/minimax_h3/test_scheduler_minimax_h3.py (lines 175-192,
  pass a generator as 4th argument): keep that signature working.
- LCM step on the host (pipeline 5540-5569): read both velocities, `lcm_step` in float32 (draws
  `torch.randn` on non-last steps, video then audio from one generator), pad, upload latents and levels.
- minimax_h3 has no stage timing tree: a profile needs host timers in the driver.

## Candidates

- A. Non-last LCM steps' noise drawn while the device computes (byte-identical). Estimate
  0.09-0.10 s a clip (2 small draws of about 4.1 M samples, 1 full of about 9.3 M). Draw rate to be measured.
- B. Rest of the non-last step's extra (pad, bf16, upload): only a device-side LCM step would cut
  it; not byte-identical. Likely no cut.
- C. Learned upscale 0.29 s: logs cannot split it (upload, device compute, readback).
- D. Stage set-ups (0.1 s x 2, 0.06 s, 0.052 s): logs cannot split them.
- E. Decode: device-bound; no host cut of 0.1 s on record.
- F. Encodes: compute for new inputs; reuse caches exist for repeats.

Stop condition not met: A is a host step off the recipe's needs, C and D need a profile.

## State (03:50 PST, 7th compaction)

Commits on the branch: 69838b46eec4 (code, cut A: scheduler `lcm_noise(i, sample, generator)` and
`lcm_step(..., noise=None)`, the pipeline draws both noises after the forward's dispatch and before the first
read-back; no switch; CPU test `test_lcm_noise_drawn_ahead_steps_to_the_same_bytes`, file 43 passed 1 skipped on
the box's host cores), 7bbc19fe298b (kit in `tt-project/t1954/`), notes commits. Committed with
`SKIP=check-models-do-not-import-tests` (the hook fails on untouched `models/tt_dit/tools/diffvae_bench.py:756`).
Nothing landed yet.

Box yyz2-c21u08, my folder `/mnt/raid/smarton/fasth3-c21u08/t1954` (ledger 10971): `job.env`, `job/`, `cache/`,
`tree-69838b46eec4` (hard links to the staged tree, my 5 changed files own inodes). SLIP, undone: writing my
tree's COMMIT file went through the hard link into task 1946's staged tree's COMMIT (wrong 03:44:41-03:45:26 PST);
restored to `c43101b15110`, ledger 10979, told in the 03:47 PST note. In a hard-linked copy: `rm` before writing.

Device jobs (limit 4, 40 box-minutes): job 1 `p1` (profile, 135 s, done), job 2 `a1` (A/B of cut A, quiet,
sent 03:46 PST, detached as `t1954-a1`; check
`ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7846/t1954-a1.rc`).
Outputs: `/home/smarton/fasth3/data/t1954/out/<tag>/` (rows.jsonl, run.log, RESULT, QUIET, clips, key planes),
steps `/home/smarton/fasth3/data/t1954/chain-steps.log`, send log `c21-send.log`, broker records `broker/<tag>.rec`.

## Job 1 (profile, tag p1; not clean: load 17-25, 1350 MHz; cache misses 0 after the first clip)

Clip walls 8.80 / 8.87 / 8.80 s (timers on), timer overhead 1.84 us a call (under 1 ms a clip).
Per clip (mean of seeds 42-44): low-res stage 2.764, refine stage 4.101; read-back waits 4.556 over 10 calls
(the device computing), forward dispatch 1.220 over 5, uploads (`from_torch`) 0.410 over 41, `update` 0.347
over 40, learned upscale 0.387, `randn` 0.127, `draw_request_latents` 0.094, `lcm_step` 0.089,
`lowres_noise_rows` 0.066.

Seed 43 timeline: text encode 0.36; `draw_request_latents` 0.032 on the main thread between the encodes;
picture encode 0.28 (0.078 of it the read-back of the wave); `lowres_noise_rows` 0.066 on the main thread at
the denoise start; small preamble 0.168; small forwards 0.654 / 0.673 / 0.650 (dispatch 0.15-0.26 + wait
0.39-0.51); host part after non-last small steps 0.124 and 0.092; upscale 0.449 (dispatch 0.21 + read-back wait
0.22); refine preamble 0.100; full forwards 1.907 / 1.906 (dispatch 0.30 + wait 1.61); host part after full
step 1 0.143; audio 0.056; decode 1.20 (0.58 waiting on read-back threads, rest dispatch).

Non-last LCM steps' host time on the critical path: 0.359 s a clip = noise draws 0.065 (cut A) + latent
uploads 0.182 + rest 0.112.

## Ranked candidates after the profile (s a clip)

- B. LCM step on the device (no velocity read-back and latent re-upload on non-last steps): est. 0.2-0.3;
  not byte-identical; follow-up.
- G. The request's start noise drawn off the main thread under the text encode (`draw_request_latents` 0.032
  + `lowres_noise_rows` 0.066): est. up to 0.098; byte-identical if the generators' order is kept; follow-up.
- A. LCM noise drawn under the forward: est. 0.065-0.079; coded; job a1 measures it.
- C. Learned upscale: half dispatch, half read-back wait; open whether host or device bounds it; follow-up.
- D. Stage set-ups: needed uploads; no cut beyond G. E. Decode: device-bound. F. Encodes: compute.

## Next step

1. ROWS note for job 1 (if not yet posted). When `t1954-a1` ends: read `out/a1/` (rows.jsonl, RESULT, QUIET);
   per-arm means of the timed clips, `sha`/`audio_sha` equal across arms per round and seed; ROWS note.
2. If A passes (0.05 s or more on clean clips, byte-identical) or my go-ahead under message 3135: land branch
   from origin/ltx-rt with 69838b46eec4 cherry-picked, `ttp checks --tests <test file> --base origin/ltx-rt`,
   `ttp checks --target origin/ltx-rt`, ponytail lane, `ttp push --detach`, landed note, `bin/fasth3-gap-row`.
3. Final table, result.json (`message`), follow-ups G, B, C.

## State (04:00 PST, 8th compaction: finish the landing of cut A, then hand off)

Job 2 (A/B of cut A, tag a1, broker job 259, 03:46-03:50 PST, 263 s, tree of 69838b46eec4; NOT clean: QUIET row
'clean: no', 4 of 12 timed clips clean, load 7.69 at the start, 9.50 at the end, peak 12.16; 1350 MHz):
picture and sound byte-identical on 6 of 6 pairs. Means over 6 timed clips an arm: clip 8.483 in line, 8.448
early (saved 0.035); denoise 6.653 / 6.624 (saved 0.029); encodes 0.533 / 0.528; decode 1.191 / 1.195; audio
0.059 / 0.058. The three steps the cut touches saved 0.045; the two it does not touch were 0.014 slower in the
early arm (load drift). Pairs' denoise saving: +0.052, -0.059, -0.024, +0.109, +0.010, +0.085.
Read: 0.03-0.045 s a clip, under the 0.05 s line. Decision under message id 3135: go ahead (one small
byte-identical commit a revert undoes), land it alone. Clip time now 8.45 s; gap to 8.0 s about 0.45 s.
Rows: `/home/smarton/fasth3/data/t1954/out/a1/rows.jsonl` (17 clip rows), `out/p1/` for the profile.

Coordinator update 03:53 PST: no job on yyz2-c21u08 after 04:30 PST; `c21 jobs done` note posted; a later job
goes to blx04 with baseline and arm in one job and the line
`blx04 reason: the ErosMax staging on yyz2-c21u08 was removed (message id 6511)`.
Box: my folder `/mnt/raid/smarton/fasth3-c21u08/t1954` removed (removal rule checked), ledger 10971 closed,
ledger 10979 (the slip) self-closing. Device jobs used: 2 of 4 (135 s + 263 s).

Candidate C (learned upscale) closed: task 1355's trace A/B measured no gain (0.322 -> 0.337 s).

## Next step

1. Land cut A: land branch from origin/ltx-rt (408bea6357c3) with 69838b46eec4 cherry-picked, `ttp checks`,
   ponytail lane, `ttp push --detach`, `ttp note "landed: ..."`, `bin/fasth3-gap-row`.
2. result.json with the table. Follow-ups: G (start noise off the main thread, est. up to 0.098 s,
   byte-identical, A/B on blx04), B (LCM step on the device, est. 0.2-0.3 s, not byte-identical).

## Landing state (04:15 PST)

Land worktree `/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1954-land`, branch `ttp/t1954-land`, head
30858a50f7c5 = 69838b46eec4 cherry-picked onto origin/ltx-rt 408bea6357c3 (same 3 code files; the device job's
tree had the same models/ files). Ponytail lane: pass on 30858a50f7c5 (`ponytail.json` in run 7846; one note:
the unit test checks the scheduler, the device A/B covers the pipeline's video-then-audio order).
`ttp checks --tests <file> --base origin/ltx-rt` gives no verdict in this project ("no plain local pytest check
of the project holds the named tests"): the new test file ran on the box's host cores, 43 passed 1 skipped.
Plain `ttp push` refuses until `ttp checks` passed on the head in that worktree.
Chain detached as `t1954-land` (`tt-project/t1954/land1954.sh`): `ttp checks --target origin/ltx-rt`, `ttp push`,
the landed note, `fasth3-gap-row beyond-list 0.03 <sha> 1954`. One line a step in
`/home/smarton/fasth3/data/t1954/land.log`; rc file `state/runs/7846/t1954-land.rc`.

At the wake: read land.log's last lines. `landed <sha>`: write result.json `done` with the message below (put the
sha's link in row 3), `no_push`, then `git worktree remove` the land worktree and delete branch `ttp/t1954-land`.
Checks failed: read `state/runs/7846/t1954-land.log`, fix, rerun the chain. Push refused outside a run: run
`ttp push --detach` in the land worktree and wait on its `--result` probe.

## Final message (draft; fill the landed commit)

ErosMax plain fast first + last, 10 s 1344x768 (3 small forwards + learned upscale + 2 full, rung 79872): what
is left to 8.0 s.

Clip time now: 8.45 s on the device (mean of 6 timed clips on yyz2-c21u08; not clean: 1-minute load 7.7 at the
start, 9.5 at the end, 4 of 12 timed clips clean; chip clock 1350 MHz). Gap to 8.0 s: about 0.45 s (to the
older 3.7 s: about 4.75 s).

| # | cut | seconds a clip | quality rows | state |
|---|---|---|---|---|
| 1 | LCM step on the device: no read-back of the velocity and no re-upload of the latents on the 3 non-last steps | estimated 0.2-0.3 (profile: uploads 0.182 + step arithmetic 0.112) | not byte-identical: needs the verdict and background lines and a sheet | open, follow-up |
| 2 | The request's start noise drawn in a host thread beside the text encode | estimated up to 0.098 (profile: 0.032 + 0.066 on the main thread) | byte-identical if the draw order is kept | open, follow-up; its A/B job goes to blx04 |
| 3 | The LCM step's noise drawn while the device computes the forward | measured 0.035 (clip 8.483 -> 8.448), 0.029 on the denoise, 0.045 on the three steps it touches | picture and sound byte-identical on 6 of 6 pairs (seeds 42-44, two rounds) | landed: COMMIT |
| 4 | Learned upscale (0.39-0.45 s) | 0 | - | closed: task #1355's A/B measured no gain (0.322 -> 0.337 s) |
| 5 | Stage set-ups, decode (1.19 s), encodes (0.53 s) | none found | - | needed uploads or device time |

Cut 3 is under my own 0.05 s line. I landed it under message id 3135: one small byte-identical commit that a
revert undoes. Cuts 1 to 3 together give about 8.1 s; the rest of the gap is device time (forwards and decode),
which no host cut here reaches.

reconcile (A/B job, in-line arm, means): steps 0.885 + 0.743 + 0.656 + 2.451 + 1.917 = 6.652 (denoise 6.653);
encodes 0.533 + denoise 6.653 + audio 0.059 + decode 1.191 = 8.436; clip 8.483; outside the stages 0.047.
Profile job (seed 43, timers on, load 17-25): the parts I timed sum to 8.91 s against 8.87 s on the wall;
0.04 s is counted twice between nested host timers and I did not locate it.

ab-check: learned upscale beside task #1355 (no gain there, none claimed here). The noise-draw bucket of the
profile is 0.065 s a clip, my A/B gives 0.029-0.045 s: within the pairs' spread on a loaded box (-0.06 to
+0.11 s a pair), under 20 ms a step apart. No earlier A/B on record for the LCM step's host part or the start
noise. Host timers cost under 1 ms a clip; the streaming profiler was not run (no profiler build on the box).

Rows: `/home/smarton/fasth3/data/t1954/out/p1/` (profile), `/home/smarton/fasth3/data/t1954/out/a1/rows.jsonl`
(A/B, 17 clip rows, clips and key planes beside it). No sheet: the landed cut is byte-identical.
Device jobs: 2 of the 4 planned (135 s + 263 s) on yyz2-c21u08; my folder there is removed.

## Final state (04:55 PST 12-16, run 7868)

- Cut A landed: 30858a50f7c5 on origin/ltx-rt at 04:37 PST (`ttp checks` exit 0 at 04:36, `ttp push` exit 0;
  ponytail lane pass on that head; the added test passed its 3 reruns; land log
  `/home/smarton/fasth3/data/t1954/land.log`). 3rd commit after c43101b15110; c43101b15110 and the served
  54bc1bd94258 are its ancestors and neither has the cut.
- The A/B job's tree (staged c43101b15110 + my files) had the same source as the landed head: the diff of
  69838b46eec4 against 30858a50f7c5 outside tt-project/ and NOTES.md is empty.
- Recomputed from `out/a1/rows.jsonl`: in-line 8.483 s, early 8.448 s, 6 of 6 pairs byte-identical.
- Gap row: `beyond-list` saved 0.03 s (tp-commit 4668b282b512, tt-project/t879/measured.json).
- sulphur note f3ed72210f2edc10 (sent 04:40 PST, one minute before the coordinator's update; it lacks the
  time the commit reached ltx-rt and the sentence that tonight's move to c43101b15110 stays; no second note
  sent, as the update says). Obligation o1001: progress and milestone receipt recorded. The coordinator
  posted the commit in chat c3897f6. `serve:` line of LTX-RT-SERVE.txt not touched.
- Land worktree and branch `ttp/t1954-land` removed. Box hours recorded (135 s + 263 s on yyz2-c21u08).
- Not done here, handed on as `continue:` follow-ups: G (start noise in a host thread, est. up to 0.098 s,
  byte-identical, A/B on blx04) and B (LCM step on the device, est. 0.2-0.3 s, not byte-identical).
  Why not here: my kit ran on yyz2-c21u08's ErosMax staging, removed at 04:45 PST; a blx04 kit, its A/B,
  the landing and the waits between them need about $20 of the $28 left, and B is larger than that.
- Hand-off: result.json `done`, `no_push` (the code reached ltx-rt through my own `ttp push`).

# Task 1962: the request's start noise on a host thread beside the prompt encode (cut G)

State 05:21 PST 12-16 (run 7878).
- Code + CPU test: f3703d11dd08 on this branch; the same commit on the land branch `ttp/t1962-land` (rebased onto
  origin/ltx-rt 7e0d7e11c5af at 05:15 PST) is **a4828ebf596f** (worktree tt-project/worktrees/t1962-land). Build key of
  the land head: 91b739f8f40b (built; the head changes only models/). `fasth3-build --key` takes the sha, not HEAD.
- Base proof: the new test against origin/ltx-rt's pipeline file: "2 failed, 192 deselected", `assert [False] == [True]`.
  Head: 439 passed, 2 skipped over test_lowres_steps, test_decode_order, test_conditioning, test_policy, test_prompt_reuse.
- Kit (tt-project/t1962/, staged in /home/smarton/fasth3/data/t1962/job/): drive1962.py (A/B in one process: arm `main`
  = the draw and the low-res cut in line on the main thread through an executor stand-in, arm `thread` = the tree),
  run1962.sh (job body, tree /home/smarton/fasth3/data/t1962/tree-a4828ebf596f, T1962_TREE picks another),
  env1962.yaml, blx04-submit.sh (template copy + reason), chain1962.sh (`bash chain1962.sh <name> <label>:<tries>`).
  Rows: /home/smarton/fasth3/data/t1962/out/<label>-<try>/rows.jsonl; table: `python3 tt-project/t1962/fasth3_ab.py table <rows.jsonl>`.
- Job g1 (blx04 broker job 030, 05:18-05:22 PST, exit 0, tree a4828ebf596f, host load 25-28, 271 s): rows
  /home/smarton/fasth3/data/t1962/out/g1-1/rows.jsonl (copy: tt-project/t1962/g1-rows.jsonl; the table wants only the
  rows with an arm: `grep '"arm"' rows.jsonl > x; python3 tt-project/t1962/fasth3_ab.py table x`).
  - 6 of 6 pairs (round, seed) picture and sound byte-identical between the arms.
  - Clip: in line 8.711 s, thread 8.574 s (6 timed clips each): 0.137 s less.
  - Parts: before the first forward ends (the small stage's set-up + `other`) 0.098 s less (per pair 0.043-0.151,
    all six positive), which is the profile's 0.032 + 0.066; the first full forward 0.037 s less (inside its spread
    2.42-2.52 s, not claimed); encoder +0.007, vae_encode +0.005, decode -0.004.
  - The second block of a round reuses the first block's pictures: vae_encode 0.04 s against 0.29-0.30 s. The
    mirrored order cancels it (0.166 against 0.170), but a round's own wall difference carries it (+0.32, -0.05).
    By picture state: new picture 8.822 -> 8.648 (0.174), reused 8.600 -> 8.501 (0.099).
  - `fasth3_ab.py table --reconcile main thread set-up,other | fasth3-reconcile`: exit 0; bucket check
    (98 ms profile against 98 ms A/B): exit 0. Earlier A/B of the same stage: none on record (the refine noise's
    thread, c03c0c2ef67d, is another draw).
- `ttp checks --target origin/ltx-rt` passed on a4828ebf596f (4 checks, 05:22 PST). Ponytail lane (opus): pass, one
  nit (the new test waits 60 s a case before it fails on the base); $TTP_RUN_DIR/ponytail.json.
- Push: `ttp push --detach` from the land worktree at 05:24 PST; marker
  /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1962-20261216-132439-243614.json; retry_when
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result <marker>`.
- After the landing: `ttp note "landed: <sha> ..."`; `tt-project/harness/bin/fasth3-gap-row beyond-list 0.13 <sha> 1962`
  (the row holds one number: 0.03 of cut A, 30858a50f7c5, task 1954, plus 0.10 of this cut); `ttp note --to sulphur`
  with the commit and numbers; result.json with `no_push` naming the landed commit.
- Not threaded by this cut: text requests and ref2va still cut their low-res noise rows in `_denoise_lowres`
  (only a frame job that asked for the low-res stage gets them from the thread).

## Final state (05:30 PST 12-16)

- LANDED: a4828ebf596f on origin/ltx-rt (on top of 7e0d7e11c5af; the push did not rebase, so the head the device job and the
  checks ran is the head that landed). Push marker tt-project/state/pushes/t1962-20261216-132439-243614.json.
- Done after the landing: the landed note; `fasth3-gap-row beyond-list 0.13 a4828ebf596f 1962` (0.03 of cut A + 0.10 of this
  cut; the row keeps one number); the note to sulphur (inbox id 6be1b44df54e974d: nothing to set, byte-identical);
  result.json written with tt-project/t1962/mkresult.py (`mkresult.py done a4828ebf596f`).
- Nothing left for this task. Follow-up handed off: the low-res start rows on the host thread for text and
  reference-picture requests too (estimated 0.066 s a clip, byte-identical).
- The next A/B kit should give each block its own pictures: here the second block of a round reused the first block's
  picture encode (0.25 s), which the mirrored order cancels only over both rounds.
