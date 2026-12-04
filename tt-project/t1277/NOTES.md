# t1277: still-camera alley render at full steps (plants flicker against base H3 full)

Read this file alone after a compact. Times are PST.

## State (update at each step)
- 2026-12-03 17:40 step 4 done, TASK ENDED: table, page, hand-off. No device job is left to run (3 of 4 used,
  11.4 box-minutes), no follow-up render (the spec forbids one).
  /home/smarton/fasth3/private/full-steps/plants-still/TABLE-STILL.txt sha256
  921ea4d7f925d66bd293e1c6f02f6504fed5169328c347a429aed98f333706b9; verdicts.json; index.html (20 file references,
  none missing; each colour video with its difference video directly below, labelled 2026-12-03, blx04, head
  4e1ea29b1714, job id; six clips h264 1344x768 yuv420p 24 fps 243 frames).
  VERDICTS (RULE-STILL.txt 8): line (1) base H3 full 'does not'; ErosMax full 'undecided'; ErosMax full + Mystic
  0.25 'undecided' (N under 1 in every arm, but the look saw speckle in both finetunes). Line (2): ErosMax full
  'undecided' (rB 1.04, rF 2.10, look more); ErosMax full + Mystic 0.25 'flickers more than base H3 full' (rB 1.66,
  rF 2.74, look more); Sulphur 3 no verdict, not rendered.
  PLANTS rows (change / B1 / B2 / rho / G / F / N): h3 0.26 / 0.34 / 0.23 / 0.66 / 8.69 / 0.026 / 0.46;
  v1n 0.24 / 0.32 / 0.24 / 0.73 / 4.29 / 0.055 / 0.47; v1nm025 0.44 / 0.52 / 0.38 / 0.72 / 5.26 / 0.072 / 0.76.
  WALL rows (change / B2 / N): h3 0.05 / 0.08 / 0.16; v1n 0.05 / 0.08 / 0.16; v1nm025 0.07 / 0.10 / 0.20. Null B2
  0.000 (plants), 0.001 (wall).
  READ: every arm's plants B2 is under 0.4 grey levels of 255, below the rule's 0.5 floor: no arm 'flickers' by
  line (1). ErosMax full's rF of 2.10 comes from its texture G being half of base's (softer leaves: hair band 2.67
  against 7.52), its B2 equals base's. Mystic 0.25 raises B2 by 1.66x.
  DETAIL rows (hair / edge, frame 120): plants h3 7.70 / 17.57, v1n 2.87 / 8.18, v1nm025 4.00 / 9.11; face h3
  7.54 / 18.93, v1n 2.82 / 11.20, v1nm025 2.98 / 11.59. The finetunes' face is softer than base H3 full's.
  CAMERA: 'camera still' for all three by RULE-STILL-AMEND-1.txt (ended or settled 9/9; largest shift 0.37 px,
  largest |zoom - 1| 0.0003); by the rule as first written 'camera moved' for all three (fits ended 2/9, 8/9, 2/9:
  a fit did not reach its 0.002-px step in 30 iterations). The amendment was written 15:24 PST, before any clip.
- 2026-12-03 17:35 step 3, the look: tt-project/t1277/look.json (sha256 85c8a5ea..., commit f8241a16fccb), written
  and committed BEFORE `table` and before any flicker figure was printed or read. By an AI on sheet-<arm>.png,
  strip-<arm>.png, detail-crops.png: h3 leaves 'none'; v1n 'speckle' (faint), against base 'more'; v1nm025
  'speckle' (visible clusters; a patch in the middle of the box at frames 30-120 may be one leaf that trembles),
  against base 'more'.
- 2026-12-03 17:33 step 3, measure done (rc 0): 'camera still' for h3, v1n, v1nm025; rows.json and sheets written.
  Update order o487 (17:32 PST, user msg 2976) is about the chunk-join fix (tasks 1278 / 1284), not this task:
  nothing changed here for it.
- 2026-12-03 17:31 step 3, boxes frozen BEFORE any residual (rows.json does not exist yet):
  /home/smarton/fasth3/private/full-steps/plants-still/BOXES-STILL.json
  sha256 f2e3b7b17db4ff3b55d02fc24107692eccc1a0b0c96e4ad749bfed27e0034b3f
  Placed by eye (an AI) on frame 120 of each arm's own export and zoom crops of it (boxcheck/zoom-*.png); no other
  frame was looked at. tt-project/t1277/box-notes.json holds the reasons.
  h3: plants [128,336] (proposal kept), wall [800,160] (proposal kept; holds fixed fixtures: house corner,
  electric box, cable, two window recesses; no bare 192-px wall exists in this frame), face [784,416].
  v1n: plants [336,384] (kept), wall MOVED to [1136,256] (proposal [480,80] held a bracket's cast shadow, a door
  sliver, pipes), face [576,384]. v1nm025: plants [272,384] (kept), wall MOVED to [1136,256] (proposal [480,48]
  held a pennant, a plank, pipes), face [576,384]. Both moved wall boxes hold the tip of a hanging basket, a hook
  and a small hole in the plaster.
  (was NEXT, all done by 17:40:) measure -> look at sheets/sheet-<arm>.png, sheets/strip-<arm>.png, detail-crops.png -> look.json -> table
  -> page -> hand-off.
- 2026-12-03 17:27 step 3 started: export done for 3 arms (crc32 of the frames ok; clips.json equal_noise True,
  equal_prompt True), proposals in boxes-proposed.json, check pictures boxcheck-<arm>.png.
- 2026-12-03 17:22 step 2 done: the chain ended, 3 jobs, all three clips kept (chain1277.results):
  job 527 h3.d clip kept 15:38 PST; job 534 v1n.d clip kept 16:32 PST (submitted 15:51 PST after 12 refused tries:
  task-1253 jobs were queued or running); job 541 v1nm025.d clip kept 17:22 PST (submitted 16:33 PST).
  Box-minutes (broker Runtime): 527 256.4 s, 534 202.6 s, 541 222.3 s = 681.3 s = 11.4 box-minutes, 3 of 4 jobs.
  Broker logs: /var/log/tt-device-broker/2026-12-03_230831_527.log, 2026-12-03_235101_534.log,
  2026-12-04_003302_541.log (names in UTC).
  Records: seed 6, 50 steps, 49 forwards, 243 frames, 24 fps, noise_sha256 video 4e80fa05c9671667 / audio
  fa2e445e20600562 in all three (equal), text_sha256 e191e4d6efb7 in all three, lowres_forwards 0, step_cache_log
  empty, warnings none, video shift 12.0, audio shift 3.0. setup.jsonl: AGMM accurate, QKV / FF_UP HiFi2,
  DYNAMIC_LENGTH 0, LTX_TRACED 1 for all three.
- 2026-12-03 15:32 run 4640 handed off 'waiting' on the detached chain (check: ttp detach --check
  tt-project/state/runs/4640/chain1277.rc). Job 527 was first in the queue behind running job 526 (FastH3 t1261);
  task 1253's jobs 528, 529 were submitted after it and stand behind it (LINE note 15:31 PST). Nothing rendered yet.
- 2026-12-03 15:28 step 3 prepared while job 527 waits in the queue (no clip on disk yet, data/t1277/out/ empty):
  tt-project/t1277/post1277.py written and self-tested on made-up frames only (see 'Post script' below).
  RULE AMENDMENT written 15:24 PST, BEFORE ANY CLIP EXISTED (job 527 queued at place 3, out/ empty):
  /home/smarton/fasth3/private/full-steps/plants-still/RULE-STILL-AMEND-1.txt
  sha256 2a005eaac6a37b5e4e189f237913b2480b49f1eeb1acc3de95d211f79a2cbfa1 (read-only). RULE-STILL.txt is unchanged.
  Why: the self-test on a made-up, perfectly still scene with frame noise gave 'camera moved': plants1273.py's
  fit() reports 'ended' only when its last step is under 0.002 px within 30 iterations, and with frame noise the
  iteration circles by 0.01-0.06 px. That flag is a tolerance of the solver, not a statement about the camera.
  What it adds (section 3 only): a fit that has not ended counts as ended when it has settled: four more single
  iterations (1/2-size level, no prior) each move under 0.25 px at the frame corner and in shift, and all results
  stay inside the bounds (|q-1| <= 0.005, |ex|, |ey| <= 2.0). Neither ended nor settled: 'camera moved'.
  The table gives both counts and both camera verdicts (as first written / amended); section 8 uses the amended
  one; where they differ the table and the hand-off say so.
- 2026-12-03 15:08 step 2 started: chain1277 runs detached (ttp detach, pid 2962256 at the start); first job 527
  (h3.d) submitted 15:08 PST, queue place 3. NEXT: when tt-project/t1277/chain1277.done exists, read
  chain1277.results, then step 3 (see 'Next steps' at the end of this file).
- 2026-12-03 15:00 step 1 done: rule written before any clip exists (no job submitted yet).
  RULE-STILL.txt: /home/smarton/fasth3/private/full-steps/plants-still/RULE-STILL.txt
  sha256 c36233efb2dc41f4cd61128198229067424d07809b17649ab187f5e115bb0052 (103 lines, made read-only)

## Head, build, weights (one head for every arm)
- ltx-rt head 4e1ea29b1714b0c15ccbcf8f19fb4981a3c03b08 (it is the full-steps matmul fix itself).
  Tree copy (read only for us): /home/smarton/fasth3/data/t1143/tree-4e1ea29b1714
  Build: worktree tt-project/worktrees/t1140-land, build commit e73131f2687c (tt-project/t1140/COMMIT.build)
- Weight leaves that exist (/home/smarton/fasth3/data/t1143/dit_cache/minimax-h3): transformer_resident_adaln
  (base H3), comfy_pruned_v1n_40222982192_resident_adaln, comfy_pruned_v1nm025_40222982264_resident_adaln.
- LEFT OUT: Sulphur 3. No converted leaf comfy_pruned_s3_40225724328_resident_adaln is left on blx04
  (bounded find under /home/smarton/fasth3/data, depth 6: no hit; the earlier tasks deleted theirs). The spec
  leaves out an arm that needs a leaf build. Cell sulphur3-still is unrunnable in this task.

## Arms and switches (identical for every job; label <model>.d, plan arm d)
Jobs: 1 base H3 full (label h3.d), 2 ErosMax full (v1n.d, /home/sulphur/models/v1/v1n.safetensors, layout
comfy_pruned), 3 ErosMax full + Mystic 0.25 (v1nm025.d, /home/sulphur/models/v1/v1nm025.safetensors).
At load: MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_QKV_MM_FIDELITY=HiFi2, MINIMAX_H3_FF_UP_MM_FIDELITY=HiFi2,
MINIMAX_H3_SDPA_MM_FIDELITY=HiFi2, MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0,
MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1, MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1.
On the request: H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0.
Clip: text only, seed 6, 10 s, 1344x768, 243 frames, 24 fps, 50 steps (49 forwards), token still-10-f49-d-s6.
Model card: none of the cards gives a full-steps recipe (task 1268), so 50 steps as the earlier full-steps arms.

## Prompt (the alley prompt of /home/smarton/fasth3/data/t1143/cases.json, camera sentences replaced)
A static, locked-off camera on a tripod looks along a narrow alley of an old Mediterranean village toward a blue wooden door at its end. Whitewashed walls, terracotta flower pots with leafy plants, green shutters, a hanging lantern and a parked scooter stand on both sides. The camera does not move. An old woman in a black shawl sits still on a chair beside the door. Nothing else moves. Cicadas and a distant dog barking.

## Same start noise: how checked
Each clip record carries noise_sha256 (video and audio). Expect video 4e80fa05c9671667 for seed 6 at this
shape (t1143's alley clips); the three records must be equal.

## Jobs (id, arm, box-minutes)
- Route: tt-project/t1277/chain1277.sh (detached as chain1277; rerun unchanged after a reboot, it adopts the
  recorded job) -> blx04-submit.sh (t1143's, plus the line rule: exit 75 while a task-1253 job is queued or
  running or the job list cannot be read) -> device-lint.sh -> ttp lock blx04-device -> broker, preemptable, 600 s.
  Job script run1277.sh (t1143's run1143.sh with t1277 paths; budget 570 s) and drive_t1277.py (drive_t1143.py with
  the plan token 'still' added). Arms in order h3.d, v1n.d, v1nm025.d; plan still-10-f49-d-s6; at most 4 started
  jobs (chain1277.ran); a job cut by its clock, a preempt or a kill is retried while a job is left.
- Files the chain writes in tt-project/t1277 (left untracked while it runs; commit them once chain1277.done
  exists): chain1277.state, .log, .ran, .results, .done, spec-<label>.txt.
- Output: /home/smarton/fasth3/data/t1277/out/<label>/<model>-still-10-f49-d-s6.{yuv,json,aud.npy}, renders.jsonl,
  done|stopped, run.log. Prompt text sha256 e191e4d6efb73d504bdc4cd3d5dc0c8427d0210d57a2f4ef9104373bed7ee417 (423 characters;
  CORRECTED 17:31 PST: this line called it the cases.json hash; data/t1277/cases.json itself has sha256
  33c5fcb706b20d0899565e4797951c87f3146d8ed1a6dfa671fbd010825a51df).
  Kernel cache: data/t1277/jit-tip (reflink copy of data/t1140/jit-tip). Ledger entry on blx04: #7237.
- Before the submit (15:07 PST): fasth3-box-health blx04 ok (broker up, device not held), ttp occupancy blx04
  --step test free, change list read (no hold on FastH3 device jobs), no task-1253 job queued or running
  (its jobs 520 and 522 had completed).
- job 527: h3.d (base H3 full), submitted 15:08 PST. LINE note posted 15:08:32 PST: ahead of it job 524 running
  (quad), job 525 queued (sulphur), job 526 queued (FastH3 t1261); no job of task 1253 queued or running.
- job 527: completed, exit 0, Runtime 256.4 s (4.3 box-minutes), clip kept 15:38 PST.
- job 534: v1n.d (ErosMax full), submitted 15:51 PST, completed, exit 0, Runtime 202.6 s (3.4 box-minutes).
- job 541: v1nm025.d (ErosMax full + Mystic 0.25), submitted 16:33 PST, completed, exit 0, Runtime 222.3 s
  (3.7 box-minutes). Total 3 jobs, 11.4 box-minutes (limit 4 jobs, 40 box-minutes). No fourth job is run.

## Post script (tt-project/t1277/post1277.py; reuses tt-project/t1273/plants1273.py unchanged)
Run from the project root: tt-project/harness/bin/fasth3-cpu ./python_env/bin/python -I tt-project/t1277/post1277.py <step>
- export: checks each record (seed 6, 50 steps, token, crc32 of the frames), encodes clips/<arm>-still-10-f49-d-s6.mp4
  (x264 veryfast crf 17, no sharpen, from the lossless frames) and clips/diff-<...>.mp4 (each frame minus the one
  before, abs per colour channel, x8); writes clips.json with equal_noise / equal_prompt.
- boxes: proposes the plants box per arm on frame 120 -> boxes-proposed.json, boxcheck-<arm>.png (96-px grid).
  crop ARM X0 Y0 W H ZOOM: zoomed piece of frame 120 (to place the face box).
- box-notes.json in this folder (by eye, frame 120 only):
  {"who": "...", "<arm>": {"plants": [x0,y0,192], "wall": [x0,y0,192] or null, "face": [x0,y0,64] or null, "note": "..."}}
  then 'boxes' again (draws them), then 'freeze' -> BOXES-STILL.json + .sha256 (sha256 into this file BEFORE 'measure').
- measure: camera check (both verdicts), plants / wall / null rows, detail rows, sheets/sheet-<arm>.png,
  sheets/strip-<arm>.png, detail-crops.png, rows.json. Prints no flicker figure: the look comes first.
- look.json in this folder, written after looking at the sheets and before 'table':
  {"who": "...", "when": "...", "arms": {"h3": {"leaves": "speckle|none|unclear", "note": "..."},
   "v1n": {"leaves": "...", "against_base": "more|alike|less|unclear", "note": "..."}, "v1nm025": {...}}}
- table -> TABLE-STILL.txt, verdicts.json. page -> index.html.
- Self-test (made-up frames only, 15:26 PST, rc 0): fixed picture + frame noise gives rho 0.866 as it must; the
  repeated-frame null gives B2 0.000 (so the 0.5 floor sets N); the export smooths frame noise (made-up sigma 2
  reads as change 0.47); the whole route export -> page runs. Self-test folder removed.

## Next steps (after the chain ends)
1. chain1277.results and data/t1277/out/*/ : which clips are kept; box-minutes per job from the broker's RECENT
   list (RUNTIME column) or /var/log/tt-device-broker/*_<id>.log; failed job: last 20 log lines + first error line.
2. noise_sha256 equal in the three clip records (expected video 4e80fa05c9671667 / audio fa2e445e20600562 prefix).
3. post1277.py (fasth3-cpu, python -I): export -> frame 120 + boxcheck pictures -> BOXES-STILL.json (sha256 into
   this file BEFORE any residual) -> camera check, measures, nulls, detail rows -> difference videos, sheets ->
   TABLE-STILL.txt, index.html in /home/smarton/fasth3/private/full-steps/plants-still/.
4. Verdict per arm by RULE-STILL.txt; hand-off message V/T/R/J/P/X; cells h3-full-still, erosmax-full-still,
   erosmax-mystic025-still; cells_unrunnable sulphur3-still (no converted weight leaf; a leaf build is excluded).
5. tp-commit the chain files and notes; tp-commit --check lists none of ours; no_push set; no follow-up render.
