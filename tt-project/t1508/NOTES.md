# Task 1508: eros stack round 2 (ErosMax 50-step file and its Mystic fuse under LightX2V)

Run folder of the first run: tt-project/state/runs/5597. Times are PST (America/Los_Angeles).
Data: /home/smarton/fasth3/data/t1508 (ledger #8161). Results: /home/smarton/fasth3/private/eros-adapters/round2 (#8162).
Task 1442's folders are reused (ledger 7831, 7832, 7947, 7963 moved to end 12-12 12:00).

## Check first (05:05-05:25 PST 12-08, read only)

- Lh (hifi2 in the last forward only): not buildable without product code. The attention matmul fidelity is fixed
  when the module is built and is captured in the trace; no switch sets it per forward. Fallback by the spec: L4s,
  which is task 1442's arm Ls (4 forwards, SDPA hifi2 in all). Ls is on disk for seeds 44 and 42 (11.24 s); only
  seed 43 is rendered here.
- eyes-42-43: L, L3 and Ls3 have seeds 44, 42 and 43 on disk with per-seed eye and quill rows
  (VERDICT.txt, ROWS-L3-rule.txt, ROWS-Ls3-rule.txt in /home/smarton/fasth3/private/eros-adapters). Read, no render.
- 2pL3 / 2pLs3: never rendered. The tree (74d30a3909cd) can take v1n + LightX2V on its two-pass path with no code
  change: `_step_endpoints` is None for this load (only HyperFlow has step endpoints, which the refine pass refuses),
  the small pass needs `MINIMAX_H3_LOWRES_UPSCALER` named at load
  (/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors, 364309088 bytes) and the request keys
  LOWRES_STEPS / LOWRES_SCALE / LOWRES_UPSCALE=learned / REFINE_STEPS. task 1442's driver already has the arm (`2e`).
- ML / ML3: never rendered with L's keys. Task 1197's job 450 (v1nm025 + LightX2V, 4 forwards) ran with every speed
  default OFF: load keys H3_VAE_DECODER_MM_FIDELITY=HiFi4, MINIMAX_H3_QKV/FF_UP/SDPA_MM_FIDELITY=hifi4,
  MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0,
  LTX_TRACED=1 (but not traced), request H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0, dense attention in all 4 forwards,
  shifts 6.0 / 3.0, start picture only (ex4s), seed 44, tree b6a097564b9a, render 22.34 s
  (record /home/smarton/fasth3/data/t1123/out/v1nm025lx.d/). So its fur blur and its darkening (about 11 grey levels by
  frame 120) were not caused by the speed keys. Its start noise (video sha256 3cf73970) is not task 1442's (66c38c4a):
  a start-picture request draws another noise than a first+last request.
- The v1nm025 folder and weight leaves of tasks 1123 and 1197 are deleted: the H3 layout is built again on CPU
  (hybrid1508.sh, started 05:20 PST, log state/runs/5597/hybrid1508.log), and the first device job has to write the
  62 G LightX2V leaf (about 510 s on task 1442's job 605, no clip in that job).
- HyperFlow arm: not built (task 1442: 22.81 s at 8 forwards on v1n, misses R2, rejected).
- Method part 4 (tt-metal main and CPU reference arms): out of scope of this task.

## Rule lines for the new arm kinds (written 05:25 PST 12-08, before any clip of this task was rendered or opened)

RULE.txt (R1-R8) and ADDENDA.txt (A1-A9) of task 1442 stand as written. Added for this task, not changed later:

B1. Request and noise: RULE.txt's request (stream request, hedgehog ex4, first and last picture, 243 frames, 1344x768,
    seeds 44, 42, 43), each arm from the start noise of task 1442's clip of that seed. The spec says "start picture";
    only the first+last request has same-noise baselines on disk (S, L, L3, Ls3, Ls), so that request is used.
B2. Lh is not built (no per-forward switch). L4s = arm Ls of task 1442 is its upper bound: seeds 44 and 42 read from
    disk, seed 43 rendered here with Ls's keys. Read against S on R1-R6 as written.
B3. 2pL3 / 2pLs3 = v1n + LightX2V x1.0 with the load keys of L3 / Ls3 (RECIPE-L-L3.txt, A9) plus the upscaler file at
    load, and per request the tree's two-pass keys: MINIMAX_H3_LOWRES_STEPS=4 (the adapter's own 4 forwards, on the
    sigmas of L, at MINIMAX_H3_LOWRES_SCALE=2/3 = 896x512), MINIMAX_H3_LOWRES_UPSCALE=learned,
    MINIMAX_H3_REFINE_STEPS=3 (3 full-size forwards; MINIMAX_H3_REFINE_DENOISE unset, the tree's default), Euler.
    The 3 full-size forwards cannot be L3's own schedule: it starts from pure noise (sigma 1.0) and would throw the
    small pass away. The recipe's refine pass is the form the tree has for full-size forwards after the upscaler.
    Read against S on R1-R6 as written, with L3 / Ls3 beside it. R8: warm seconds against 8.0 s and against S.
B4. ML / ML3 = the v1nm025 folder + LightX2V x1.0 with exactly L's / L3's keys. Two reads:
    (a) against S on R1-R6 as written (S has no Mystic, so this says what the rule asks of a served option);
    (b) Mystic on against off, same noise, ML against L and ML3 against L3:
        fur blur remains = head-fur detail (perframe.py, R3's window) at frames 8, 24 or 120 more than 3 % under the
        Mystic-off arm (three-seed mean, each seed listed);
        darkening remains = luma against the start picture at frame 120 more than 1 grey level further below than the
        Mystic-off arm. Job 450 read about 11 grey levels.
B5. Seconds per clip: from the render jobs' own logs, A5 and A7 as written; the warm-up clip and the first timed clip
    of each arm in a process are left out, so two steady clips per arm remain. No timing job.
B6. eyes-42-43: the rows on disk are read; nothing is rendered for it.

## Job plan (4 jobs, 600 s each, preemptable, blx04 broker; about 40 box-minutes)

1. ML leaf job: v1nm025 + LightX2V with L's keys, writes the weight leaf (about 510 s), no clip expected.
2. ML job: same load from the leaf; ML (4 forwards) and ML3 (3 forwards) on seeds 44, 42, 43.
3. 2pL3 job: v1n, L3's keys + upscaler; f4r3 two-pass Euler on seeds 44, 42, 43.
4. 2pLs3 job: v1n, Ls3's keys + upscaler; f4r3 two-pass Euler on seeds 44, 42, 43, then Ls (L4s) seed 43.
Jobs 3 and 4 need no new weights and go first while the layout builds. No slack: a lost job drops a two-pass arm
first (the Mystic on/off read is the named goal).

## State

- 05:20 PST layout build started (ttp detach hybrid1508); 05:41 PST done, rc 0: /home/smarton/fasth3/data/t1508/h3-layout/v1nm025
  (66.3 GB, 51 AdaLN linears, worst relative error 8.01e-04), cache folder /home/smarton/fasth3/data/t1508/dit_cache-v1nm025.
- Scripts written and committed (9a1ef1db4be9): run1508.sh, drive_t1508.py, blx04-submit.sh, chain1508.sh.
  `run1508.sh <label> check <plan>` passed for ML, 2pL3, 2pLs3; device-lint rc 0 for the three commands; killscan clean.
- Job order changed from the plan above (the layout was ready before any submit): one chain, steps file round2.steps:
  1 ML (leaf write), 2 ML (ML + ML3 clips, same plan, kept clips skipped), 3 2pL3, 4 2pLs3 (+ L4s seed 43).
  ML first: the Mystic on/off read is the named goal. Budget 570 s a step, job limit 600 s. Cap of 4 jobs is in the chain
  (jobs.count); a leaf job that fails stops the chain (exit 15) with 3 jobs left.
- 05:46 PST box checks: broker up, device not held; no live stream; host load 45.7 (the leaf job is sensitive to load).
- Chain: `ttp detach chain1508 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1508/chain1508.sh tt-project/t1508/round2.steps`
  Files in tt-project/t1508/: round2.state (job ids), round2.log, round2.results, round2.done (exit code), jobs.count, jobs.list.
  Clips: /home/smarton/fasth3/data/t1508/out/<label>/ (run.log, renders.jsonl, *.yuv).
- The first launch failed (the chain saves its steps as <name>.steps, which was the input file). Launched again 05:47 PST as
  `ttp detach chain1508b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1508/chain1508.sh tt-project/t1508/round2.in round2`
  (log and rc: state/runs/5597/chain1508b.log, chain1508b.rc; the chain's exit code also lands in round2.done).

## State at 06:32 PST 12-08 (end of run 5597)

Jobs (all blx04 broker, preemptable, 600 s; the cap of 4 is used up, jobs.count = 4):
- 109, 05:47:57-05:58:31 PST: ML leaf write. Ended by the run script's own clock (exit 7), 0 clips, as planned.
- 112, 05:59:47-06:09:51 PST: completed, 8 clips kept under out/ML (ML = f4 and ML3 = f3: warm-up + seeds 44, 42, 43).
- 115, 06:10:06-06:19:39 PST: completed, 4 clips kept under out/2pL3 (warm-up + seeds 44, 42, 43); no fallback line in run.log.
- 122, submitted 06:19:59 PST: 2pLs3 (warm-up + 44, 42, 43) and L4s seed 43. At 06:31 PST still in the broker's line
  (no run.log under out/2pLs3). It is the last job this task may submit.
- Hold missed: the coordinator's update of 05:50 PST (no new blx04 job until 06:25 PST, for the user's chat agent) reached
  this run only at about 06:30 PST, when a 37-minute subagent call returned. The chain submitted jobs 112, 115 and 122
  inside the hold. Said in the `update:` note and in the hand-off.

Checksums (fasth3-cpu sha256sum): upscaler.safetensors e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9
(364309088 bytes); /home/sulphur/models/v1/v1nm025.safetensors
7215ea7012f317e646888da6ef4422fb51161505b03a5987120c60cc097811fc (40222982264 bytes), the same as task 1197 recorded.

Post scripts (written by a subagent of this run, tested on ML): post1508.sh <arm...>, rule1508.py (ROWS-<arm>.txt, TABLE.txt),
times1508.py (TIMES.txt). Results only under /home/smarton/fasth3/private/eros-adapters/round2/ (clips, crops, look, pairs,
pulse, rows.jsonl, ROWS-<arm>.txt, TABLE.txt, TIMES.txt, BGSTAB.txt, FILES.txt). About 3.3 CPU minutes a clip.
- `post1508.sh ML` ran (79 files). The subagent's report, NOT yet checked by me and the crops not yet read:
  ML misses R3 (eyes and quills at frame 120); B4(b): fur blur remains (frames 8 and 120), darkening does not;
  warm time 9.76 s. Read ROWS-ML.txt, the crops and the diff videos before any of it is quoted.
- The rest runs detached: `ttp detach postall1508 -- bash tt-project/t1508/postall1508.sh` (ML3 and 2pL3 now, then it waits
  for round2.done, then 2pLs3 and L4s). Its exit code: state/runs/5597/postall1508.rc and round2/POSTALL.rc.
- Subagent's notes: L4s is shown beside L (Ls has no seed 43; seeds 44 and 42 of L4s are Ls itself, read from task 1442's
  rows); the lossless head dip of Ls, L3 and Ls3 is not re-read (frames deleted by task 1442), it comes from rows.jsonl
  head.D; the two-pass timing path was tested only on made-up records: check TIMES.txt for 2pL3 against renders.jsonl by hand.

eyes-42-43 (read from disk, nothing rendered; rows in ROWS-L3-rule.txt / ROWS-Ls3-rule.txt, mean (44/42/43)):
- eyes band c, frame 120: S 1.35 (1.39/1.62/1.03); L 1.30 (1.05/1.46/1.38) -3.6 % MISS; L3 1.24 (0.96/1.39/1.36) -8.0 % MISS;
  Ls3 1.21 (1.05/1.29/1.29) -10.1 % MISS. Frame 24: L +6.6 %, L3 -3.4 % MISS, Ls3 -0.3 %. Frame 8: all three above S.
- quills, frame 120: S 0.84 (0.88/0.81/0.84); L 0.82 (0.75/0.78/0.93) -2.6 % holds; L3 0.76 (0.71/0.76/0.81) -9.8 % MISS;
  Ls3 0.79 (0.76/0.76/0.85) -6.1 % MISS.
- By eye (crops/s42-eyes.jpg, s43-eyes.jpg, c3-s42-eyes.jpg, cLs3-s43-eyes.jpg): seed 42 frame 120, S and the 50-step file
  show open eyes with brown irises and a clean lid line; L and L3 show the eyes turned sideways, near-black pupils, softer
  lids, L3 with colour specks at the pupil edge: the measured miss matches the look. Seed 43 frame 120: S is mid-blink
  with a smeared lid (1.03), L, L3 and Ls3 have open clean eyes: the arms hold there. So the frame-120 eye miss is on
  seeds 44 and 42 (two of three), and partly follows what the eyes do in that frame (gaze, blink).
- Still to write: round2/EYES-42-43.txt with these rows (the cell's result file).

Run 5655 (12-08, from 10:00 EST): read and judged; steps 1-6 of the earlier "Next run" list are done.
- Result: no arm holds every rule line on three seeds (each misses R3's eye line at frame 120 on the mean). End
  condition (3): the proposal, no "ready" note to sulphur, no further round named by this task.
- Proposal with the table, by-eye read, Mystic on/off, times, card table and the per-arm recommendation:
  /home/smarton/fasth3/private/eros-adapters/round2/PROPOSAL.txt. Pairs: round2/pairs/. Per-seed table: round2/TABLE.txt.
- Three-seed misses: ML R3 (eyes -4.2 %, quills -6.6 % at f120), 9.76 s; ML3 R2, R3, R7 (ghost rabbit ears at f120/f180
  on seeds 44 and 43), 7.95 s; 2pL3 R3 (eyes f120 -18.1 %; seed 42 alone R1), 11.09 s; 2pLs3 R3 (eyes f120 -8.2 % only;
  by eye a blink on seeds 44/43 and a turned head on 42), 12.51 s; L4s R3 (eyes f120 -4.9 % only), about 11.24 s.
- Mystic on against off: fur at f8 about 10 % lower (ML also -4.6 % at f120); darkening gone (0.97 / 0.63 grey levels).
- Found on task 1442's clips: L3 has the same ghost ears (seed 43 clear, seed 44 faint); 4-forward and two-pass arms clean.
- Two-pass seconds checked by hand against renders.jsonl (the upscaler's 0.30 s sits inside the first full forward's
  step time; 2pL3 seed 42 = 11.113 s, 2pLs3 seed 42 = 12.488 s; lines in PROPOSAL.txt).
- New scripts: frames1508.sh (frame sheets), endsnap1508.py (end-of-clip step, ENDSNAP.txt), ears1508.sh (rabbit-ear
  sheets), score1508.sh (VBench list through `fasth3-score --bean`), vbtable1508.py (VBench rows beside S, 50 and L).
- VBench: `ttp detach score1508` started 10:14 EST on the Beanfield route (19 rows: fast dimensions of every round-2
  clip, motion_smoothness of the two two-pass arms); log and rc in state/runs/5655/score1508.{log,rc}; rows with
  `python3 tt-project/t1508/vbtable1508.py`; logs in round2/vb/. No exabox, no blx04 scoring.
- Left: nothing but reading the VBench rows if the list had not ended at the hand-off.

### Run 5655, 10:24 EST 12-08: hand-off state
- Note to sulphur sent 10:21 EST (queued, files as 95807c1c5d0dbb95; text in note-sulphur-L3-ears.txt): ghost rabbit ears in L3,
  the stream candidate of note d26b61c5e5d44065. It calls no arm ready.
- handoff1508.py builds the hand-off: `vb` prints the VBench block, `proposal` appends the VBENCH section to
  round2/PROPOSAL.txt (once), `result` writes $TTP_RUN_DIR/result.json. A first result.json (status done, VBench
  'still scoring') is on disk in run 5655.
- Scoring list (score1508, Beanfield route, 19 rows) started 10:14 EST; no VB line yet at 10:24 EST.
- Exact next step: when round2/vb/*.log hold VB lines, `handoff1508.py proposal`, then `handoff1508.py result`;
  post `ttp obligation receipt o408` and `o423` with PROPOSAL.txt's path; `tp-commit --check`.

### Run 5655, 10:30 EST 12-08: handed off waiting (light) on the scoring list only
- The whole answer is in run 5655's result.json (summary and message); receipts on o408 and o423 posted 10:28 EST (their text says 10:35 EST, my clock slip).
- Wait: `ttp detach --check tt-project/state/runs/5655/score1508.rc` (logs of the list come back only when it ends,
  4 of 19 rows done at 10:29 EST, end about 11:00-11:20 EST). on_pass_cmd: vbdone1508.sh (appends the VBENCH section to round2/PROPOSAL.txt once; its log is
  round2/vb/vbdone1508.log). post1508.sh is the measures script of run 5597, untouched.
- Exact next step of the wake: `python3 tt-project/t1508/handoff1508.py result` (status done, VBench rows read from
  round2/vb/), `tp-commit --check`, one `ttp note`. Nothing else is left; no further round is named.

## Run 5673, 10:36 EST 12-08: the waiting hand-off of run 5655 was refused; on-pass script fixed, handed off again

- Why refused: the daemon's dry run of `on_pass_cmd` found nothing in vbdone1508.sh that writes a hand-off to
  `$TTP_RESULT`, so a passed probe would have woken a model run instead of recording done.
- Fix: `handoff1508.py result` writes to `$TTP_RESULT` when the daemon sets it (else `$TTP_RUN_DIR/result.json`);
  vbdone1508.sh now runs `proposal` (VBENCH section, once) and then `result`, and exits 0 only when `$TTP_RESULT`
  holds status done. Tested on a copy of PROPOSAL.txt with a test result path (rc 0, status done; rc 1 with no
  `$TTP_RESULT`); the daemon's own check (`ttp.onpassdry.check`, read-only) says verdict ok. The real PROPOSAL.txt
  still has no VBENCH section: the on-pass run writes it.
- Scoring list score1508: still running, 15 of 19 rows done at 10:35 EST, none failed; end about 10:40-10:55 EST.
- Wait: `ttp detach --check tt-project/state/runs/5655/score1508.rc`; on a pass vbdone1508.sh records done by
  itself (log: round2/vb/vbdone1508.log). No model step is left. Only if the probe wakes as broken (the list failed):
  `python3 -B tt-project/t1508/handoff1508.py proposal`, then `python3 -B tt-project/t1508/handoff1508.py result`,
  `tp-commit --check`, one `ttp note`.
