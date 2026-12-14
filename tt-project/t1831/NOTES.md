# t1831 notes (LightX2V + reference sheet + start picture: 8-step arms e6, s7, v11, ep)

State at 20:47 PST 12-13 (run 7176):
- Rule: `RULE-8step.txt`, committed before any clip (3fa5634bacce). Never rewritten.
- DUE note sent (box yyz2-d35u02 through its broker, under the shared lock; tree b5fe2096ada7 on build 7521c0d87053).
- Box folder `/mnt/raid/smarton/fasth3-t1831` on yyz2-d35u02 (machine change #10186, ends in 3 days; undo: `ssh yyz2-d35u02 rm -rf /mnt/raid/smarton/fasth3-t1831`).
  - `tree-b5fe2096ada7/` (COMMIT checked), `models/` with both 8-step files fetched from Hugging Face lightx2v/Minimax-h3-Turbo (public, no token), size 1383677808 each, sha256 equal to HF metadata:
    v1.0 9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2, v1.1 46c64fc94509489f18dd1f545172e30c8df7d4cc50a30e96744409b4288c937d.
  - The lane `/mnt/raid/smarton/fasth3-d35u02` is read in place: build-7521c0d87053, venv, models/minimax-h3, cache; its READY / HOLD / NOT-USABLE and job.lock are honoured.
- Arm ep is runnable with no pipeline change: `H3_SOL_ATTN=1` on the 8-step file (preset None) gives `SolSchedule()`, the same values as the `lightx2v-ref` entry (policy.py at b5fe2096ada7, sol_schedule). Arms a and e ran dense (only 10eros-max is on by default).
- Arm a's and arm e's comparison frames on blx04 are half-size (`/home/smarton/fasth3/data/ref-cells-base/out/{twolevel-lx/a,carry-lx/e}/sNN/look-fNNN.jpg`); their raw frames sit on yyz2-d30u08, which is with Quad tonight.

Next step: write `drive1831.py`, `job1831.sh`, `send1831.sh` (from tt-project/t1818), copy inputs + `sharp-a.json` + scripts to the box, `ttp killscan`, then
`ttp detach chain1831 --idle-ok "waits on the yyz2-d35u02 broker" -- bash tt-project/t1831/send1831.sh chain` (e6, s7 always; v11, ep by the rule).
Then reads (`fasth3-cpu`), ROWS notes, PATHS note, the dated section in `/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md`, result.json.
Results folder: `/home/smarton/fasth3/data/ref-8step-arms/`.

## State 21:02 PST 12-13 (run 7176, 5 compactions)
- Box side ready on yyz2-d35u02 (Q=/mnt/raid/smarton/fasth3-t1831, ledger change #10186): both adapters (sha256 ok),
  tree b5fe2096ada7 Python, inputs equal to blx04's, sharp-a.json, own cache dir `$Q/cache/dit` (six links to the
  lane's shared parts; our transformer entries are built into it), job.env (TT_METAL_HOME = lane build 7521c0d87053).
- Broker facts (probe job 015, opened nothing): env file works, mask unset inside a job, 32 chips, cwd from -w.
  The broker reaps a job that is silent 300 s -> job1831.sh prints a line every 20 s. `--preemptable -t 600`.
- The device-weight cache keeps a build only whole (staging dir `.name.staging-*`, renamed at the end): a build must
  finish inside one job (363 s on yyz2-d30u08). A cut build leaves nothing: no second identical send; say so.
- Entry names: `..._resident_adaln_<adapter stem>_<digest12>_x1.0` / `_x0.7`. 141G free at the start; floor 40 GB
  (send1831.sh `room` keeps 42 GB and removes only our own entries: x0.7 first, then v1.1, then v1.0 x1.0).
- ep is runnable with no pipeline change: H3_SOL_ATTN=1 on the 8-step file gives the lightx2v-ref schedule values.
- Scripts: drive1831.py (driver), job1831.sh (box, inside the broker job; state in $Q/jobs/job-<tag>.rc: 0 done,
  7 send again, 75 not free, 3 file, 4 chips, 6 failed), setup1831.sh (box folder, idempotent), send1831.sh (chain).
- Chain: `ttp detach chain1831 --idle-ok "waits on the yyz2-d35u02 broker" -- bash tt-project/t1831/send1831.sh chain`
  e6, s7 always; v11 then ep only while no arm kept the level 3 of 3 by the numbers. Single arms: `chain v11`.
  Its files: /home/smarton/fasth3/data/ref-8step-arms/{jobs,out}; state-jobs.txt, state-arms.txt here.
- Next: read the clips (read script from tt-project/t1818/read1818.py: level rows, sharpness vs arm a, look sheets
  with arm a and arm e, held), the look read on full-size frames, ROWS notes, PATHS note, the dated section in
  /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md, result.json. Hand off by about 22:00 PST.

## State 21:05 PST 12-13 (run 7176, 6 compactions): chain running, read kit ready
- Chain `chain1831` launched 21:00 PST (detached; log and rc in tt-project/state/runs/7176/chain1831.{log,rc}); arm e6's
  first job is broker job 016 on yyz2-d35u02 (build job). Job files: /home/smarton/fasth3/data/ref-8step-arms/jobs/
  (`<tag>.res` = "state secs load brokerid"), clips' rows and frames: .../ref-8step-arms/out/<arm>/.
  Per arm state: tt-project/t1831/state-arms.txt; broker ids: state-jobs.txt.
- The chain ends by itself: after e6 and s7 when one of them kept the level 3 of 3 by the numbers (then the look read
  decides; a single further arm is sent with `ttp detach <name> --idle-ok "waits on the yyz2-d35u02 broker" -- bash
  tt-project/t1831/send1831.sh chain v11` (or `ep`)), or after all four arms, or at the first arm whose state is not 0.
- State 6 on a first (build) job = the build did not fit in the 540 s body; a cut build keeps nothing. Do not send the
  same job again. Quote the job log's last 20 lines and first error line; next candidate: blx04 through its broker
  (spec's second choice, with the `blx04 reason:` line) or the same box once the CPU renders of tasks 1825/1792 end.
- Read (CPU, blx04, a few seconds):
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1831/read1831.py
  /home/smarton/fasth3/data/ref-8step-arms/out /home/smarton/fasth3/data/ref-cells-base/out/twolevel-lx/a
  /home/smarton/fasth3/data/ref-cells-base/out/carry-lx /home/smarton/fasth3/data/ref-cells-base/in-novel e6,s7`
  It prints the table and the ROWS lines and writes out/read/{rows.md, rows.json, side-<arm>-s<seed>-{1,2}.jpg (a | e |
  arm at frames 8,24,60 / 120,180,235), full-<arm>-s<seed>.jpg}. Self-tested on task 1818's arm w.
- Then: look at side-* and full-* pages per seed (held = the sheet's ginger cat on screen in one of the six frames;
  look fails on a doubled sign or price tag, a repeated product box, sign text with extra letters, a reference-sheet
  panel in the frame); write tt-project/t1831/held.json and look.json as {"e6": {"42": [true, "why"], ...}} (look true
  = clean); run the read again; send one `ROWS lightx2v 8-step arms: ...` note per arm and a `PATHS` note; add the
  dated section to /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md (format: tt-project/t1818/SECTION-cells-base.md,
  tt-project/t1818/apply_section.py) with its fix line; tp-commit; result.json (cells: rule, e6, s7, v11, ep, table).
- Order o908 (text brightness of Flash): not this task's; nothing changed for it; the hand-off says nothing on it.

## State 21:33 PST 12-13: the arms run on yyz2-d30u08 through its broker (chain1831b)

- yyz2-d35u02: build job t1831-e6-1 (broker job 016) ended with state 6. Last lines: "converting weights to device:
  534/534 tensors (100%), 141s", "Writing cache to ...", `job1831 run rc 124 after 581 s load 41.49`, "own cache entry
  ... 21G". First error line: none. Cause from the log: the job's own 581 s limit cut the run during the cache write
  (about 428 s had passed before the write began: torch load + merge 244 s, convert 141 s). Not a device fault. A new
  device-weight entry does not fit a 600 s job on that box as pinned (CPUs 0-7,56-63) and loaded: no arm can give a
  clip there. Leftover there: /mnt/raid/smarton/fasth3-t1831 (21 G cut staging dir, models, tree); ledger #10186 open
  (undo `ssh yyz2-d35u02 rm -rf /mnt/raid/smarton/fasth3-t1831`).
- Order o913 (21:10 PST) opened yyz2-d30u08 to this task: the arms moved there. That lane has arm e's device weights
  (v1.0 at x1.0: e6 and ep load warm), the v1.0 file, tree b5fe2096ada7, build a29b7b89691c, task 1810's inputs.
  s7 and v11 build their device weights on the first load (arm e's cold load took 363 s there as a direct run).
- A tt-buddy device broker runs on yyz2-d30u08 since tonight (ledger #10197). So the kit sends each job through it:
  `sendb1831.sh` (sender) and `jobb1831.sh` (box side): `tt-device-mcp run-bg -w .. -e job.env -t 600 --preemptable`,
  the broker's device mask passed on, a line every 20 s, exit code and log in `$T/jobs/job-<tag>.{rc,log}`.
- Lock: taken per job and freed between jobs (the 21:20 PST update). No job was lost to that so far.
- Ledger for yyz2-d30u08: #10209 (undo `ssh yyz2-d30u08 rm -rf /mnt/raid/smarton/fasth3-d30u08/t1831`; the two new
  cache entries `transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_8step_v1.0_..._x0.7` and `..._v1.1_..._x1.0`
  in `$T/cache/dit/minimax-h3` stay unless the lane owner task wants them gone).
- Chain: `ttp detach chain1831b` started 21:29 PST from run 7176: v1.1 file fetch (CPU lock), then arms e6, s7, v11,
  ep, two sends at most per arm. Log `tt-project/state/runs/7176/chain1831b.log`, job logs
  `/home/smarton/fasth3/data/ref-8step-arms/jobs/t1831b-*.log`, broker ids `tt-project/t1831/state-jobs-b.txt`.
  retry_when: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7176/chain1831b.rc`.
- All four arms are in one chain (the stop rule would need a model wake between arms, which costs more than two short
  jobs); the hand-off names the first arm that passes in the spec's order.

Next step when the chain is over:
1. `grep -E "END|arm .* middles|job .* over" tt-project/state/runs/7176/chain1831b.log`; a failed job: last 20 lines
   and first error line of its `jobs/t1831b-<arm>-<n>.log` before any cause.
2. Read: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python
   tt-project/t1831/read1831.py /home/smarton/fasth3/data/ref-8step-arms/out
   /home/smarton/fasth3/data/ref-cells-base/out/twolevel-lx/a /home/smarton/fasth3/data/ref-cells-base/out/carry-lx
   /home/smarton/fasth3/data/ref-cells-base/in-novel e6,s7,v11,ep` (arms with clips only).
3. Look at `out/read/side-<arm>-s<seed>-{1,2}.jpg` and `full-*.jpg`; write `held.json` and `look.json` beside the
   script; run the read again; one `ROWS lightx2v 8-step arms: ...` note per arm, one `PATHS` note.
4. Fill `SECTION-cells-base.md` (@@NOISE@@ @@JOBS@@ @@ANSWER@@ @@TABLE@@ @@READ@@ @@FIX@@), write `FIX-update.txt`,
   run `apply1831.py`. tp-commit.
5. Undo and close ledger #10186 (yyz2-d35u02) and #10209 (yyz2-d30u08, after the frames are on blx04).
An arm whose build job is cut (s7, v11): it is sent once more by the chain only if its job ended with 7; a job that
ended 6 with a cut cache write means that arm does not fit 600 s jobs: say so, name it the next candidate with the
cost of its job (one build of about 6-10 min + three clips).

## State 21:40 PST 12-13 (run 7204): arm e6 read, chain on s7

- e6 (job t1831b-e6-1, broker job 004, 21:30-21:33 PST, rc 0) is read in full: middles 119.3 / 119.2 / 120.3,
  level kept 3 of 3, held 3 of 3, soft 0 of 3, look clean 0 of 3: does not pass. Look per seed is in
  `held.json` / `look.json` beside the reader (s42 and s43: sign text and price tag doubled at f60, partial
  second box at the right edge; s44: sign text doubled at f24-f60 and sheet cat panels in the frame at f120,
  f180, f235). Milder than arm e (no two full boxes), but the same fault. ROWS note for e6 and the new DUE
  note (rows about 23:30 PST) are sent.
- Chain: t1831b-s7-1 is broker job 006 on yyz2-d30u08 since 21:35 PST; v11 and ep follow.
- Next: steps 1-5 of the section above for s7, v11, ep. Add their entries to `held.json` and `look.json`
  (keep e6's), run the reader with `e6,s7,v11,ep` (arms with clips only).

## State 22:55 PST 12-13 (run 7237): all four arms read, section applied, clean-up

- Jobs, all on yyz2-d30u08 through its broker (chain1831b, over): e6-1 (broker job 004, rc 0, 162 s), s7-1
  (job 006, rc 7 after 503 s: the job script's planned stop of a build job, device weights for v1.0 at x0.7
  built, no error line, test passed), s7-2 (job 012, rc 0, 105 s), v11-1 (job 023, rc 0, 502 s), ep-1 (job 027,
  rc 0, 162 s). 1434 s in all, already in fasth3-box-hours (the chain added each line).
- Result (picture 128.5; noise equal to arm e's on 12 of 12 clips; soft on none):
  - e6: level kept 3 of 3 | held 3 of 3 | look clean 0 of 3 | middles 119.3 / 119.2 / 120.3: does not pass.
  - s7: level kept 3 of 3 | held 3 of 3 | look clean 3 of 3 | middles 118.4 / 119.0 / 119.5: PASSES, first in the order.
  - v11: level kept 0 of 3 | held 3 of 3 | look clean 2 of 3 | middles 76.2 / 92.2 / 84.4: does not pass.
  - ep: level kept 3 of 3 | held 3 of 3 | look clean 0 of 3 | middles 121.9 / 122.6 / 121.9: does not pass.
  The doubling goes with the v1.0 adapter at strength 1.0 at 8 forwards (e, e6, ep); shifts and the attention
  schedule do not change it; strength 0.7 removes it and keeps the level.
- Step 4 is done: `fill1831.py` wrote `SECTION-filled.md`, `apply1831.py` put it and `FIX-update.txt` into
  `/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md` at 22:49 PST (section at line 545, fix line 14; the file
  as it was before: `/home/smarton/fasth3/data/ref-8step-arms/CELLS-base.before-t1831.md`). Never run apply twice.
- Update 21:46 PST (yyz2-d35u02): task 1849 had already removed `/mnt/raid/smarton/fasth3-t1831` at 22:17 PST
  (23.8 GiB) and closed ledger #10186; `ls` on the box at 22:51 PST confirms it is gone. Nothing left to do.
- Update 22:33 PST (sender rules), for any FURTHER send on a broker box (none was needed, the chain was over):
  no `ttp lock <box>` around the submit; the broker's command ends 0 for the job script's stop codes 7 and 75
  and writes the true code to an rc file the sender reads (`'<command>; c=$?; case $c in 7|75) exit 0 ;; esac;
  exit $c'`, kit templates/broker-box/send.sh and job.sh); templates/device-lint.sh before the submit.
  `sendb1831.sh` / `jobb1831.sh` were NOT changed (no send after the update): a follow-up starts from the kit,
  not from these two files.
- Update 22:47 PST (order 5668, yyz2-c21u08 chip 22): does not touch this task, no job of it ran there.
- `clips1831.sh` (detached, run 7237): copies arm s7's three raw clips to blx04, checks sha256, encodes
  `out/read/clip-s7-s{42,43,44}.mp4` for viewing and drops the raw copy.
- yyz2-d30u08 clean-up: see the end of this section.
- yyz2-d30u08 clean-up, done 23:00 PST: the task folder `/mnt/raid/smarton/fasth3-d30u08/t1831` (5.5 GiB: the 12
  raw clips, the v1.1 file, logs) and the v1.1 x1.0 device-weight entry (62 G) are removed (only my files, no
  symlink or mount inside, no process on them). Kept: the lane cache's
  `cache/dit/minimax-h3/transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16_9bac880b1a5d_x0.7`
  (63 G, arm s7's device weights), in ledger #10209 with its undo (ends 12-16 21:29 PST): a follow-up read of
  arm s7 uses it or removes it.
- Clip for viewing: only seed 42 of arm s7 was copied (the copy from the box ran at 1 MB/s; stopped after the
  first clip): `/home/smarton/fasth3/data/ref-8step-arms/out/read/clip-s7-s42.mp4` (sha256 of its raw source
  85071f26c0bb...). `clips1831.sh` cannot run again: its source folder is gone.
- Left: nothing for this task. Follow-ups are in run 7237's result.json (arm s7 with first + last pictures and
  on a second scene with background-stability and VBench rows; then the preset change).
