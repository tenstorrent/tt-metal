# Task 1998: ErosMax web default first + last 10 s (8 small + 3 full LCM, device LCM step on): beyond-list arms against as served

Rows and look pairs only. Nothing lands, no default changes, nothing goes to sulphur. The owner's agent looks first (message id 6732).

## Rule (written 11:54 PST 12-16, before any clip of this task exists and before any job was sent; never rewritten, message id 1701)
The lines and bars are task 1971's for its LCM cells (tt-project/t1971/NOTES.md lines 7-15, read as its lines 574-580 fix them,
and its forwards lines 342-359 for the lines the first list lacks), with the sides renamed:
arm = one of sol3 (Sol on the 3 full forwards), qkv (to_qkv lofi), sol3qkv (both), and any further arm a job adds;
reference = the as-served arm of the SAME job (dense full forwards, serving's env), same seeds 42-44, same noise and pictures.
Every line is arm minus as served, read against as served's own seed spread over seeds 42-44:
- VBench subject, background and motion: the arm's mean of each dimension not below as served's mean by more than as served's
  seed SD of that dimension; a line within 0.002 of its bar is rescored (all rows of this task are CPU-scored anyway while
  yyz2-c21u08 is down).
- Background stability (the background-stability measure, bg.left.swim_mean): ratio arm / as served per seed inside
  1 +- twice as served's seed spread (SD / mean), never over 1.25. A cell that swims does not ship (message id 1532).
- Still-pixel flicker with its own mask (judge line 'flicker h3 (own mask)'): arm per seed not above as served by more than
  as served's seed SD.
- Still-quarter flicker on the common mask (flk line 'flick1923 still quarter'): arm per seed not above as served by more than
  as served's seed SD.
- Detail and hair band at frames 0 / 8 / 24 (and 120) against the start picture: arm not below as served by more than as
  served's seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture, and the last frame against the last picture (raw clips): the
  arm's offset not larger than as served's by more than as served's seed SD; last-frame PSNR against the last picture not
  below as served's by more than 0.5 dB a seed.
- Head shift in frames 1-8: the arm's largest luma shift against frame 0 not above as served's by more than 1.0 grey level.
- Sound: loudness within 1 LU of as served per seed, no new clipping.
- Look: worst frame of each pair (lowest frame PSNR) and the 2x crops of a still background region and of the subject: no
  seam, tile edge, banding, smear, shimmer or artifact that as served lacks; visibly softer texture at 2x is a miss.
- PSNR / PCC against as served: a first pass only; a miss is a row, never a drop.
Counting (message id 6722): a line misses on a seed when it is over its bar there. An arm's lines HOLD when no line misses on
more than one seed and no miss is at 1.5 times its bar or more; a single-seed miss under 1.5 times its bar is a letter miss:
it is reported with its bar and ratio and does not turn the arm's lines to missed. Background outside its limits on any seed,
or a look miss on any seed, is a miss whatever the other lines say.
Each miss is reported with its bar and its ratio. Luma lines are read on raw clips; the serving host corrects them for users.
This task gives rows and pairs only: no verdict here lands anything.

## State (append only)

- 11:52 PST 12-16: the rule above is commit 4acc745f0d97 (the header's 11:54 is a typing slip; the commit time stands). No job
  had been sent and no clip existed.
- 11:55 PST: order 6745 (owner's agent): run as planned, behind the landings; every Sol arm carries the still-background flicker
  row (arm against as served, same noise, per seed, grey levels a frame; /home/smarton/fasth3/private/background-stability/TOOL)
  in the same table line as its seconds, with its difference video under the colour video. A Sol arm without it is no candidate.
  Other arms get the row where it costs no device time. Nothing lands.
- 12:10 PST: settled from code and records (tree /home/smarton/fasth3/data/t1971/tree-02551066d492, ltx-rt 02551066d492):
  - Sol (arm sol3): per request H3_SOL_ATTN=1 + H3_SOL_DENSE_STEPS=0 (policy.py:382-401; preset 10eros-max tau 1.13). The small
    pass always runs dense; the full stage counts its steps from 0, so all 3 full forwards run sparse. A change of schedule
    releases the denoise traces: the block's first clip recompiles and is untimed. Card (10Eros-Max, v1.0): 'LCM/simple, 8-12
    steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2': 13% SLA = tau 1.13; start 0.2 of 11
    forwards = 2 dense forwards, both in the small pass. So the arm is the card's recipe.
  - to_qkv lofi (arms qkv, sol3qkv): load-time (MINIMAX_H3_QKV_MM_FIDELITY, transformer_block_minimax_h3.py:172): a second
    model load in the same job. Served value hifi2: /home/sulphur/ltx-server/ltx_server/h3.py:250 BASE_MATMUL_ENV (read only).
  - bf8 linears: no switch in the tree (only the constructor argument ff1_output_dtype; layers/linear.py has no fidelity entry
    for a quantized dtype; the weight cache is bf16). Cell bf8 unrunnable. Needs: an env switch to ff1_output_dtype, a dtype
    per Linear parameter with its fidelity entry, a bf8 weight cache of v1t, then a same-noise job.
  - smaller first pass (0.3 MP at 1.83x = 736x416, latent 46x26): MINIMAX_H3_LOWRES_SCALE is one fraction for both axes
    (pipeline 4779-4817) and 46/84 != 26/48: no value reaches it. Cell small03 unrunnable. Needs: a per-axis low-res size with
    the pictures' low-res rows and a denoise shape for it. The learned upscaler itself takes any low size.
- Plan: j1 (one load, hifi2): srv x2 rounds, sol3 x2 rounds, srv2 seconds only. j2 (two loads in one job): srv | qkv, sol3qkv
  (sol3qkv dropped if j1 rules Sol out on the background). j3 only if useful.
- Kit copied from tt-project/t1994 (names changed only); next: edit drive1998.py / run1998.sh for these arms, stage in
  /home/smarton/fasth3/data/t1998/job, plan + collect check, scale note, chain c1 j1.
- 12:10 PST: kit ready. drive1998.py: JOBS j1 (srv, sol3, srv2, sol3r; one load, part h), j2 (srv part h; qkv, sol3qkv part l =
  a second process with MINIMAX_H3_QKV_MM_FIDELITY=lofi), j3 (srv, small05 = LOWRES_SCALE 1/2, a proxy, not the card's shape).
  Sol per request: H3_SOL_ATTN=1 + H3_SOL_DENSE_STEPS=0 (3 full forwards sparse, tau 1.13 preset; small pass dense by code).
  Plan: j1 about 450 s, j2 about 464 s, j3 about 268 s, one 570 s job each. run1998.sh runs one pytest per part (`drive1998.py
  parts <job>`), echoes the chip clock at the start. blx04-submit.sh re-copied from the template (names + reason only).
  Staged in /home/smarton/fasth3/data/t1998/job; `run1998.sh 570 j1-1 check` collects 1 test.
  After a job check: sol3's untimed clip log has `attention: Sol-Attn (tau 1.13, dense steps 0`, the next dense block
  `attention: dense ring`; timed clips 0 cache misses; small-pass step seconds equal srv's; j1 and j2 srv shas equal per seed;
  load row qkv_built LoFi for part l.
  next: device-lint, scale note, `ttp detach t1998-c1 --idle-ok ... -- bash /home/smarton/fasth3/data/t1998/job/chain1998.sh c1 j1:2`;
  then adapt the readers (pairs, pic, flk, crop, judge, secs: arms still t1994's w83a / w82a) to srv / sol3 / qkv / sol3qkv.
- 12:13 PST: chain c1 (job j1: srv / sol3 / srv2 / sol3r) launched: `ttp detach t1998-c1 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1998/job/chain1998.sh c1 j1:2`; rc file tt-project/state/runs/8032/t1998-c1.rc, steps in /home/smarton/fasth3/data/t1998/chain-steps.log, chain.log beside it. Its first 8 submit tries (12:06-12:10 PST) were refused with "blx04-submit.sh: Permission denied": the staged copy was not executable (my copy step, not the box). Fixed 12:11 PST with chmod +x on the staged file and the tracked one; the chain retries every 30 s by itself.
- 12:11 PST: readers changed for this task's form (order 6745 and the spec's pair form): pic1998.py `--diff` = 2x2 sheet, each side's own frame difference (|frame - the one before| x8, luma) directly below its colour video; crop1998.py = two fixed windows a pair, `subject` (most detail at frame 8) and `bg` (still background: least change frame 8 -> 24 among textured windows); secs1998.py takes `srv+srv2` to read two blocks as one arm. Not yet run on a clip.
- Update 12:08 PST (turn 8044.2): commit tracked files after each round of edits; yyz2-c21u08 answers ssh again since 11:57 PST (the one read of it is still mine to make before any device scoring); a separate task stages the ErosMax files on its lane: change nothing before READY.
- Next: when c1 ends, the after-job checks (attention lines, 0 cache misses, small-pass seconds equal, shas differ), secs1998.py srv+srv2 sol3+sol3r, box-hours, then c2 (`chain1998.sh c2 j2:2`); readers per pair: pairs1998 -> stage-pic (diff) + stage-flk under `ttp lock --cpu yyz2-c31u02` -> crop1998 -> bgstab.py -> fasth3-score -> judge1998.
- 12:28 PST: yyz2-c21u08 read rc=0 at 12:13:31 PST: VBench goes through `fasth3-score --device` (CPU route only as fallback, then 'CPU-scored' beside the rows). small05 (LOWRES_SCALE=1/2, 672x384, 2.0x) runs the learned upscaler without a code change (pipeline_minimax_h3.py:877-878, 4807-4816; latent 24x42); beside its rows: frames stay in the prompt (text-only table expects 2/3: policy.py:275, 299-302) and no chroma trim (table lists only 896x512: policy.py:535-546). It is a proxy, not the card workflow's shape (small03 stays unrunnable).
- 12:30 PST: after1998.sh (reads of one job: pairs, bgstab rows, crops with the bg window = the centre of bgstab's own static-background box, score list + `fasth3-score --device`, stage-pic with the diff panes, stage-flk, judge, secs; AFTER_PARTS=local | remote), gate1998.py (done file, 3 timed clips an arm, Sol line on the sparse arm only, 0 cache misses, sparse shas differ from srv's) and seq1998.sh (waits c1.done -> gate j1 -> local reads -> c2 (j2:2) beside the remote reads -> gate j2 -> reads -> c3 (j3:1) only if j1 and j2 took one try each). Smoke on t1971's fl10 off/on seed 42 pair: crop1998.py and bgstab.py --pairs both rc 0 (ratio_own 0.971 there; not a row of this task). Launched as `ttp detach t1998-seq`; log /home/smarton/fasth3/data/t1998/seq.log.
- Next (at the wake, when t1998-seq.rc exists): read seq.log (gate lines, rc lines), chain-steps.log (job ids), book each job (`tt-device-mcp status -j <id>` runtime -> `bin/fasth3-box-hours add blx04 1998 <s> <what>`), chip clock from each job's "T1998 ..." line, then read/<arm>/judge-<arm>.txt, read/secs-j*.txt, bgstab-<arm>.jsonl and flk-<arm>.jsonl; look at sheets and crops in /home/smarton/fasth3/private/web-default-beyond-list/<arm>/; write INDEX.txt and the per-seed table there; `fasth3_ab.py table out/j1/rows.jsonl --reconcile srv sol3 forwards | fasth3-reconcile`; the 'ROWS beyond-list arms' note; result.json (cells sol3, qkv, sol3qkv; cells_unrunnable bf8, small03). If a gate missed (seq exit 5 or 6): quote the job log's last 20 lines and first error line, decide the next job by hand.
- 12:21 PST: correction of the two stamps above: the lines marked 12:28 and 12:30 PST were written at about 12:19 PST (t1998-seq was launched at 12:19 PST). At 12:20 PST chain c1 is at submit try 24, refused only for the one-FastH3-job rule (job 168 of task 1996 waits behind a serving-side job); no device job of this task has run yet. Hand-off: waiting on t1998-seq.rc.
- 13:05 PST (run 8073, woken by the coordinator's 12:47 PST update for message id 6773): no device job of this task has run
  yet. Chain c1 is at submit try 90 (12:59 PST), refused each time by the blx04 order only (another owner's waiting jobs, one
  FastH3 job at a time, chains with a promised time first; this spec has no `blx04 due:` line, so none is set). t1998-c1 and
  t1998-seq (run 8032) both still run; nothing was restarted. yyz2-c21u08's lane has no ErosMax files yet (task 1999 stages
  them; no word of READY): nothing changed there.
  Update acted on: every arm's rows carry which of the 8 small and 3 full forwards run dense and which sparse. secs1998.py
  prints it as `forwards` in each seconds row (read/secs-j*.txt); the per-seed table, INDEX.txt and the ROWS note carry the
  same labels:
    srv, srv2, qkv, small05: small 1-8 dense, full 1-3 dense
    sol3, sol3r, sol3qkv:    small 1-8 dense, full 1-3 sparse (Sol tau 1.13, the card's 13% SLA)
  No planned arm is dense, sparse, dense on the full forwards: the Sol arms are dense for forwards 1-8 and sparse for 9-11,
  with no dense end. No arm is added for message id 6773's schedule (ltx-rt-mac designs it and sends its jobs).
- Next: unchanged (the 'Next (at the wake, when t1998-seq.rc exists)' line above), plus the forwards label on every arm line.
- 13:02 PST: correction of the stamp above: the line marked 13:05 PST was written at 13:01 PST (the chain's try 92 was at
  13:01:08 PST). Hand-off of run 8073: waiting on t1998-seq.rc, as before.
- 13:25 PST (run 8085, woken by a task update with no new text): still no device job of task 1998. Chain c1 is at submit
  try 130 (13:24:45 PST), refused each time by blx04's order only; t1998-c1 (pid 58316) and t1998-seq (pid 1373592) are
  alive; out/j1 is empty. Cause read from harness/bin/fasth3-blx04-last-resort: FastH3's waiting chains are ordered by
  FASTH3_BLX04_DUE (a spec's `blx04 due:` line); a submit with no promised time is refused while any other task's fresh
  waiting record has one. This spec has no `blx04 due:` line. Waiting records at 13:23 PST (state/fasth3-blx04-due/):
  task 1971 due 13:50 PST, 2003 due 14:15 PST, 1996 due 16:00 PST, 2005 due 18:00 PST, 1998 none. ltx-host's jobs also
  recur every few minutes (job 194 running at 13:24 PST). So j1 goes only when none of those chains waits, or when the
  spec gets a `blx04 due:` line (then relaunch nothing: chain1998.sh would need FASTH3_BLX04_DUE in its environment, so
  stop c1 and seq by pid and start both again with it), or when the yyz2-c21u08 lane is READY for ErosMax (task 1999
  waits on disk room there; no READY-erosmax at 13:23 PST). Nothing was changed, restarted or sent to a box in this run.
- Next: unchanged (the 'Next (at the wake, when t1998-seq.rc exists)' line above).

### Run 8102, state of 14:00 PST 12-16 (spec update of 13:40 PST: blx04 due 16:30)
- Still no device job of task 1998 has run. The chain of run 8032 made 178 submit tries; all were refused (first for the
  missing promised time, from about 13:45 PST because a live stream holds blx04: "blx04: broker up, device not held
  blx04 held by a live stream").
- Stopped t1998-c1 (pid 58316) and t1998-seq (pid 1373592) of run 8032 with `ttp detach --stop`. The stop left
  `j1.1 pending` in c1.state; the blx04 broker held no job of this task (running: ltx-host job 201; queue empty), so
  `j1.1<TAB>refused` was appended and the relaunch submits again.
- Guest boxes read once at 13:56 PST, as the update orders: f201 and f202 both answer "route (bridge or tunnel) down:
  the loopback forward refused the connection" (ssh rc 255); `ttp occupancy f201|f202 --step test` exit 75;
  `tt-project/t1598/submit1598.sh check` timed out at 90 s. Neither can take the job: it stays on blx04. Task 1999 is
  still queued: no READY-erosmax on the yyz2-c21u08 lane.
- seq1998.sh now passes the promised time to its later chains (`DUE=${T1998_DUE:-1630}`, `j2:2:$DUE`, `j3:1:$DUE`).
- Relaunched at 13:58 PST under run 8102: `t1998-c1` = `chain1998.sh c1 j1:2:1630` (FASTH3_BLX04_DUE=16:30) and
  `t1998-seq` = seq1998.sh. rc files: tt-project/state/runs/8102/t1998-c1.rc and t1998-seq.rc. Both sit in
  `ttp detach`'s own occupancy wait while the stream holds blx04, then the chain submits.
- Machine-change ledger: #11170 on blx04 covers /home/smarton/fasth3/data/t1998 and
  /home/smarton/fasth3/private/web-default-beyond-list.
- Next: unchanged (the "Next (at the wake, when t1998-seq.rc exists)" line above), with the rc file of run 8102.
  If a later update says READY-erosmax is posted for the yyz2-c21u08 lane and j1 is still unsent: stop the chain and
  send the job there through templates/broker-box/send.sh (BROKER_BOX_QUIET=1 for the timed job).
- 15:47 PST, run 8153 (urgent update of 15:32 PST: unsent jobs go to the ErosMax lane on yyz2-c21u08):
  - blx04: `t1998-c1` and `t1998-seq` of run 8102 stopped about 15:36 PST with `ttp detach --stop` (c1.state's last
    line `j1.1 refused`); the blx04 broker holds no job of task 1998. No device job of this task has run anywhere yet.
  - Lane (T=/mnt/raid/smarton/fasth3-c21u08): the tip's tree `$T/tree-4f60c90b109a` (COMMIT 4f60c90b109a, has the
    second-pass sound fixes) was staged there by another task at 15:40 PST, build `$T/build-91b739f8f40b`. I read it
    only: no tree of mine is staged. /mnt/raid free 209507 MiB at 15:43 PST (job guard 205824 MiB = 201 GiB).
  - drive1998.py: quiet gate and marks around timed clips (QUIET_SH of a job sent with BROKER_BOX_QUIET=1); no-op
    when unset. run1998-box.sh: the job body for the lane (port of run1998.sh; env -i; heartbeat every 20 s; free
    room at start and end; exit 0 done, 7 cut, 6 failed, 3 missing file, 75 no room).
  - Next: ledger entry on yyz2-c21u08 for `$T/t1998`; stage1998-box.sh (driver, fasth3_ab.py, body, home.png,
    prompt.txt; job.env from `$T/t2003/job.env`); collect-only check on the box (`run1998-box.sh 570 j1-0 check`);
    chain1998-box.sh j1 4 (send.sh run with BROKER_BOX_QUIET=1, tags j1-1.., resend on 7, rsync out/j1 back to
    /home/smarton/fasth3/data/t1998/out/j1 and remove the clip-/ykeys-/audio- files on the box); launch with
    `ttp detach t1998-box --step none --idle-ok "waits on the c21u08 broker"`; after1998.sh STAMP becomes
    "yyz2-c21u08 12-16 4f60c90b109a"; hand off `waiting`.

### Run 8153, 16:0x PST 12-16: lane scripts written (nothing sent yet at this line)
- `chain1998-box.sh [j1 tries] [j2 tries] [j3 tries]`: one job at a time through send.sh (QUIET), waits while jobs of
  tasks 2010/2017 run or wait in the c21u08 broker, copies exports back and removes them from the box, then gate and
  after1998.sh. State lines: /home/smarton/fasth3/data/t1998/box-chain.state; send logs: data/t1998/box/chain-<tag>.log;
  broker state: tt-project/t1998/broker/<tag>.{job,rec,...}.
- `stage1998-box.sh`: stages drive1998.py, fasth3_ab.py, run1998-box.sh, home.png, prompt.txt and job.env to
  /mnt/raid/smarton/fasth3-c21u08/t1998 (ledger #11218), hash read-back, collect-only check.
- run1998-box.sh: staging guard (a new weight cache staging folder over 256 MiB stops the job and is removed).
- after1998.sh: pane stamp from T1998_STAMP (the chain sets "yyz2-c21u08 12-16 4f60c90b109a").
- Next: stage, scale note, `ttp detach t1998-box --step none --idle-ok "waits on the c21u08 broker" -- bash tt-project/t1998/chain1998-box.sh`.

### Run 8153, 16:03 PST 12-16: on the yyz2-c21u08 lane, chain running (read this first at the next wake)
- Staged (ledger #11218): /mnt/raid/smarton/fasth3-c21u08/t1998/{job,in,cwd,tmp,out,job.env}; tree tree-4f60c90b109a
  (ltx-rt tip, read only), build build-91b739f8f40b. Collect-only check passed.
- Job 330 (j1-1, 15:55 PST) failed after 42 s, before any clip: drive1998.py asserted
  `pme._LCM_DEVICE_STEP_ENV`; the tip moved the name to `policy.LCM_DEVICE_STEP_ENV` (and lists the web default in
  `LCM_DEVICE_STEP_ON`, so it is on by default there; the driver still sends MINIMAX_H3_LCM_DEVICE_STEP=1). Fixed
  (commit c1ceeb5ac920), restaged, `broker/j1-1.skip` makes the chain start at j1-2. Its non-zero end may have made the
  broker reset the mesh (the kit maps only 7 and 75 to 0); the broker was idle and not held when j1-2 went.
- Chain: `ttp detach t1998-box2 ... bash tt-project/t1998/chain1998-box.sh 5 3 2` (pid 409773 at launch);
  rc file tt-project/state/runs/8153/t1998-box2.rc; state lines /home/smarton/fasth3/data/t1998/box-chain.state;
  send logs /home/smarton/fasth3/data/t1998/box/chain-<tag>.log; rows and clips /home/smarton/fasth3/data/t1998/out/<job>/;
  reader logs /home/smarton/fasth3/data/t1998/after-<job>.log.
- Chain exit: 0 all jobs and readers ran; 5 a gate missed; 6 a job failed (first error lines in chain-<tag>.log and
  out/<job>/run-*.log); 7 a job not done in its tries (send more: raise the tries, done-<cell> files resume);
  75 the box could not take a job (HOLD, room under 202 GiB, tasks 2010/2017 in the broker for 40 min): relaunch.
- At the wake: read box-chain.state, then per job `python3 gate1998.py`, secs1998.py rows (with chip clock, load1 and
  the QUIET clean flag: data/t1998/box/quiet-rows.txt), judge1998.py lines, the background row of each Sol arm, pairs
  in /home/smarton/fasth3/private/web-default-beyond-list/<arm>/ (stamp yyz2-c21u08 12-16 4f60c90b109a), then the
  'ROWS beyond-list arms' note and the chat message. Lane seconds are never set beside blx04 rows (13.63 s is blx04's).
- When all rows are in: remove /mnt/raid/smarton/fasth3-c21u08/t1998 and close ledger #11218.

### Run 8172, 16:25 PST 12-16: job 331's Sol arm was as served; job j4 patches the process; chain t1998-box3 running
- Job 331 (j1-2, RC 0, 298 s): gate missed. Every cell logs only `attention: dense ring`; sol3's frames equal srv's on
  seeds 42-44. Cause, from the tip's code (pipeline_minimax_h3.py at 4f60c90b109a): `_denoise_refine` (4711) calls
  `_denoise(..., first_stage=True)`; `_set_sol_attention` (4644) arms no Sol request for a first stage and
  `_is_sol_dense_step` (4574) returns True for one. So at the tip NO switch puts Sol on the 3 full forwards of a two-pass
  recipe: H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=0 changes nothing there. A landing would need a tree change: a flag from
  `_denoise_refine` that lets the two Sol calls treat the refine pass as a full-resolution stage (and a switch for it).
- By-product of job 331: out/j1 holds as-served clips of seeds 42-44 twice over (srv and "sol3" are the same frames):
  renders repeat exactly on this lane; its sol3/sol3r seconds are as-served seconds (the job's timing noise floor).
- drive1998.py now has `_sol_on_refine(pipeline)` (commit 7b980bb31f7e): while the refine pass of a request with
  H3_SOL_ATTN=1 runs, those two calls see first_stage=False; `_denoise` itself still gets first_stage=True (sampler
  choice, prompt left in place, no step cache). Process patch only: tree untouched, nothing lands. Cell rows carry
  `forwards` ("8 small dense + 3 full Sol tau 1.13 every block" | "... dense").
- Job j4 = j1's cells with the patch (JOBS["j4"]). chain1998-box.sh now runs j4 -> gate -> j2 -> j3, lets jobs of tasks
  2010, 2017 AND 2019 go first; after1998.sh's joined seconds line reads j4. Staged on the lane 16:17 PST (hashes equal,
  collect-only check 1 test).
- Chain: `ttp detach t1998-box3` (pid 3228953, tries 3 3 2), log/rc in tt-project/state/runs/8172/t1998-box3.{log,rc}.
  j4-1 = broker job 336, sent 16:18 PST. State lines: /home/smarton/fasth3/data/t1998/box-chain.state.
- Order 6883 (16:11 PST): the 0.3 s host/device overlap is built after this task's Sol rows and task 2005; no step here changes.
- bf8 and small03 stay as written above (lines 53-58): no switch / no LOWRES_SCALE value reaches the card's shape.
- Next (at the wake, t1998-box3.rc exists): box-chain.state (gate lines, rc), then per finished job
  data/t1998/read/<arm>/judge-<arm>.txt, read/secs-j*.txt (secs-j4-joined.txt), the still-background flicker row of
  each Sol arm (bgstab files of after1998.sh), pairs in /home/smarton/fasth3/private/web-default-beyond-list/<arm>/,
  then `ttp note "ROWS beyond-list arms ..."`, result.json with `message`, remove the lane folder t1998, close ledger #11218.
  The ROWS note must say: Sol rows come from a process patch, the tip has no switch for it.

### Run 8207, 17:45 PST 12-16: all device rows read, pairs complete, lane cleaned, ROWS note sent
- Chain t1998-box3 ended rc=0 at 17:28 PST. Broker jobs on yyz2-c21u08: 336 (j4: srv, sol3), 338 (j2: srv, qkv, sol3qkv),
  342 (j3: srv, small05); scoring jobs 345 / 348 / 351. All booked with fasth3-box-hours.
- Rows (lane seconds, chip clock 1350 MHz, 0 trace misses; never set beside a blx04 row). Full text:
  tt-project/t1998/ROWS-beyond-list.md (written by rows1998.py from data/t1998/read; copy in the pair folder as ROWS.txt).
  - as served 13.456 s = 0.341 + 0.295 + 11.546 (8 small 5.350 + 3 full 6.180) + 0.057 + 1.196 + residue 0.022.
  - sol3 12.162 s, saves 1.29 s (full forwards 1.277). Background ratio 1.054 1.147 1.091 (in). Misses: still-quarter
    flicker +0.099 +0.100 +0.114 (bar 0.009, all seeds), |luma - picture| f0 +0.29 +0.22 +0.24 (bar 0.04, all seeds),
    device VBench motion 0.9932 under 0.9933.
  - qkv 13.258 s against 13.438, saves 0.18 s. Background in. Misses: luma f0 and f8 on all seeds, detail on s44, lap f120
    s43, last frame PSNR s42.
  - sol3qkv 12.012 s, saves 1.43 s. Background ratio 1.160 1.300 1.168: over 1.25 on s43 = swims, no candidate.
  - small05 11.095 s against 13.461, saves 2.37 s. Dynamic degree 0.667 against 1.0, detail down on all seeds.
  - bf8, small03: could not run (lines 53-58).
- Earlier figures of the same stages: task 1997's estimates (Sol on the 3 full forwards 0.9-1.4 s, to_qkv lofi about 0.2 s,
  smaller first pass 1.7-2.1 s, bf8 0.4-0.7 s); task 1006 (blx04, v1.0 Turbo text at 4 steps): a full forward 1.78 s dense
  -> 1.24 s sparse = 0.54 s; here 1.913 -> 1.482 = 0.43 s at tau 1.13. Task 1180 (v1t reference jobs, Sol on the last
  forward): background ratio 1.216 on seed 42, 'Sol adds flicker'.
- Pairs: /home/smarton/fasth3/private/web-default-beyond-list/{sol3,qkv,sol3qkv,small05}/ + INDEX.txt + ROWS.txt
  (index1998.py, rows1998.py; rerun both after the CPU rescore).
- Lane folder /mnt/raid/smarton/fasth3-lane/t1998 on yyz2-c21u08 removed by the msg 5106 rule (copy of its 55 small files:
  /home/smarton/fasth3/data/t1998/lane-final/); ledger #11218 closed; #11170 (data and pairs on blx04) stays for the look.
- CPU rescore of the two VBench lines within 0.002 of their bars (background_consistency, motion_smoothness; 15 clips,
  list /home/smarton/fasth3/data/t1998/score/list-cpu.txt): `ttp detach t1998-cpu2` (run 8207), first sent to
  yyz2-d26u08, moved by the route to yyz2-c31u02 at 17:38 PST. Logs data/t1998/score/cpu-<side>-s<seed>.log.
- Order 6938 (17:30 PST, for task 1971): no step here changes; the background ratio is the swim line here already.
- Next: when t1998-cpu2.rc exists: `python tt-project/t1998/index1998.py && python tt-project/t1998/rows1998.py`,
  copy ROWS-beyond-list.md to the pair folder (ROWS.txt) and to tt-project/t1998/, read the `CPU ...` lines per arm,
  one `ttp note` with them, tp-commit, result.json with `message`. Nothing lands (no_push).

### Run 8207, 17:50 PST 12-16: the hand-off is a script; only the CPU rescore is open

- `finish1998.sh [RESULT_JSON]` reruns `index1998.py` and `rows1998.py` (they add the CPU lines once the 15 logs of
  `/home/smarton/fasth3/data/t1998/score/cpu-<side>-s<seed>.log` have their `VB {` line), copies ROWS to the pair
  folder (`ROWS.txt`) and to `tt-project/t1998/ROWS-beyond-list.md`, writes `data/t1998/read/cpu-lines.txt` and, with
  a path, the hand-off through `handoff1998.py` (status done with 15 CPU rows, else waiting on the detached job
  `t1998-cpu2` of run 8207: `ttp detach --check tt-project/state/runs/8207/t1998-cpu2.rc`).
- `handoff1998.py --out FILE` holds the chat answer (one line per arm, what bf8 and small03 need, the pair folder) and,
  in the summary, the lines verdict / background / reconcile / gap / ab-check / model card.
- My own look at crops (sol3 s43, sol3qkv s43 background f24, qkv s44 subject f8, small05 s43 subject f24): the three
  attention arms look like the clip as served in stills; small05 has a visibly softer knit texture.
- Next step when the rescore has ended: `tt-project/t1998/finish1998.sh $TTP_RUN_DIR/result.json`, then
  `tp-commit "tt-project: t1998 ROWS with the CPU rescore" tt-project/t1998/ROWS-beyond-list.md`, one `ttp note` with the
  CPU lines, `tp-commit --check`.
- Order 6938 (17:37 PST, for task 1971): nothing changed here; this task already judged by the background ratio, limit 1.25.

### Run 8207, 17:55 PST 12-16: handed off waiting on the CPU rescore

- At 17:50 PST the CPU rescore (detached job t1998-cpu2 of run 8207, on yyz2-c31u02, 15 clips, 30 parts) still ran with
  0 of 15 rows. No polling: run 8207 handed off `waiting`, light wake, `retry_when`
  `tt-project/harness/bin/ttp detach --check tt-project/state/runs/8207/t1998-cpu2.rc`.
- Next step of the wake, one command: `tt-project/t1998/finish1998.sh $TTP_RUN_DIR/result.json`. It reruns the two
  writers with the CPU lines, copies ROWS to the pair folder and the task folder, commits the task folder's ROWS file
  with tp-commit and writes the hand-off (done when 15 CPU rows are in). Then one `ttp note` with the lines of
  `/home/smarton/fasth3/data/t1998/read/cpu-lines.txt` and `tt-project/harness/bin/tp-commit --check`.
- If the rescore ended short of 15 rows, handoff1998.py writes a waiting hand-off that asks for a standard run at
  once: read the log's tail, rerun the missing rows with `fasth3-score --list /home/smarton/fasth3/data/t1998/score/list-cpu.txt`
  (detached), then the step above.
- A waiting hand-off's `message` does not reach the chat (replymsg.py: only a done hand-off's does), so the done
  hand-off carries the full answer; handoff1998.py has no short second form.
- The CPU rows cannot change a verdict: each arm misses other lines on every seed or swims. They are reported as rows.

### Run 8217, 18:05 PST 12-16: CPU rescore in, handed off done

- The CPU rescore `t1998-cpu2` ended rc=0 (15 of 15 rows on yyz2-c31u02, 1477 s). `finish1998.sh` reran the writers:
  ROWS (pair folder `ROWS.txt`, task folder, commit 151dc2e5688f) and INDEX.txt now carry the CPU lines.
- CPU lines (mean of seeds 42-44; bar = as served's mean minus its seed spread): background_consistency passes on all
  four arms (0.9758-0.9761 against 0.9741); motion_smoothness 0.9932 against 0.9933 misses on sol3 and sol3qkv and
  passes on qkv and small05 (0.9936). They change no verdict: no arm holds its lines.
- handoff1998.py: the chat message now carries the luma head line. result.json of run 8217 is `done`, no_push.
- Nothing runs for this task any more. Ledger #11170 (data and pairs on blx04) stays open for the owner's agent's look.
