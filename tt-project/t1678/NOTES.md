# Task 1678 notes

## State (19:30 EST 12-09)
- Device jobs run: 0 of 3. Rule: RULE-1678.md (committed before any job).
- Next step: write drive1678.py / job1678.sh / chain1678.sh, launch job A detached under the yyz2-d30u08 lock,
  hand off waiting on the chain.

## Step 1: records
- Spend of the four tasks before this one: 1524 $34.48, 1542 $31.16, 1663 $39.13, 1659 $42.82: **$147.60** summed.
- Device compare of record (task 1663): box yyz2-d30u08, folder /mnt/raid/smarton/fasth3-d30u08, tree c1c2bd5c8ad3
  on build a29b7b89691c, driver `tt-project/t1663/drive1663.py` job j2 (arm lxr-fl), job body `job1663.sh`.
  Twin on the box: `out/t1663/lxr-fl/{x00..x03,v00..v03}.pt`. Reference on the box: `in/t1663/ref/forward00.pt`
  (the authors' code on CPU, fp32, seed 44; from task 1542). Request: ex4 first.jpg, last.jpg, prompt.txt,
  ref-embeds.pt; 243 frames, 1344x768, seed 44.
- Rows of record, forward 1 velocity (task 1659 `rowbf16.py`): device/fp32 0.7363 (frames 12-42), 0.9042 (0-11),
  0.9386 (43-71); authors' code in bf16 on CPU/fp32 0.9605, 0.9829, 0.9953.
- Was an all-off arm ever compared for forward 1? Not for this arm. Task 1196 did it once for LightX2V forward 1
  at 448x256 on the older tree 3159993419c8 with patched objects (`tt-project/t1196/run1196.sh:39-42`): per-block
  error 5.06x the authors' bf16 error as served, 2.82x with fp32 accumulation in attention, 2.20x with to_out
  HiFi4 too. Task 1306 saved blocks for the plain-reference arm (158 frames, as served only): error grew smoothly,
  B00 0.032 to B49 0.602. Arm lxr-fl at 243 frames, 1344x768, current tree: never.
- Speed settings on in arm lxr-fl as the twin ran it (job1663.sh:97-99; tree c1c2bd5c8ad3, models/tt_dit):
  - matmul pins and fidelity: MINIMAX_H3_AGMM_MODE accurate (default); to_qkv HiFi2; FF up HiFi2 with approx
    mode; attention product (ring joint SDPA) HiFi2 without fp32 accumulation; to_out HiFi2, approx mode, fp32
    accumulation; ff2 and the modulation gathers HiFi2, approx mode.
  - attention: H3_SOL_ATTN=0 (sparse attention off), ring SDPA in chunks; step cache default (no part in
    forward 1); MINIMAX_H3_LOWRES_STEPS=0; MINIMAX_H3_PROMPT_REUSE=0.
  - dtypes: block weights bf16, stream bf16; time embedder fp32; AdaLN tables bf16; adapter folded in fp32, then
    rounded to bf16 (stochastic, seed 0).
  - traced or eager: eager (cold clip; LTX_TRACED=1 is set but the H3 pipeline does not read it).
  - row padding: MINIMAX_H3_DYNAMIC_LENGTH=0: padded, bucketed lengths; weights not sharded (dit_fsdp False).
  - norm weight folded into the modulation table (MINIMAX_H3_FOLD_NORM_WEIGHT=1); AdaLN modulation precomputed
    (MINIMAX_H3_ADALN_PRECOMPUTE=1).

## Box
- yyz2-c21u08 (first by the spec) has no `transformer_ref` (62 G), no ref2v adapter and no ref cache leaf (63 G),
  176 G free of 880 G, and task 1659's render running. Staging took task 1663 31 min and the leaf build is a device
  job of its own. That is past the spec's 30 minutes, so job A goes to yyz2-d30u08, where the twin, the leaf and the
  reference are staged. One short picture job under its lock; no seconds row. Nothing staged on c21u08.

## Arms of job A
- Arm S: exactly job1663.sh's switches (the twin's). Its v00 must equal the twin's bytes before rows count.
- Arm O = arm S plus: MINIMAX_H3_QKV_MM_FIDELITY=hifi4, MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4,
  MINIMAX_H3_SDPA_MM_FIDELITY=hifi4, MINIMAX_H3_FOLD_NORM_WEIGHT=0, MINIMAX_H3_ADALN_PRECOMPUTE=0,
  MINIMAX_H3_AGMM_MODE=accurate, MINIMAX_H3_STEP_CACHE=0 (H3_SOL_ATTN=0, LOWRES_STEPS=0, PROMPT_REUSE=0 are
  already off in arm S).
- No switch, named and left (a code change would be needed): attention product without fp32 accumulation
  (attention :347-352); to_out HiFi2/approx (:277-283); ff2 and gathers HiFi2/approx (block :188-194); FF up
  approx mode; ring SDPA chunk sizes; bf16 weights and stream; AdaLN tables bf16; adapter rounding to bf16.
  Left as the twin's because changing them rebuilds the 63 G leaf or takes another code path: MINIMAX_H3_DIT_FSDP,
  MINIMAX_H3_DYNAMIC_LENGTH.

## Dumps (what is kept)
- Per arm, on the box under out/t1678/<arm>/: v00.pt, x00.pt; blocks/E.npy (rows entering block 0) and
  B00..B49.npy: channel sample of the joint stream after each block (first channel shard, every 4th channel:
  336 of 5376, all rows, bf16 bits as int16); for blocks 0, 12, 24, 36, 49 the whole tensor too. Whole tensors of
  all 50 blocks for 2 arms do not fit one 600 s job with two loads.

## State at 20:22 EST 12-09 (run 6442, before the waiting hand-off)

Device jobs run: 0 of 3. Spend about $42.5 of $50 (the coordinator's 20:14 EST update: it raises the limit if job A
has not run by $42; said in the hand-off).

Files written (checked: `bash -n`, `ttp killscan`, a parse of each .py; the job body and the chain were dry-run with
stand-ins by the subagent that wrote them; nothing has run on a box yet):
- `drive1678.py`: drive1663.py's job j2, one arm per process (`T1678_ARM` arm-S or arm-O), never converts weights,
  stops after forward 1 (x00.pt, v00.pt, arm.json), writes twin.json (bytes against out/t1663/lxr-fl), block saver
  from task 1306 (fails soft, time cut `T1678_BLOCKS_BUDGET` 150 s, `T1678_BLOCKS=0` turns it off).
- `job1678.sh`: job.lock (75), the soak gate of job1667.sh (76 after 300 s), arm-S (ends by 290 s) then arm-O (ends
  by 560 s), each its own pytest process; appends `out/t1678/DEVICE-JOBS` when the gate ends; runs `cmp1678.py`;
  last line `RESULT1678 S=.. O=.. twinS=..`. Exit 0 = arm-S gave v00, 6 = arm-S failed, 7 = stopped.
- `cmp1678.py`: velocity PCC rows per pool (twin, arm-S, arm-O against fp32; arm-O against arm-S), `SELFCHECK`
  = the twin row must read 0.7363 / 0.9042 / 0.9386 (it does on the project host's copies).
- `chain1678.sh`: stages to the lane's in/t1678, ONE job under one hold of lock yyz2-d30u08, fetches rows.json,
  arm.json, twin.json, blocks/meta.json and logs to /home/smarton/fasth3/data/t1678/jobA/.
  It sends no job once DEVICE-JOBS has a line; `CHAIN1678_ALLOW=1` or `2` permits a deliberate further job.
- CPU side (NOT launched): `ref1678.py`, `jobref1678.sh`, `statusref1678.sh`, `chainref1678.sh`,
  `probe-ref1678.sh`, `cmpblk1678.py` (self-test passes, 19 checks).

Correction to the notes above: in the joint stream of a block the row order is text 2288 | pictures 2016 | sound 810
| video 72576, so latent frame f is joint rows 5114 + 1008 f. Rows 2016 + 1008 f is the order of the velocity
tensor only. `cmpblk1678.py` pools through the index files both sides save, so the rule's pools stay as written.

Coordinator update of 19:55 EST: yyz2-c31u02 is paused for FastH3 until Quad's back note (at the latest about 02:00
EST 12-10). `chainref1678.sh` is therefore NOT launched: no start, copy or large read there before the coordinator
passes on that note. Records check asked by the update: task 1542's fp32 record on the project host
(/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44) holds forward00..03.pt and one `block-ckpt.pt` (not opened yet:
look at its keys at the wake; a resume state of one block is not the 50 block outputs). Task 1659's bf16 record
holds forward00.pt only. So the CPU forward with hooks is still needed unless block-ckpt.pt says otherwise.

Chain: `chain1678` detached at about 20:22 EST; the lock of yyz2-d30u08 was held by task 1673 since 20:15 EST.
Block dumps stay on the box under the lane's out/t1678/<arm>/blocks (about 7 GB an arm).
Not verified before the job: block read time at 243 frames, shard placement (meta.json records it), the soak gate
against a live soak, that arm-O hits the same cache leaf (the code says the leaf name does not depend on its switches).
Ledger: the guard `user_undo` refused an undo text that began like the lane folder's own (change 8450); the entry
names only in/t1678 and out/t1678, relative to the lane folder.

Next step at the wake:
1. Read /home/smarton/fasth3/data/t1678/jobA/rows.json and twin.json: `SELFCHECK ok` and arm-S v00 equal to the
   twin, else the job's rows do not count. Send `ttp note "FIRST: arm S <pcc>, arm O <pcc> against fp32 in frames
   12-42 ..."`, then `ttp obligation progress o569`.
2. Arm O at 0.95 or more: bisect the seven switches in at most 2 more jobs (`CHAIN1678_ALLOW`), then stop with a
   'Proposal: ...' follow-up. Else step 4: after Quad's back note, `WINDOW_WAIT=0 ttp detach chainref1678 --idle-ok
   "..." -- bash tt-project/t1678/chainref1678.sh` (about 125 min at 24 threads), move the device samples (E, B00..B49,
   R*, layout files) to yyz2-c31u02 through the project host, run `cmpblk1678.py` there at nice 19, read the rule.

## Run 6461 (20:35 EST 12-09): job A read; step 4 prepared, waits for yyz2-c31u02

Job A (the one device job so far, c1210-0117-1 on yyz2-d30u08, 20:19-20:22 EST 12-09, rc 0, device closed):
`RESULT1678 S=ok O=ok twinS=equal`. Results fetched to `/home/smarton/fasth3/data/t1678/jobA/` (rows.json).

    forward 1, velocity   12-42     0-11    43-71      all     (PCC, pools of latent frames)
    twin (#1663) / fp32  0.7363   0.9042   0.9386   0.8459
    arm S / fp32         0.7363   0.9042   0.9386   0.8459    as served; bytes-equal to the twin (max abs diff 0.0)
    arm O / fp32         0.7430   0.9041   0.9428   0.8507    the seven switches off
    arm O / arm S        0.9713   0.9884   0.9925   0.9827    the switches do act (rel err 0.24 in 12-42)

Read by RULE-1678.md: arm O is 0.7430 in frames 12-42, far under 0.95: the switchable optimizations of ours do not
explain it. No switch bisect; step 4 (per block) follows. `FIRST:` note sent, obligation progress recorded.

Records check: no per-block outputs of the authors' fp32 forward 1 exist (`t1542/.../block-ckpt.pt` is one resume
tensor of 77690 x 5376 fp32, task 1659 kept forward00.pt only). The CPU forward with hooks has to run.

yyz2-c31u02 is paused (Quad's note 07807f53396ffa4a: tray test, back at the latest about 02:00 EST 12-10). The
coordinator's update: nothing starts, is copied or read there before it passes on Quad's back note.

Done in this run:
- `chainall1678.sh [pull|all]`: step 4 as one detached chain (pull of the device samples to the project host, the
  wait for the pause, chainref1678.sh, the samples to c31u02, the wait for ref/DONE, cmpblk1678.py there, the table
  to `/home/smarton/fasth3/data/t1678/blk/blk1678.json` and `.txt`). Markers in `/home/smarton/fasth3/data/t1678/chainall/`.
- `chainall1678.sh pull` runs detached as `pull1678b` (run 6461): E, B00..B49, R*, layout files and meta.json of both
  arms from yyz2-d30u08, in holds of its lane lock of at most 4 min (at 20:33 EST it was queued behind task 1679's chain).
  It touches no other box. Not needed for the next step: `all` resumes it.
- `probe-go1678.sh`: exit 0 once c31u02's lock is no longer paused, or after 01:00 EST 12-10 (the retry time the coordinator named).

### Next step (exactly)
1. Read the coordinator's update (`ttp steer`): Quad's back note for yyz2-c31u02. Run
   `bash tt-project/t1678/probe-go1678.sh`. If it says the box is still paused (it passed by the clock): start
   nothing; `ttp note` that step 4 has not started; hand off `waiting` with
   `retry_when` `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp lock --probe yyz2-c31u02`, wake_tier light,
   the same next step.
2. Else, from the project root:
   `ttp detach chainall1678 --idle-ok "waits on yyz2-c31u02: the CPU reference forward and the lock" -- bash tt-project/t1678/chainall1678.sh all`
   and hand off `waiting` with the `retry_when` it prints (`ttp detach --check .../chainall1678.rc`), wake_tier
   standard, no next_step. The reference waits on the box for task 1495's render (one render per host) and takes
   about 125 min at 24 threads.
3. The wake after it (standard): read the chain's log (the table is printed at its end; last line
   `CHAINALL1678 done rc=0`) and `blk/blk1678.json`; read the rule on arm S (E >= 0.99 in 12-42; the first block more
   than 0.03 under the block before it; else no single block). Record the files on c31u02 with
   `ttp machines change add yyz2-c31u02 "..." --undo "..." --expires 3d`. If a block is named and budget allows:
   one more job of at most 600 s on yyz2-d30u08 for the op inside it (2 of 3 device jobs are left), from the kept
   F tensors of the block before; else the final hand-off (first line: which of the three ends).
Hand-off cells so far: arm-served 0.7363 / 0.9042 / 0.9386, arm-alloff 0.7430 / 0.9041 / 0.9428, cause open.

## Run 6476 (21:58 EST 12-09): step 4 started on yyz2-c31u02

Coordinator's update of 21:45 EST 12-09 (Quad's note 6558de72a6cc0f93): yyz2-c31u02 is back since 21:37 EST, the pause
is lifted; our forward first, then task 1495's render; the chain removes FastH3's hold file
`/home/smarton/fasth3/data/t1495/hold-yyz2-c31u02` when the forward has ended (also when it failed) and notes it;
budget 70, 3 device jobs stand.

- `pull1678b` ended rc 0 at 21:07 EST: both arms' samples are in `/home/smarton/fasth3/data/t1678/jobA/<arm>/blocks`
  (61 files, 3245 MB each).
- Scripts changed (commit 1c9823709f48, the ignored drivers are tracked now): `jobref1678.sh` has no 22:10 EST gate
  any more (`GO_UTC`, default 21:37 EST 12-09; `HEAD_S` 0); `chainall1678.sh` has `release` (removes the hold file
  after the wait for the forward ends with done or failed, or when the job could not be started and the box says no
  job of ours runs; it stays when the box does not answer or after the 20 h limit) and waits for the forward even
  when arm S's samples did not reach the box.
- Box read at 21:56 EST (read-only): bh-glx-803-c31u02 up since about 20:17 EST, load 2.3, 509 GB memory available,
  607 GB free on /mnt/raid, no folder of ours yet, no render running.
- Started at 21:56 EST: `ttp detach chainall1678 --idle-ok ... -- bash tt-project/t1678/chainall1678.sh all`
  (run 6476; log `tt-project/state/runs/6476/chainall1678.log`, rc file beside it). The forward takes about 125 min
  at 24 threads (estimate from task 1659's bf16 run), so the table is expected about 00:30 EST 12-10.
- 21:57 EST: `CHAINREF1678 started pid=1106615` (job on the box); 21:58 EST its state is `running` (ref1678.py
  loading the model, 501 GB free). Change ledger entry #8809 on yyz2-c31u02 records the folder (undo: rm -rf of it,
  expires in 3 d), so step 2 below needs no second entry.

### Next step (exactly)
1. Wake (standard) once `ttp detach --check tt-project/state/runs/6476/chainall1678.rc` passes. Read the log's end
   (`CHAINALL1678 done rc=0` and the table before it) and `/home/smarton/fasth3/data/t1678/blk/blk1678.json`.
   Check `hold removed:` is in the log (else: is the forward still running? if not, `rm -f` the hold file and note it).
2. Read RULE-1678.md on arm S: E >= 0.99 in 12-42; the first block more than 0.03 under the block before it; else no
   single block. Record the files on c31u02: `ttp machines change add yyz2-c31u02 "task 1678: /mnt/raid/smarton/fasth3-t1678 (reference forward 1 per block, device samples)" --undo "ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1678" --expires 3d`.
3. If a block is named and budget allows: one more job of at most 600 s on yyz2-d30u08 for the op inside it (2 of 3
   device jobs are left), from the kept F tensors of the block before; else the final hand-off (first line: which of
   the three ends; cells arm-served, arm-alloff, cause).
If the chain failed (rc 1): its log's last `FAILED:` line says where; a second start of the same command resumes
from the markers in `/home/smarton/fasth3/data/t1678/chainall/` (delete `ref-started.ok` only if the job on the box
is gone: `bash tt-project/t1678/probe-ref1678.sh`).

## Run 6502 (12-10, from 23:59 EST 12-09): the per-block table is read; the same-input check

- The first chain ended rc 1 (ref1678.py had unlinked its own three index files); fixed (fixidx1678.py/.sh, commit
  e37aabe03ad5), the compare ended rc 0 at 00:01 EST 12-10. The hold file of task 1495
  (`/home/smarton/fasth3/data/t1495/hold-yyz2-c31u02`) was removed at 23:57 EST 12-09 and is absent (looked again at
  00:25 EST after the coordinator's update of 00:20 EST).
- Table: `/home/smarton/fasth3/data/t1678/blk/blk1678.txt` (+ .json). E reads 1.0000 on both arms. Arm S, frames 12-42:
  B00 0.9992, B01-B28 0.9999 down to 0.9969, B29 0.9947, B33 0.9690, B36 0.9472, B39 0.8883, **B40 0.8499 (first fall
  over 0.03)**, B41 0.7963, B42 0.7432, B43 0.6748, B44 0.5972, B45 0.5142, B46 0.4485, B47 0.4359, B48 0.4611,
  B49 0.6139; velocity 0.7363. Arm O (seven switches off) agrees with arm S to 0.005 on every block (B40 0.8549,
  velocity 0.7430): End 1 is out. By the rule: End 2, block 40 first, blocks 41-46 after it.
- What the table cannot say: both runs are free runs, so every device block after the first small difference gets
  another input than the authors' block. 1 - PCC grows about 1.3-1.5x a block from block 29 on (0.0010 at B24, 0.053
  at B36, 0.150 at B40, 0.55 at B46): a block that errs and a model that grows an earlier difference look the same.
- The same-input check (CPU only, no device job; 1 of 3 device jobs used): the authors' code in fp32 goes on after
  block K from the DEVICE's own whole tensor F<K> of arm S (ref1678.py `--must-resume K`, `--last-block`):
  stage tf36 = blocks 37-49 and the velocity from the device's F36, stage tf24 = blocks 25-36 from the device's F24.
  Scripts: `mktf1678.py` (the folder: device F<K> as fp32 in the reference's rows, links to the reference's files),
  `jobtf1678.sh` (on yyz2-c31u02, jobref1678.sh's one-render gate, nice 19, CPUs 40-63), `cmptf1678.py` (table),
  `starttf1678.sh` (remote start | poll | stop), `chaintf1678.sh` (detached chain on the project host: pulls F36 and
  F24 from yyz2-d30u08, pushes them, starts the job, polls, fetches).
  Table columns per block k > K, pools 12-42 | 0-11 | 43-71: free (device / reference), forced (device / the authors'
  blocks on the device's input), carry (the authors' blocks on the device's input / reference).
  Reading: forced near 1 and carry near free = the device's blocks after K do what the authors' do, the fall is an
  earlier difference grown by the model itself; forced near free = the device's blocks after K err themselves.
  B37 of tf36 and B25 of tf24 are one device block alone on the same input.
- If the job waits over 25 min behind another render (task 1495's arm N), the chain sets the stop file and ends 75:
  then the hand-off is End 2 with the caveat above and the check as the one "Proposal: ..." follow-up.
- Next step at the wake: read `/home/smarton/fasth3/data/t1678/blk/tf1678.txt` (and `chaintf/last-poll.txt`,
  `blk/jobtf.log`), judge errs-or-grows, write the final result.json (message for the chat, cells arm-served,
  arm-alloff, cause; no_push), `ttp obligation receipt o569`. New files on yyz2-c31u02 (devF/, tf36/, tf24/, tf1678.*,
  jobtf.log, state-tf, tf.rc, look1678.sh, about 12 GB) lie under the folder of ledger entry 8809 (expires 3 d).

### 00:27 EST 12-10: the chain started again (run 6502)
- The first launch (chaintf1678, pid 4074232) waited for an exclusive hold of yyz2-d30u08, which a post-landing batch of
  ttproject held shared since 00:07 EST. Stopped by its pids; the pull is a read of two files and now asks for a shared hold
  (commit 0081dc1e91a1). Started again as `chaintf1678b` (pid 724211):
  log `tt-project/state/runs/6502/chaintf1678b.log`, rc `tt-project/state/runs/6502/chaintf1678b.rc`.
- A dry run of cmptf1678.py on yyz2-c31u02 with the reference itself as the same-input folder gave forced = free and
  carry = 1.0000 on every row, as it must.
- Next step at the wake: read `/home/smarton/fasth3/data/t1678/blk/tf1678.txt`, `blk/tf36-meta.json` (VCHECK of the velocity from
  the device's F36), `blk/jobtf.log` and the chain's rc (0 done, 75 the turn given up to task 1495's render, else failed);
  judge "errs itself" against "grows an earlier difference" for blocks 37-49 and 25-36; then the final hand-off.

## Run 6517 (01:59 EST 12-10): the same-input check is read; final hand-off

- Chain `chaintf1678b` ended rc 0 at 01:59 EST 12-10 (tf36 done 01:19 EST, tf24 done 01:59 EST). Nothing of this task
  runs on yyz2-c31u02 (process list at 02:05 EST: none of ref1678/jobtf1678/cmptf1678); its folder holds 31 G under
  ledger entry #8809 (expires in 3 d). Task 1495's hold file `hold-yyz2-c31u02` is absent (looked again at 02:03 EST).
- Tables, copied into this folder: `table-blk1678.txt` (the two free runs, per block) and `table-tf1678.txt` (the
  same-input check). Originals: `/home/smarton/fasth3/data/t1678/blk/`.
- Same-input check, frames 12-42 (pools 0-11 and 43-71 read the same way):
  - One device block alone on the same input: block 25 1.0000, block 37 0.9996 (block 0, whose input E is equal on
    both sides, 0.9992).
  - From the device's output of block 24 (0.9990 against the reference): the authors' own blocks 25-36 end at 0.9555
    at block 36; the device's free run reads 0.9472 there; the device against the authors' blocks on its own input 0.9904.
    So 1 - PCC 0.0010 at block 24 becomes 0.0445 at block 36 inside the authors' code alone; the device's own blocks
    25-36 add 0.0096.
  - From the device's output of block 36 (0.9472): the authors' own blocks 37-49 read 0.8527 at block 40 (device
    0.8499), 0.4399 at block 47 (device 0.4359), 0.6159 at block 49 (device 0.6139); the device against the authors'
    blocks on its own input stays at 0.9981 at block 40 and 0.9637 at its lowest (block 48).
  - Velocity, all video rows: the authors' blocks 37-49 on the device's block-36 output read 0.8470 against the fp32
    reference (VCHECK in tf36-meta.json); the device's own velocity reads 0.8459.
- Reading. By RULE-1678.md (free runs, arm S): End 2, block 40 first (0.8883 to 0.8499), blocks 41-46 after it; End 1
  is out (arm O 0.7430 against the line 0.95). The same-input check, which the rule does not cover, says block 40 and
  its neighbours do not err themselves: the authors' own blocks fall the same way from the device's input. The fall is
  the model's own growth (about 1.4x a block from block 29) of small differences that are there by block 24 (0.001)
  and that every device block adds to (0.0000-0.0008 a block on the same input).
- Not run: the op bisect inside block 40 (2 of 3 device jobs left). It would look for a fault the same-input check
  shows is not there. What would say more is in the one follow-up of the hand-off (Proposal: the settings that have
  no switch, patched in the driver as task 1196 did at 448x256).
- Not known: one seed (44), one forward (1), one request (ex4, 243 frames, 1344x768); where the 0.001 at block 24
  comes from (block 0's own 0.0008 carried, or blocks 1-24 together); whether the settings without a switch (attention
  product without fp32 accumulation, to_out and ff2 HiFi2 with approx mode, bf16 weights and stream) bring the device
  to the bf16 CPU row (0.9605) when raised.
- Device jobs: 1 of 3 used (job A, c1210-0117-1 on yyz2-d30u08, 20:19-20:22 EST 12-09). No Slurm job.
