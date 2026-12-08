# Task 1452 notes (Beanfield device lane, box yyz2-d35u08)

## State at 16:06 PST 12-07 (run 5330)
- Route: direct device jobs over ssh under an exclusive `ttp lock yyz2-d35u08`, box claimed with tt-buddy's box-claim
  (13:38 PST). Gates before every device job, both must hold: Quad's
  /home/smarton/quad/results/yyz2-803/box-status.tsv row d35u08, column others_device_ok starts with `yes`; tt-buddy's
  /home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json entry yyz2-d35u08 has device_jobs true
  (refreshed every 10 min, at :01, :11, ...). Tell Quad (ttp note --to Quad) and tt-buddy each start, Quad each end.
- Lane (coordinator, 13:00 PST): one ErosMax clip, task 1422's srv-ex4fl-10-f4-eu-s44, tree ltx-rt 74d30a3909cd.
  Files of this lane: stage1452e.sh, send1452.sh (blx04); setup1452e.sh, imp1452e.py, drive1452.py, job1452e.sh
  (box, in /mnt/raid/smarton/fasth3-dev1452/bin). stage1452.sh, setup1452.sh, imp1452.py, job1452.sh are the older
  Flash/broker versions: not used.
- On the box, /mnt/raid/smarton/fasth3-dev1452 (116G, /mnt/raid 722G free), DONE-<step> files say what is finished:
  eros (v1t.safetensors, sha ok), src, bundle, sfpi, venv, check (imports, 0 device paths opened), parts (base
  model parts 73G from public HF, sha ok at 15:26 PST), upscaler. Ledger entry #8000 covers the folder.
- Staging is complete (15:45 PST): all eight DONE files exist, the upscaler too. The upscaler was fetched on the box
  from its public source (huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler, sha256 6e0f3569..., into
  dl-upscaler/) and task 1104's checked copy re-made from it by bin/ups1452.py with bin/ups-header.bin (the first
  28464 bytes of our copy); the result has our sha256 e45171c8... (step `setup1452e.sh upsdl`, rc 0). The slow
  copy from blx04 (send1452.sh) is no longer needed. fin1452: rc 0 at 15:26:53 PST (collect check, 1 test).
  The exclusive lock was tested with a no-op (rc 0).
- Gate check, read only: `bash tt-project/t1452/gate1452.sh` (exit 0 = both owners' files allow a FastH3 device job).
  Why it read no on 12-07: 15:08-15:21 PST my copy slowed logins; 15:33-15:40 PST the shared ssh tunnel from blx04
  was full of several projects' copies (logins 21-35 s against the 25 s reach checks; box load 2.3); from 15:47 PST
  Quad's CPU-only suite shards run on the box (/mnt/raid/smarton/quad-suite-pool/run.fg.*, load 123 at 15:46 PST)
  and Quad's file reads "no: Quad smoke process pid 712192 (no Quad task found) running" (most likely the shard's
  stub smoke). Asked Quad: notes f84adbbaadf1c01f (reach limit) and d58d9570932a33bc (shards off the lent box, or
  not counted); tt-buddy: 817cecd29f4a5990. A login over a live master connection takes 5 s, a new one 20-90 s.
- Read-only look before each start: `ssh yyz2-d35u08 'bash /mnt/raid/smarton/fasth3-dev1452/bin/job1452e.sh holders
  h1'` prints who holds a chip (same account: by open file or a chip tool as the command; other accounts: by
  command line), the chip count (33 = 32 chips + by-id) and the load. 15:49 PST: holders none.
- Device jobs. One command from a worker run, in /home/smarton/fasth3/tt-metal:
  `bash tt-project/t1452/start1452.sh build b1 570` (then `build b2 570` ..., at the end `clip c1 570`). It checks
  the gate, looks read-only that nobody holds a chip, tells Quad and tt-buddy the start, and starts
  `ttp lock yyz2-d35u08 -- ssh yyz2-d35u08 'bash /mnt/raid/smarton/fasth3-dev1452/bin/job1452e.sh MODE TAG 570'`
  with `ttp detach dev<TAG>`; it prints the retry_when (the run folder's dev<TAG>.rc). After each job: read
  dev<TAG>.log capped (tail -c 900), send Quad the end with the box's state, `ttp note` the step.
  Exit 0 done, 7 stopped on time (run again, new tag: it goes on), 6 failed, 4 chips held by someone, 75 our own job
  runs, 3 inputs missing. build jobs until all weight-cache leaves exist (cut jobs keep their tensors in
  cache/dit/.../.<leaf>.t1452-staging), then `job1452e.sh clip c1 570` (needs DONE-upscaler).
  Unmeasured on the box: device open (HugePages_Free reads 0), torch state-dict load time, cold kernel cache.
  If the device does not open or a chip errors: stop, change nothing, tell Quad (note --reply 576136803e740854).
- Then the comparison (script tt-project/t1452/cmp1452.py, numpy + PIL, written 15:56 PST, compiled, not run yet):
  1. first the records: the box's $T/out/srv/srv-ex4fl-10-f4-eu-s44.json against $T/in/twin/ (noise_sha256 must be
     equal: same noise; latent_sha256 aaceb484c11d1c71 and crc32 ae80a7e9 equal = the same clip bit for bit).
  2. if they differ: on the box (CPU, cores 0,3,32,35, nice 10, no lock needed for the device but no job running)
     `$T/venv/bin/python -I $T/bin/cmp1452.py pick $T/out/srv/srv-ex4fl-10-f4-eu-s44.yuv $T/out/box.npz` (copy
     cmp1452.py into $T/bin first, a few kB); on blx04 `tt-project/harness/bin/fasth3-cpu python3 -I
     tt-project/t1452/cmp1452.py pick /home/smarton/fasth3/data/t1422/out/srv/srv-ex4fl-10-f4-eu-s44.yuv
     /home/smarton/fasth3/data/t1452/twin.npz` (seconds of CPU); bring box.npz back (about 5 MB, once, under
     `ttp lock --shared yyz2-d35u08`, never the 376 MB yuv); `cmp1452.py rows twin.npz box.npz
     /home/smarton/fasth3/data/t1452/pair.jpg` prints the rows (PSNR of Y, luma, fur and sign detail at frames
     0, 8, 24, 120, 240; frame-to-frame change of the sign, leaves and fur windows) and writes one crop pair to look at.
  Post `ROWS lane beanfield smoke` (rows, the box's seconds as that box's, box state after), `ROWS lane beanfield
  ready` (the start1452.sh line and the plain lock + ssh line, limits, what a job must not do),
  `ttp obligation receipt o569`.
- Gate at 15:58 PST: Quad's file says yes since 15:54 PST (free until 20:21 PST, then Quad's own run); tt-buddy's
  list was last written 15:47:45 PST and still says no (it counted Quad's CPU-only shards, gone since 15:53 PST).
- Notes sent: Quad 06f2d43aecbcc15a, tt-buddy 491b0282fac71f2a (staging); the three above; eta rows at 14:5x,
  15:25 and 15:45 PST. Texts of the later ones: tt-project/t1452/notes/.

## The 16:00 PST update (run 5330) and the fallback box

- (1) yyz2-c31u02: done 16:02 PST. One read-only ssh: no /home/smarton/fasth3-ref*, no process of ours; Quad told
  by reply 137df4a99ee865b5 to its note e9358fee081bff5e.
- (2) Fallback yyz2-d26u02 (tt-buddy's note 02533a6882403195): device jobs there only through tt-buddy's broker
  (`tt-device-mcp run-bg` on the box, one job at a time, queued), no claim, no direct job. Use it "if yyz2-d35u08
  still reads no at 16:30 PST or is asked back". Not started: at 16:06 PST the condition is not met.
  The wait probe passes when the gate opens or at 16:30 PST (epoch 1796689800), whichever is first.
  At the wake: `bash tt-project/t1452/gate1452.sh`. Yes: `bash tt-project/t1452/start1452.sh build b1 570`.
  No, and 16:30 PST is past: stage on yyz2-d26u02 (below) and keep reading the gate; yyz2-d35u08 is fully staged,
  so if its gate opens during the staging, its first job runs there at once.
- yyz2-d26u02, read only at 16:03 PST: bh-glx-803-d26u02, /mnt/raid 21T (21T free), / 453G free, 64 CPUs, load 2.9,
  32 chips, HugePages_Free 0; /mnt/raid/smarton holds cache, leftover-logs, pip-cache, tt-device-broker-stage,
  ttproject-cache (not ours: never touch); our Mystic CPU render of task 1437 runs in /home/smarton/fasth3-ref1437
  at nice 19: never stop, renice or re-pin it, and read which cores it holds before choosing ours.
  Broker: /usr/local/bin/tt-device-mcp (run-bg [-w DIR] [-e ENVFILE] [-t S] cmd; status; logs); queue empty, 12 jobs
  so far. Its help says: a job that returns 0 gets no check; a SIGKILL means a device reset by the broker. So our job
  must end by itself well inside -t and return 0: submit as
  `tt-device-mcp run-bg -t 600 'bash /mnt/raid/smarton/fasth3-dev1452/bin/job1452e.sh build b1 540; rc=$?; echo
  job1452e rc=$rc; [ $rc = 7 ] && exit 0; exit $rc'` (exit 7 = stopped on its time, tensors kept, is no fault).
  Unknown there: whether the broker itself keeps the chips open (job1452e.sh would then exit 4 on its holders
  look: run `job1452e.sh holders h1` first and fit the look), and how the broker masks devices for a job.
- Staging there, as on yyz2-d35u08 (the scripts take the box as an argument; setup1452e.sh has no box name):
  1. `ttp occupancy yyz2-d26u02 --step test`; lsblk and df on the box; `ttp machines change add yyz2-d26u02
     "FastH3 task 1452: staging folder /mnt/raid/smarton/fasth3-dev1452 for device jobs through tt-buddy's broker"
     --undo "ssh yyz2-d26u02 rm -rf /mnt/raid/smarton/fasth3-dev1452" --expires 3d`; tell Quad and tt-buddy.
  2. `bash tt-project/t1452/stage1452e.sh pack` (job1452e.sh changed at 16:04 PST: it now accepts both boxes; the
     copy on yyz2-d35u08 is the earlier one and works there), then `stage1452e.sh send yyz2-d26u02` detached: 46 MB,
     the only copy through the tunnel (it slows logins to every Beanfield box while it runs: one at a time).
  3. on the box, detached (`ttp detach --remote`): `setup1452e.sh eros` (40 GB from Hugging Face, public),
     `rest`, `fin`, `upsdl`; all else comes from public sources on the box. On yyz2-d35u08 this took 14:33-15:45 PST.
- (3) `ROWS lane beanfield ready` with the exact submit line once a lane's smoke clip matches.
- tt-buddy asked again (note 2308be54c90579f9, 16:02 PST) for a longer reach check: its 15:59 PST check read
  "no answer within 25 s" while Quad's file said yes and the box was idle. Its checks run about 1.5 min before the
  list is written (15:47:45, 16:00:42 PST: next about 16:13:40): make no ssh call of ours in those minutes.

## The first device job (run 5330, 16:07 PST 12-07)

- Gate turned to yes at about 16:07 PST (tt-buddy's list, after note 2308be54c90579f9; Quad's file yes until 20:21 PST).
- `bash tt-project/t1452/start1452.sh build b1 570` at 16:07:38 PST: holders none, chips 33, load 2.43; Quad told
  (note 372cc9f1c983d1aa), tt-buddy's copy queued (1e3b5c3db284c49f); detached as devb1 (pid 4128901).
  Log tt-project/state/runs/5330/devb1.log, rc file tt-project/state/runs/5330/devb1.rc; on the box
  /mnt/raid/smarton/fasth3-dev1452/jobs/b1/run.log and out/srv/setup.jsonl. It ends by itself by 16:18 PST.
- Next step, at the wake: `cat` the rc file, `tail -c 900` the log. Send the end note to Quad and tt-buddy (box-after
  line: chips, still open, load). Then by rc:
  7 = stopped on its time, tensors kept: `bash tt-project/t1452/start1452.sh build b2 570` (it reads the gate and
      the holders itself and sends the start notes), hand off waiting on the retry_when it prints;
  0 with "DONE build": `bash tt-project/t1452/start1452.sh clip c1 570`;
  6, or the device did not open, or a chip error: stop, change nothing, no reset; `ttp note --reply
      576136803e740854` with the error lines (first error line and the last 20 log lines), post it;
  4 = chips held by someone else: no job, wait and read the gate again.
- Once the first job shows how much one job builds: the remaining build jobs may run as one detached chain
  (gate, job under the lock, end line; stop at the first rc other than 7) with one start and one end note to Quad for
  the series, instead of one worker run per job. Not written yet.
- The fallback (yyz2-d26u02) is not due while the gate says yes; it is due if the box is asked back.

## The chain (run 5330, started 16:11 PST 12-07)

- `tt-project/t1452/chain1452.sh 2 8 570`, detached as chain1452 (pid 324216) with CHAIN_AFTER=<run 5330>/devb1.rc:
  it waits for job b1's result file, and if b1 stopped on its own time (rc 7, "STOPPED on time") it runs build b2..b9
  one at a time until "DONE build", then clip c1 (c2, c3). b1 rc 0 with DONE build: straight to the clip. Anything
  else: one note to Quad and tt-buddy, no job, exit 94.
- Before each job: no stop file, clock before 19:40 PST, gate1452.sh says yes (a no is read again each minute for up
  to 16 min, then exit 92). Each job under the exclusive lock, at most 570 s. A job cut by its time limit instead of
  its own stop ends the chain (93). One start and one end note to Quad and tt-buddy for the series (the chain sends
  them). After each job: `ttp progress report result --key <tag>`.
- Log tt-project/state/runs/5330/chain1452.log, rc tt-project/state/runs/5330/chain1452.rc (0 = clip rendered,
  7 = cache not whole after 8 more builds, 4 held, 6 failed, 75 lock busy, 90 stop file, 91 clock, 92 gate, 93 cut by
  the time limit, 94 first job not as planned, 124/255 link to the job lost).
- Stop it: `touch tt-project/t1452/chain.stop` (no further job) or `ttp detach --stop chain1452` (the running job
  ends too). If Quad asks the box back: stop it, tell Quad, go to the fallback box.
- The wake reads the rc and log, then the "Then:" recipe above (records, cmp1452.py, rows smoke and ready, receipt).
- Dry-run of the chain against stand-ins passed at 16:11 PST (rc 7 then DONE build then a clip cut by its limit: 93).

## Run 5358 (16:30-16:55 PST 12-07): why the first chain stopped, the fixes, the clip chain

- chain1452 (run 5330) ended rc 92: from about 16:16 PST Quad's file read `no: Quad run.sh process pid 1519725
  (no Quad task found) running` (a Quad-run no: it stops a job). Both files read yes again from 16:47 PST
  (Quad's row stamped 16:37 PST, tt-buddy's list 16:47 PST, `quad_until` 17:41 PST).
- Job b1 (rc 0, "DONE build") had built four leaves and then failed its clip try: `FileNotFoundError ...
  vision_tower/TP4_0_SP8_1_mesh4x8_bf16_cc5d3b7bfd6a2/pos_embed.weight.pt`. Cause: my own driver. Its resumable
  writer wrote the tensors one by one and skipped the Qwen3-VL vision tower's own `save()`, which adds that file.
  Fix (drive1452.py): a leaf whose class, or a child's, overrides `Module.save` is written by the tree's writer in
  one go. The bad leaf was removed on the box at 16:47 PST (folder 207G); the clip job builds it again (about 2 s to
  write; the non-build `load` forces only the transformer to be a cache hit).
- job1452e.sh: old `*.error` files move to the job's folder before a run; any `.error` after a run is exit 6;
  "DONE clip" needs the clip's `.json`. Both files installed on the box (sha256 d005ed45d07777ab, 478b3eeed54f3b0d).
- The access bridge's forwarded ports (127.0.0.1:2253) dropped at about 16:36-16:38 and 16:41-16:42 PST, back within
  a minute each time. A job in the foreground of an ssh call gets HUP then and stops. New `run1452.sh MODE TAG
  BUDGET`: starts job1452e.sh on the box in a session of its own (output, rc and pid in $T/jobs/_run/TAG/), reads the
  rc every 20 s, passes a TERM on; `run1452.sh stop TAG` ends the job. The chain's `one()` calls it under the lock.
- Clip chain: `ttp detach chain1452b ... env CHAIN_AFTER=tt-project/state/runs/5330/devb1.rc bash
  tt-project/t1452/chain1452.sh 2 8 570` at 16:50 PST (run 5358): straight to clip c1 (c2, c3 while rc 7), no start
  after 19:40 PST. Log and rc: tt-project/state/runs/5358/chain1452b.{log,rc}. Gate reading acted on: both files yes.
- Compare, by script: `final1452.sh <chain rc file>` (detached as final1452 in run 5358; waits for the chain's rc):
  picks frames on the box (CPU, nice 19, under our job lock), brings box.npz and the record back, prints the record
  compare and cmp1452.py's rows to /home/smarton/fasth3/data/t1452/final.out, crop pair pair.jpg there. The twin's
  pick is done: /home/smarton/fasth3/data/t1452/twin.npz (243 frames, yuv sha256 01dc79d6e15911a1).
- The wake: read final.out (capped) and look at pair.jpg; then `ROWS lane beanfield smoke`, `ROWS lane beanfield
  ready` (submit line: `ttp lock yyz2-d35u08 -- timeout -k 10 720 bash tt-project/t1452/run1452.sh clip TAG 570`
  after `bash tt-project/t1452/gate1452.sh`), `ttp obligation receipt o569`. Chain rc 7/93: start it again for c2
  (same line, the jit cache is warmer). Chain rc 6: read $T/jobs/c1/run.log on the box (first error line).

## Run 5367 (16:58-17:15 PST 12-07): the smoke row, the ready row, the lane as it stands
- Smoke (posted as `ROWS lane beanfield smoke`): chain job c1 ended rc 0 (pytest 1 passed, 340 s); `final1452.sh` rc 0.
  /home/smarton/fasth3/data/t1452/final.out: every record field the same as the blx04 twin (task 1422's
  srv-ex4fl-10-f4-eu-s44: noise sha256, latent sha256 aaceb484c11d1c71, crc32 ae80a7e9, 243 frames, 4 forwards, euler,
  sigmas 1.0, 0.97297, 0.92308, 0.8, 0.0); the whole frame file is identical (sha256 01dc79d6e15911a1), PSNR(Y) 99.0 dB
  (the script's value for equal frames) at frames 0, 8, 24, 120, 240; pair.jpg (frame 24, fur and sign crops) looked at.
  The box's render seconds are in final.out as box-only: not a result beside blx04 rows.
- Box after the job (17:00 PST): holders none, 33 chip entries, none open, no process of ours; nothing reset or changed.
- Ready (posted as `ROWS lane beanfield ready`, 3 parts, texts in tt-project/state/runs/5367/ready/p1..p3.txt):
  - job line: `bash tt-project/t1452/start1452.sh clip TAG 570 [PLAN]` (gates, read-only holders look, start notes to
    Quad and tt-buddy, then detached `ttp lock yyz2-d35u08 -- timeout -k 10 720 bash tt-project/t1452/run1452.sh clip
    TAG 570 [PLAN]`). start1452.sh now goes through run1452.sh (the job survives a bridge drop) and takes a PLAN;
    its guards were tested (bad tag rc 2, budget 571 rc 2), its new last line was not run end to end as one command:
    the lock + run1452.sh line itself is what the chain ran for job c1, and run1452.sh with a PLAN was run in the
    read-only holders mode (rc 0).
  - back to blx04: `ttp lock --shared yyz2-d35u08 -- bash tt-project/t1452/fetch1452.sh PLAN [OUT_DIR]` (new; tested
    on the smoke clip at 17:06 PST: 88 s, the npz and the record equal to box.npz and box.json).
  - limits as in the note; Quad's own run on the box is due 17:42 PST 12-07 (the gate decides each start).
- Quad and tt-buddy told (queued notes f8ecf8bac60a3807, 5530a8bc3f8b21dd): the lane is used by FastH3's device tasks,
  claim and folder kept until 2026-12-10, released sooner if they ask.
- Left for whoever ends the lane: at the ledger end (#7948, #8000: 2026-12-10) or when the device tasks are done,
  `ssh yyz2-d35u08 rm -rf /mnt/raid/smarton/fasth3-dev1452` after looking at it, `ttp machines change close` both,
  and tt-buddy's `box-claim yyz2-d35u08 FastH3 --release`.
- Not staged: HyperFlow Flash (the 13:00 PST change put ErosMax v1t on the lane), other cases' pictures, other shapes.
