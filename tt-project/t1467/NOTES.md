# Task 1467: Beanfield device lane through tt-buddy's broker (state at 05:53 PST 12-08, run 5610)

## Where it stands
- Step 1 (release): DONE 17:34:46 PST 12-07. Our direct claim on yyz2-d35u08 was handed back (reply note
  89e97c0c578a2c8f to tt-buddy, note 48f4286c81c09a7c to Quad).
- Step 2 (broker on): tt-buddy's tt-device-mcp broker is on yyz2-d35u08 since about 18:56 PST 12-07 (tt-buddy's ledger
  entry 8086; recovery and automatic power cycle armed by tt-buddy, entries 8090/8100/8115: a job the broker has to
  kill may get a reset from the broker, so every job of ours ends itself inside its budget).
- The route from blx04 is back (forward on 127.0.0.1:2253). Run 5610, 12-08: gate yes 05:27 PST; the Flash stage of
  20:19 PST 12-07 had never reached the box, so it was sent again at 05:32 PST (tar over ssh, start-d35u08.sh):
  port tree $T/tree-ddc859a8060c done 05:32 PST, Flash weights fl2va_bf16 and ref2va_bf16 downloaded and checked by
  sha256 (DONE flash ref2va_bf16 at 05:37 PST), tasks/t1467/flash.sh and bin/job1467.sh on the box.
- CPU preflight on the box passed 05:33 PST: `bash -n` of both scripts, `holders: none`, and
  `pytest --collect-only -k test_t1205` in the job's environment collected 1 test (test_t1205[blackhole-4x8]).
- Step 3 and 4 RUN DETACHED: `tt-project/t1467/lane1467.sh` (now `ttp detach lane1467b` of run 5610, started
  05:46 PST 12-08 with LANE1467_ADOPT=fl1t0541, CHAIN1467_LAST=1796742900 = 07:15 PST 12-08, BOX1467=yyz2-d35u08).
  It does: A watch the Flash job fl1t0541 (broker job 025, started on the chips 05:41:46 PST, ends by itself by
  05:51 PST), then `rows1467.sh` posts `ROWS lane beanfield broker` (2 parts) once a job ended with rc 0 or 7;
  B the spec's ErosMax twin (`clip` job, plan ex4fl-10-f4-eu-s44, up to 3 jobs), fetch1467.sh and cmp1452.py rows
  against /home/smarton/fasth3/data/t1452/twin.npz; C the Flash twin to its end (chain1467.sh, 5 jobs in all).
  It waits on the owners' files between steps (Quad's row at 05:38 PST: free until Quad's task at 06:04 PST).
  Files, all under /home/smarton/fasth3/data/t1467/chain: lane.log, lane-state (written at the end), lane.pid,
  <tag>.log per job, rows-1.txt, rows-2.txt, rows-posted, eros/srv-ex4fl-10-f4-eu-s44.{npz,json}, eros/pair.jpg,
  twin-eros.txt, fetch-eros.log, state and fetch.log (the Flash chain, with its TWIN line).
  Wake probe: `bash tt-project/t1467/wait1467b.sh` (exit 0 once lane-state is there or the driver is gone).
- What went wrong at 05:42 PST (first driver, `ttp detach lane1467`): run1467.sh read the broker's line
  `Status:  running  [PREEMPTABLE 10min]` as an unknown state and gave up with rc 98 after 40 s, while broker job
  025 kept running. The driver took that as a failed job, posted no ROWS note, and queued a second job behind it
  (clip e1t0542, broker job 026, start limit 120 s). I stopped the driver by its pid at 05:43 PST and wrote
  $T/jobs/_run/e1t0542/cancel at 05:45 PST: job 026 ends itself with code 75 when the broker starts it and opens
  no chip. Fixed: run1467.sh takes the first word of the Status line; chain1467.sh has CHAIN1467_ADOPT=TAG and
  lane1467.sh LANE1467_ADOPT=TAG (watch a job that is already in the broker, send nothing new). The first log is
  kept as chain/fl1t0541.first.
- Known gap: `job1467.sh holders` printed `holders: none` at 05:42 PST while job 025 of ours ran (it had not opened
  the chips yet). What keeps two jobs of ours apart is the exclusive `ttp lock BOX` held by run1467.sh until the
  job's rc is read; with the parse fixed that holds again.

## Results so far (12-08, PST)
- First job through tt-buddy's broker on yyz2-d35u08: Flash, tag fl1t0541, broker job 025, on the chips 05:41:46,
  DONE 05:46:35, rc 0, broker Runtime 294.1 s, chips 33 before and after, none left open.
- `ROWS lane beanfield broker` posted in 2 parts at 05:50 (rows-1.txt, rows-2.txt, markers *.sent, rows-posted).
- Flash twin: SAME. The box clip (record chain/bdev1-ex4s-n243-f6-e-s44.json, tree ddc859a8060c, seed 44, 6
  forwards, 243 frames 1344x768) has latent_sha256 159226131eb4ea20 and frames_sha256 29748527ff2509df..., equal to
  blx04's clips of the same token from task 1474 (flashd1, job 756, port head 5335e68f5e7e, the parent line of
  ddc859a8060c) and task 1463 (mhost1). The chain's own TWIN line says `differs` because its default twin was task
  1463's mdevb1 (older head 10155687b2b4, another mix arm): that is code, not the box. Lines: chain/twin-flash.txt.
- Broker job 026 (clip e1t0542, queued by mistake at 05:42): cancel file written 05:45; its end still to be read.
- ErosMax twin (spec step 3): clip job e1t0550 = broker job 027, queued 05:50:25 (position 0), budget 570 s.

## Exact next step (the wake after the driver ended)
1. `cat /home/smarton/fasth3/data/t1467/chain/lane-state; tail -n 30 .../lane.log | cut -c1-300`.
2. rows-posted missing though a job ended with rc 0 or 7: `bash tt-project/t1467/rows1467.sh yyz2-d35u08 TAG RC
   /home/smarton/fasth3/data/t1467/chain "<what the job was>"` (it posts only the parts not sent yet).
3. twin-eros.txt there: read its rows (frames 0, 8, 24, 120, 240, the whole-file sha256, the record fields), open
   eros/pair.jpg, and post the twin row as a second note (`ROWS lane beanfield broker twin`), ending `[Authored by AI]`.
   The Flash TWIN line of chain/state goes in the same note; blx04's Flash twin (task 1463 job 716) may be from an
   older port head, so a difference there may be code, not the box.
4. A step that did not run because an owner's file said no: start the driver again with a new CHAIN1467_LAST
   (it skips what is done: rows-posted, the fetched ErosMax file, a `done` chain state).
5. Then `ttp obligation receipt o569`, and yyz2-d26u02 (base folder only, unchecked) as a follow-up.

## What is staged (T = /mnt/raid/smarton/fasth3-dev1452 on each box)
yyz2-d35u08 (ledger entries 7948, 8000 from task 1452; 8146 from this task, ends 2026-12-21):
- VERIFIED by task 1452: $T/tt-metal-74d30a3909cd (ltx-rt 74d30a3909cd source with blx04's built files), $T/venv,
  $T/models/minimax-h3 (base parts), ErosMax v1.0 low-step weights and the learned upscaler, $T/cache/{jit,dit}.
- ON THE BOX since 05:32-05:37 PST 12-08 (sent from /home/smarton/fasth3/data/t1467/stage with start-d35u08.sh; the
  12-07 send had not arrived): $T/models/flash/{fl2va_bf16,ref2va_bf16} (HyperFlow Flash from public Hugging Face
  VideoRebirthAI/hyperflow-h3-flash by curl, no token, sha256 against $T/in/SHA256SUMS.flash; markers
  $T/DONE-flash-fl2va_bf16 and $T/DONE-flash-ref2va_bf16; log $T/hf-flash.log), and the port's Python tree
  $T/tree-ddc859a8060c (8 files of branch t1463-land at ddc859a8060c, the head after its 19:56 PST fix, laid over the
  74d30a3909cd Python tree; built files stay those of 74d30a3909cd; marker $T/DONE-port-ddc859a8060c; log
  $T/port.log), $T/tasks/t1467/flash.sh, lane scripts in $T/bin (job1467.sh, flash1467.sh, setup1467.sh,
  drive_flash1467.py).
- NOT STAGED: the author's tree (pshah/hyperflow-flash at 4bf18ea1f153). setup1467.sh has a mode for its source
  (`setup1467.sh srca SECS`, from public GitHub into $T/tt-metal-4bf18ea1f153) but it was not run there, and it has
  no built files of its own on the box. Local copy on blx04: /home/smarton/fasth3/data/t1445/tree-4bf18ea1f153.
yyz2-d26u02 (ledger entry 8128, ends 2026-12-21):
- Base lane folder sent 19:46 PST (send1467b of run 5397, exit 0): tree 74d30a3909cd with built files, sfpi, venv,
  MiniMax-H3 base parts. Flash weights, port tree (the local stage held port 5335e68f5e7e at 19:50 PST, the older
  head), markers there: NOT CHECKED after the send.

## The broker call and the job line
On the box the job is queued as (run1467.sh does this):
  cd $T && tt-device-mcp run-bg 'bash $T/bin/job1467.sh own TAG BUDGET t1467/flash.sh NOT_AFTER' -w $T -t BUDGET+30 --preemptable
From a worker run on blx04 (gate on both owners' files, occupancy, holders check, lock, detached):
  BOX1467=yyz2-d35u08 bash tt-project/t1467/start1467.sh own TAG 570 t1467/flash.sh
  (TAG a-z0-9, new for each job; BUDGET 150..570, never more; exit 7 = stopped on its own time, send again with a
  new tag; another task's script goes under $T/tasks/<its folder>/ and gets T1467_T, T1467_JOB, T1467_JOBDIR,
  T1467_DEADLINE.)
The model-free chain for the Flash twin (up to 5 jobs, fetches the clip, prints a TWIN line):
  CHAIN1467_LAST=<epoch> BOX1467=yyz2-d35u08 ttp detach chain1467 --idle-ok "waits on the box's broker job" -- bash tt-project/t1467/chain1467.sh
  state: /home/smarton/fasth3/data/t1467/chain/state (done|cap|max|gate|occupancy|holders|failed), chain.log there.
Environment of the Flash job (flashtask1467.sh = $T/tasks/t1467/flash.sh; B=$T/tt-metal-74d30a3909cd,
W=$T/tree-ddc859a8060c, O=$T/out):
  env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$O/home TMPDIR=$T/tmp/job LANG=C.UTF-8
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3
  MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_FLASH_PATH=$T/models/flash
  MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
Flash twin plan: label bdev1, plan wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44 (twin of blx04 clip
mdevb1-ex4s-n243-f6-e-s44, task 1463 job 716). ErosMax twin of the spec: plan ex4fl-10-f4-eu-s44 against
/home/smarton/fasth3/data/t1452/twin.npz (frame file sha256 01dc79d6e15911a1, latent_sha256 aaceb484c11d1c71).

## Limits (unchanged)
Device jobs only through tt-buddy's broker; no reset, no power, clock, voltage or PCIe change; hugepages as they are;
files only under /mnt/raid/smarton; never 1200; at most 570 s a job (-t at most 600); both status files re-read
before each job; leave at once when asked; a chip error: stop, leave, tell Quad and tt-buddy, reset nothing;
seconds read on a Beanfield box are never set beside blx04 rows.
