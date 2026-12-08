# t1496: Flash dense attention op split into phases (kernel cycle sums)

No push (a measurement). At most 2 device jobs (one 10 s, one 15 s). Never edit `tt-project/worktrees/t1442-build` (B).

## State 02:55 PST 12-08 (run 5554): research done, nothing built or submitted yet

Reuse of task 1491 (`tt-project/t1491/`): `run1491.sh` (env, guards, `check` mode = pytest --collect-only), `chain1491.sh`,
`blx04-submit.sh`, `drive_flash1491.py` (test `test_t1205`), `prof1491.py` (op-id hooks, Stop at `SectionStart audio`, env
`T1491_PROF_STOP`). B = `tt-project/worktrees/t1442-build` (HEAD 74d30a3909cd), W = `/home/smarton/fasth3/data/t1491/tree-a918af9bf47e`.
Profile arm env: `T1474_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 TT_METAL_STREAMING_PROFILER=1 ..._OPS_CSV=... ..._FIFO_MB=32
T1491_PROF=prof1491.py`, `MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0`, plans `pr2=ex4s-n243-f6-e-s44` (10 s), `pr3=ex4s-n362-f6-e-s44` (15 s).
Job 030 (10 s, warm profiled cache): load 46 s, Stop 85 s after load, mesh close 130 s; capture 127,009,171 frames = 20,977 MB;
the ops-csv consumer missed 9.78 GB (forwards 1-3 partial, 4-6 whole). Cold profiled kernel cache = 227 s of compile.

Numbers to match: attention 1,476.4 ms of a 2,206.5 ms profiled forward at 10 s (unprofiled 2,225), 3,355.1 of 4,399.1 at 15 s (4,413).

## Design

1. Private kernel root S: `python tt-project/t840/mkroot840.py $B /home/smarton/fasth3/data/t1496/root
   ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels=<patched copy>`; run with `TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S`,
   own `TT_METAL_CACHE`, cwd = a folder with no `ttnn/` (cwd is searched before the root). A new root recompiles every kernel.
2. Header `t1496_prof.hpp`: static cycle sums per slot (`RISCV_DEBUG_REG_WALL_CLOCK_L[0]`), one
   `DeviceTimestampedData("T1496", slot<<56 | count<<32 | cycles)` per slot at the end of `kernel_main`, active under
   `PROFILE_STREAMING` on TRISC UNPACK, NCRISC and BRISC. (`t840/t767_prof.hpp` is compiled out under PROFILE_STREAMING.)
   Compute marks need `ckernel::tensix_sync()` before each ADD (overhead = its own bucket).
3. Zone CSV (`TT_METAL_STREAMING_PROFILER_ZONE_CSV`): one row per event (TS_DATA rows carry chip, core, RISC, runtime id, value),
   rows in host RAM until mesh close. OPEN: volume (every kernel run adds 2 zone rows a RISC) against the 600 s limit.

## Mark points (line numbers in B, from the code read; verify before patching)

K = `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels`.
Compute `compute/ring_joint_sdpa.cpp`: kernel_main 36, pre-loop waits 288/322/327, ring loop 429-828, `sdpa_ring_v2` call 630-724.
`compute/compute_streaming.hpp`: `sdpa_ring_v2` 2012-2834 (Q loop 2298-2786, K loop 2417-2748, step call 2665-2728, signal to writer
2447-2450, end drains 2791-2833). `sdpa_inner_loop_step` 905-1641: setup 982-1005; wait K 1010; wait Q 1014; sub-max + exp + row-sum
(`sub_exp_block_bcast_cols` 340-434) at 1076-1092 and 1289-1297; Q.K matmul 1093-1114; mask 1144-1183; max reduce 1196-1216;
out reserve 1274; wait V 1305-1306; V matmul + accumulate 1308-1349, 1499-1532; rescale (exp 1486-1491, `salad_correct_fused`)
1535-1583; reciprocal + normalize 1421-1439 (body `sdpa_streaming_common.hpp:431-533`); pops 1224-1228, 1636-1639.
Sub+exp of row group q-1 is interleaved with the Q.K matmul of row group q per K subblock; the rescale with the V matmul.
Reader `dataflow/ring_joint_reader.cpp` (kernel_main ~232; ring loop 908-1552, Q loop 1034-1531, K loop 1160-1530): ring wait
`get_next_ring_id_and_sync()` 933-938; `cb_k.reserve_back` 1295, `cb_v.reserve_back` 1486; chain receive 1299-1302, 1489-1494;
DRAM read `fetch_k_from_source` 1344-1370, `fetch_v_from_source` 1495-1517; chain forward 1373-1377, 1521-1525; Q read 1412-1442.
Writer `dataflow/ring_joint_writer.cpp` (kernel_main ~481; ring loop 902-1380, Q loop 1167-1306): ring wait 918-923; wait on compute
`cb_sig.wait_front(1)` 1260-1264, `cb.wait_front` in `write_block_row_grouped_trid` (`dataflow_common.hpp:1709`), max/sum waits 266-267;
DRAM write 1710-1724, 1266-1278, saves 235-297; barriers 1043, 1311-1313; restore read 1185-1191, prefetch 1233-1240; setup 817-858.
K/V transfer between chips = separate all-gather program (4 cores a chip), seen in the SDPA kernels as the ring wait.

## Next step

Settle the zone CSV volume (rows a forward, bytes, close time), then write the header + marks, CPU compile proof, `run1496.sh check`.

## 03:07 PST: zone CSV volume finding and the design that follows

- Stock zone CSV is not usable: every RISC of every kernel launch records one `*-KERNEL` zone
  (`tt_metal/hw/firmware/src/tt-1xx/{brisck.cc:77,ncrisck.cc:51,70,trisck.cc:73,91}`), the zone CSV consumer keeps
  2 rows of 72 B per zone in memory until the last receiver detaches and has no filter (`zone_csv.cpp:81-88`,
  `service.cpp:183-199`). Job 030 had 127 M frames / 20,977 MB: about 0.5-1 G zones a clip = 70-150 GB of RAM.
- Design (decided, NOT built yet):
  a) private root S = `/home/smarton/fasth3/data/t1496/root` by `tt-project/t840/mkroot840.py` from B, with real
     patched copies of 3 folders: the sdpa `kernels` folder (marks + header `t1496_prof.hpp`), the firmware wrapper
     folder `tt_metal/hw/firmware/src/tt-1xx` (`*-KERNEL` zone only when the kernel source defines `T1496_KEEP`;
     check first that the kernel source is included before that point, and whether the launch marker still goes out),
     the all-gather `kernels` folder (`#define T1496_KEEP 1` so their zones stay).
  b) header: static cycle sums per slot, on under `PROFILE_STREAMING`, on all 3 TRISC threads + NCRISC + BRISC;
     emitted once at the end of `kernel_main` with `DeviceTimestampedData`, two 28-bit sums packed per 64-bit value
     with a slot-pair id. Compute marks at kernel-API statement boundaries with `tensix_sync()` before each ADD
     (semantics per thread still to verify). Slots: see the mark map above.
  c) rows with gating: 47 x 32 x 110 launches a forward x (10 kernel rows + about 26 data rows) = about 6 M rows a
     forward; keep the ops CSV on too (op span per chip).
  d) job sizing: new root = cold cache (227 s compile in task 1491) + load 46 + clip 90 + close up to 130 at 32 MiB
     = about 500 s of a 570 s budget: tight. `device-lint.sh --cold`; 30 s heartbeat through teardown.
  e) CPU proof: compile the patched kernels with the real defines (mock run in S with the streaming env, or
     `TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1` and g++ by hand) through `fasth3-build` / `fasth3-cpu`;
     `run1496.sh check` = pytest collect-only with the test's mesh parameters.
- Next: write `t1496_prof.hpp` + `patch1496.py`, build S, compile proof; then `run1496.sh`, `chain1496.sh`,
  `blx04-submit.sh`, `reduce1496.py`. 0 of 2 jobs used.

## 03:45 PST: CPU proof passed (cell cpu-proof); 0 of 2 jobs used; hand-off before the submit

Done by two helpers, checked by me:
- `t1496_prof.hpp` (12 cycle-sum slots a RISC, lap style, on only with PROFILE_KERNEL + PROFILE_STREAMING + T1496_KEEP;
  emitted once a kernel run as four `DeviceTimestampedData("T1496A".."T1496D")` rows, three sums each in units of 64 cycles,
  21 bits a field, saturating). Zone CSV: value in column 7 (`data`), name in column 11, type `TS_DATA` in column 12.
- `patch1496.py` copies the sdpa kernels, the all-gather kernels and the firmware wrappers from the build tree
  (74d30a3909cd) to `/home/smarton/fasth3/data/t1496/src`, inserts the marks by line + expected text and builds the root
  `/home/smarton/fasth3/data/t1496/root` (`root.ok` = build head). Marks: compute_streaming.hpp 22, reader 17, writer 16,
  dataflow_common.hpp 3. Nothing written in the shared build tree.
- Gate: `#define T1496_KEEP 1` at the top of the 3 sdpa and 2 all-gather kernel sources; the wrappers (trisck/ncrisck/brisck)
  keep the `*-KERNEL` zone only under it. Launch markers of other kernels stay (wrapper-level gate, option i), so the FIFO
  volume is about job 030's; FIFO set to 16 MiB.
- Slots. Compute: 0 other, 1 wait K, 2 wait Q, 3 wait V (1-3 mean something on TRISC0 only), 4 Q.K matmul, 5 softmax,
  6 max reduce, 7 mask, 8 V matmul, 9 rescale, 10 reciprocal + normalize, 11 out reserve / signal / drains.
  Reader: 0 other, 1 ring wait, 2 reserve K, 3 reserve V, 4 chain receive, 5 DRAM read K, 6 DRAM read V, 7 chain forward,
  8 Q read, 9 set-up. Writer: 0 other, 1 ring wait, 2 wait on compute, 3 DRAM write, 4 barriers, 5 restore/prefetch, 6 set-up.
- Compile proof: `fasth3-cpu python3 tt-project/t1496/cc1496.py` replays the JIT compile and link commands; 20 kernels x
  (stock, patched) all rc 0, stock rebuilds match the cached .text sizes of task 1491's cache; summary
  `/home/smarton/fasth3/data/t1496/cc/result.json`. Compute kernel at 243 frames: TRISC0 13,476 -> 15,408 B, TRISC1 13,004 ->
  15,104, TRISC2 16,024 -> 18,064 (limit 1,497 KiB).
- Harness: `run1496.sh` (labels ph2 = 10 s, ph3 = 15 s), `chain1496.sh` (chain_job, cap 2), `blx04-submit.sh` (template copy),
  `drive_flash1496.py`, `prof1496.py`. `run1496.sh check ph2=ex4s-n243-f6-e-s44` with the root ready: rc 0, collects
  `test_t1205[NOTSET-4x8]`, log `/home/smarton/fasth3/data/t1496/check.ph2.log`.

Not proven on CPU (read before the submit):
1. That the `tensix_sync()` marks in compute cannot stall (argued: it waits only for the calling thread's own instructions).
2. Firmware built from the root (only cached firmware was linked against); the new root compiles all kernels cold (about 227 s).
3. Ring load: 4 data rows = 20-24 ring words a RISC a launch; a full ring blocks the kernel until drained.
4. Job time: cold compile 227 + load 46 + clip to forward 6 about 90 + close (130 s at 32 MiB in job 030) is close to 570 s.
   Options: stop after forward 3 (`T1491_PROF_STOP`), or warm the kernel cache in the job and take the rows from a second job
   (that would use both jobs for 10 s).

Next step (exact):
1. Read the marks once for item 1 (`diff -r` of `/home/smarton/fasth3/data/t1496/src/sdpa_kernels` against the build tree).
2. Device preamble: `tt-project/harness/bin/fasth3-box-health blx04`, `ttp machines change list blx04`, broker job list.
3. `bash tt-project/harness/templates/device-lint.sh g15blx04 --workdir /home/smarton/fasth3/tt-metal/tt-project/t1496 --env
   /home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml --timeout 600 --cold 227 t1496 bash
   /home/smarton/fasth3/tt-metal/tt-project/t1496/run1496.sh 570 ph2=ex4s-n243-f6-e-s44`
4. `ttp detach ph2 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1496/chain1496.sh ph2 ph2=ex4s-n243-f6-e-s44`
5. Reducer `reduce1496.py` (not written yet) over `out/ph2/zones.<job>.csv` + ops CSV; then ph3 the same way.

## Task 1501 (run 5567, 2026-12-08 from 03:44 PST): the three open points, then the jobs

Open points of task 1496's hand-off, settled before the submit:
1. Sync marks cannot add a stall (by reading). `T1496_LAPS` = `ckernel::tensix_sync()` (waits for this thread's own
   queued Tensix instructions) + one clock read. A sync can only add a deadlock when a wait cycle holds a RISC-level
   cross-thread signal. In the dense path every cross-thread signal is itself a queued Tensix instruction: the kernel's
   semaphores (UNPACK_MATH_DONE, FPU_SFPU, PACK_DONE) go through `t6_semaphore_post / wait_on_zero / wait_on_max`, CB
   push/pop on a TRISC are `STALLWAIT` + `STOREREG` (`llk_io_pack.h:65-71`, `llk_io_unpack.h:49-51`). The only RISC-level
   signals are the mailbox handshakes inside one LLK call (`cmath_common.h:278`, `cunpack_common.h:1000`,
   `llk_fp32_dest_acc.h:51-77`), and no mark sits inside an LLK or API call. RISC-level semaphore spins exist only in
   the sparse path (`sparse_ring_streaming.hpp:755`). The marks stay; the warm-up job is the device proof. Fallback if it
   stalls: drop `tensix_sync()` from `laps()` (then Q.K matmul, softmax, V matmul, rescale and normalize are issue times
   only and merge into one "compute issue + wait" bucket).
2. Extra rows fit (by reading `tt_metal/hw/inc/internal/profiler/kernel_profiler_streaming.hpp`): the L1 ring is
   lossless, a full ring blocks the producer and writes a stall zone, a relay drains it. 4 rows = 20-24 words a RISC a
   kernel run. Fields saturate at 2^27 cycles (0x1FFFFF), above one call at 10 s and 15 s.
3. Cold build in one 600 s job: 227 (task 1491, unverified for this root) + 46 + 85 + 65..130 = 423-488 s of the test's
   555 s: too close, and a timeout loses every row (CSVs are written at mesh close). So: one build-only warm-up job
   first (coordinator's update of 03:47 PST), outside the cap of 2.

Changes for it (this run): `drive_flash1496.py` `T1496_STOP_STEP` (a profiled clip ends after that forward);
`run1496.sh` label `ph1` = warm-up (same switches and `TT_METAL_CACHE=/home/smarton/fasth3/data/t1496/jit_prof` as
every ph<k>, `T1496_STOP_STEP=1`); `chain1496.sh` chain name `warm<k>` takes only ph1 blocks, at most 1, outside the cap.
`run1496.sh check ph1=ex4s-n243-f6-e-s44`: rc 0, 1 test collected (`/home/smarton/fasth3/data/t1496/tmp/check_ph1.log`).

Order of jobs: `warm1 ph1=ex4s-n243-f6-e-s44` -> read its log (forward 1 done? zone CSV has T1496A..D rows? compile s?)
-> `ph2 ph2=ex4s-n243-f6-e-s44` -> reduce1496.py + ROWS note -> `ph3 ph3=ex4s-n362-f6-e-s44`.

State at 04:02 PST (run 5567, after the 3rd compaction):
- Device preamble 03:56 PST: `fasth3-box-health blx04` rc 0 (broker up, device not held); `ttp occupancy blx04 --step test`
  free; ledger: no hold or pause for FastH3 on blx04; device-lint of `run1496.sh 570 ph1=ex4s-n243-f6-e-s44`
  (`--timeout 600 --cold 227`) rc 0. Ledger entry #8159 = the data folder `/home/smarton/fasth3/data/t1496`.
- Warm-up submitted 03:57 PST: chain `warm1` (detached, rc file `tt-project/state/runs/5567/warm1.rc`), broker job 081,
  at 04:02 PST 4th in the line behind 072 (running), 074, 075, 080. Chain files `warm1.{spec,state,log,ran}` here
  (ignored by git). 0 of 2 profile jobs used.
- Next: (a) write `reduce1496.py` and test its ops part on `/home/smarton/fasth3/data/t1491/out/pr2/` (ops.030.csv,
  prof.030.json); (b) when 081 ends read `/home/smarton/fasth3/data/t1496/out/ph1/run.log` (forward 1 done, compile s,
  close s, `T1496A..D` rows in `out/ph1/zones.081.csv`); a stall -> drop `tensix_sync()` from `laps()` (see point 1);
  (c) preamble + device-lint again, then
  `ttp detach ph2 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1496/chain1496.sh ph2 ph2=ex4s-n243-f6-e-s44`.

## State at 04:06 PST (run 5567, after the 4th compaction)

- Reducer written: `tt-project/t1496/reduce1496.py <folder> <job> [--base-ms 1476.4] [--unprofiled-ms 2225] [--first]`
  (15 s: `--base-ms 3355.1 --unprofiled-ms 4413`). `--selftest` passes (synthetic zone CSV, ops CSV and marks).
  Run it as `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1496/reduce1496.py /home/smarton/fasth3/data/t1496/out/ph2 <job>`.
  It writes `reduce.<job>.txt` and `.json` in the block folder.
- Its method: attention call = run host id with T1496 rows; forward ranges from the DenoiseStep marks of
  `prof.<job>.json` (task 1491's rule); a slot's cycles become ms as its share of the op's cycle span on that chip
  (ops CSV end - start cycle) times the op's ns there; mean over the kernel's cores; sum over a forward's calls;
  median over the used forwards (complete, not forward 1 unless `--first`); mean, fastest, slowest chip.
  Tables: unpack (TRISC0, the only thread with wait K/Q/V), math, pack, reader, writer; each sums to the op with the
  row "op time outside this kernel's marks". The patch's own overhead = this job's attention bucket - 1,476.4 ms.
- Warm-up job 081 still in the line at 04:05 PST (074 running, then 075, 080, 081).
- Next: (a) when 081 ends read `tt-project/t1496/warm1.done`, `out/ph1/run.log`; run the reducer on `out/ph1` with
  `--first` (checks the RISC names and which RISC has the reader's slots 0-9 and the writer's 0-6);
  (b) preamble + device-lint + `ttp detach ph2 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1496/chain1496.sh ph2 ph2=ex4s-n243-f6-e-s44`.

## State at 04:20 PST (run 5567): reducer and digest ready, warm-up job 081 still in the line

- `reduce1496.py` now also reads the `*-KERNEL` zone of each core: the op's span on a chip from its zones against the
  ops CSV span (a check of the cycles-to-ms rule), kernel time a core for the cores with marks (SDPA) beside the sum
  of their marks, and for the cores without marks (all-gather: the K/V ring transfer). A job with no DenoiseStep
  mark is read as one forward. Checked on task 1491's job 030 (`/home/smarton/fasth3/data/t1491/out/pr2`): the
  reducer's attention-bucket rule gives 1,480.1 / 1,472.9 / 1,476.2 ms for forwards 4-6 (task 1491: 1,476.4), 47
  calls a forward, 114 cores a chip in the op, csv id = hook id (shift 0), one ops CSV row a (chip, id).
- `bash tt-project/t1496/digest1496.sh <label> [--first]`: exit code, progress rows, file sizes, T1496 row count and
  the reducer's tables of one finished block, in about 80 short lines. An on_pass_cmd is not possible (the daemon
  refuses one that records no hand-off, task 1500's notes), so the wake runs it by hand.
- Exact next step when job 081 has ended (`tt-project/t1496/warm1.done` exists):
  1. `bash tt-project/t1496/digest1496.sh ph1 --first`. Judge: rc 0, forward 1 done, T1496A rows > 0, no saturated
     field, RISC names map to unpack/math/pack/reader/writer, the reader table has slots 0-9 and the writer 0-6,
     "sum of its marks" within a few % of the kernel time a core, span check near 1.0.
  2. Time budget of the 10 s job from `out/ph1/progress.jsonl` and `run.log`: set-up with the warm kernel cache +
     6 profiled forwards (about 2.3 s each) + mesh close with the zone CSV (the warm-up's close time x up to 6) must
     stay under 570 s; if not, lower the forwards with `T1496_STOP_STEP` (4 gives forwards 2-4) rather than raise
     the limit.
  3. If the warm-up stalled or timed out with no forward done: last 20 log lines + first error line in the notes,
     drop `tensix_sync()` from `laps()` in `t1496_prof.hpp`, rebuild the root with `patch1496.py`, one more warm-up.
  4. Preamble (`tt-project/harness/bin/fasth3-box-health blx04`, `ttp occupancy blx04 --step test`,
     `tt-device-mcp status`, `ttp machines change list blx04`), device-lint, then
     `ttp detach ph2 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1496/chain1496.sh ph2 ph2=ex4s-n243-f6-e-s44`
     and hand off `waiting` on `ph2.rc` of that run.
  5. After ph2: `bash tt-project/t1496/digest1496.sh ph2`, the `ROWS flash attention phases` note, then ph3
     (`ph3=ex4s-n362-f6-e-s44`, reducer options `--base-ms 3355.1 --unprofiled-ms 4413`), the named cuts, ab-check.

## Task 1501 run 5584 (04:25-04:50 PST 12-08): warm-up job 081 failed, SDPA program 5,184 B over the kernel config buffer

Job 081 (chain warm1, ph1 block, 04:14-04:16 PST, 161 s, rc 6). No forward ran; the kernel cache got the 533 other kernels.
First error line (`/home/smarton/fasth3/data/t1496/out/ph1/run.log:1483`):
`TT_THROW: Program size (75872) too large for kernel config buffer (70688) on TENSIX, 5184 B over: runtime args 2096 B,
semaphores 128 B, circular buffers 320 B, dataflow buffers 0 B, kernel text 73328 B (brisc 7932, ncrisc 8272, trisc0 18656,
trisc1 21468, trisc2 16984), text-sizing group cores {[0-0 - 10-9]}, kernels ring_joint_writer, ring_joint_reader,
ring_joint_sdpa` (`check_kernel_config_fits`, program.cpp:4183, from `MeshWorkloadImpl::compile` at the first attention
call). Last 20 lines: the Python backtrace, `1 failed, 2 warnings in 152.94s`, `JIT cache stats: 0/533 hits`, the UMD
cluster close.

Cause: the failing program is the small 9-tile SDPA call (stock 64,400 B of kernel text + data, 3,744 B of room). The
marks added about 1,800 B to each of its five kernels, 1,600 B of it in `emit()` (four inlined DeviceTimestampedData
bodies). "Kernel text" in the check is ELF .text + .data; the CPU proof had the same sizes but never summed them.
The 243-frame program would have failed too (68,900 + 2,544 B).

Fix (CPU proof rerun, 40 compiles and links rc 0, `/home/smarton/fasth3/data/t1496/cc/result.json`):
- `emit()` is one loop over four rows through one inlined time_stamped_data, `optimize("Os")`: 540 B instead of 1,600.
  The row format is unchanged (the streaming zone CSV keeps only the first value of a data record, so no trailers).
- The marks compile only where the op's define map has `SDPA_MIN_BLOCKED_PACK_TILES` (the large dense programs, 243 and
  362 frames). The small 9-tile program is byte-for-byte stock again and its time is not split (it is not in the
  1,476.4 ms bucket's 48 calls a forward).
- `cc1496.py` now ends with a fit row per program and exits 1 under 1,500 B of room:
  243: stock 59,000, patched 63,492 B, room 4,652; 362: 58,224 / 62,600, room 5,544; small: 64,400 / 64,400, room 3,744
  (limit 70,688 less job 081's 2,544 B of runtime args, semaphores and buffer configs; the large programs' runtime args
  are not known from a log, hence the margin).
- `chain1496.sh`: a second warm-up chain is allowed (warm cap 2), since 081 ended before a kernel ran.

Next: chain `warm2` (ph1 block, 1 forward) proves the build and the first forward on the device; then
`bash tt-project/t1496/digest1496.sh ph1 --first`, judge (rc 0, T1496 rows per RISC, no saturated field, span check, time
budget for 6 forwards), then chain `ph2 ph2=ex4s-n243-f6-e-s44`, the reducer, the ROWS note, chain `ph3`.
0 of 2 profile jobs used.

## Task 1501 run 5592 (04:50-05:00 PST 12-08): warm-up 087 judged good, 10 s profile job 091 submitted

Warm-up job 087 (chain warm2, ph1 block, 1 forward, 04:43-04:47 PST): rc 0, 213.6 s, pytest "1 passed in 203.80s".
Zone CSV `/home/smarton/fasth3/data/t1496/out/ph1/zones.087.csv` 16,366,336 rows, 0 dropped bytes, FIFO high-water 0 %.
No stall from the `tensix_sync()` marks. The kernel cache `jit_prof` is warm now. Host load 65 at start, 39 at end.

Row A naming: row A comes out as TS_DATA named `<RISC>-KERNEL`, not `T1496A` (its descriptor id collides with the
kernel zone's in the name table; log: "event names: 5 id collisions"). The values are right: for one core the 12 slots
x 64 equal the kernel zone span to 0.003 % on all five RISCs. `reduce1496.py` reads TS_DATA rows named `*-KERNEL` as
row A; `digest1496.sh` counts `T1496B` rows (commit 7ff5f2d7ab47). After that: 7,520 kernel runs, all 110 cores a chip,
0 saturated fields.

Forward 1 only (`reduce.087.txt`, a preview, not the median the answer uses): attention op 1,547.9 ms a forward
(fastest chip 1,498.5, slowest 1,575.0) against 1,476.4 stock (task 1491) = +71.5 ms, +4.8 %, the patch's overhead.
Unpack thread: Q.K matmul 547.9 (35.4 %), V matmul + accumulate 533.5 (34.5 %), softmax (sub-max, exp, row-sum) 123.3
(8.0 %), max reduce 111.5 (7.2 %), rescale 114.6 (7.4 %), wait K 40.4 (1.9..71.3 by chip), wait Q 7.6, wait V 2.1,
mask 5.1, other 13.0, outside the marks 47.1. Reader: ring wait 40.1 (0..71.6), reserve K 430.9 and reserve V 346.4
(compute is behind), chain receive 306.9, chain forward 281.4, DRAM reads 52.3, Q read 33.4. Writer: wait on compute
1,301.4 (84 %), DRAM write 22.4. All-gather cores (no marks): reader kernel 440 ms, writer 459 ms a forward.
Reading so far: the op is compute-bound; reader and writer mostly wait on the compute kernel.

Time budget: the warm-up's close took about 29 s for one forward of data (15 s link sync, 14 s CSV write). Six forwards:
about 332-341 s of the test's 555 s. So ph2 runs the full 6 forwards.

ph2: preamble at 04:52 PST (box health rc 0, occupancy free, no hold, none of ours in the line), device-lint rc 0,
`ttp detach ph2 ... chain1496.sh ph2 ph2=ex4s-n243-f6-e-s44` in run 5592: **job 091**, submitted 04:53 PST.
1 of 2 profile jobs used.

Next (exact):
1. `ttp detach --check tt-project/state/runs/5592/ph2.rc` passes -> `bash tt-project/t1496/digest1496.sh ph2`
   (reducer: `fasth3-cpu python_env/bin/python -I tt-project/t1496/reduce1496.py /home/smarton/fasth3/data/t1496/out/ph2 091`).
   A failed job: quote the last 20 log lines and the first error line; no third profile job.
2. `ttp note` headed `ROWS flash attention phases` (at most 3 parts under 1,100 characters, host load beside the table),
   `ttp obligation progress o569`.
3. Decide ph3's forwards from job 091's close time (15 s data is about 2.3x a forward; `T1496_STOP_STEP=4` if 6 would
   not fit 555 s), preamble + lint, `ttp detach ph3 ... chain1496.sh ph3 ph3=ex4s-n362-f6-e-s44`, reducer with
   `--base-ms 3355.1 --unprofiled-ms 4413`.
4. Named cuts with ms a forward and seconds a 10 s and a 15 s clip; `fasth3-reconcile bucket` against task 1491 (LoFi
   matmuls 7.3 of 31.4 ms a call) and task 840 (sparse compute 86 %); gap line (15.16-15.51 s against 8.0 s);
   `ttp obligation receipt o569`; result.json with `message`, `cells`, `no_push`.

## Task 1501 run 5595 (12-08 05:01 PST on)

Job 091 (ph2, 10 s) judged GOOD: rc 0, "1 passed in 136.74s", 6 forwards (hook clock about 2.27 s each), zone CSV
88,021,376 rows, 0 dropped bytes, 0 saturated fields, 110 cores a kernel run for every role, op span from zones = ops csv
(1.0000), marks sum to kernel time (1,517.9 of 1,518.5 ms a core). Whole table: `/home/smarton/fasth3/data/t1496/out/ph2/reduce.091.txt`
(.json beside it). Median of forwards 2-6, mean chip (fastest / slowest), ms a forward, unpack thread (the primary view):
Q.K matmul 548.2 (537.1 / 567.2) 35.1 % | V matmul + accumulate 533.8 (523.0 / 552.3) 34.1 % | softmax 123.3 7.9 % |
max reduce 111.5 7.1 % | rescale 114.7 7.3 % | wait K 56.7 (1.9 / 92.3) 3.6 % | wait Q 7.6 | wait V 2.1 | mask 5.1 |
recip 1.1 | other 13.0 + out 0.7 | outside the marks 45.5 2.9 %. Op 1,563.8 (1,503.6 / 1,591.2); stock (task 1491) 1,476.4;
patch overhead +87.4 ms (+5.9 %). Forward 2,269.3 profiled (unprofiled 2,225; task 1491's stock profile job 030: 2,206.5).
Math thread agrees within about 10 % (its Q.K 613.8 holds the K and Q waits); the pack thread trails the pipeline (Q.K 305.5,
softmax 541.9): not for shares. Reader: reserve K 435.6 + reserve V 350.4 (compute is behind, 50.3 %), chain receive 303.1,
chain forward 277.1, ring wait 56.8 (0 / 93.1), DRAM reads 52.3, Q read 33.6. Writer: wait on compute 1,301.8 (83.2 %),
restore + prefetch 192.8, DRAM write 22.3. All-gather cores (no marks): reader 484.3 (268.1 / 663.0), writer 525.2 (268.9 / 693.0).
Matmuls + softmax = 1,205.3 ms = 77.1 %; every other phase 358.5 ms = 22.9 % -> the "under 10 %" clause does NOT apply; cuts are named.
Host load (load.txt) 54.77 at job start, 27.94 at the end.

Posted 05:10 PST: update ack, `ROWS flash attention phases` 1/3 and 2/3 (texts in `/home/smarton/fasth3/data/t1496/post/rows-{1,2}.txt`),
`ttp obligation progress o569`.

ph3 (15 s, `ph3=ex4s-n362-f6-e-s44`, full 6 forwards): preamble 05:03 PST all clear, device-lint rc 0, **job 095** submitted
05:05 PST by `ttp detach ph3 ...` of run 5595 (rc file `tt-project/state/runs/5595/ph3.rc`). 2 of 2 profile jobs used: no more.

Next (exact):
1. `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5595/ph3.rc` passes ->
   `ttp detach dig3 --cores 4 -- bash tt-project/t1496/digest1496.sh ph3 --base-ms 3355.1 --unprofiled-ms 4413` (about 10-12 min
   for about 200M rows), then read `/home/smarton/fasth3/data/t1496/out/ph3/reduce.095.txt`. Judge: rc 0, 6 forwards, 0 saturated,
   span check. Failed: quote the last 20 log lines and the first error line; the 15 s cell is then unrunnable in this task.
2. `ROWS flash attention phases` 3/3 (15 s table + named cuts, under 1,100 characters), `ttp obligation progress o569`.
3. Named cuts (build nothing): (a) max reduce + rescale = online-softmax bookkeeping 226 ms a forward at 10 s; (b) wait K 56.7 ms
   mean, 1.9..92.3 by ring position; (c) the two matmuls 1,082 ms beside task 1491's LoFi arm (7.3 of 31.4 ms a call, picture
   lines missed); (d) outside the marks 45.5. `fasth3-reconcile bucket` for task 1491 and task 840; reconcile line
   (forward x 6 + stages = clip); gap line (15.16-15.51 s against 8.0 s; author's table 15.22 s).
4. `ttp obligation receipt o569`, `tp-commit --check`, result.json (`message`, `cells`, `no_push`).

### Run 5595, after the 2nd compaction (05:18 PST)
- Reducer now writes per-chip rows (`chips` in reduce.<job>.json), commit d8cea7c21afe; ph2 re-digest dig2b rc 0,
  same table as the first run.
- Per chip, job 091 (10 s): 8 chips (ids 3, 7, 11, 15, 16, 20, 24, 28) wait 1.9-5.3 ms a forward for K and have an op
  span of 1,809-1,813 M cycles; the other 24 wait 59.7-92.3 ms and have 1,866-1,909 M. Task 1491's stock rows
  (/home/smarton/fasth3/data/t1491/rows/chips-10s.txt) show 1,658 M on the same 8 chips and 1,744-1,785 M on the
  others: its "extra cycles on 24 of 32 chips, +65.1 ms, cause not known" is the compute kernel waiting for K from
  the ring. `fasth3-reconcile bucket` 1.21 ms x 47 against 65.1: rc 0.
- Patch overhead in cycles: 1,809 M against 1,658 M on the 8 chips that do not wait = +151 M (+9.1 %), about
  +117 ms there (chip 3: 1,393 -> 1,509 ms); mean chip +87.4 ms (+5.9 %) because job 091's clock ran 1.195 GHz
  against 1.175 in job 030 and the waiting chips absorb part of it. The marks call tensix_sync() at each phase end,
  so the overhead is drain time that the stock kernel overlaps with the next phase; it cannot be given to a phase.
  Stock estimate of a phase = measured x 0.944.
- Reconcile runs: matmul bucket 23.02 ms a call x 47 = 1,081.9 against task 1491's LoFi saving 345: rc 1, gap 736.9
  (the A/B removed one of HiFi2's two multiplier phases, not the matmuls; the bucket holds both phases, about 690 ms,
  plus about 330 ms of unpack, pack, accumulate and loop control). Op bucket 33.27 x 47 against 1,476.4: rc 0.
- Named cuts drafted (estimates, nothing built): (a) rescale + max reduce on every K chunk, 226 ms a forward
  (sparse kernel has a lazy rescale, dense does not); (b) wait K, 57 ms mean, 24 of 32 chips; (c) matmul fidelity:
  measured by task 1491, 345 ms a forward, flicker line missed, not a cut that holds; softmax exp is already the
  approximate one; outside the kernel 45.5 ms, no cut.
- Job 095 (15 s) started 05:12:47 PST; its 6 forwards ended (4.58 s apart). Next: dig3, read reduce.095.txt, note 3/3.

### Run 5595, after the 3rd compaction (05:23 PST): 15 s table (job 095), ring facts, cuts

- Job 095 (15 s, `ex4s-n362-f6-e-s44`) ended rc 0 at 05:16 PST; digest dig3 rc 0. Both profile jobs are used, no third.
  Table: `/home/smarton/fasth3/data/t1496/out/ph3/reduce.095.txt` (.json). Checks: 6 forwards, 282 attention ids x 32
  chips, 0 saturated fields, every core present, zone span / ops span 1.0000, forwards 2-6 used.
- 15 s, ms a forward (mean, fastest chip, slowest chip, share): the op 3,548.4 (3,436.9 / 3,601.6); stock bucket of
  task 1491 3,355.1; patch overhead +193.3 (+5.8 %); forward 4,566.5 profiled, 4,413.0 unprofiled.
  Unpack thread: Q.K matmul 1,166.4 (1,125.3 / 1,193.0) 32.9 %; V matmul + accumulate 1,131.9 (1,092.1 / 1,157.7)
  31.9 %; softmax 261.1 (251.9 / 267.0) 7.4 %; max reduce 239.5 6.7 %; rescale 249.2 7.0 %; wait K 99.6
  (4.0 / 215.3) 2.8 %; wait Q 14.1; wait V 4.4; mask 11.7; recip + normalize 1.6; out reserve 1.5; other 27.5;
  op time outside the kernel's marks 339.6 (286.0 / 391.8) 9.6 %; sum 3,548.1.
  Matmuls + softmax 2,559.4 = 72.1 %; every other phase 989.0 = 27.9 %.
  Reader: ring wait 96.3 (0 / 212.5); reserve K 954.4 + V 762.2 (compute is behind); chain receive 621.8; chain
  forward 634.1; DRAM read K 38.1 + V 37.7; Q read 43.0. Writer: wait on compute 2,911.8 (82.1 %); restore +
  prefetch 271.9; DRAM write 23.4. All-gather cores: reader 863.7 (377.5 / 1,522.3), writer 980.3 (377.8 / 1,668.7).
  Per call (/47): Q.K 24.8, V 24.1, softmax 5.56, max 5.10, rescale 5.30, wait K 2.12, outside 7.2; 75.5 ms a call.
- New at 15 s: "op time outside the kernel's marks" is 339.6 ms a forward (9.6 %), against 45.5 (2.9 %) at 10 s. It
  agrees with task 1491's in-kernel share (0.883 at 15 s, 0.950 at 10 s). Cause not settled: cores that finish their
  share early and idle (task 748: busiest core 9 % over the ideal) or a late kernel start. A per-core split in the
  reducer (start gap, end gap, CPU only, re-digest about 10 min) would settle it.
- Slot 9 "rescale" = `salad_correct_row` (prev.out and prev.sum times exp(prev max - cur max)) plus
  `sub_exp_first_col_blocks`, on every K chunk after the first. The sparse ring kernel has a lazy rescale
  (`kLazyThrRaw`); the dense one does not. Task 767: a cut must keep the lazy threshold or the output changes.
- Ring (from code): 8 chips along mesh axis 1, closed, both directions; a chip consumes local K/V first, then
  +1, -1, +2, -2, +3, -3, +-4 (`ring_id_sequencer.hpp:56-79`); reader waits on the all-gather semaphore
  (`ring_joint_reader.cpp:678`). Why chips 3, 7, 11, 15, 16, 20, 24, 28 never wait is not settled by the code.
- Cuts (estimates, nothing built): (a) lazy rescale in the dense kernel: 115 ms a forward at 10 s, 249 at 15 s,
  upper bound 0.65 s a 10 s clip, 1.4 s a 15 s clip; (b) start the K/V gather before the op: wait K 57 / 100 ms mean,
  0.2-0.4 s a 10 s clip, up to 0.6 s a 15 s clip; (c) matmul fidelity: task 1491 measured 2.06 s a 10 s clip, flicker
  line missed 3 of 3, does not hold; (d) outside-the-kernel time at 15 s: 340 ms a forward, 2.0 s a 15 s clip, cause
  open; softmax and max reduce: no cut.
- Posted: ROWS note 1/3 and 2/3. Left: per-core split (or report open), 15 s reconcile lines, ROWS 3/3,
  `ttp obligation progress o569` then `receipt`, `tp-commit --check`, result.json in state/runs/5595.

### Run 5595, after the 4th compaction (05:36 PST): the time outside the kernel marks is settled; final cuts

- Per-core split (reduce1496.py, commits faad73d3c5c0 and c017ed084d0c; both digests rc 0, `dig4`):
  all 110 SDPA cores of a chip start together (ops CSV: first-to-last start 0.000 ms) and the op ends with the
  busiest core. The whole "outside the marks" bucket is cores that end before the busiest core:
  10 s 45.4 ms a forward (36.4 / 53.5), 15 s 339.5 (285.9 / 391.7). Core kernel time / the chip's longest
  (lowest, 10 %, median, 90 %): 10 s 0.798, 0.835, 0.999, 1.000; 15 s 0.873, 0.875, 0.889, 0.999.
- 10 s per-core dump (`reduce.091.json` key `cores`, chips 0, 3, 15): 18 of 110 cores are short (0.80-0.84 of the
  longest), 92 are full. That is 4 against 5 Q chunks: 92 x 5 + 18 x 4 = 532 = 14 heads x 38 chunks, and
  532 % 110 = 92 cores get the extra chunk, as `flat_q_split` gives them. Mean core 4.84 of 5 chunks = 3.3 % idle
  (measured 2.9 % of the op).
  15 s (from the quantiles, no per-core dump in `reduce.095.json`): 7 against 8 chunks; 14 x 56 = 784 =
  96 x 7 + 14 x 8 fits (12.7 % of cores full); mean core 7.13 of 8 = 10.9 % idle (measured 9.6 %).
- Cause in code (kernel root, read by a subagent): `flat_q_split`
  (`ring_joint_sdpa_program_factory.cpp:1063-1076`, from `build_q_work_plan` 1365-1388) gives each core a floor
  or ceil share of whole Q chunks (q chunk 256 tokens = 8 tile rows; `attention_minimax_h3.py:37-40`, 114-117).
  The balanced, rotated split (F:3072-3088) needs `!use_head_chain`; H3 runs head chains, so the static split holds.
  Q rows are independent, so a different Q split does not change the output.
- Final cuts (estimates, nothing built):
  1. even Q split over the 110 cores: 45 ms a forward at 10 s, 340 at 15 s (measured idle time, upper bound of the
     gain) = up to 0.26 s a 10 s clip, 1.9 s a 15 s clip. First step: a settings-only blx04 A/B of the Q chunk size
     per length; then a program-factory split by tile rows. Output unchanged.
  2. lazy rescale in the dense kernel (the sparse kernel has it): rescale 114.7 / 249.2 ms a forward = up to
     0.65 s / 1.4 s a clip; kernel change, CPU numerics proof, picture rows.
  3. K/V gather started before the op: wait K 56.7 / 99.6 ms a forward = 0.2-0.4 s / up to 0.6 s a clip.
  4. LoFi matmuls: measured by task 1491, 2.06 s a 10 s clip, flicker line missed 3 of 3: does not hold.
  Softmax, max reduce: no cut. Together at most about 1.3 s of the 15.10 s 10 s clip; gap to 8.0 s stays 5.8 s or more.
- Left: ROWS 3/3 note, `ttp obligation progress o569` then `receipt`, `tp-commit --check`, result.json in
  state/runs/5595. No device job is queued or running; both profile jobs are used.
