# Task 1638: Flash op-by-op dump with the fp32 attention arm on

Notes, drivers and tables only (no_push). Cells: dump, replay, answer.

## Question
Does the ring SDPA op's own error fall to the authors' bf16 level (0.17 %) with fp32 accumulation on, and which op or
block holds the rest of the 6.25 % forward-0 video error? Stop condition, checked first after the replay: op d's own
error at blocks 0 and 24 not under 0.5 % with fp32 on = the kernel route is answered (table, say so, the user chooses).
No kernel work, no model code change, no camera clip here.

Base arm (task 1623, `tt-project/t1623/ops-table.md`): op d own-output error 2.246 % (block 0) / 2.499 % (block 24)
against 0.170 / 0.169 % of the authors' bf16.

## Route (coordinator update 06:03 EST 12-09)
The dump runs on blx04 through its broker (task 1623's driver, env and inputs are there). One job at a time,
preemptable, at most 600 s, FASTH3_BLX04_REASON set in the chain.

## Files
- `run1638.sh`: job body, copy of `t1623/run1623c.sh`. Labels `flashofp32refpops` (blocks 0,24) and
  `flashofp32refpopsNN` (one block, for a split): arm O with MINIMAX_H3_SDPA_MM_FIDELITY unset and T1608_SDPA_FP32=1.
  Driver `t1623/drive_ops1623.py`, unchanged. Output `/home/smarton/fasth3/data/t1638/dev/<label>/blocks`.
  30 s between the stop signal and the kill (the driver closes the device).
- `chain1638.sh`: chain (chain_job), state/log/spec in `/home/smarton/fasth3/data/t1638/` (untracked).
- `blx04-submit.sh`: the template, names only.

## State
- 06:10 EST: input check ok; chain launched detached, blx04 job 462 submitted 06:10:14 EST:
  `ttp detach chain1638 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1638/chain1638.sh opsfp32 flashofp32refpops 0,24`
  log `/home/smarton/fasth3/data/t1638/opsfp32.log`, rc file `tt-project/state/runs/6213/chain1638.rc`.

- 06:12 EST: blx04 job 462 ended completed, exit 0, chain ends 0 (one job, about 2 min). meta.json complete true;
  t1608: fp32 true, 47 blocks armed, 25 SDPA calls, all 25 with fp32; the model's own (q, k) chunk pair (256, 512) was
  refused with fp32 (TT_THROW), the op ran with (128, 512). Dump 11 G in
  `/home/smarton/fasth3/data/t1638/dev/flashofp32refpops/blocks`. Cell dump is finished.
- 06:15 EST: replay pipeline launched detached (ledger entry 8561 on f201, folder `/home/smarton/fasth3-f201/t1638`,
  ends 12:14 EST; undo `ssh f201 rm -rf /home/smarton/fasth3-f201/t1638`, then `ttp machines change close 8561`):
  `ttp detach replay1638 --idle-ok "..." -- bash tt-project/t1638/replay1638.sh`
  log `tt-project/state/runs/6213/replay1638.log`, rc `tt-project/state/runs/6213/replay1638.rc`;
  results land in `/home/smarton/fasth3/data/t1638/ops-out/ops-b00.md`, `ops-b24.md` (+ json, run-bNN.log/rc).
  Expected: block 00 about 10 min after the start, block 24 about 10 min later (link to f201 about 4.4 MB/s).

- 06:15 EST: the first launch (replay1638) ended rc 1 within a minute: "ssh: connect to host 127.0.0.1 port 2223:
  Connection refused / rsync: connection unexpectedly closed" = the route to f201 dropped for a moment (a direct ssh
  seconds later worked). replay1638.sh now retries rsync and ssh 8 times and starts each replay only once
  (`out/run-bNN.started` on f201; remove a stale one before restarting a replay that did not finish).
  Relaunched as `replay1638b`: log `tt-project/state/runs/6213/replay1638b.log`, rc `...replay1638b.rc`;
  retry_when `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6213/replay1638b.rc`.
  06:16:17 EST "dump complete", block 00 copying (about 9 min), then its replay (about 30 s), block 24 after it.
- `mktable1638.py` (tested on the base arm's files): the side-by-side table.
  `python3 tt-project/t1638/mktable1638.py /home/smarton/fasth3/data/t1638/ops-out tt-project/t1623 > tt-project/t1638/ops-table-fp32.md`
- For the answer, from task 1623: whole-model forward-0 video error by block, base -> fp32 arm
  (`tt-project/t1623/ffB-vs-base.md`): block 00 2.14 -> 1.45 %, 01 1.51 -> 1.21, 02-16 about 1.9-2.0 -> 2.0-2.2
  (no gain), 17 2.95 -> 2.26, 20 3.14 -> 2.35, 30 20.74 -> 13.58, 38 39.24 -> 31.52, end 9.60 -> 6.25 % against
  4.13 % of the authors' bf16. Kernel facts and the emulation split: `tt-project/t1623/NOTES.md` lines 248-320.

- 06:21 EST: `first1638.sh` launched detached as `first1638` (model-free tail): waits for replay1638b.rc, then writes
  `/home/smarton/fasth3/data/t1638/ops-table-fp32.md` (mktable1638.py), `first.txt` (the FIRST line) and sends it with
  `ttp note` (output in `first.note.out`, "note rc N" in `tt-project/state/runs/6213/first1638.log`).
  Run 6213 handed off `waiting` on `ttp detach --check .../runs/6213/first1638.rc` (expected about 06:40 EST).

## Answer ingredients (fixed facts, from task 1623's records)
- Base arm op d own-output error 2.246 % (block 0) / 2.499 % (block 24); authors' bf16 0.170 / 0.169 %.
- Kernels (tree 632e733c6260, `ring_joint_sdpa_program_factory.cpp:1904` `use_streaming_compute = !fp32_dest_acc_en`):
  the base arm and serving run the streaming kernel (fast approximate exp hard-coded, bf16 intermediates); the fp32 arm
  runs the other kernel (`compute_common.hpp:420-458`: exact exp, row sum and Q.K^T in fp32) and here with q chunk 128
  (256x512 refused: circular buffers do not fit L1). So this arm = fp32 accumulation + exact exp + other kernel +
  smaller q chunk together; the dump does not split them.
- CPU emulation of the op (task 1623, error at the op's output, block 0 / 24): device's op 2.241 / 2.502; fast exp alone
  0.419 / 0.531; bf16 accumulation alone 1.977 / 1.897; bf16 only in the running row sum 1.612 / 1.468, only in the
  running output 1.163 / 1.111, only in the logits 0.946 / 1.261; 32-key tile steps 0.251 / 0.285.
- Whole model, forward 0 video velocity error: 9.60 % base -> 6.25 % fp32 arm, authors' bf16 4.13 % (audio 6.13 -> 6.23).
  By block (base -> fp32): 00 2.14 -> 1.45; 02-16 1.9-2.0 -> 2.0-2.2 (no gain); 20 3.14 -> 2.35; 24 5.09 -> 3.45;
  30 20.74 -> 13.58; 38 39.24 -> 31.52; 46 20.06 -> 13.91 (`tt-project/t1623/ffB-vs-base.md`).
- Camera (10 s start-picture clip 1344x768, sign shift px, seeds 42/43/45): base 33/4/46, fp32 arm 34/0/12; authors'
  bf16 on CPU 0.05 px on seed 42 (4 s clip, task 1536). Tasks 1617/1612: HyperFlow 8-step holds the camera where Flash
  moves it, a low-res first forward moves it on Flash: Flash's few-step take is part of it, not only rounding.
- Seconds a 10 s clip: full fp32 arm +18.4 measured (22.21 -> 40.61 s); exact exp on the streaming kernel about +2
  (1-3) estimated, 2 lines; fp32 accumulators (row sum, output, logits) on the streaming path: not measured, L1 room
  not known (the fp32 arm already needed q chunk 128 to fit).
- Not known: blocks other than 0 and 24, forwards 1-5, other seeds; every 8th row only; the split of the fp32 arm's
  gain between fp32 accumulation, exact exp and chunking; whether a streaming-path kernel with fp32 only in the three
  places reaches the same error; its seconds; whether the camera holds then (it still slides on seeds 42 and 45 with
  the full fp32 arm).

## Run 6234 (06:50-07:05 EST 12-09): read, stop condition, answer
- first1638 sent the FIRST note ("note rc 0"). Replay: run-b00.rc 0, run-b24.rc 0; layout fit 0.166 / 0.167 % (right
  mapping). Table `tt-project/t1638/ops-table-fp32.md`, JSONs `ops-fp32-b00.json`, `ops-fp32-b24.json` (copies of
  `/home/smarton/fasth3/data/t1638/ops-out/ops-bNN.json`).
- Op d own error, base / fp32 / authors' bf16: block 0 2.246 / 0.928 / 0.170 %; block 24 2.499 / 1.515 / 0.169 %.
  Not under 0.5 % = the stop condition holds: the kernel route is answered (no), nothing further started.
- Video rows, adds at the half's output (base / fp32 / bf16): block 0 d 1.690 / 0.451 / 0.044, e 0.576 / 0.575 /
  0.335, half 1.779 / 0.912 / 0.451; block 24 d 0.651 / 0.389 / 0.036, e 0.377 / 0.375 / 0.228, half 0.773 / 0.638 /
  0.265. Share of the fp32 arm's extra over bf16: d 46.6 / 63.0 %, e 50.5 / 37.3 %.
- Kernel code fact (tree 632e733c6260, `ring_joint_sdpa_program_factory.cpp:2525-2532, 2599-2606`): under
  `fp32_dest_acc_en` only `sum_df` (cb_sum) and `qk_im_df` (cb_qk_im) are Float32; `im_df` (cb_out_im_A/B) and
  `stats_df` (cb_max, cb_exp_max_diff) stay Float16_b. So the fp32 arm = fp32 row sum + fp32 logits + exact exp + other
  kernel + q chunk 128; the running output is still bf16 (task 1623's emulation: bf16 only there 1.163 / 1.111 %).
- The answer as sent: `tt-project/t1638/ANSWER.md`.
- Clean-up: f201 folder removed and ledger entry 8561 closed in this run (see the hand-off). The 11 G dump stays in
  `/home/smarton/fasth3/data/t1638/dev/flashofp32refpops/blocks` (untracked data; delete when no follow-up needs it).

## Next steps
0. `cat /home/smarton/fasth3/data/t1638/first.txt; tail -3 tt-project/state/runs/6213/first1638.log;
   cut -c1-200 tt-project/state/runs/6213/replay1638b.log | tail -5`. first1638 rc 4 = the replay pipeline failed:
   quote its first error line and last lines, fix, relaunch (resumable: stage.done, rsync --partial; remove a stale
   `out/run-bNN.started` on f201 first). "note rc" not 0 or no first.note.out: send the FIRST line with `ttp note`.
1. Check the q, k layout fit (about 0.166 % = right mapping) and read op d's row of each block.
2. Stop condition: op d not under 0.5 % at both blocks = the kernel route is answered, say so.
3. `cp /home/smarton/fasth3/data/t1638/ops-table-fp32.md tt-project/t1638/`; copy ops-out/ops-b00.json, ops-b24.json to
   `tt-project/t1638/ops-fp32-bNN.json`; tp-commit with NOTES.md.
4. Write the answer (table beside the base arm, op d against the bf16 level, the op or block that holds the rest,
   yes or no on the kernel change, not known, seconds estimate).
5. `ssh f201 rm -rf /home/smarton/fasth3-f201/t1638`, `ttp machines change close 8561`; `tp-commit --check`;
   `ttp obligation receipt o569 "<evidence>"`; result.json (message = the full answer; cells dump, replay, answer;
   no_push).
