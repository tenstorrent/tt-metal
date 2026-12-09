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

## Next steps
1. When the chain ends 0: check `dev/flashofp32refpops/blocks/meta.json` (complete true) and run.log for
   "T1608 ring SDPA with fp32_dest_acc_en ran with (q, k) chunks" (the fp32 path really ran, which chunk pair).
   Exit 7 twice: split by block (labels flashofp32refpops00 with inside 0, flashofp32refpops24 with inside 24).
2. Replay: `replay1638.sh` (to write): subset on blx04 (`fasth3-cpu`, `t1623/subset1623.py`), copy to f201's host CPUs
   (`/home/smarton/fasth3-f201/t1638`; t1623's folder there is gone, so site, src, cpu files are copied again as
   `t1623/copy1623ops.sh` did), `t1623/ops1623.py --blocks 0` then `24`, nice 19, 24 threads; fetch out/.
3. `ops-table-fp32.md` beside the base arm; `ttp note "FIRST: ..."`; stop condition; result.json (message = the answer).
