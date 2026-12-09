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

## Next steps
1. When `ops-out/ops-b00.md` and `ops-b24.md` exist: read the line "Error at each op's own output" (d att device)
   and the q, k layout fit (about 0.166 % = right mapping). `ttp note "FIRST: ..."` with op d's own error of the fp32
   arm at blocks 0 and 24 beside the base arm's 2.246 / 2.499 % and the authors' bf16 0.170 / 0.169 %.
2. Stop condition: not under 0.5 % at both blocks = the kernel route is answered, say so.
3. `tt-project/t1638/ops-table-fp32.md` = header + ops-b00.md + ops-b24.md; tp-commit with NOTES.md.
4. Remove f201's folder, close ledger entry 8561; `ttp obligation receipt o569 "<evidence>"`; result.json
   (message = the full answer; cells dump, replay, answer; no_push).
