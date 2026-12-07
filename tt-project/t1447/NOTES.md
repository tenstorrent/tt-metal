# Task 1447: HyperFlow 8 forwards at 4 s, as served against speed defaults off on five more seeds

**Stopped by the coordinator's stop order of 11:05 PST 2026-12-07** (update of 11:12 PST): the user finds HyperFlow
right as it is (message id 3815: "lightx2v and hyperflow is great"), so the five-seed check is not needed.
Nothing was rendered, read or measured. There is no row and no verdict.

## What exists

- The rule, written before any frame (10:44 PST): `/home/smarton/fasth3/private/hyperflow-4s/RULE.txt`
  (sha256 `ecdc7e234abea11248743de23a8809a6580b66bfc4f1e51f69c4b8606a7a2c3b`) with `ADDENDUM-1-time.txt`. Kept as a record.
- The drivers in this folder, after task 1419's: `prep1447.sh` (stages the served tree 3170ed33b257 and the caches as
  reflink copies of task 1419's), `run1447.sh` and `drive_t1447.py` (one arm per job: hfs, hfo, hfa; seeds 45-49 of the
  ex4 start-picture request, 107 frames, 8 forwards), `blx04-submit.sh`, `chain1447.sh` (one job in line, holds back
  while a job labelled flash waits), `all1447.sh` (hfo, then hfs, then hfa), `close1447.sh` (the clean-up's last step).
- The arms, all at commit 3170ed33b257 (C++ build e73131f2687c) with `MINIMAX_H3_DYNAMIC_LENGTH=0`:
  hfs = as served (`MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0`); hfo = speed defaults off (hfs plus
  `MINIMAX_H3_AGMM_MODE=accurate`, the QKV, FF-up and SDPA matmul fidelities `hifi4`, `MINIMAX_H3_STEP_CACHE=0`,
  `MINIMAX_H3_ADALN_PRECOMPUTE=0`, `H3_VAE_DECODER_MM_FIDELITY=HiFi4`, `MINIMAX_H3_PROMPT_REUSE=0`); hfa = hfs plus
  `MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 MINIMAX_H3_PROMPT_REUSE=0`.
  `run1447.sh` holds the exact lists.
- The read scripts, never run: `edge1447.py`, `first1447.py` (unchanged copies of task 1420's), `pose1447.py`
  (task 1420's with a `.yuv` reference), `psnr1447.py` (PSNR and PCC of a twin against the hfo clip). The post step
  and the table script were not written.

## What ran

- `prep1447.sh` ran once (CPU only).
- blx04 job 621 (arm hfo, seeds 45-49) was submitted at 11:03 PST after two refusals by the disk check
  (/home under 300 G free). It never started: withdrawn at 11:14 PST (`tt-device-mcp kill 621`, status killed).
  No hfs or hfa job was submitted. No device time was used.

## Clean-up done for the stop order

- Detached driver `all1447` stopped with `ttp detach --stop all1447` (11:13 PST), before the job was withdrawn, so
  no further job could be submitted.
- `/home/smarton/fasth3/data/t1447` (12 G shown, reflink copies of task 1419's caches, no clip): the delete started
  at 11:16 PST as detached job `rm1447` of run 5270 (`rm -rf` of that literal path). It is slow: the host load was 122
  and about 2,000 files went per minute, with 32,700 left at 11:25 PST.
- Machine change 7903 (that folder) is closed by `close1447.sh`, detached as `close1447` at 11:27 PST: it waits for the
  delete to end, checks the folder is gone and then runs `ttp machines change close 7903`. Its record is `close.log` in
  this folder. Check: `ls -d /home/smarton/fasth3/data/t1447` says no such file, and `close.log` ends `close: rc 0`.
- Nothing of task 1419's or 1420's was changed (their folders were only read).

## If the check is ever wanted again

Run `prep1447.sh`, then `ttp detach all1447 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1447/all1447.sh`.
Remove `hfo.state` first: it still names job 621, which was withdrawn. The read (post step, tables, the look at 2x
crops and the diff video) is still to be written; seeds 42-44 come from task 1420's
`/home/smarton/fasth3/data/t1420/pose/so.txt` (S / O finest band 1.006, 0.904, 0.910 at 4 s).
