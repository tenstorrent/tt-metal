# t1736 notes (Flash 10 s against the author's SOL numbers)

## Done
- Step 1: the FIRST note went out 22:14 PST 12-12 (text: FIRST.md). LoFi is not his SOL; the same method in our
  tree is the `H3_SOL_ATTN` switch. His 10.44 s SOL / 13.54 s dense; ours 13.86 s stock, 12.55 s LoFi 3-6.
- Read from the tip (a03c58046a92): `H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=0` gives 0 dense forwards
  (policy.sol_schedule; Flash has no preset, so SolSchedule() defaults: dense_layers 2, sinks, pooled). There is no
  env key for dense_layers: every block sparse needs a wrap of `set_sol_request` in the driver (dense_layers=0),
  as task 1581's driver did (drive_flash1581.py:86-101). The lane env sets MINIMAX_H3_DYNAMIC_LENGTH=0.

## Step 2 design (device, one job, two at most)
- Box yyz2-d35u02 (/mnt/raid/smarton/fasth3-d35u02, `ttp lock yyz2-d35u02`) once task 1731 marks it usable;
  else yyz2-c21u08 (task 1700's toolkit) or blx04 through its broker.
- Files: drive_flash1736.py = t1588/drive_flash1588.py + `T1736_SOL_ALL=1` wrap; job1736.sh = t1731/job1731.sh
  with names changed; arm env files under the lane's tasks/: stock (none), sol6 (H3_SOL_ATTN=1 H3_SOL_TAU=1.25
  H3_SOL_DENSE_STEPS=0 T1736_SOL_ALL=1), lofi3456 (MINIMAX_H3_SDPA_LOFI_FORWARDS=3,4,5,6).
- Plan per arm: wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s42,mos-n243-f6-t-s43; arms one after another
  in one lock hold, sharing 570 s.
- First clip there must equal its twin by bytes (stock mos-n243-f6-t-s44 against task 1700's stock of that request).

## Next step
Write the driver, job script and env files; stage; launch detached; step 3 picture lines by t1700/RULE.md.

## State at 22:33 PST 12-12 (run 6806, after the 4th compaction)
- Obligation o692 (owed to the user for message 5117): progress recorded 22:26 PST; a receipt is owed once the
  answer exists (`ttp obligation receipt o692 "<evidence>"`), progress at least every 2 h until then.
- Order o694 (user msg 5125, ErosMax files on the Beanfield dev boxes): does not touch this task; nothing changed.
- Boxes: yyz2-d35u02 lock free, ssh answers; task 1731's notes (22:22 PST) decide it is usable (proof clip
  repeat-equal and equal to the lanes' tip-era records, latent 4f8fb198efee2097; it differs from blx04 job 343
  only because that tree is older than commit a3bcb6465a02). USABLE/READY and the lanes row were not written yet
  at 22:32 PST. yyz2-c21u08: lock free, ssh hung 4 times. blx04: FastH3 job 704 running, 705 queued (a job waits).
- Choice: yyz2-d35u02 (the spec's first box), job sent once READY/USABLE is on the box. Scripts: job1736.sh
  (box side, three arm blocks in one lock hold: stock, sol6, lofi3456), drive_flash1736.py (= t1588 driver + the
  every-block-sparse wrap under T1736_SOL_ALL=1), env files sol6.env / lofi3456.env.
- Twin of the first clip: the box's proof clip ex4s-n243-f6-e-s44 (latent 4f8fb198efee2097, frames 1130b80f...,
  sound e72f3fe5...) runs first in the stock arm.
- Next step: write the scripts, the dated rule addendum, stage them, launch detached.

## 22:42 PST 12-12: device job a sent to yyz2-d35u02 (run 6806)

- Files of this task (all committed): `drive_flash1736.py` (t1588's driver + `T1736_SOL_ALL=1`: the Sol request goes to
  every block, each request logged to `<out>/sol1736.jsonl`), `job1736.sh` (lane job, a copy of job1731.sh),
  `run1736.sh` (box side: arms as blocks in one lock hold, kernel-cache files written after each arm's warm-up clip),
  `send1736.sh` (host side: gate1731.sh, then `ttp lock --timeout 600 yyz2-d35u02 -- ssh ... run1736.sh`),
  `t1736-sol6.env` (H3_SOL_ATTN=1, H3_SOL_TAU=1.25, H3_SOL_DENSE_STEPS=0, T1736_SOL_ALL=1), `t1736-lofi3456.env`,
  `RULE-ADDENDUM.md` (written before any clip).
- Staged on the box (ledger entry 9810): bin/job1736.sh, bin/run1736.sh, in/drive_flash1736.py, tasks/t1736-*.env.
  READY and USABLE were there at 22:40 PST; lanes row of d35u02 is in fasth3-lanes.txt.
- Job a: `ttp detach job1736a ... send1736.sh a 570 stock=<6 clips> sol6=<6 clips> lofi3456=<4 clips>`;
  rc file `tt-project/state/runs/6806/job1736a.rc`, box log copy `/home/smarton/fasth3/data/flash-sol/jobs/a.log`.
  Labels on the box: `/mnt/raid/smarton/fasth3-d35u02/out/fl1736-{stock,sol6,lofi3456}/`.
  Exit 7 = send again (only missing clips render); a second job is the last one (two at most).
- Twin check: `fl1736-stock-ex4s-n243-f6-e-s44.json` must show latent 4f8fb198efee2097, frames 1130b80f..., sound e72f3fe5...
- After the job: fetch the json files and sol1736.jsonl into `/home/smarton/fasth3/data/flash-sol/out/<label>/`;
  rows per arm from `step_t` and `marks`; then the picture lines (rule of task 1700 unchanged): a copy of
  `tt-project/t1700/rows1700.sh` for the in-place frames route d35u02 -> yyz2-c31u02, `scatter1700.py --allow
  tt-project/t1700/ALLOW-rule.json`, sheet by a copy of `look1700.py` into `/home/smarton/fasth3/private/flash-sol/`.
- Obligation o692: progress recorded 22:26 PST; receipt once the answer exists.
