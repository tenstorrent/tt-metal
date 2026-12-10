# Task 1700: how to run the device jobs

All commands are run on blx04 from `/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1700`; `ttp` is
`/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp`. The toolkit is task 1686's, renamed and fitted;
nothing here resets a box, writes a chip or uses sudo.

Cell: Flash 10 s text 1344x768, case `mos-n243-f6-t`, 6 forwards, seeds 44 42 43. One code state for every arm:
commit `d9649bb06011` on the lane's build `a29b7b89691c`. A device job is at most 570 s. A label's ending names
its arm; the job script and the driver both refuse to open the device when the keys are not the arm's.

| arm | keys |
|---|---|
| stock | none |
| lofi-56 | `MINIMAX_H3_SDPA_LOFI_FORWARDS=5,6` |
| lofi-last | `MINIMAX_H3_SDPA_LOFI_FORWARDS=6` |
| lr23 | `MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE=2/3` |
| lr23-lofi-56 | lr23's keys and `T1700_FORCE_LOFI=5,6` (the driver's hook sets forwards 5 and 6 to LoFi) |
| lr23-lofi-last | lr23's keys and `T1700_FORCE_LOFI=6` |
| blocks | seconds only, one process: block A stock, B lr23, C lofi, D lr23 + lofi; `T1700_BLOCK_LOFI=5,6` or `6` |

## The commands

Picture jobs, yyz2-c21u08 only. Each clip stage is one job: two arms, each its own process, plan per arm: warm
clip of seed 44, then seeds 44, 42, 43. Stage `j1` = stock + lofi-56, then the stock compare with task 1686's
stock; `j2` = lr23 + lr23-lofi-56; `pic` = the picture rows of every pair against `fl1700a-stock`:

    BOX1700=yyz2-c21u08 ttp detach j12-1700 --idle-ok "waits on the lane lock" -- tt-project/t1700/chain1700.sh j1 j2 pic

The fallback, only when asked (`j3` = lofi-last + lr23-lofi-last):

    BOX1700=yyz2-c21u08 ttp detach j3-1700 --idle-ok "waits on the lane lock" -- tt-project/t1700/chain1700.sh j3 pic

The seconds job, yyz2-d30u08 only (`s1` = arm blocks, one process, blocks A B C D A B C D of 3 clips each):

    BOX1700=yyz2-d30u08 ttp detach s1-1700 --idle-ok "waits on the lane lock" -- tt-project/t1700/chain1700.sh s1

In front of the `s1` launch, when wanted: `LOFI1700=6` (LoFi on forward 6 alone in blocks C and D),
`PLAN1700S="A D C B A"` (another block order), `LABEL1700S=fl1700t-blocks` (a second seconds job; a blocks label
is run once, also when the clock cut it short: its clips are kept and usable).

Has a chain ended? Read only, touches no box; exit 0 = ended, 1 = still runs, 2 = no such job (use as `retry_when`):

    tt-project/t1700/probe1700.sh j12-1700
    tt-project/t1700/probe1700.sh j3-1700
    tt-project/t1700/probe1700.sh s1-1700 yyz2-d30u08

Other commands:

- The same launch again finishes what is missing: clips that are there are not made again.
- A stage sends one job; `MAXJOBS1700=<n>` in front allows more (a clip stage the clock stopped: launch it again).
- An arm that failed is not sent again unless `RETRY1700=1` is put in front of the launch.
- Stop a chain: `ttp detach --stop <name>`; the running arm gets a stop file, ends its clip and closes the device.
- Picture rows alone (after the clip stages): `BOX1700=yyz2-c21u08 ttp detach pic-1700 --idle-ok "waits on the CPU host" -- tt-project/t1700/chain1700.sh pic`
- Picture rows of one pair by hand: `T1700_SEEDS="44 42 43" tt-project/t1700/rows1700.sh <ARM label> fl1700a-stock mos-n243-f6-t`
- A table against the rule by hand: `python3 -I tt-project/t1700/scatter1700.py --allow tt-project/t1700/ALLOW-rule.json /home/smarton/fasth3/data/t1700/post/QUAL-<ARM label>-vs-fl1700a-stock.txt`
- The stock compare by hand: `python3 -I tt-project/t1700/stockeq1700.py /home/smarton/fasth3/data/t1700/out/fl1700a-stock fl1700a-stock mos-n243-f6-t /home/smarton/fasth3/data/t1686/out/fl1686b-stock fl1686b-stock`
- Undo on a lane (removes only `<lane folder>/t1700`): `ttp lock yyz2-c21u08 -- tt-project/t1700/undo1700.sh yyz2-c21u08`

Checks without a box (no ssh, no lock):

- `python3 -I -B tt-project/t1700/selftest1700.py` (the driver's arm and hook logic, the tables, the stock compare)
- `bash tt-project/t1700/dry1700.sh chain` (every stage of the chain as a dry run, scratch in `tmp/dry`)
- `DRY1700_DIR=$PWD/tmp/dry-1700 tt-project/harness/bin/fasth3-cpu bash tt-project/t1700/dry1700.sh 1700` (the job script with a stand-in driver, about 6 minutes)
- One dry chain by hand: `DRY1700=1 T1700_ROOT=$PWD/tmp/dry BOX1700=yyz2-c21u08 tt-project/t1700/chain1700.sh j1 j2 j3 pic`

## How a chain ends

The chain's log is `<run folder>/<name>.log`, its exit code `<run folder>/<name>.rc` (`ttp detach` prints both).

| last line of the log | exit | meaning |
|---|---|---|
| `CHAIN_DONE j1 j2 pic on yyz2-c21u08` | 0 | every stage ran: clips made and fetched, tables written |
| `CHAIN_DONE ..., but an arm FAILED in: ...` | 6 | an arm failed or ran the wrong keys; its rows are marked, not compared |
| `CHAIN_FAIL stock-differs: ...` | 1 | this task's stock is not task 1686's stock (`post/STOCK-EQ.txt`); no later stage ran |
| `CHAIN_FAIL stock-missing: ...` | 1 | a stock record of a seed is missing, so the compare is not whole; no later stage ran |
| `CHAIN_FAIL stage <stage> runs on <lane> only, ...` | 2 | a stage on the wrong box; nothing was sent |
| `CHAIN_FAIL stage <stage> on <lane>` | 1 | the line before says what; after `<stage>: not done after 1 jobs: <labels>` (the clock stopped an arm) launch again |
| `CHAIN_FAIL ...` | 1 | the line says what (the rule files, the commit, staging, another chain alive); nothing was sent |
| `LOCK-NOT-OURS-15MIN ...` | 75 | the lane was in use or its lock busy for 15 minutes in total; launch again later |

After `STOCK_DIFFERENT` the stages `j2` and `j3` refuse to start until stage `j1` has written the file again.

## Where things land (blx04, under `/home/smarton/fasth3/data/t1700/`)

- `chain/<lane>/state`: one `sent` and one `end ... rc=` line per device job. `k1700<stage><n>-<time>.log`: that job's lines.
- `chain/yyz2-c21u08/LABELS-j1` (`-j2`, `-j3`), `chain/yyz2-d30u08/BLOCKS-<label>`: written when the stage's device part is done.
- `out/<label>/`: `<label>-mos-n243-f6-t-s<seed>.{json,mp4,rows.npy}`, `results.jsonl`, `run.log`, and for the clip
  stages `frames/` and `pack/` (the frames, as task 1686 fetched them; the rows need them).
  Labels: `fl1700a-stock`, `fl1700a-lofi-56`; `fl1700b-lr23`, `fl1700b-lr23-lofi-56`; `fl1700c-lofi-last`,
  `fl1700c-lr23-lofi-last`; blocks `fl1700s-blocks` (clips `fl1700s-blocks-<a|b|c|d><n>-mos-n243-f6-t-s<seed>`, mp4 and records only).
  Each record holds `arm`, the keys as the process read them, `sdpa_steps` (what each forward was set to), `sdpa_arm_ok`, `build`, `overlay_commit`.
- `post/STOCK-EQ.txt`: first line `STOCK_EQUAL`, `STOCK_DIFFERENT` or `STOCK_MISSING`, then both hashes (latent, frames) per seed.
- `post/SEC-j1.txt`, `SEC-j2.txt`, `SEC-j3.txt`: seconds per clip and per forward, each arm beside `fl1700a-stock`
  (for j2 and j3 the base is another job's, the table says so); `SEC-j2-own.txt`, `SEC-j3-own.txt`: the stage's own two arms, one job.
- `post/SEC-fl1700s-blocks.txt`: the blocks table (means per arm, saving against A, each block in the order run with
  the host load, the per-forward seconds, dense forwards against A's); `AB-<name>.txt`, `RECON-<name>-...`: the same
  records through `fasth3_ab.py` and `fasth3-reconcile`.
- `post/QUAL-<ARM label>-vs-fl1700a-stock.txt`: the picture table. Its own HOLD/MISS words decide nothing here.
- `post/RULE-<ARM label>-vs-fl1700a-stock.txt`: every seed's read against `ALLOW-rule.json` (cell tx10), `ok` or `OVER`,
  and a last line `OVER the allowance: N seed reads, M means`. The seed reads decide (RULE.md, RULE-1686.md).
- `post/<ARM label>-vs-fl1700a-stock/look/mos-n243-fx-t-s<seed>-pair.mp4` (stock left, arm right), `-page.mp4`, `-absdiff.mp4`.
- `stage/`: the local copies sent to the lane. On the lane everything of this task is in `/mnt/raid/smarton/fasth3-<c21u08|d30u08>/t1700/`.

The seconds tables are made on blx04 (small Python at once). The picture rows run on the borrowed CPU host
yyz2-c31u02 under a shared lock at nice 19, in `/mnt/raid/smarton/fasth3-t1700`. VBench is not in this toolkit.

## Expected time (not measured for this task; from task 1686's jobs of the same shape)

- Staging: about 1 to 2 minutes. One clip job with two arms: about 300 s (per arm: load about 70 s, warm clip
  about 35 s, three clips of about 14 s). The lr23 arms and the hook's LoFi forwards trace new programs in their
  warm clip; if an arm has under 150 s left it is not started: launch the stage again.
- The blocks job: 25 clips in one process, about 450 s or more; the first clip of every block is left out of the
  means. If the clock cuts it short the table is made of the blocks that ran.
- Pack on the lane about 2 minutes, fetch about 1 minute, then the picture rows on the CPU host.
