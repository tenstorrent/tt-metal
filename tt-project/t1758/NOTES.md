# t1758: wider trial of the VBench scorer of tt-metal PR 68772 (head c75cccda0748)

Measure only, no_push. Order: message 5239 (obligation o724, due 10:30 PST 12-13). Box: yyz2-c21u08
(lane /mnt/raid/smarton/fasth3-c21u08, staging folder t1758 inside it). Results: /home/smarton/fasth3/data/scorer-wide/.

## Clips (verified 07:40 PST 12-13: all 1344x768, 24 fps, 243 frames). D = /home/smarton/fasth3/data
| tag | what | path | sha256 (first 16) | our CPU VBench on record |
| a cam  | Flash stock, 6 forwards, text, seed 44, fast camera 18.6 px/frame, rendered on yyz2-c21u08 | D/t1700/post/vbclips/fl1700a-stock-mos-n243-fx-t-s44-raw.mp4 | 6114cecd8c571119 | subj 0.8515 bg 0.9204 img 0.6986 motion 0.9858 dyn 1.0 (D/t1700/post/vb/fl1700a-stock-s44-*.log) |
| b start | LightX2V as served, 4 forwards, hedgehog start picture, seed 44, rendered on yyz2-c21u08 | D/t1712/outB/lx/t1712lx-served-lex4s-n243-f4-a-s44.mp4 | 4ad06243f67f1ea3 | 0.9792 / 0.9819 / 0.7862 (D/t1712/measures/vb-t1712-lxa-s44.log), but on task 1712's crf-17 encode, not this file |
| c fl   | Flash as served, 6 forwards, first+last, seed 44, rendered on yyz2-c21u08 | D/t1712/outB/fl/t1712fl-served-ex4s-n243-f6-e-s44.mp4 | 7b494d2473cbc799 | 0.9739 / 0.9849 / 0.7826 (D/t1712/measures/vb-fle-s44.log), same caveat |
| d console | TT Console LightX2V, text, seed 44, as delivered | D/console-lines/clips/ttc-lx-mos-t-s44/ttc-lx-mos-t-s44.mp4 | 378df63d19cfb280 | 0.8965 / 0.9176 / 0.6527, motion 0.9851, dyn 1.0 (D/t1701/vb/ttc-lightx2v-s44-*.log) |

## Plan
- Stage as task 1711 did (files in D/t1711): his models tree by `git archive c75cccda0748 models/tt_dit models/common models/conftest.py`
  -> t1758/w; site (D/t1711/site) -> t1758/site; weights (D/t1711/vbcache, sha256 in D/t1711/out/vbcache-big.sha256) -> t1758/vbcache;
  build of the PR head (key 70b419353142) put together on the box from lane build build-f1d42f712847 + D/t1711/out/delta.tar.xz
  (plan.tsv, want.files) then fix.tar.xz (fix.list, fix.files) -> t1758/build. Both archives are needed.
- Device backend: lane venv python, PYTHONPATH w:build/ttnn:build/tools:site, TT_METAL_HOME=build. Job A = run 1 of all four clips in
  one process (budget 570 s), job B = run 2 in a new process. A job stopped on time is sent again and resumes.
- CPU backend: on yyz2-c21u08's own CPUs (yyz2-c31u02 still runs task 1740's work), /mnt/raid/smarton/fasth3-score/venv python,
  24 threads, nice 19, one clip per `ttp lock --cpu` command.
- Table: table1758.py -> D/scorer-wide/table.txt, copy here.

## State
- 07:40 PST: clips verified. Nothing on the box yet. Next: write scripts here, add the ledger entry, stage, launch chain.

## State 07:55 PST 12-13 (run 6978)
- Scripts written and syntax-checked: score1758.py (driver, both backends), box1758.sh (box side: asm, cpu, tt, folder),
  stage1758.sh (project host: copies + assembly under `ttp lock --cpu`), chain1758.sh (device run 1 = job A, device run 2 =
  job B, then CPU clips a, d, b, c, each under the box lock; state in tt-project/t1758/chain/).
- Ledger entry #9949 on yyz2-c21u08 for /mnt/raid/smarton/fasth3-c21u08/t1758 (expires 2026-12-20).
- Launched detached from run 6978: `t1758-stage` (stage1758.sh) and `t1758-chain` (chain1758.sh <stage rc file>).
  Logs: tt-project/state/runs/6978/t1758-stage.log, t1758-chain.log; chain state: tt-project/t1758/chain/chain.log.
- Results are pulled to /home/smarton/fasth3/data/scorer-wide/out/{tt-run1,tt-run2,cpu-run1}.json.
- Next: when chain.log has CHAIN_END, run `python3 tt-project/t1758/table1758.py` (writes the table to
  /home/smarton/fasth3/data/scorer-wide/table.txt and tt-project/t1758/table.txt), post `ROWS scorer-wide:`, record
  `ttp obligation receipt o724`, write result.json (cells: clips, stage, cpu-runs, device-runs, table, header, handback).
- If a job stops on time (rc 7) the chain sends it again (up to 4 sends); the table says the run was split.
- If the chain died: relaunch `ttp detach t1758-chain2 --idle-ok "waits on the yyz2-c21u08 lock" -- tt-project/t1758/chain1758.sh <rc file>`
  (it adopts `*.done`; a send whose log exists is not repeated, the next number is used).

## State 08:01 PST 12-13 (run 6978, after compaction 6)
- Staging (detached t1758-stage): models tree, drivers and the four clips are on the box (in/a..d.mp4, sizes equal).
  `ttp copy` caps rsync at 2 MB/s, so site (236 MB), vbcache (825 MB) and the build archive (150 MB) take about 10 min more.
- The seeding of the weights from the box's shared scoring cache was NOT done (the --cpu lock was held; the rsync
  takes about 10 min and the box lock is the longer wait anyway). The weights come by rsync from task 1711's vbcache.
- 08:03 PST: chain1758.sh's run() now waits out rc 75 (lock or box busy; 12 waits) instead of ending; the first chain
  (t1758-chain, only waiting for the staging) was stopped with `ttp detach --stop` and relaunched as `t1758-chain2`:
  rc file tt-project/state/runs/6978/t1758-chain2.rc.
- Clip d: task 1701 scored t1701/ttc/ttc-text-s44.mp4, sha256 equal to my pick (378df63d...), so its own numbers are
  from the same file.
- table1758.py and ours.json written (the table from out/*.json; exit 3 while values are missing).
- Next: wait for `assembly rc 0` in t1758-stage.log; the chain (detached t1758-chain2) then sends device job A, B and
  the four CPU clips; at CHAIN_END run `python3 tt-project/t1758/table1758.py --write`, post `ROWS scorer-wide:`,
  `ttp obligation receipt o724`, write result.json.

## State 08:07 PST 12-13 (run 6978, after compaction 7)
- Staging (detached t1758-stage): `site sent` at 08:03:56 PST; the weights copy (825 MB) waits for its turn on the shared
  copy lane (another FastH3 copy of 54 MB ahead), then the build archive (150 MB), then the assembly under `--cpu` lock.
- Chain: detached `t1758-chain2` (rc file tt-project/state/runs/6978/t1758-chain2.rc), waits for the staging's rc file.
  chain/ still empty. The old `t1758-chain` was stopped by me.
- Next: wait for `assembly rc 0` in t1758-stage.log; the chain then sends ttA, ttB, cpu a, d, b, c. At `CHAIN_END all
  runs in` (chain/chain.log): `python3 tt-project/t1758/table1758.py --write`, check it, commit table.txt, note
  `ROWS scorer-wide:`, `ttp obligation receipt o724`, result.json (cells: clips, stage, cpu-runs, device-runs, table,
  header, handback; no_push "measure only"; say nothing was changed for order o759).
- If the run ends first (about 09:25 PST): hand off `waiting`, retry_when
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6978/t1758-chain2.rc`, wake_tier standard.

## State 08:16 PST 12-13 (run 6978, after compaction 8: hand-off `waiting`)
- Staging (detached `t1758-stage`, rc file tt-project/state/runs/6978/t1758-stage.rc): site, models tree, drivers, clips on the
  box; weights copy at 421 of 825 MB at 08:14 PST (about 0.65 MB/s on the shared copy lane); then delta.tar.xz, then the assembly
  under `ttp lock --cpu` (log line `assembly rc 0` = cell `stage` done). Safe to run again: `bash tt-project/t1758/stage1758.sh`.
- Chain: `t1758-chain2` stopped by me before any send; relaunched as **`t1758-chain3`** (rc file
  tt-project/state/runs/6978/t1758-chain3.rc) with the CPU clips two a send: sends are `ttA`, `ttB`, `cpu-ad` (a,d), `cpu-bc`
  (b,c). State in tt-project/t1758/chain/ (chain.log; `CHAIN_END all runs in` = all rows in). It waits at most 60 min for the
  staging's rc file, counted from 08:14 PST.
- CPU backend import test on the box passed (scoring venv python 3.10.12, torch 2.14.1+cpu; the device backend's host torch
  is 2.11.0+cpu: the table prints torch per process). The CPU record will have two processes (a,d and b,c).
- yyz2-c31u02 at 08:09 PST: load 38, task 1740's xdec1740.py still at about 20 cores: the spec's condition for CPU scoring
  there is not met, so the CPU clips stay on yyz2-c21u08.
- Notes sent: `RATE: scorer-wide 11:00 PST`; obligation o724 progress at 07:54 and 08:15 PST (due 10:30 PST: record progress
  again at the wake; receipt once the table is checked).
- Orders o759 (message 5301) and o772 (message 5314) are for other tasks: nothing changed here for them.
- Wake (retry_when = detach check of t1758-chain3.rc):
  1. `tail -n 5 tt-project/t1758/chain/chain.log`. If the chain ended because the staging's rc file was late or the staging
     failed: read `tail -n 3 tt-project/state/runs/6978/t1758-stage.log`, fix, rerun stage1758.sh detached, relaunch the chain
     (`ttp detach t1758-chain4 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1758/chain1758.sh <stage rc file>`).
     A failed job: first error line and last 20 lines of chain/<name>-<k>.log and the box's jobs/ log before naming a cause.
  2. `python3 tt-project/t1758/table1758.py --write | head -n 30`; check line 1 (the header by the order's rule) and each row.
  3. Commit table.txt and chain/ with tp-commit; `ROWS scorer-wide:` note with the table; `ttp obligation receipt o724`.
  4. result.json `done` with cells clips, stage, cpu-runs, device-runs, table, header, handback; `message` = header line, the
     per-clip result, seconds a clip per backend, the folder command
     (`ttp lock yyz2-c21u08 -- ssh yyz2-c21u08 "bash /mnt/raid/smarton/fasth3-c21u08/t1758/drv/box1758.sh folder <run> <dir>"`),
     what is staged (ledger entry #9949), `no_push` "measure only".

## State 09:40 PST 12-13 (run 7010: all rows in, table written)
- The chain ended rc 1 only because the route to the box dropped at 09:34 PST during the last CPU send (rc 255). The CPU job for
  clips b,c went on on the box and ended `RESULT DONE` at 09:38 PST. Pulled out/ and jobs/ by rsync at 09:40 PST.
- `python3 tt-project/t1758/table1758.py --write` exits 0: 20 of 20 rows inside the tolerance, device run 2 = run 1 on every
  value. Table: /home/smarton/fasth3/data/scorer-wide/table.txt and tt-project/t1758/table.txt (equal).
- table1758.py now also prints the pairs over the dynamic-degree threshold (18.0 at 768; 1.0 needs 20 of 80).
- Ledger entry #9949 edited to the true size (5.5 G, of it 3.0 G kernel cache).
- No third device run: the order says device twice. The hand-back command (`box1758.sh folder`) has the same body as the
  jobs that ran (tt mode); its clip list is the only new part and was not run on a device.
- Left: ROWS note, obligation receipt o724, result.json. Nothing runs on the box for this task.

## State 09:45 PST 12-13 (run 7010: handed off done; the commit messages say 09:50 and 10:05 PST, those labels were ahead of the clock)
- Table committed (54e8b41ee68b; `chain/` is ignored state and stays untracked: tp-commit refuses a directory path).
- `ROWS scorer-wide:` note posted; `ttp obligation receipt o724` recorded; box hours were recorded by the chain (478, 97, 145 s).
- Folder mode of box1758.sh: its clip-list lines checked off the device (tag = basename, empty and non-mp4 files skipped,
  same `tag path` format as drv/clips.txt); never run on the device as such (the order said device twice).
- Nothing of this task runs on yyz2-c21u08; the staged folder stays under ledger entry 9949 (ends 2026-12-20 12:00 PST).
- Nothing left for this task.
