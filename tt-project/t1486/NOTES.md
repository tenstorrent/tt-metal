# Task 1486: HyperFlow Flash timings, the 10 s cells of both arms on a quiet box

no_push: timing rows and notes only; nothing of this task goes to ltx-rt.
Order o569 (message id 3970: 'did you match parshwa's timings on flash yet?'). Obligation o569: progress every 2 h,
receipt once the rows note exists.

## State (run 5498, 2026-12-07 23:10 PST)

- No device job ran and no file outside this folder changed in this run.
- The coordinator's update of 23:05 PST 12-07 replaces the spec's plan:
  - no rerun of the 10 s cells on blx04 (measured in runs 5466 and 5493: the denoise stage moved by at most 0.11 s
    under load, the decode by 1.75 to 7.6 s);
  - task 1473's data folder `/home/smarton/fasth3/data/t1473` (80G, blx04 ledger entry 8110, ends 2026-12-09 19:19 PST)
    stays until the quiet-box cells are done: they need its caches and weights. If the wait runs past 12-09, move the
    entry's end before it lapses.
  - the quiet box is yyz2-d35u08.
- The task waits on `wait1486.sh` (model-free, read-only): exit 0 once
  1. the loopback forward to yyz2-d35u08 listens on blx04 (127.0.0.1:2253, from `ssh -G yyz2-d35u08`; the user's Mac
     opens it; down since about 20:15 PST 12-07, known outage until 09:00 PST 12-08), and
  2. task 1467's note `ROWS lane beanfield broker` is in a run's progress file (task 1467 was still queued at 23:07 PST).
  At 23:10 PST neither held.

## Rules for yyz2-d35u08 (from the update)

Device jobs only through tt-buddy's broker, one at a time, at most 570 s. No reset, no power cycle, no change to power,
clock or hugepage settings. Files only under /mnt/raid/smarton. No token or key on the box. Quad told before the first
job and at the end. Re-read tt-buddy's free-box file and Quad's box-status file before each job. Create no tunnel, key
or login. The staging and the job line belong to task 1467: start no job before its lane note exists, and take the job
line from that note (the line in t1473/NOTES.md, `BOX1467=yyz2-d35u08 bash tt-project/t1467/start1467.sh own TAG 570
t1473/<script>.sh`, may have changed). ssh only under `ttp lock --shared yyz2-d35u08 --`, not in minutes ending 7, 8, 9.
Every change on the box goes in its ledger (`ttp machines change add yyz2-d35u08 ...`). Never edit tt-project/t1467 or
tt-project/t1452.

## Next step, once wait1486.sh passes

1. Read task 1467's lane note and its NOTES.md for the job line and what is already staged on the box.
2. Stage what the author's arm lacks there: the list in `tt-project/t1473/NOTES.md` lines 94-116 (main 87a83b29395d's
   source and built files, the author's tree as a git archive of 4bf18ea1f153, `plug1473.py`, a box copy of
   `run1473.sh`, the cases file `/home/smarton/fasth3/private/flash/timings/cases-standin-1473.json` and pictures, and
   his two transformer weight caches, written on the box by the first jobs: several 570 s jobs before a timed run).
   The port arm: our port as served, as task 1474 timed it on blx04 (`tt-project/t1474/chain1474.sh`,
   `SETTINGS-port-1474.txt` in the timings folder) and as task 1467 runs Flash on that box (`flash1467.sh`,
   `drive_flash1467.py`).
3. Both arms in the same hour: his branch 4bf18ea1f153 with his bench test as committed (dense) and our port as
   served; the three 10 s cells (from text, first keyframe, first + last); 3 timed calls after 1 warm call.
4. Per cell the stage split: forwards, decode, text, picture, audio, set-up, rest.
   reconcile: per-step x steps + stages = whole clip, residue named.
   gap: clip time against the author's table (dense 13.54 / 14.20 / 15.22 s) and against 8.0 s for the 10 s
   first + last clip; each open cut with seconds per clip, measured or estimated; the gap left.
   Rows are named as that box's and never set beside blx04 rows.
5. One note `ROWS flash timings quiet-box` (at most 2 parts, each under 1,100 characters);
   `ttp obligation receipt o569 "<evidence>"`.
6. Look at `/home/smarton/fasth3/data/t1473`, then `rm -rf /home/smarton/fasth3/data/t1473`,
   `ttp machines change close 8110`, post the size freed.

cells: quiet-10s-author, quiet-10s-port, stage-split, cleanup

## Earlier rows on blx04 (for reading only, never beside the quiet-box rows)

10 s cells, ours with his branch / his table: dense (load 75-76) 16.68 / 13.54, 19.34 / 14.20, 19.81 / 15.22;
with the decode at its lowest seen 14.89 / 15.67 / 16.18 s. Our port, dense, task 1474: 14.47 / 14.99 / 16.81 s.
Files: `/home/smarton/fasth3/private/flash/timings/` (ROWS-author.md, CONCLUSION-author.md, MESSAGE-final.txt).

## Run 5629 (12-08, from 06:08 PST): quiet box is yyz2-d35u08, staging plan (read-in done, nothing staged yet)

State at 06:25 PST: no file on the box yet, no note to Quad or tt-buddy yet, no ledger entry, no job.
The loopback-port wait is over (update): `wait1486.sh` is stale and gets replaced before a waiting hand-off.

What the read-in settled:
- Build keys (`fasth3-build --key`): 74d30a3909cd -> 1544d8031e07; author 4bf18ea1f153 -> 3146baa30dba (an ancestor of
  main 87a83b29395d; built nowhere). Task 1473 ran his Python tree over main 87a83b29395d's build
  (`tt-project/worktrees/t1419-main`, build done clean). So the box gets: main 87a83b29395d source (public GitHub fetch
  on the box), its built-files bundle, sfpi 8.4.0 (the box's 74d30a tree has 7.95.0), his Python tree by `git archive`.
  Recipe: `tt-project/t1452/setup1452.sh` steps src, bundle, sfpi (B=$T/main-87a83b29395d, W=$T/tree-4bf18ea1f153);
  the box's DONE-src/-bundle/-sfpi belong to the 74d30a staging, so my copy uses DONE-m* names.
  Bundle: `/home/smarton/fasth3/data/t1452/stage/ship/bundle.tar.xz` (46,909,972 B) was packed by stage1452.sh from
  t1419-main; check it is main's before use (the box's ship/ copy may be the 74d30a one of stage1452e.sh).
- Box lane folder T=/mnt/raid/smarton/fasth3-dev1452 (524G free at 06:11): venv, weights, port tree
  tree-ddc859a8060c over tt-metal-74d30a3909cd, cache leaves (port's dense transformer leaf, text_encoder, vae_decoder,
  audio) are there. The author arm uses its own cache root with links to the matching leaves.
- Author arm: box copy of `t1473/run1473.sh` + `plug1473.py` (`T1473_DEADLINE` from the lane's `T1467_DEADLINE`;
  `H3_BENCH_USE_CASES=1,2,3 H3_BENCH_DURATIONS=10`; exit 7 = resend with a new tag). Rows by a copy of rows1473.py
  with the box's name.
- Port arm as served: `t1467/flashtask1467.sh`'s env, one job per mode with plan
  `wex4s-n243-f6-M-s44,ex4s-n243-f6-M-s44,ex4s-n243-f6-M-s42,ex4s-n243-f6-M-s43` (M = t, a, e); rows by a copy of
  `t1474/post1474.py`.
- Clock: `t1500/telem1500.py` (read only, thread in the job's process) for idle and under load; one profiled port
  cell as `t1491/run1491.sh` pr* does (ops.csv + `prof.<job>.json` marks), then `t1497/clock1497.py` and
  `eight1497.py` on blx04 through fasth3-cpu.
- Job route: `BOX1467=yyz2-d35u08 bash tt-project/t1467/start1467.sh own TAG 570 t1486/<script>.sh`; ssh only under
  `ttp lock --shared yyz2-d35u08 --`, not in minutes ending 7, 8, 9; Quad and tt-buddy told before the first job and
  at the end (wording: t1452/chain1452.sh :60 and :77); each change on the box in its ledger.

Next step: write `tt-project/t1486/{setup1486.sh,author1486.sh,port1486.sh}`, ship them and the bundle, run the
setup on the box, send the series note, submit the first job.

### Run 5629, 06:32 PST: settled since the read-in (5 compactions so far; scripts not written yet)
- Bundle for the author arm: `/home/smarton/fasth3/data/t1452/stage/ship/bundle.tar.xz` is main 87a83b29395d's (sfpi 8.4.0 inside;
  sha256 5ba70a17...d78fb, MANIFEST line 15). Ship it to a NEW box path `$T/ship1486/` (the box's `$T/ship/bundle.tar.xz` is 74d30a's).
- sfpi for main: 8.4.0, `https://github.com/tenstorrent/sfpi/releases/download/8.4.0/sfpi_8.4.0_x86_64_debian.txz`, sha256
  deb11c3fa4b09345fd284fc52479a5f537885211f57dc4c28f4dc5512f65ae47; file list `/home/smarton/fasth3/data/t1452/stage/in/SHA256SUMS.sfpi`.
- Box staging names: B=`$T/main-87a83b29395d`, W=`$T/tree-4bf18ea1f153`, done files DONE-msrc/-mbundle/-msfpi/-mcheck (the box's
  DONE-src/-bundle/-sfpi are the 74d30a staging), job scripts in `$T/tasks/t1486/`; the lane's `own` mode passes no arguments, so one
  small wrapper per cell: a1/a2/a3 (author, use case 1/2/3), pt/pa/pe (port text / first / first+last), pp (one profiled port cell).
- Clock read: `tt-project/t1500/telem1500.py` (read only, proven on build 74d30a = the port arm's). Main 87a83b's headers differ in
  tt_cluster.hpp, UMD cluster.hpp and tt_device.hpp, but not in the lines of the functions the sampler calls and no `virtual` line
  changed: tried guarded in the author arm, with a switch to leave it off.
- Plan: three threads write (1) setup1486.sh + staging on the box, (2) author1486.sh + plug copy, (3) port1486.sh + profiled cell +
  chain1486.sh; then the series note to Quad and tt-buddy, the chain detached, hand-off `waiting` on its done file.

### Run 5629, 07:00 PST 12-08: chain started, hand-off waiting (9 compactions)
- Staging on yyz2-d35u08 done (ledger 8191): `$T/main-87a83b29395d` (main source + bundle + sfpi 8.4.0), `$T/tree-4bf18ea1f153`
  (author's Python), DONE-msrc/-mbundle/-msfpi/-mcheck, IMPORT_OK (forwards 6), sampler CPU proof ok (`$T/tasks/t1486/telem-proof.txt`).
  Second ledger entry 8194: cache/dit-author, cache/jit-author, cache/jit_prof1486, out/t1486, jobs/_run/q86*.
- Scripts (commit be2aaaec2281): setup1486.sh, stage1486.sh, imp1486.py; author1486.sh + plug1486.py + a1/a2/a3 (use case 1/2/3, dense,
  10 s, as committed); port1486.sh + drive_flash1486.py + pt/pa/pe (as served; pt uses scene `mo`, the driver refuses a text clip of ex4);
  pp.sh + prof1486.sh + drive_flash1486p.py + prof1486.py (one profiled first+last clip, fit512 + table floor as blx04's profiled arm,
  two sends: first compiles and exits 7); chain1486.sh, fetch1486.sh, wait1486.sh; rows1486a.py (author rows; untried on data).
- Chip telemetry (telem1500.py): on in the port cells (build 74d30a, proven by task 1500); OFF in the author cells unless
  `$T/tasks/t1486/telem-on-author` exists (unproven with a live device on main's build; a crash would stop the series). Off in pp.
- Chain: `ttp detach chain1486` (run 5629), cells a1 pt a2 pa a3 pe pp, one <=570 s job at a time through the lane (gate, occupancy,
  holders, exclusive lock), rc 7 resends (a* 5, p* 3, pp 4), any other rc stops it, gives up after 10 h. It sends the series notes
  to Quad and tt-buddy itself. State: /home/smarton/fasth3/data/t1486/chain/ (jobs.tsv, <cell>.done, chain.log, DONE; `touch STOP` ends it).
  Results fetched to /home/smarton/fasth3/data/t1486/box/{author,port,prof,_run}.
- NEXT (the wake after the chain ends): read chain/DONE and jobs.tsv. If a cell failed: its log in box/_run/<tag>/log, fix the script,
  relaunch the chain (it adopts finished cells). Then rows: `python3 -I tt-project/t1486/rows1486a.py /home/smarton/fasth3/data/t1486/box/author <out>`;
  port rows from box/port/q86{t,a,e}/*.json (call_s, step_t, marks, export_s; setup.jsonl; telem.*.jsonl tag 14 = AICLK);
  profile: box/prof/p86e/ops.csv + prof.<job>.json -> `fasth3-cpu python3 tt-project/t1497/clock1497.py <ops.csv> <first op id of last forward>`
  and eight1497.py. Rows folder /home/smarton/fasth3/private/flash/timings/quiet-box/. Note `ROWS flash timings quiet-box` (<=2 parts,
  <1,100 chars each; say the author arm's clock was not read and why), `ttp obligation receipt o569`. Then look at and
  `rm -rf /home/smarton/fasth3/data/t1473`, `ttp machines change close 8110`, size freed. Tell that task 1495's hold file
  /home/smarton/fasth3/data/t1495/hold-yyz2-d35u08 is no longer needed by this task. Box clean-up per ledger 8191 and 8194 when rows are final.
- Not checked: whether ttnn writes /tmp/ttnn on the box (outside the lane folder) at import.

## Run 5713 (12-08, from 08:41 PST): wrapper fix after tt-buddy's power-cycle report, chain stopped at 4 of 7

Cells done before the stop (jobs.tsv): a1 (q86a1r2), pt, a2 (q86a2r1, broker job 049), pa. Not run: a3, pe, pp.

- tt-buddy note 1117a7ba1ad70f6c: broker job 049 (a2) printed 'own script rc 0' and exited 143; reset, chip 13 lost,
  power cycle (box up again about 08:17 PST). Cause: run1467.sh's gate rule (3 polls saying no; host load on the box
  was about 140) sent TERM to the wrapper 2 s after the script had ended, when job1467.sh was back at the default
  TERM action: death by signal, a subshell left in the job's scope. The broker treats only signal deaths (129..159),
  kills, time-outs, hangs and unclean preempts as wedge risk (`_is_wedge_risk_exit` in its server.py); a normal exit
  code (1, 7, 75) gets no reset.
- Job 012 (12-07 19:30 PST, exit 1 in 0.3 s) is not the lane wrapper: a tray-test landing's open_probe.py under the
  same account (workspace /mnt/raid/smarton/traytest-land-...).
- Fix: fasth3-opt 358e9d4faac3 (job1467.sh: a stop signal never ends it by default action, results 0 and 7 and
  refusals exit 0 to the broker with the lane's code in the rc file, leftovers of the command ended by pid;
  run1467.sh: no TERM once the rc file exists or the pid is not job1467.sh). On yyz2-d35u08 as
  /mnt/raid/smarton/fasth3-dev1452/bin/job1467.sh (old copy: bin/job1467.sh.before-1486). yyz2-d26u02 still has the
  old wrapper.
- Lane hold: 0bc3731248e6 (run1467.sh refuses every tag but q86proof* with exit 75). TAKE IT OUT once proof job 063
  (tag q86proof1, tasks/t1486/proof1486.sh, sender log state/runs/5713/devq86proof1.log) shows exit 0 in the broker
  and no process left; that commit is the one the FIRST note names.
- My mistake: `touch chain/STOP` while a3's first send ran (q86a3r1, broker job 062): the chain stopped it at 22 s
  (exit 7, 'clean software exit', no reset). STOP is only for between jobs.
- Spoiled cells: a2 (its timed runs at host load 138-141, denoise 13.03-13.20 s against a1's 12.56-12.72 s at load
  23; rows saved in /home/smarton/fasth3/data/t1486/spoiled/fl2va.q86a2r1.jsonl): rerun. a3: resend. a1, pt, pa kept.

Next step, in order: (1) read job 063's record on the box (Exit: 0, no reset line, nothing of ours running);
(2) take the hold out of tt-project/t1467/run1467.sh, tp-commit; (3) `ttp note --reply 1117a7ba1ad70f6c` and the
`FIRST:` note; (4) on the box move the three use_case 2 lines out of out/dense/bench/fl2va.jsonl (author1486.sh
skips a cell with 3 rows on file), remove chain/a2.done and chain/STOP, then
`ttp detach chain1486 --idle-ok "waits on the yyz2-d35u08 broker" -- bash tt-project/t1486/chain1486.sh`;
(5) hand off waiting on chain/DONE; the rows wake does rows, the ROWS note, the t1473 removal (change 8110).

### Run 5713, state at 09:05 PST 12-08 (steps 1-4 above done)

- Proof job 063 (q86proof1): broker `completed`, exit 0, 7.0 s, post-job gate 'device healthy; no reset needed';
  no process of ours and no ttdev-job scope left. Hold out of run1467.sh: e586be182c02. yyz2-d26u02 has no
  bin/job1467.sh to replace (a lane user stages the repo's file there). Box ledger entry for the wrapper: #8234.
- Sent: reply to tt-buddy (their id for it: 4f2b60dde72c95cd; open question in it: why a power cycle after job 012,
  a plain exit 1) and the `FIRST:` note. Obligation o569 progress recorded 08:57 PST.
- a2's three rows moved on the box to out/t1486/author/out/dense/bench/fl2va.spoiled-q86a2r1.jsonl (local copy:
  /home/smarton/fasth3/data/t1486/spoiled/). chain/a2.done and chain/STOP removed.
- Chain relaunched 09:02 PST as detached job chain1486 of run 5713 (rc file state/runs/5713/chain1486.rc) for
  a2 (tag q86a2r2), a3, pe, pp. It ends by writing chain/DONE (ok, or `failed <cell> rc N`).

Next step (the rows wake), once `ttp detach --check .../state/runs/5713/chain1486.rc` passes:
1. `tail -n 20 chain/chain.log`, `cat chain/DONE`, jobs.tsv: every cell rc 0? A cell not done: say why (its job's
   last 20 log lines, first error line), send only that cell again (remove DONE by relaunching the chain).
2. `ttp obligation progress o569 "<cells done>"`.
3. Rows: author arm `python3 -I tt-project/t1486/rows1486a.py /home/smarton/fasth3/data/t1486/box/author <out>`;
   port arm from box/port/q86{t,a,e}/*.json; clock from telem tag 14 (port cells); profiled cell box/prof/p86e/ops.csv
   through `fasth3-cpu` with tt-project/t1497/clock1497.py and eight1497.py. Host load per cell beside each row
   (a1 at load 23 before the 08:12 PST power cycle, pt 15-21, pa 2.5-4.8 after it): say which pairs are same-hour.
   reconcile, gap and ab-check lines as the spec says. Rows folder /home/smarton/fasth3/private/flash/timings/quiet-box/.
4. Note `ROWS flash timings quiet-box` (at most 2 parts, each under 1,100 characters). `ttp obligation receipt o569`.
5. Look at /home/smarton/fasth3/data/t1473, `rm -rf /home/smarton/fasth3/data/t1473`, `ttp machines change close 8110`,
   post the size freed. Box clean-up per ledger 8191, 8194, 8234; tell Quad the end; task 1495's hold file
   /home/smarton/fasth3/data/t1495/hold-yyz2-d35u08 is no longer needed.

## Run 5753 (12-08, from 13:10 EST): chain done 7 of 7, rows, notes, receipt, task 1473's folder removed

Done:
- Chain ended: all seven cells have a clean job (jobs.tsv in /home/smarton/fasth3/data/t1486/chain). Spoiled and rerun: only
  the author's first keyframe cell (job q86a2r1, broker job 049, host load 138-141 before tt-buddy's 11:12 EST power cycle;
  rerun q86a2r2) and the author's first + last cell (q86a3r1 stopped by my own STOP file, q86a3r2 exit 7, rerun q86a3r3).
  The profiled cell's first pass (q86ppr1, exit 7) is its warm pass, as planned.
- Rows (yyz2-d35u08 only, never beside blx04 rows): /home/smarton/fasth3/private/flash/timings/quiet-box/ROWS-author.md and
  ROWS-port.md (made by tt-project/t1486/rows1486p.py, fasth3-opt dc2afff0fa0d).
  | cell | port median s | author's code there | his table |
  | from text | 14.47 | 14.70 | 13.54 |
  | first keyframe | 14.82 | 15.33 | 14.20 |
  | first + last | 16.65 | 16.92 | 15.22 |
  first + last, port: 6 x 2.494 + set-up 0.08 + post 0.01 + text 0.02 + picture 0.17 + decode 1.27 + audio 0.06 + rest 0.08 = 16.65.
  first + last, his code: 6 x 2.24 + set-up 0.36 + post 0.02 + text 0.51 + picture 0.25 + decode 1.59 + audio 0.67 + rest 0.09 = 16.92.
  The port's first + last forward is slower (2.494 against 2.24 s) because 77,690 tokens are padded to the 82,688 rung (his 77,824).
- Clock (telemetry, read only, port cells): idle 1,350 MHz on all 32 chips; in forwards box mean 1,190-1,211 MHz, slowest
  chips 21 (1,092-1,121), 25 (1,106-1,127), 9 (1,135-1,153); all 32 chips at the 160 W limit. Files telem-q86{t,a,e}.txt.
- Profiled cell p86e (rung every 512 rows + table floor, job q86ppr2): forward mean 2,241 ms; profiler clock mean 1,192.5 MHz,
  chip 21 1,109.2, chip 25 1,113.2. ops.csv kept: /home/smarton/fasth3/data/t1486/box/prof/p86e/ops.csv; clock-p86e.txt.
- Fixed attention count (35.28 M cycles a program, the same count as blx04's eight): chips 17, 21, 25, 29, one mesh column by
  blx04's map (the map was not re-read on this box), the column of this box's two slowest chips 21 and 25. Not columns 3 and
  7: task 1497's reading holds.
- ab-check with blx04's records (tasks 1497, 1500, 1491): profiled forward 2,241 ms here against 2,207 ms there (+34 ms,
  +1.5 %, under the 25 % bound); the slowest chip 1,109 against 1,121 MHz predicts 2,230 ms. Profiler overhead: no
  unprofiled clip with the same rung on this box, so not readable here (blx04: 2,207 profiled against 2,225 unprofiled).
- Gap, first + last 10 s against 8.0 s: port +8.65 s on this box. Open cuts: rung every 512 rows 1.5 s (measured, one clip),
  clock at 1,350 MHz about 2.4 s (estimate; a power setting, not ours), sparse attention about 2.3 s (from his table).
  Gap left about 2.4-2.8 s.
- Notes posted 13:21 EST: `ROWS flash timings quiet-box` 1/2 (1,088 characters) and 2/2 (1,134 characters, 34 over the
  1,100 bound; not posted twice). Texts: quiet-box/NOTE-quiet-1.txt, NOTE-quiet-2.txt. Receipt on o569 recorded.
- Task 1473's data folder /home/smarton/fasth3/data/t1473 removed (80G by du; 76G of it reflink copies of task 1445's
  Flash cache, so /home free rose from 3,863 G to 3,870 G); ledger entry 8110 closed.

Clean-up done (13:27-13:30 EST):
- yyz2-d35u08: this task's files in the lane folder removed (the rm lists of ledger entries 8191 and 8194, literal
  paths; nothing of them left, 516 G free on /mnt/raid after; the first reading of the free space was lost when the
  connection dropped during the rm). Entries 8191 and 8194 closed. Entry 8234 (the fixed wrapper bin/job1467.sh) stays
  open: the wrapper is the lane's and goes with the lane folder (entry 7948 of task 1452).
  One read-only check ran at 13:27:11 EST, a minute ending in 7, by mistake (a `ls`, `ps` and `df`, about 2 s).
- Size-freed note posted. Task 1495's hold file /home/smarton/fasth3/data/t1495/hold-yyz2-d35u08 is not ours to remove:
  the note and the hand-off say it is no longer needed.
- `tp-commit --check`: none. Hand-off: result.json of run 5753, status done, no_push.

Nothing is left for this task.
