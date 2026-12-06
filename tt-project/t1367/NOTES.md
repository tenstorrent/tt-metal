# t1367: old Eros at 4 forwards, step grids g16 (0 8 16 31 32) and g24 (0 8 24 31 32) against the kept served clips

Follows task 1357 (grid g31 = 0 12 24 31 32 missed rule lines a2 and g). Orders o496 and o497. No tree change
(`no_push`): renders, rows and a hand-off only. The rule is `/home/smarton/fasth3/private/blur-olderos/RULE-GRID10.txt`
(sha256 15dde2678ad1f2bc..., read only, no new line).

## End condition (coordinator, 13:25 PST 12-05)

As soon as both arms' rows exist: if neither grid holds lines a2 and g on the 10 seeds, render nothing further and hand
off the rows with one paragraph worded as a proposal to rest the step-grid search. Start no third grid.

## Layout

- Drivers: this folder. `drive_t1367.py` (arms g16, g24 added to task 1357's driver; node lists in `MAIN`),
  `run1367.sh` (one job: one model load, a resumable plan), `chain1367.sh` (one chain an arm, `chain_job`, at most 2
  jobs a chain, 4 for the task), `both1367.sh` (g16's chain, then g24's: one job of ours in line at a time),
  `post1367.sh loop` (exports, rows, scoring lists, tables, the early and `FIRST:` notes), `note1367.py`,
  `measure1367.py` / `chest1367.py` / `motion1367.py` (the arm comes from `T1367_ARM`), `wait1367.sh` (the wait probe).
- Job data: `/home/smarton/fasth3/data/t1367` (tree f08d45a1ebf1, cache and kernel cache as reflink copies of task
  1357's; clips under `out/q7a`).
- Results: `/home/smarton/fasth3/private/blur-olderos/grid10b/` (`TABLE-<arm>.txt`, `verdict-<arm>.json`,
  `CHEST-<arm>.txt`, `MOTION-<arm>.txt`, `rows/`, `clips/`, `pairs/`, `crops/`, `vb/`, `bg/`, `log/`). Served's parts
  (exports, rows, fur texts, VBench logs) are copies from task 1357's `grid10`; no served clip is rendered again.
- Served's records for the noise check: `/home/smarton/fasth3/data/t1357/out/q7a`.

## State

See the dated lines below; the newest is last.
- 14:08 PST 12-05 (run 4933): drivers written and syntax-checked; prep (`prep1367.sh`: tree, caches and pictures as reflink
  copies of task 1357's) running; ledger entries #7447 (data/t1367) and #7448 (grid10b), both end 2026-12-12 09:01 PST.
  Next: `run1367.sh q7a check <plan> -`, then launch from the run folder
  `ttp detach both1367 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1367/both1367.sh` and
  `ttp detach post1367 --idle-ok "waits on the blx04 job and on scoring" -- bash tt-project/t1367/post1367.sh loop`;
  the wait probe is `bash tt-project/t1367/wait1367.sh`. Nothing has run on the device yet.
- 14:18 PST 12-05 (run 4933): prep ended clean (`T1367_PREP ok`), `run1367.sh q7a check` passed for the g16 plan (tree
  f08d45a1ebf1, build e73131f2687c), the collect check passed (1 test), one `post1367.sh pass` seeded grid10b with served's
  kept parts (30 exports, 30 scoring logs, 20 head rows). Launched from run 4933 at 14:17 PST:
  `ttp detach both1367` (pid 644075: chain c1367g16, then c1367g24) and `ttp detach post1367` (pid 646593: the post loop).
  No job is submitted yet: blx04's broker was in its own recovery after another project's job 047 (post-job gate: eth-core
  heartbeat frozen; its reset and fabric check were running), with quad's job 052 and sulphur's 053 queued ahead. The chain
  waits for `fasth3-box-health blx04` (up to 8 h), then submits and sends the `LINE:` note; the job id lands in
  `c1367g16.state`. Wait probe: `bash tt-project/t1367/wait1367.sh` (exit 0 once `grid10b/log/post.done` exists).
  The next wake reads, in this order: `rows/noise-<arm>.json` (same on 10 of 10 seeds before any row is read),
  `TABLE-<arm>.txt` and `verdict-<arm>.json`, `MOTION-<arm>.txt`, `CHEST-<arm>.txt`, `rows/bgstab-<arm>.jsonl`, then makes
  the pairs and the AI look, runs the tables again, sends the `ROWS` note and applies outcome (i), (ii) or (iii).
- 17:10 PST 12-05 (run 4954): both chains ended clean (20 clips, same noise as served on 10 of 10 seeds), the tables
  exist (`grid10b/TABLE-g16.txt`, `TABLE-g24.txt`, line 137 the rule lines). First `ROWS` note sent 17:10:47 PST (text in
  `tt-project/state/runs/4954/progress.md`): g24 misses a2 (7 of 10 seeds), g16 holds a2, fur gain +0.10/+0.17/+0.15,
  misses e1 on the as-served export at frame 120 by 0.02; line g open (g16 0 of 10, g24 2 of 10 dynamic_degree rows).
  AI look at stills done for lines b and h (g16 sheets of seeds 44 45 48 51, fur crops 44 47 51, the chest sheet):
  b and h hold for g16 by the look; noted in run 4958's second note.
- 17:27 PST 12-05 (run 4958): blx04 rebooted about 17:12 PST; the scoring lists and the post loop of run 4933 died with
  it (no score lost but g24 seed 44's, which was in progress). `post1367.sh` starts a list only once, so scoring was
  restarted with `rescore1367.sh`: `ttp detach rescore1367` (pid 426927; log and rc
  `tt-project/state/runs/4958/rescore1367.{log,rc}`), launched 17:23 PST. It runs list g16 (seed 42 up) and, beside it,
  `vb/list-g16-ddrev.txt` (`--local`, g16's 10 dynamic_degree rows from seed 51 down; rows are skipped by the log's
  flock and `VB ` line, so each is scored once), then list g24, one `post1367.sh pass` once g16 has its 10
  dynamic_degree rows (flow count -> `MOTION-g16.txt`, tables), a last pass and `log/post.done` when both lists ended.
  The exabox connection was down (since 16:31 PST); once it is back the lists hand over and adopt jobs 258942 (g16)
  and 258902 (g24). A second job, `ttp detach report1367` (pid 638272), only reports each new score row
  (`ttp progress report result --key t1367-scores`) for obligation o496. Never stop either by hand (scoring rule).
  Wait probe: `bash tt-project/t1367/wait1367g.sh` (exit 0 once g16's 10 raw clips have dynamic_degree, or
  `log/post.done` exists, or the rescore job is no longer running). Expected: about 19:00 to 21:15 PST 12-05.
  Next wake: read g16's 10 `vb/q7a-ex4fl-10-g16-s*-raw.dd.log` `VB` lines beside served's (mean 0.80; line g: not lower
  by more than 0.10; the other four dimensions when their rows exist), `MOTION-g16.txt` as the second view, send the
  second `ROWS` note (g16 beside served, line g's verdict), then outcome (ii) if g holds for g16 (small gain at no
  cost, e1 as8 miss of 0.02; the coordinator decides) or (iii) if not (rest the step-grid search). No third grid.
  If the rescore job is gone (another reboot): launch `rescore1367.sh` again the same way; it resumes.

**17:40 PST 12-05, run 4964 (woken by the 17:25 PST update after the reboot).** Nothing started, stopped or signalled.
  - The two `fasth3-score` drivers of run 4958 for g16 are alive (pids 427046 and 449293, parent `rescore1367.sh` pid
    426929) and are left alone: their list is line g's own rows (10 raw clips, five dimensions, dynamic_degree first;
    RULE-GRID10 names no other export for line g). 0 of 10 g16 dynamic_degree rows at 17:36 PST.
  - g24's list is not restarted (the update: g24 misses a2, its line g decides nothing): `grid10b/vb/list-g24.txt` now
    holds only its 2 scored rows, so the rescore job's later `fasth3-score --list list-g24.txt` finds nothing to score
    and `post1367.sh` does not write the list again. The full 30-row list is kept as `vb/list-g24.full.txt`; to score
    g24 later: `mv list-g24.full.txt list-g24.txt` and one `fasth3-score --list` on it.
  - `ROWS` part 2 (chest fur, flicker, brightness) and part 3 (background stability, seconds, rule lines per grid,
    recommendation so far) sent at about 17:38 PST, each under 900 characters, figures from TABLE-/CHEST-/verdict-
    files and rows/bgstab-*.jsonl.
  - Wait: `bash tt-project/t1367/wait1367g.sh` (g16's 10 dynamic_degree rows). Next wake as written above: line g for
    g16 beside served (0.80), one more `ROWS` note with the verdict and the recommendation, then outcome (ii) or (iii),
    the spend line, `ttp obligation receipt o496`.

## 20:15 PST 12-05, run 4988: final rows, outcome (iii), nothing left running

  - g16's 10 dynamic_degree rows were in. Line g for g16 MISSES: dynamic_degree 0.60 against served 0.80 (limit
    -0.10; seeds 43 and 51 turn static); the four other VBench scores hold. Second view (`grid10b/MOTION-g16.txt`,
    decides nothing): moving frame pairs 23.7 against 24.4 of 80, both seeds sit at VBench's 20-of-80 threshold.
  - The AI look (not a person's) closed lines b and h: `grid10b/look-g16.json` and `look-g24.json` (2x fur crops of
    seeds 42-51 at frames 8, 24, 120 and the frames 0-11 sheets): no artifact that served lacks, no jump the measure
    missed. Tables rebuilt with the table step only (`T1367_ARM=<arm> fasth3-cpu python -I measure1367.py table`),
    not the whole `post1367.sh pass` (it would start the scoring lists again).
  - Final rule lines (RULE-GRID10.txt sha256 15dde267..., unchanged, no line written):
    g16: a1 a2 b c1 c2 d e1_raw f h hold; e1_as8 MISSES (frame 120, by 0.02); g MISSES.
    g24: a1 b c1 c2 d e1_raw e1_as8 f h hold; a2 MISSES (7 of 10 seeds further, limit 5); g open (2 of 10 clips
    scored, list not restarted as the 17:25 update ordered).
  - Outcome (iii), the end condition: neither grid holds a2 and g. Nothing further rendered, no third grid. The
    hand-off proposes resting the step-grid search; the softness work on old Eros stays open.
  - Beside task 1357's grid g31 (fur raw 1.55 / 1.72 / 1.46): g24 1.59 / 1.81 / 1.55 keeps its gain and its a2 miss;
    g16 1.25 / 1.53 / 1.39 keeps under half of it (+0.10 / +0.17 / +0.15 against +0.40 / +0.36 / +0.22) and misses g. Served 1.15 / 1.36 / 1.24; TT Console's line
    2.09 / 2.15 / 2.01.
  - Final `ROWS` note sent at 20:11 PST. No process of this task runs (the reporter job ended; no scoring list).
    Spend on record: task 1315 $31.13, task 1332 $27.17, task 1357 $28.48, task 1367 $20.40 before this run.
