# t1086 notes (shimmer: dddd against ddds on Mystic stream clips, 1344x768 and 1024x768)

State at 03:08 PST 2026-12-01 (run 3937):
- RULE.txt written 02:28 PST, dated lines added 03:03 PST, before any clip of this task existed:
  /home/smarton/fasth3/private/streaming/shimmer-dense/RULE.txt. Never rewrite; only dated lines at the end.
- blx04 job 866 (run1086.sh ad0eadcc6592 all, 600 s, preemptable) started 03:05 PST. The chain
  (`chain1086.sh`, detached as `chain1086`, rc file state/runs/3937/chain1086.rc) submits at most 3 jobs, makes the
  lossless copies after each (data/t1086/exports) and writes `chain1086.done` (0: all 15 clips; 7: job cap; else
  failed) and `chain1086.results` (one line a job). Ledger entries #6815 (data folder) and #6816 (result folder).
- The measures (`post1086.sh`, detached as `post1086`, rc file state/runs/3937/post1086.rc) wait for the copies,
  measure a cell at a time while no job of ours is on the device, send each cell's `ttp note "result: ..."`,
  rewrite TABLE.txt, then run VBench (fasth3-score --local --list data/t1086/vbench.list) beside the export share,
  sound, background, pairs and stills. Markers here: `post1086.noted.<cell>`, `post1086.measured` (rc; the table has
  every measure but VBench), `post1086.vbench.rc`, `post1086.done` (0 = VBench in the table too; 21 timeout, 31 clips
  failed, 32 measures failed, 33 VBench failed), log `post1086.log`.
- Both are safe to start again with the same command (they skip what is on disk; the chain adopts its job).

Readings so far (hedgehog seed 42, full frame, existing files):
- The chat agent's readings reproduce: 0.044 previous page, 0.043 our 8 forwards dense, 0.058 our 8 forwards Sol,
  0.066 our 4 forwards ddds (its 0.064).
- Export alone, the same ddds frames of task 1066: lossless 0.093, ultrafast crf 20 0.066, veryfast crf 17 0.042.
- Anchor (8 forwards all dense, veryfast crf 17): 0.023 full, 0.023 window; seed 43 0.023 / 0.027; alley 0.153 / 0.175.

Next step at the wake (standard: it reads and judges):
1. `cat chain1086.results chain1086.done; tail post1086.log; cat post1086.measured post1086.done`.
   A failed job: quote its last 20 log lines and first error line (/var/log/tt-device-broker/*_<id>.log,
   data/t1086/out/ad0eadcc6592-all/batch/run.log) before naming a cause.
2. Read /home/smarton/fasth3/private/streaming/shimmer-dense/TABLE.txt; check every counted clip's "ran" column
   against its arm; the rows->rung column (a real stream clip packs into the 79872 rung, +0.035 s a forward).
3. AI look at pairs/ and the stills sheets in data/t1086/meas/stills/ (say it is an AI look).
4. Add to `table-notes.txt` (appended to the table by `score1086.py table`): the look, the split in words, the
   proposal with `open condition: the user's look at the pairs`; rerun
   `python_env/bin/python -I score1086.py table`.
5. `ttp obligation receipt o364 "<TABLE.txt, pairs/>"`; the test scratch folder is already removed (03:07 PST); remove
   data/t1086/jit and data/t1086/tmp; tp-commit the live files; result.json with `message` for the chat.
   VBench not in yet: say so and wait light on `post1086.done`, or report it as following.
