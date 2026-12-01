# t1082: the passing cuts measured together on the Mystic stream clip (notes for the next run)

Serves obligation o359 (user message 2011, chat c3897f6). A measure only: no code change, nothing goes to ltx-rt.
Cells: stack10-ldds, stack10-ldss (10 s chain clip), stack4-dsss (4 s answer clip). Times below are PST.

## Where things are
- Rule, written before any clip (23:52 PST 11-30, read-only, never rewritten):
  `/home/smarton/fasth3/private/streaming/stack/RULE.txt`.
- Results: `/home/smarton/fasth3/private/streaming/stack/` (`TABLE.txt`, `verdict.json`, `measures.jsonl`, `bg/`,
  `pairs/` with the side-by-side mp4s and `pairs/stills/pages/` with the still pages).
- Data: `/home/smarton/fasth3/data/t1082/` (`out/ad0eadcc6592-s10`, `out/ad0eadcc6592-s4`: the jobs' records and /v1
  exports; `exports/`: crc-checked lossless copies; `vb/`: VBench logs; `judge.out`). Ledger entries 6802 and 6803.
- Tools here: `drive_t1082.py` + `run1082.sh` + `spec-s10.txt` / `spec-s4.txt` (the device job), `blx04-submit.sh`,
  `chain1082.sh` (submits s10 then s4 through the broker, exports the frames, then runs `hook1082.sh all-done`),
  `score1082.py` (stages `work measure,frames,bg4,bg10,pairs,pages`; `lists`; `judge`; `brief`), `hook1082.sh`
  (the stages in slices through fasth3-cpu, the VBench list through `fasth3-score --local --list` beside them, then
  `judge` on what is measured).

## The device jobs
- Chain `chain1082`, started 00:09 PST 12-01 with `ttp detach chain1082 --idle-ok "waits on the blx04 broker"`.
  Its rc file: `tt-project/state/runs/3916/chain1082.rc`; log `t1082/chain1082.log`; one line a job in
  `t1082/chain1082.results`; job ids in `t1082/chain1082.state` (a relaunch of the same driver adopts them).
- s10 (three arms at 10 s: ctl ddds, ldds, ldss; each arm's repeated request for prompt reuse; then the overlap-32
  decodes of the saved latents in a second process) was submitted as blx04 job 842 at 00:20 PST, after the broker's
  own recovery. s4 (ctl ddds, dsss at 4 s, the same two phases) follows it.
- Each job: `--preemptable`, 600 s, one at a time. At most 3 jobs and 30 box-minutes for the task.

## What a wake does
1. `cat t1082/chain1082.results; tail -5 t1082/chain1082.log; tail -20 t1082/chain1082.hook.log`.
2. Check each timed clip's `pattern_ran` (forwards as run), `flags_ok`, `trace_captures`, `cache_misses` in
   `out/*/renders.jsonl`; a `<arm>-<S>.unreachable` file means that arm could not be reached by request env
   (stack10-ldss then goes to `cells_unrunnable` with the reason, and Ldds stands alone).
3. When the hook has ended (`judge rc=` in `chain1082.hook.log`): look at the pages in
   `stack/pairs/stills/pages/` (index.txt lists them), write `t1082/look.json` (`{"<cell>/<row>": {"note": ...,
   "miss": null or text}}` for the rows `arm@32`, `arm@64`, `control@32`), write `t1082/gap.txt` (open cuts, one a
   line), run `python -I t1082/score1082.py judge`, then one `ttp note "result: ..."` per cell, the obligation
   receipt, clean-up (`data/t1082/jit`, raw frames, the scratch folder) and the hand-off with the chat message.
4. A cell that misses: `T1082_VB_ROWS=arm@32,arm@64 python -I t1082/score1082.py lists` only if the list stays at
   24 clips or fewer; else the smaller stack is UNCLEAR on VBench and said so.

## State at 00:37 PST 12-01 (end of the first run)
- `score1082.py`, `hook1082.sh` and `shim/ffmpeg` are installed here and were run on scratch copies of task 1066's
  clips (4 s and 10 s: measures, kept frames, background, pairs, pages, VBench list, judge, brief all ended rc 0).
  The scratch folder is removed; a fix goes straight into `score1082.py` (rename a temp file over it).
- `gap.txt` (the open cuts for the gap line) is written from records; change it only if a record changed.
- The hook reports `ttp progress report result --key t1082-score-<n>` a slice and two `ttp obligation progress o359`.
- Left: the jobs (842 waits behind one job of another project), the scoring the chain's hook runs, then step 3
  above. Scoring takes about 1.5-2 h after the s4 job: 40 clips measured about a minute each, 20 clips on VBench
  one at a time.
- The hook by hand, if the chain died after the jobs: `ttp detach score1082 --idle-ok "CPU scoring, one clip at a
  time" -- bash tt-project/t1082/hook1082.sh all-done ad0eadcc6592`; every stage skips what is on disk.
