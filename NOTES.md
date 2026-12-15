# t1925 notes (resident AdaLN tables allocated at the build)

## Done
- Code commit 1f1a3ed0714e on 5b8e5dee0004 (= origin/ltx-rt tip at 17:29 PST 12-14). CPU: 12 passed; the new test fails on the base's pipeline file (1 failed).
- Rig in tt-project/t1925/ (copied from t1916, adapted): job1925.sh (broker job script), drive1908.py (driver),
  chain.sh (cells in order, one broker job a cell), stage.sh (stages trees + bin to the box).
- Staged on yyz2-d30u08: /mnt/raid/smarton/fasth3-d30u08/t1925 with tree-1f1a3ed0714e, tree-5b8e5dee0004, bin, in, job.env.

## Rules for the jobs (coordinator update 17:31 PST)
- Warm every cell and both start orders first with passes that end by themselves well inside the body limit,
  repeated until a pass compiles nothing (JIT cache stats: N/N hits). Only then proof and timing jobs.
- No job may end by the broker's limit or by a kill (job 398 of task 1891 did: a reset).
- Hybrid cell: host libs build-91b739f8f40b + kernel root build-a29b7b89691c (10th argument). Never a run wholly
  under the build-91b root (cold).
- Name the lxvs cell's `first` order row in the first `ROWS tabfirst:` note.
- Told times: rows about 20:30 PST, on ltx-rt about 21:30 PST, latest 23:30 PST. A slip: `ROWS tabfirst, times:` note.

## Next steps (state at 18:00 PST 12-14)
Done since: self-stop in drive1908.py + job1925.sh (staged on the box), judge.py (zero-miss rule), chain.sh pass loop,
all.sh, ledger entry #10704; timing rig (jobt1925.sh, time1925.py staged in $Q/bin; time.sh, tread.py here), armed
with tt-project/t1925/time.ready (commit 18a95d921198). origin/ltx-rt still 5b8e5dee0004 at 17:48 PST. Added lines 44.
RUNNING: `ttp detach t1925-all` = tt-project/t1925/all.sh (chain.sh cells -> time.sh (sec, secf) -> chain.sh mem15).
  log /home/smarton/fasth3/tt-metal/tt-project/state/runs/7563/t1925-all.log, rc file .../7563/t1925-all.rc
  check: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check <rc file>
  results: tt-project/t1925/proof.log (CLIP/WARM/LEFT/VERDICT/CELL lines), tt-project/t1925/rows/<tag>-p<n>.txt|.judge,
  rows/<tag>.ok; timing: tt-project/t1925/time.log (TIMED/ARM/PAIR/Q/VERDICT/SECONDS lines), rows/sec-p<n>.read
  rc 0 all proven; 8 no verdict; 9 unequal hash (stops the landing); 10 a cell not proven after its passes; a relaunch
  resumes (cells with .ok are skipped). Never edit chain.sh / all.sh / time.sh in place while it runs.
Results so far (18:00 PST):
  job 431 lxvs p1: lazy cb3e5994dbb07653 / 6de36759eb4e705f EQUAL (42 kernels compiled); first arm stopped itself after
  314.8 s, 395 kernels compiled, job rc 0 (the self-stop works on the device). `FIRST:` note sent.
  job 432 lxvs p2: lazy and first both cb3e5994dbb07653 / 6de36759eb4e705f EQUAL, 0 kernels compiled, both log
  'adaLN tables: wrote 48 rows, 1 schedule(s) resident' -> CELL lxvs PASS (= memory-10s too). Job 433 = lxfl p1.
  A pass takes 5-8 min with the queue; expect cells done about 19:00, timing about 19:40, mem15 about 20:05 PST.
WATCHER: `ttp detach t1925-rowsnote` = tt-project/t1925/rowsnote.sh posts one `ROWS tabfirst:` note per proven cell
  (lxvs lxfl lxtext eros fltext mem15), marks rows/<tag>.noted (lxvs noted 17:59 PST). A proven cell with no .noted
  file at the wake: post its note by hand (`bash tt-project/t1925/rowsnote.sh dry` prints the texts). The seconds
  notes (sec, secf) are written by hand from time.log.
1. Notes as cells finish: `ROWS tabfirst:` (first one names the lxvs `first` order row: sha, kernels compiled, the
   `adaLN tables: wrote ... resident` line), memory-10s (lxvs first arm ran to its end), memory-15s (mem15), seconds
   (time.log: medians, PAIR line, load1, AICLK, clean flag, stage split; secf = LightX2V with the DiT weights sharded,
   not h3-hyperflow-r2v itself).
2. Landing run: ponytail review -> $TTP_RUN_DIR/ponytail.json, `ttp checks --target origin/ltx-rt`, note to ltx-rt-mac
   (`ttp note --reply e507442db34a726d`), `ttp push --detach` of 1f1a3ed0714e (rebase + rerun lxvs if the tip moved),
   `landed:` note, serving note (`ttp note --reply 2b6c5549fcdfea25`), serve line, fasth3-gap-row.
Told times: rows 20:30 PST, on ltx-rt 21:30 PST, latest 23:30 PST; a slip -> `ROWS tabfirst, times:` note at once.
Draft, note to ltx-rt-mac before the push (`ttp note --reply e507442db34a726d`; needs the fltext cell proven):
  "FastH3 is about to push one commit to ltx-rt: 1f1a3ed0714e 'minimax_h3: the resident AdaLN tables are allocated at
  the build'. It touches the shared base pipeline file pipelines/minimax_h3/pipeline_minimax_h3.py and the shared
  transformer block transformer_block_minimax_h3.py (plus one unit test). Flash text 10 s, seed 42, both start orders,
  serving's device set: clip 004e7d66061566a2 / sound 3a4914c03fc0b7ce, equal to before. No answer needed."
Draft, note to serving after the landing (`ttp note --reply 2b6c5549fcdfea25`): the commit; the PAIR rows of sec and
  secf (medians, load1, AICLK, clean flag); no clip changes (five cells, both start orders, hashes equal); it needs no
  rollout of its own and rides their next ordinary fleet move (the owner's agent's word, message id 6143); capture-
  first workers hold about 100 MB a device more from the build; a swapped-in transformer still takes the lazy path.
