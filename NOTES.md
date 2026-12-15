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

## Next steps (state at 17:46 PST 12-14)
Done since: self-stop in drive1908.py + job1925.sh (staged on the box), judge.py (zero-miss rule), chain.sh pass loop,
all.sh, ledger entry #10704.
RUNNING: `ttp detach t1925-all` = tt-project/t1925/all.sh (chain.sh cells -> time.sh if time.ready -> chain.sh mem15).
  log /home/smarton/fasth3/tt-metal/tt-project/state/runs/7563/t1925-all.log, rc file .../7563/t1925-all.rc
  check: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check <rc file>
  results: tt-project/t1925/proof.log (CLIP/WARM/LEFT/VERDICT/CELL lines), tt-project/t1925/rows/<tag>-p<n>.txt|.judge, rows/<tag>.ok
  rc 0 all proven; 8 no verdict; 9 unequal hash (stops the landing); 10 a cell not proven after 7 passes; a relaunch resumes.
  First job: 431 (lxvs pass 1) sent 17:43 PST. Never edit chain.sh / all.sh in place while it runs.
1. Notes as cells finish: `FIRST:` (first equal-hash cell), `ROWS tabfirst:` (name the lxvs `first` order row: sha, kernels
   compiled, the `adaLN tables: wrote ... resident` line), memory-10s (lxvs first arm ran to its end), memory-15s (mem15).
2. Timing rig jobt1925.sh / time1925.py / time.sh: tip 5b8e5dee0004 against 1f1a3ed0714e in one job, both capture-first
   (T1908_SETUP=first), LightX2V fl, first + drop + 3 timed, BROKER_BOX_QUIET=1, self-stop, kernel root build-a29b;
   then the same pair with T1916_FSDP=1 (say: LightX2V with DiT weights sharded, not h3-hyperflow-r2v). Stage to
   $Q/bin, then `touch tt-project/t1925/time.ready` (all.sh picks it up), or launch time.sh detached after all.sh ends.
3. Landing run: ponytail review -> $TTP_RUN_DIR/ponytail.json, `ttp checks --target origin/ltx-rt`, note to ltx-rt-mac
   (`ttp note --reply e507442db34a726d`), `ttp push --detach` of 1f1a3ed0714e (rebase + rerun lxvs if the tip moved),
   `landed:` note, serving note (`ttp note --reply 2b6c5549fcdfea25`), serve line, fasth3-gap-row.
Told times: rows 20:30 PST, on ltx-rt 21:30 PST, latest 23:30 PST; a slip -> `ROWS tabfirst, times:` note at once.
