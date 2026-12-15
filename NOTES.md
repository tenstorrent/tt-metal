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

## Next steps
1. Self-stop in drive1908.py (SIGALRM at T1908_SELFSTOP -> WarmStop, warm_stop row, done-ARM, rc 0) and job1925.sh;
   chain.sh pass loop with the zero-miss rule; restage bin (stage.sh or rsync); start
   `ttp detach t1925-chain --step none --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1925/chain.sh`.
2. Timing rig jobt1925.sh / time1925.py: tip 5b8e5dee0004 against 1f1a3ed0714e in one job, capture-first, first + drop + 3 timed,
   BROKER_BOX_QUIET=1; then the same pair with the DiT weights sharded (T1916_FSDP=1, LightX2V).
3. Landing run: ponytail review -> $TTP_RUN_DIR/ponytail.json, `ttp checks --target origin/ltx-rt`, note to ltx-rt-mac
   (`ttp note --reply e507442db34a726d`), `ttp push --detach` of 1f1a3ed0714e (rebase + rerun lxvs if the tip moved),
   `landed:` note, serving note (`ttp note --reply 2b6c5549fcdfea25`), serve line, fasth3-gap-row.
4. Ledger entry for the t1925 folder on the box (ttp machines change add).
