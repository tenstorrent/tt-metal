
## Run 5004 (2026-12-05, hand-off about 23:10 PST): part A done, step 1c done, part B's first job submitted

Posted (ttp note): ROWS mystic-fullfile-textonly; ROWS mystic-fullfile-motion (22:43 PST); ROWS sulphur-note mystic-fullfile
(note 114ccb0601b6d6b7 to sulphur, text t1392/sulphur-note-fullfile.txt; 3 pair files under
/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/pairs/); ROWS mystic-s44-swap (text t1386/rows-note-1c.txt).

Step 1c (blx04 job 197, table /home/smarton/fasth3/private/blur-textonly/mystic/swap44/job197/TABLE.txt): no arm holds.
Seed 44 kept lowest: base 0.29, H (first latent held) 0.83, S4 0.37, SE 0.41 (line 0.78). H worsens head fur at frames
8 / 120 (-10% / -8%) and lowers the seed 42 control (0.23 against 0.54). SE's "VOID?" in the table is only the driver's
mixed-arm warning; its Euler small pass ran. End condition met: no further arm, nothing lands.

Part B (the Mystic author's setup; arm AU, and AU4 if the load and the 600 s allow): blx04 job 212, chain chain1392b
(state/runs/5004/chain1392b.log and .rc; unit log t1392/au.log, done marker t1392/au.done; out dir
/home/smarton/fasth3/data/t1392/out/au, ledger entry #7488). Rule file
/home/smarton/fasth3/private/blur-textonly/mystic-author/RULE-AUTHOR.txt (never rewritten).
CPU measures: t1392/post1392b.sh, detached as post1392b (state/runs/5004/post1392b.log and .rc): it waits for the chain's
rc, then export, bgkept, perframe fur window, first.py, pairs (served Mystic text-only left), 2x fur crops, look sheets
and t1392/table1392b.py -> /home/smarton/fasth3/private/blur-textonly/mystic-author/job212/TABLE.txt, log/post.log.
The two scripts have NOT run on real clips yet: check log/post.log for FAILED lines (clip names; the served clips' path
.../mystic/clips/mys-ex4s-10-f8r3l-text-s<seed>-raw.mp4), fix and rerun `bash t1392/post1392b.sh` (resumable).

Next step, once post1392b.rc is there: read au.log (a failed job: its last 20 lines and first error line; known risk:
drive_t1392.py line 645 passes weights=None to policy.step_cache_default for AU), TABLE.txt (capped), the noise hashes
against job 156, an AI look on crops/s*-fur-f8-24-120.jpg beside Console's; then the end condition: A1 not met at any
frame -> no further job. Post ROWS mystic-author (every line holds or misses, the TT Console row, served Mystic's
tree-request and text-only rows, the differences from the author's workflow, seconds, crops, pairs). A1 met: at most 2
more blx04 jobs (3 for part B in all). Then tp-commit (au.state, au.log and au.done are left uncommitted while the
chain runs), obligation o497 progress, hand-off with the spend of task 1386 and of this task.
Dollar stop of task 1392: $40; about $38.5 spent at this hand-off, so part B's read goes to a continue follow-up.

## Run 5018 (task #1393), state at 00:17 PST 12-06: handed off at the coordinator's $28 stop

Part B (arm AU):
- blx04 job 212 failed (exit 7, no clip, no weight cache). First error line: "E       Failed: Timeout (>554.0s) from pytest-timeout."
  Cause, from its log: the read of the base plus the two merges took 407.7 s on the host with the device held (Mystic merge
  199.6 s), and the 554 s test timeout cut the conversion at 428/534 tensors. Its last 20 log lines (first 40,496 bytes of
  /home/smarton/fasth3/data/t1392/out/au/run.log) are quoted under this section.
- Fix (commit 01dc7bdec8c3): the same read and merges once on CPU, premerge1392.py through premerge1393.sh, into
  /home/smarton/fasth3/data/t1392/premerged-au (14 shards, 66,280,503,792 bytes, each read back equal, 1103.8 s); run1392.sh
  exports T1392_PREMERGED on a leaf miss and the driver hook loads the folder (mystic1392.load_premerged).
- blx04 job 228 (second of at most 3) submitted 23:40 PST 12-05. At 00:17 PST 12-06: Job: 228 Owner: smarton Status: queued [PREEMPTABLE 10min] Command: bash /home/smarton/fasth3/tt-metal/tt-project/t1392/run1392.sh au 570 ex4s-10-f12-eu-s42-x,ex4s-10-f12-eu-s43-x,ex4s-10-f12-eu-s44-x ex4s-10-f4-eu-s42-x,ex4s-10-f4-eu-s43-x
  au.state: au.2	pending;au.2	job	228;  clips (.yuv) in out/au: 0
- Detached in run 5018: chain1393 (running (no rc file yet); submits au.3 only after an exit 7 with no clip and a written leaf or a signal) and
  post1393 (running (no rc file yet); post1392b.sh into /home/smarton/fasth3/private/blur-textonly/mystic-author/job212/, TABLE.txt, log/post.log).
  Wait for both: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5018/post1393.rc
- Not done: the read of the table, lines A1 to A4, the end condition, the note ROWS mystic-author.

Part D (coordinator's update of 23:22 PST 12-05: job 175's full-file recipe with the LightX2V adapter at 0.75, label v1nm025l75):
- Rule file, written 23:57 PST 12-05 before any job, never rewritten:
  /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/RULE-L75.txt (sha256 0409f8f367902aff496497264171b991a0580205230a51092a10d356906510b8).
- Weights pre-merged on CPU (673.8 s, 14 shards, 66,280,503,792 bytes): /home/smarton/fasth3/data/t1392/premerged-l75
  (premerge1392.py with T1393_BASE=/home/smarton/fasth3/data/t1372/h3-layout/v1nm025 T1393_MYSTIC=0). index built_from: /home/smarton/fasth3/data/t1372/h3-layout/v1nm025/transformer 0.75 None 97b775707bb5 f08d45a1ebf1
- Built: label v1nm025l75 in drive_t1392.py (patch: applied; KIND lx, LX_STRENGTH 0.75, a hook that loads the pre-merged
  folder) and in run1392.sh (cache dir /home/smarton/fasth3/data/t1386/dit_cache-v1nm025, new leaf ..._x0.75), spec-l75.txt,
  chain1393d.sh. Syntax: ok. Check: T1392 check ok: v1nm025l75 on f08d45a1ebf12d3838515acd790ec42a60e6e1cf, build e73131f2687c957020102f8e93ead747e17b0cb2, plan ex4s-10-f4-2p-s43,ex4s-10-f4-2p-s42,ex4s-10-f4-2p-s44, optional none, file none, model folder /  Collect: T1392 check ok: v1nm025l75 on f08d45a1ebf12d3838515acd790ec42a60e6e1cf, build e73131f2687c957020102f8e93ead747e17b0cb2, plan ex4s-10-f4-2p-s43,ex4s-10-f4-2p-s42,ex4s-10-f4-2p-s44, optional none, file none, model folder /
  The hook has not run on real weights: only syntax, check and collect.
- Not done: no part D job submitted. Next: ttp detach --idle-ok "waits on the blx04 broker" chain1393d -- bash /home/smarton/fasth3/tt-metal/tt-project/t1392/chain1393d.sh
  (one job, 600 s; it waits by itself behind part B's job). Then the post: post1392b.sh with
  SRC=/home/smarton/fasth3/data/t1392/out/v1nm025l75 R=/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/l75 RC=<chain rc>,
  plus whole-frame rows (perframe.py, MARGIN=16, no BOX) for the l75 clips and the three served Mystic text-only clips
  (/home/smarton/fasth3/private/blur-textonly/mystic/clips/mys-ex4s-10-f8r3l-text-s4[234]-raw.mp4). Check each clip record
  against job 175's (/home/smarton/fasth3/data/t1386/out/v1nm025lx): request_env, first-draw video noise hash
  (s42 8373e3a61427c5c3, s43 43ac775f2b95f8c3, s44 3cf73970d8b8d41b), 4 + 3 forwards, LCM, step_cache_default '', and the setup
  record's switches equal but for the adapter strength. Then ROWS mystic-fullfile-l75 by RULE-L75.txt.
- How serving would get 0.75: the tree's load key MINIMAX_H3_LORA_STRENGTH (pipeline argument lora_strength); no merged file
  exists; a new ..._x0.75 weights leaf means a conversion and a worker reload.

Job 212, last 20 log lines:
      File "/home/smarton/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/lib/python3.10/contextlib.py", line 576, in __exit__
        raise exc_details[1]
      File "/home/smarton/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/lib/python3.10/contextlib.py", line 561, in __exit__
        if cb(*exc_details):
      File "/home/smarton/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/lib/python3.10/contextlib.py", line 449, in _exit_wrapper
        callback(*args, **kwds)
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/unraisableexception.py", line 94, in cleanup
        gc_collect_harder(gc_collect_iterations)
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/unraisableexception.py", line 33, in gc_collect_harder
        gc.collect()
      File "/home/smarton/fasth3/data/t1386/tree-f08d45a1ebf1/models/tt_dit/tests/models/minimax_h3/drive_t1392_au_job.py", line 198, in _term
        raise KeyboardInterrupt("SIGTERM")
    KeyboardInterrupt: SIGTERM
    2026-12-06 07:02:41.892 | info     |    BuildKernels | JIT cache stats: 192/192 hits (100.0%) [192 cached, 702 build-once dedup, 0 merged artifacts, 0 merged ge
    2026-12-06 07:02:41.892 | info     |    BuildKernels | JIT telemetry: 38 registered TelemetryTokens (build_cache_telemetry.cpp:599)
    2026-12-06 07:02:42.129 | info     |          Device | Closing user mode device drivers (tt_cluster.cpp:628)
    2026-12-06 07:02:42.129 | info     |             UMD | Closing devices in cluster (cluster.cpp:1599)
    2026-12-06 07:02:44.627 | info     |             UMD | Closing devices in cluster completed. (cluster.cpp:1609)
    2026-12-06 07:02:44.627 | info     |             UMD | Cluster destructor started. (cluster.cpp:1290)
    2026-12-06 07:02:44.628 | info     |             UMD | Cluster destructor completed. (cluster.cpp:1303)

## Run 5028 (task #1396), 2026-12-06 about 01:15 PST: parts B and D read and posted; nothing left to run

Part B (arm AU), posted 00:30 PST 12-06 as `ROWS mystic-author` (text: t1392/rows-note-author.txt):
- blx04 job 228 (the second of at most 3) ended exit 7 by the driver's own time guard, not by an error:
  /home/smarton/fasth3/data/t1392/out/au/stopped = "au-ex4s-10-f12-eu-s43-x: 46 s needed, 44 s left". The first weight
  conversion took about 6 of its 10 minutes, so ONE clip exists (seed 42, 12 forwards). pytest: 1 passed in 482.50 s.
  First error-level line of run.last.log (line 187, 00:25:06 PST): "error | Op | mesh_partition of tensor dim 3 along
  mesh axis 0, which already shards dim 0 ...", an op log line after the clip, not the cause of the exit.
- Read on seed 42 only: A1 (head fur 1.33/1.44/1.18 against the line 1.64/1.78/1.95) MISSES at all three frames; A2, A3
  and A4 hold on seed 42. End condition met (A1 at no frame): no au.3 job, part B is closed.
- Table and files: /home/smarton/fasth3/private/blur-textonly/mystic-author/job212/ (TABLE.txt, crops, look, pairs).

Part D (arm l75: job 175's full-file recipe with the LightX2V adapter at 0.75), posted about 01:10 PST 12-06 as
`ROWS mystic-fullfile-l75` (text: t1392/rows-note-l75.txt):
- blx04 job 232, the one job: submitted 00:26:35 PST, ended 00:38:19 PST, status completed, exit 0. 3 of 3 clips count
  (the rule's keys, 4 + 3 forwards, LCM, job 175's first-draw noise by hash, switches equal but for the strength).
  Load 412.5 s (the new ..._x0.75 leaf was written); clips 11.78 s and 11.63 s steady, the first one 41.21 s.
- CPU post: t1392/post1396d.sh (rc 0, no FAILED line) and t1392/table1396d.py ->
  /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/l75/TABLE.txt; the 100% and 50% sign sheets of line b by
  t1392/look1396d-sign.sh (the post's own sheets were at 67% and 33%).
- By RULE-L75.txt (sha256 0409f8f36790..., unchanged): a HOLDS (kept_min 0.855/0.840/0.849; AI look: nothing
  repainted), b HOLDS (AI look), c MISSES in both readings (head fur 1.14/1.26/1.39 against the 1.0 recipe's
  1.50/1.42/1.66), d HOLDS, e HOLDS (no duck), f MISSES in both readings on the whole frame at frame 120 (-5.1 against
  the limits -1.0 and -3.3; the 1.0 recipe -4.4). 0.75 is darker and softer than 1.0. Seen in the look: on seed 43 a grey
  fur-like smear behind the ears at frames 121 and 242, absent at 1.0.
- What follows by the rule (f misses in reading 1): no note to sulphur, no motion read, no further arm, 0.85 not run.
  Part D is closed.

Data: deleted /home/smarton/fasth3/data/t1392/premerged-au (62 G, after part B's note) and
/home/smarton/fasth3/data/t1392/premerged-l75 (62 G, part D's lines do not hold). Left: dit_cache-au (63 G, arm AU's
leaf), out (2 G, the clips' lossless frames), and the ..._x0.75 leaf (about 63 G) under
/home/smarton/fasth3/data/t1386/dit_cache-v1nm025/minimax-h3/. Ledger entries #7488 (ends 12-20) and #7476 (ends 12-11)
stay open: the folders hold the frames behind the posted rows and the tree and caches job 175's recipe runs from.

Job 228, last 20 log lines (tail -20 of /home/smarton/fasth3/data/t1392/out/au/run.last.log, cut at 200 characters):
      <frozen importlib._bootstrap>:241: DeprecationWarning: builtin type SwigPyObject has no __module__ attribute
    
    -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
    ==================================== PASSES ====================================
    - generated xml file: /home/smarton/fasth3/data/t1392/out/au/generated/test_reports/most_recent_tests.xml -
    ============================= slowest 25 durations =============================
    473.63s call     models/tt_dit/tests/models/minimax_h3/drive_t1392_au_job.py::test_t1392[blackhole-4x8]
    8.46s setup    models/tt_dit/tests/models/minimax_h3/drive_t1392_au_job.py::test_t1392[blackhole-4x8]
    0.15s teardown models/tt_dit/tests/models/minimax_h3/drive_t1392_au_job.py::test_t1392[blackhole-4x8]
    =========================== short test summary info ============================
    PASSED ../../../t1386/tree-f08d45a1ebf1/models/tt_dit/tests/models/minimax_h3/drive_t1392_au_job.py::test_t1392[blackhole-4x8]
    ================== 1 passed, 2 warnings in 482.50s (0:08:02) ===================
    sys:1: DeprecationWarning: builtin type swigvarlink has no __module__ attribute
    2026-12-06 08:25:13.002 | info     |    BuildKernels | JIT cache stats: 1733/1733 hits (100.0%) [1733 cached, 12415 build-once dedup, 0 merged artifacts, 0 merged genfiles] (build_cache_telemetry.cpp:
    2026-12-06 08:25:13.002 | info     |    BuildKernels | JIT telemetry: 39 registered TelemetryTokens (build_cache_telemetry.cpp:599)
    2026-12-06 08:25:13.256 | info     |          Device | Closing user mode device drivers (tt_cluster.cpp:628)
    2026-12-06 08:25:13.256 | info     |             UMD | Closing devices in cluster (cluster.cpp:1599)
    2026-12-06 08:25:15.314 | info     |             UMD | Closing devices in cluster completed. (cluster.cpp:1609)
    2026-12-06 08:25:15.314 | info     |             UMD | Cluster destructor started. (cluster.cpp:1290)
    2026-12-06 08:25:15.315 | info     |             UMD | Cluster destructor completed. (cluster.cpp:1303)
