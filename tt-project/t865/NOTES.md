# t865 notes (worker run 3212, 2026-11-27 PST)

## State at 16:15 PST 11-27
- Part 1 (AdaLN table writer) is committed on branch `ttp/t865-h3-set-up-before-the-first-forward-write`:
  2bf2a954ea5 (code and tests) and d7b4928b5ca (a docstring, from the ponytail review). Base: 98bac7b10f3, the
  `origin/ltx-rt` tip at 16:05 PST.
- CPU: the 10 tests of `models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py` pass on d7b4928b5ca (3.65 s,
  run with `/tmp/cpu865.sh`: PYTHONPATH of the worktree plus the built tree worktrees/t764). The new test file on the
  base: 6 failed, 4 passed.
- Ponytail review (opus, fresh context): no block finding; the docstring note is fixed; the two reformatted hunks
  are black's, forced by pre-commit.
- Device: chain `chain865` (detached from run 3212; log `state/runs/3212/chain865.log`, state
  `tt-project/t865/chain865.state`) submits `run865.sh` through the blx04 broker, one job at a time, up to 4 jobs,
  until `/home/smarton/fasth3/data/t865/out/complete` exists. It writes its exit code to
  `tt-project/t865/chain865.done` when it ends (0: every phase done).

## What the job writes (/home/smarton/fasth3/data/t865/out)
- `A.json`: before any trace, both writers write the warm-up, 4-forward and 8-forward schedules with 4 roles (ref2va)
  and 3 roles (t2va, fl2va); round 1 is the timed one. `equal` must be all true (tables read back to the host).
- `B_old.json`, `B_new.json`: ref2va clips at 6 s, seed 0, switches swap4, same4, to8, same8, back4. Per clip
  `adaln.write_s`, `adaln.rows_written`, `adaln.programs_added` (must be 0), `preamble_s`, `steps` (steps[0] holds
  the set-up), `tables.sha256`, `video_sha256`, `audio_sha256`. Old and new must agree on the last three per clip.
- `C_158.json`, `C_243.json`: 3 clips each (drop the first), `parts` = [host call s, device wait s] for each part of
  the ref2va set-up; `notes` has the cap and used row counts and a hash of the condition rows; `hash_s` is my own
  hashing time inside the preamble (subtract it).
- `run.<n>.log`: one per job.

## Next step
1. `cat tt-project/t865/chain865.done`; read the files above. A failed job: quote its last 20 log lines and first
   error line before naming a cause.
2. Judge Part 1: tables equal, outputs identical, 0 programs added, write time before and after per switch.
3. Part 2: from C's parts decide: a contained identical-output cut as a second commit, or a follow-up with the saving.
   Code read so far: every ref2va request pads the condition rows to the caps (149632 video rows, 2432 audio rows,
   prompt 61440), uploads them to 32 devices and runs proj_in over all of them; nothing is reused across requests.
4. `ttp checks --target origin/ltx-rt` on the final head (rebase first if ltx-rt moved), `ttp push --own --detach`,
   `tp-commit --check`, hand off.

## Results (worker run 3254, 17:10 PST 11-27)
Device: blx04 broker jobs 891 (16:13-16:22 PST) and 898 (submitted 16:37, ended 16:58 PST), head d7b4928b5cae on
ltx-rt 98bac7b10f3, one model load each, 570 s limit, preemptable. Data: /home/smarton/fasth3/data/t865/out.

Job 891 "failed exit 7" is run865.sh's own code for "phases remain", not a fault: pytest passed (1 passed in
489 s); the cold start (pipeline build 88.9 s, first clip 171 s) left no room for the last clip. First guard line:
`[t865] no room for B_new back4: need 49s, 37s left`, then `T865_EXIT=7 (phases remain)`. Job 898 resumed from the
saved phases and ended 0 (`complete` = ok). Last 20 lines of job 891's log are at the end of this file.

### Part 1: AdaLN table write (plain timers, s)
| case | old writer | new writer |
|---|---|---|
| ref2va clip, switch to 4 forwards | 0.771 (72 rows) | 0.146 (48 rows) |
| ref2va clip, switch to 8 forwards | 0.859 (96 rows) | 0.216 (96 rows; 0.135 in job 891) |
| ref2va clip, back to 4 forwards | 0.406 (48 rows) | 0.138 (48 rows) |
| ref2va clip, same schedule | 0.000 | 0.000 |
| write only, 4 roles, 4 / 8 forwards (A, round 1) | 0.752 / 0.869 | 0.132 / 0.131 |
| write only, 3 roles (t2va, fl2va), 4 / 8 forwards | 0.591 / 1.549 (126 rows: all dropped, rewritten) | 0.135 / 0.133 (36 / 72 rows) |
First step of the clip (set-up + one forward): 2.906 -> 2.260 (to 4), 3.044 -> 2.416 (to 8), 2.526 -> 2.265 (back
to 4); same schedule 2.09-2.20 both. Steady forward 1.20-1.21 both.
Equal: A `equal` 6 of 6 true (tables read back, old against new); per clip the table sha256, video sha256 and
audio sha256 agree old against new on all 5 clips; programs added 0 on every timed write.
Beside #851 (served: median 0.59 s at 4 forwards, 1.04 s at 8; 0.2 s + 0.011 s per row): the old writer here is
0.59-0.77 s at 4 and 0.86-1.55 s at 8, the same range. The 3-role cases are table writes, not clips (same code path).
Reconcile, 6 s ref2va clip at 4 forwards after a switch (back4):
- new: 7.324 = encoder 0.377 + VAE encode 0.115 + denoising 5.899 + audio 0.055 + VAE decode 0.817, residue 0.061;
  denoising 5.899 = set-up 1.059 (ref2va 0.920 + table write 0.138) + 4 x 1.206, residue 0.016.
- old: 7.582 = 0.364 + 0.120 + 6.157 + 0.060 + 0.822, residue 0.059; denoising 6.157 = set-up 1.322
  (0.916 + 0.406) + 4 x 1.207, residue 0.007.

### Part 2: ref2va set-up per part (clips 1-2 of 3; host call s, device wait s)
Set-up 0.97-1.07 s, of which 0.083-0.086 s is the driver's own hashing: 0.88-0.99 s real. Same at 6 s and 10 s.
- prepare_static_sources 0.685 + 0.002; inside it token_refiner 0.628 + 0.046, context_embedder 0.000 + 0.005,
  proj_in 0.000 + 0.001, audio_proj_in 0.001 + 0.000.
- upload of condition video 0.083-0.093 + 0.003-0.005 (cap 149632 rows, 1008 used); condition audio 0.001-0.003
  (cap 2432 rows, 0 used); video 0.065-0.090; audio 0.001-0.002; host padding 0.015-0.022.
Cause: the token refiner call on the prompt rows (transformer_minimax_h3.py:439, prompt padded to its cap) holds the
host for 0.63 s of the 0.88 s; the device waits only 0.05 s after it, so it is host time in the call, not compute.
The prompt differs per request, so reuse across requests is not the fix: not a contained cut. Handed back as a
follow-up (up to about 0.6 s per ref2va request, estimated; uploads of used rows only: up to about 0.08 s more).

### Last 20 lines of job 891's log (run.0.log)
    - generated xml file: /home/smarton/fasth3/data/t865/out/generated/test_reports/most_recent_tests.xml -
    ============================= slowest 25 durations =============================
    478.33s call     models/tt_dit/tests/models/minimax_h3/test_t865_drive.py::test_t865[blackhole-4x8]
    10.50s setup    models/tt_dit/tests/models/minimax_h3/test_t865_drive.py::test_t865[blackhole-4x8]
    0.19s teardown models/tt_dit/tests/models/minimax_h3/test_t865_drive.py::test_t865[blackhole-4x8]
    =========================== short test summary info ============================
    PASSED ../../../tt-metal/tt-project/worktrees/t865/models/tt_dit/tests/models/minimax_h3/test_t865_drive.py::test_t865[blackhole-4x8]
    ================== 1 passed, 3 warnings in 489.07s (0:08:09) ===================
    sys:1: DeprecationWarning: builtin type swigvarlink has no __module__ attribute
    2026-11-28 00:21:52.103 | info     |    BuildKernels | JIT cache stats: 820/1862 hits (44.0%) [820 cached, 13621 build-once dedup, 0 merged artifacts, 0 merged genfiles] (build_cac
    2026-11-28 00:21:52.103 | info     |    BuildKernels | JIT telemetry: 53 registered TelemetryTokens (build_cache_telemetry.cpp:510)
    2026-11-28 00:21:52.373 | info     |          Device | Closing user mode device drivers (tt_cluster.cpp:628)
    2026-11-28 00:21:52.373 | info     |             UMD | Closing devices in cluster (cluster.cpp:1580)
    2026-11-28 00:21:54.286 | info     |             UMD | Closing devices in cluster completed. (cluster.cpp:1590)
    2026-11-28 00:21:54.286 | info     |             UMD | Cluster destructor started. (cluster.cpp:1281)
    2026-11-28 00:21:54.286 | info     |             UMD | Cluster destructor completed. (cluster.cpp:1294)
    [t865] pytest rc=0
    /home/smarton/fasth3/data/t865/out/A.json
    /home/smarton/fasth3/data/t865/out/B_old.json
    /home/smarton/fasth3/data/t865/out/warm_158.json
