# SB.1: why the host stalls started (OWNER 2026-12-07)

## Answer

**No host-threading change since 12-04 started the stalls, and none brings the rate down when switched off.** Together
they lower it. The stalls predate 12-05. They became visible when the ladder's steady wall changed from synced to
back to back (BB.1, committed 12-06 01:12; MS.1 added the stall rate 12-06 22:40).

1. **Interleaved A/B (one load, 21 rounds a variant, seeded, 1,008 timed runs, 0 builds).** Stall = above q25 + 5 ms;
   b2b judged on the per-chunk wall of a 3-chunk run, sync on each chunk.

   | variant | b2b stall (own q25) | sync stall (own q25) | b2b ms a chunk vs def, paired median per cell (4x2k 131k / single 131k / 4x2k 1M / single 1M) |
   |---|---|---|---|
   | def (today) | **9.5 %** | 9.5 % | - |
   | ida: IDS_READ_ASYNC off (HS.2 / HS.3) | 19.0 % | 9.1 % | +1.74 / +1.31 / +2.87 / +2.33 |
   | cpp: HOST_SETUP_CPP off (HS.4) | 16.7 % | 8.3 % | +0.21 / +0.41 / -0.12 / -0.03 |
   | uc: HOST_UCLAMP off (UC.1) | 10.7 % | 5.6 % | +0.76 / +1.15 / -0.35 / +0.31 |
   | rp: HOST_WORKER_REPIN off (WR.1) | 16.7 % | 8.3 % | -0.05 / +0.55 / +0.27 / +0.05 |
   | old: all four off (the 12-04 host path) | 14.3 % (29.8 % vs the cell's pooled q25) | 8.3 % | +2.20 / +4.44 / +2.51 / +4.44 |

   - Synced chunks stall at 5.6-9.5 % in every variant. The differences are within the noise (n = 252 a variant).
   - Back to back, today's defaults have the lowest rate (n = 84 a variant).
   - The 12-04 host path is 2.2-4.4 ms a chunk slower, and slower in 76 of 84 paired rounds.
   - Per-cell tables: `/scratch/dnijemcevic/sb1/sb1.tables.txt`.

2. **History (every per-run wall list on disk, no new run).** Share of runs above q25 + 5 ms:
   - synced, ledger results by commit day: 11-22..12-06 between 9.1 % and 15.6 % every day (12-03 9.1, 12-04 13.7,
     12-05 11.1, 12-06 10.9); the probes in /scratch: 12-02..12-06 10.4-12.7 %.
   - b2b: not recorded before 12-05. From then on, 15-25 % a run. A run is 2-6 chunks, so one run catches more of the
     same per-chunk stalls.
   - HS.2's probe (12-05 14:29, before HS.3 and before the Weka client started at 21:00) on its off side (the
     pre-12-05 code): b2b 26 %, sync 9 %.
   - HS.3 / HS.4's probes on the same cells: on 15 % / 12 % b2b, off 30 % / 20 %.
   - Before BB.1 the ladder reported the median of synced, settle-checked walls. A ~10 % per-chunk outlier rate does
     not move that median. A 10-run median of 3-chunk b2b runs at a 20-30 % stall-run rate does move (DS41-530).

3. **The box.** Measured per run, before and after:

   | quantity | value |
   |---|---|
   | MemAvailable | 42-45 GiB |
   | swap used | 7.8-8.0 of 8 GiB (full) |
   | driver unaccounted (hostmem.unaccounted) | 90.9-91.2 GiB; 68 GB on 12-06 (DS41-528), 85 this morning |
   | MemTotal | 377 GiB (566 GB in logs until 11-23, 377 since 11-27) |
   | memory PSI or swap-ins | in 396 / 1008 runs |

   Memory pressure does not separate the stall runs from the clean ones:

   | | stall rate with memory PSI | stall rate without |
   |---|---|---|
   | b2b | 22 % | 17 % |
   | sync | 32 % | 25 % |

   Clean runs carry more swap-ins than stall runs (b2b 30.3 vs 6.3 a run). The largest outlier (165 ms, sync, 4x2k 1M)
   had 0 PSI and 0 swap-ins.

   Other box changes:
   - The Weka client's two pollers (CPUs 1 / 2, 99 %) started on 12-05 at 21:00. HS.2's probe at 14:29 already
     stalled, and WR.1 handles the pollers. Switching WR.1 off does not lower the rate.
   - The box rebooted on 12-05 at 05:39. There is no per-run data from 12-04 vs 12-05 that differs.

## What a reset would change, and how to verify

A reboot frees the driver's ~91 GiB, empties the 8 GiB swap and lifts MemAvailable during a run from ~43 to ~130 GiB.
This data predicts it removes only the rare swap class (DS41-528: +80..+500 ms runs, the resident engram table paged
out), not the 5-ms class this task measured.

To verify after the reboot:
1. Check `hostmem.unaccounted()` ~0 and swap used ~0.
2. Run this probe with `SB1_VARIANTS=def`.
3. Expect the stall rate unchanged (~9.5 % b2b and sync), and the runs above q25 + 20 ms (sync 10 / 252 today) and
   any swap-ins to drop.

## (c) and code without a switch

- (c) = (b). HOST_HIDE has no setting: it has been always on since P.78. HOST_HIDE_DEFER is 3, as before. The chain
  thread runs only under IDS_READ_ASYNC=on. So `ida` is the pre-HS.3 engram path.
- HS.3's unswitched change is engram_host.cpp's glued_core refactor; the off path uses it too. A rebuild-free test:
  - build the pre-HS.3 engram_host.cpp (git show 9327611673d) into a separate .so the way engram_host_cpp.build does;
  - time fill_job / glued_job against today's with tests/perf/bench_engram_host_cpp.py, on the CPU only;
  - check the bytes with tests/test_engram_host_cpp.py.
- HS.3's ttnn hook events.cpp `mesh_event_wait_handle` is not called when the switch is off.
- UC.1's native apply_uclamp_self is undone by HOST_UCLAMP=off: host_clamp sweeps every /proc/self/task thread. The
  probe asserted applied() per run.
- HS.4 and WR.1 have no unswitched parts.

## Method

- Probe: tests/perf/test_sb1_stall.py, layers 0-20, DECODER_SKIP=decode, the gate's packed walls env, head
  b0ab89937fe. Ladder steady chunks: 3 a run after a synced untimed previous chunk.
- Per (case, history) group, 12 units (6 variants x b2b / sync) in a seeded random order each round.
- Each variant's switches are on for the whole run. The run asserts:
  - HOST_UCLAMP / HOST_WORKER_REPIN applied;
  - PendingIds made (IDS on) or none (off);
  - start_setup called iff HOST_SETUP_CPP on.
- Resident runner: 1 device open, 1 model load, smoke + full requests.

## Re-run

    <the walls env> SB1_OUT=/scratch/$USER/sb1/sb1.json.gz SB1_POS=131072,1024000 SB1_CASES=4x2k,single \
        SB1_ROUNDS=21 scripts/run_safe_pytest.sh --run-all --no-precompile \
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_sb1_stall.py          # (resident submit, ~9 min held)
    python_env/bin/python models/demos/deepseek_v41_flash_d_p/tests/perf/sb1_tables.py /scratch/$USER/sb1/sb1.json.gz
