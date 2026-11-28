# EH.1: engram host path, HP.2 levers 1 / 4 / 5 and the CQ-0 probe

OWNER 2026-11-28. Galaxy 8x4, 8192-token chunks, the gate's PACKED* switches, `BRINGUP_POS_TOKENS=agentic_cc`,
`DECODER_SKIP=decode`, resident engram table, C++ host path. One model load (layers 0-20, slots at 1048576), both
positions in one resident-runner request (`20261128-122442-422c08`, logs `resident/logs/20261128-122441.run{0,1}.log`).

## Levers and defaults

| # | lever | switch (tt/settings.py) | default | byte-identical |
|---|---|---|---|---|
| 1 | one C++ call per glued engram job (segment table; one hash and one gather `parallel_for` over every segment; tile-row addresses made once a staging; the GIL released once): `engram_host_cpp.glued_job`, `csrc/engram_host.cpp:engram_glued_job`, `TtEngramRows.stage_tp_glued` | `ENGRAM_GLUED_ONECALL` | **on** | yes: 56 cases, 0 bytes differ |
| 4 | single path: the TP-sharded rows in `upload_pieces(single=True)` uploads below the 32 MiB pinned threshold (`_begin_engram_async`, `TtEngramRows.stage_tp`; concat on the device as the glued path) | `ENGRAM_SINGLE_PIECES` | **on** | yes: each chip's pieces back to back = its one-upload bytes |
| 5 | `HOST_HIDE_THREADS` 24 / 32 / 48 | `HOST_HIDE_THREADS` | **24 (kept)** | n/a |

Byte identity: `tests/perf/test_engram_onecall.py` (gate unit). It is host-only. It stages through the model's own
`_staging_tp` for every box's mesh shape (8x4, 4x4, 2x4, 2x2), upload pieces 1 and 2. The real layer-1 hasher and the
canonical prompt read a sparse table of the real size. Layouts: 4x2k (2 rotations), 4x1792 + tail pad, 1x8192, a
32-row request start + pad, and PB.9G-style aligned lanes (rows past valid, pad jobs). Each staging is pre-filled
with junk, and every share is checked as written. Result: `engram_onecall_mismatch` 0.

Also changed: `_staging_tp` keeps one staging per (q, pieces) instead of one. A single chunk and a glued chunk then
no longer rebuild it when they alternate, and the A/B does not pay the rebuild either.

## Per lever: in-model A/B

Method: `tests/perf/test_host_idle_map.py`, with `IDLE_LEVERS`. Each value is warmed once, then 7 rounds alternate
off / on. Each round is one shipped run plus one engram-before run (X.10). Values are medians, in ms per chunk.
"exposed" = shipped wall - engram-before wall. "L1 / L14 job" = the worker job's host span, t0 -> t1.

### Lever 1, ENGRAM_GLUED_ONECALL (glued 4x2k; the single path does not use it)

| case | history | wall off -> on | engram exposed off -> on | L1 job span | L1 fill (C++ hash + gather + Python) |
|---|---|---|---|---|---|
| 4x2k | 139264 | 105.69 -> **102.65** (-3.0) | 5.42 -> 2.33 | 9.60 -> 7.21 | 7.41 -> 5.07 (hash 1.03 -> 0.57, gather 4.77 -> 4.13) |
| 4x2k | 1024000 | 132.60 -> **130.67** (-1.9) | 2.53 -> 0.22 | 9.40 -> 7.08 | 7.51 -> 5.09 (hash 1.08 -> 0.55, gather 4.88 -> 4.27) |
| single8192 | 139264 / 1024000 | 94.34 -> 94.37 / 119.69 -> 119.64 | (noise) | unchanged | not on this path |

- CPU bench (`bench_engram_scaling.py`, now with `onecall` rows; busy host, load ~10). 4x2048 at 24 threads:
  5.10 -> 3.86 ms. With a GIL-hungry Python thread: 27.39 -> 8.93 ms.
- The gate test's own timing: 5.10 -> 2.88 ms.
- The one GIL re-take that is left still waits up to one switch interval while the main thread runs Python. That is
  the ~5 ms "python" column of the spin rows, for the single job too.

### Lever 4, ENGRAM_SINGLE_PIECES (single 8192; packed chunks already use pieces)

| case | history | wall off -> on | engram exposed off -> on | L14 upload | L14 job span |
|---|---|---|---|---|---|
| single8192 | 139264 | 98.27 -> **96.09** (-2.2) | 4.07 -> 2.57 | 13.67 -> 1.78 | 18.86 -> 6.79 |
| single8192 | 1024000 | 120.47 -> **119.72** (-0.75) | 2.67 -> 1.34 | 15.79 -> 1.89 | 21.02 -> 6.64 |
| 4x2k | 139264 / 1024000 | 102.95 -> 102.65 / 131.66 -> 131.27 | (noise) | unchanged | not on this path |

### Lever 5, HOST_HIDE_THREADS (both levers on; 14 runs per value, median wall; engram exposed in brackets)

| case | history | 24 | 32 | 48 |
|---|---|---|---|---|
| single8192 | 139264 | **95.46** (0.85) | 96.96 (4.19) | 95.57 (3.01) |
| 4x2k | 139264 | **103.03** (2.19) | 103.55 (3.30) | 103.21 (2.35) |
| single8192 | 1024000 | 120.33 (2.95) | **120.29** (2.51) | 121.68 (3.96) |
| 4x2k | 1024000 | **130.84** (0.72) | 132.12 (2.37) | 132.01 (1.82) |

Decision: keep 24. On the CPU bench alone, 32 threads saves 0.5-1.3 ms a job (HP.2), but in the model it is equal
or slower in every case. The pool's extra threads then compete with the main thread's dispatch and the device
driver's threads.

## The idle map with the new defaults (gate env; compare HP.1)

| case | history | wall HP.1 -> EH.1 | device busy | exposed HP.1 -> EH.1 | engram exposed (A/B) HP.1 -> EH.1 |
|---|---|---|---|---|---|
| single8192 | 139264 | 99.12 -> 94.96 | 85.76 | 13.33 -> 9.20 | 4.21 -> 2.66 |
| 4x2k | 139264 | 104.93 -> 102.41 | 91.56 | 13.25 -> 10.86 | 3.26 -> 1.25 |
| single8192 | 1024000 | 123.52 -> 120.55 | 110.30 | 14.39 -> 10.25 | 2.69 -> 3.75 |
| 4x2k | 1024000 | 131.54 -> 131.17 | 117.53 | 15.42 -> 13.64 | 0.52 -> 0.54 |

These are repeated-position walls (rule 20c): the same ids, rows and position every timed run, with a device sync
before each chunk. They are a best case, as HP.2 section 3 labels them. The in-load A/B columns above compare the two
values under identical conditions, so their deltas are the lever's.

## The CQ-0 probe (diagnostic, never shipped)

**Question.** Are HP.1's device-side gaps at L2 / L3 / L8 the engram uploads sharing CQ 0 with the layers?

**Setup.** `IDLE_PROBE_CQ0=1`: the same steady chunk under the real-time profiler, 3 runs, smallest span kept. Every
engram job (hash, gather, and its upload on CQ 0) runs right after the chunk's begin, before any layer is launched.
This is compared with the shipped rt run. Values are rt device gaps in ms on the longest-span chip; the rt gaps
overstate the clean run's gaps (DS41-409).

| segment | single 139k shipped / before | 4x2k 139k | single 1M | 4x2k 1M |
|---|---|---|---|---|
| L8 | **2.22 / 0.10** | **1.78 / 0.12** | < 0.1 / < 0.1 | **1.69 / 0.25** |
| L7 | 0.39 / 0.08 | 0.08 / 0.08 | 0.45 / 0.08 | small |
| L1 | 0.08 / 0.08 | 1.07 / 0.26 | small | 0.75 / 0.75 |
| L2 | 2.14 / 5.23 | 6.13 / 7.67 | 0.09 / 2.47 | 1.34 / 2.52 |
| L3 | 0.08 / 0.08 | small | small | 0.95 / 0.80 |
| L0 | 1.91 / 1.32 | 3.95 / 2.05 | 1.04 / 2.33 | 2.49 / 1.94 |

**Verdict: partly confirmed.**
- **L8 (and L7): yes.** The gap is L14's upload on CQ 0. L14's job is submitted once L4 is launched, and its
  53.5 MB write lands between L7's and L8's programs. With the uploads done first, the gap disappears: 1.7-2.2 ms
  -> 0.1-0.25 ms. It stays after ENGRAM_SINGLE_PIECES, because a non-blocking write still occupies CQ 0 for the
  ~2 ms the device needs to take in 53.5 MB.
- **L1 at 4x2k 139k: mostly.** 1.07 -> 0.26.
- **L2 / L3: no.** The gaps stay or grow with no upload anywhere near them, so they are device-side gaps of the
  layers themselves. Layer 2 is the first indexer layer (index top-k, history prefetch consumers), and the
  engram-before runs leave the device idle during the wait just before L0.
- **What a second command queue for the uploads (HP.2 lever 3) can save:** at most the L8 / L7 gaps plus L1's at
  4x2k, about 1.5-2.5 ms a chunk, not the 3-5 ms HP.2 estimated from L2 + L3 + L8.

## Re-run

```
# the gate unit (new defaults)
<gate env> IDLE_POS=139264 scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_host_idle_map.py
# this report's runs: add IDLE_LEVERS=ENGRAM_GLUED_ONECALL,ENGRAM_SINGLE_PIECES IDLE_SWEEP=3:24,3:32,3:48 IDLE_PROBE_CQ0=1, at IDLE_POS 139264 and 1024000
# bytes: scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_engram_onecall.py
# CPU bench: PYTHONPATH=$PWD python_env/bin/python models/demos/deepseek_v41_flash_d_p/tests/perf/bench_engram_scaling.py
```
