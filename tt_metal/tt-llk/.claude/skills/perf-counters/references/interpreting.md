# Interpreting counters: recipes

Each recipe says what to capture, what to read and what the numbers mean.
Metric formulas are in `tt_metal/tt-llk/tools/python/tt_llk_perf/metrics.py`
and the catalogue in `tt_metal/tt-llk/docs/performance_counters/hardware_reference.md`;
the ops report columns in `docs/source/ttnn/ttnn/profiling_ttnn_operations.rst`
and, for the `PM` columns, `tools/tracy/process_ops_logs.py`.

General rules:

- `*_pct` / `(%)` metrics are bounded 0-100; `*_ratio` metrics cross domains
  and can exceed 1 (the excess is the signal).
- A counter that does not move means no such event. Tensix and NoC counters do
  not see a RISC-V core polling a CB or a semaphore.
- Take timing from a run without counters; use the counter run to explain it.
- One change at a time; compare against the same build without the change.

## 1. Which engine bounds my kernel

Metal level:

```bash
python -m tracy -r -m --perf-counter-multipass --profiler-capture-perf-counters=fpu,pack,unpack "pytest path/to/test.py"
```

- Start with `DEVICE KERNEL DURATION [ns]` against `PM IDEAL [ns]` and the
  `PM FPU UTIL (%)` column of the op.
- `Compute-to-Unpack Ratio` (`compute_to_unpack_ratio`): above 1
  compute-bound, below 1 unpack-bound.
- `Math-to-Pack Handoff Efficiency` above 1: the packer is the handoff
  bottleneck.
- `FPU Util`, `MATH Util`, `SFPU Util`, `Packer Utilization`: the share of
  cycles each engine was busy.

LLK level:

- Run the test with `--perf` and compare each isolate run with `L1_TO_L1` in
  `.post.csv`: the thread whose isolate time is closest to `L1_TO_L1` limits
  the kernel ([llk-harness.md](llk-harness.md)).

## 2. Why it stalls

- Math: `math_pipeline_util_pct` = `MATH_INSTRN_STARTED / MATH_INSTRN_AVAILABLE`.
  Low means math instructions were ready but blocked; split the cause with the
  data hazard (D2S), scoreboard and source A / B valid wait counters
  ([tensix.md](tensix.md)).
- Thread stall rate: `THREAD_STALLS_<t> / ref_cnt` per thread.
- FPU and SFPU overlap: `max(0, FPU + SFPU - MATH) / ref_cnt`.
- TRISC held back by the Tensix: arm `MEM_INS_BUF_WRITE` and `MEM_STALL_ANY`
  with the RISC-V PMC; a high `riscv_mem_stall_per_tti_push_ratio` means each
  pushed instruction waits ([riscv-pmc.md](riscv-pmc.md)).
- Stall counters near zero but a long wall time: the kernel waits on data in a
  RISC-V poll loop, which no counter sees. Put a `DeviceZoneScopedN` around the
  `cb_wait_front` or read the RISC-V cycle counter. At op level,
  `DEVICE COMPUTE CB WAIT FRONT [ns]` shows the time compute waited for input
  and `DEVICE COMPUTE CB RESERVE BACK [ns]` the time it waited for output space.
- A low thread 0 stall rate does not rule out a data wait.

## 3. Utilisation against an ideal

- Op level: `PM IDEAL [ns]` is the model ideal; the ratio
  `PM IDEAL / DEVICE KERNEL DURATION` is how close the op runs to it.
- Engine level: `FPU Util` = `FPU_COUNTER / cycles` of the FPU bank window,
  `MATH Util` counts FPU or SFPU active.
- Full grid: `Avg FPU util on full grid (%)` averages over every core of the
  grid, idle cores as 0, so it also shows how much of the grid the op uses.
- LLK level: `FPU Util` and `MATH Util` of the `TILE_LOOP` zone in the counter
  run, per run type, next to the cycles per tile in `.post.csv`.

## 4. NoC and DRAM bandwidth

- NoC per core: `TT_METAL_PROFILE_NOC_COUNTERS=3`; `noc_bytes_in` and
  `noc_bytes_out` per launch in `noc_counters_report.csv`; divide by the
  launch device time for bytes per second ([noc.md](noc.md)).
- NoC per op: `--collect-noc-traces`, then `NOC UTIL (%)`,
  `MULTICAST NOC UTIL (%)`, `DRAM BW UTIL (%)` and
  `DRAM BW UTIL PER CTRL (%)` from tt-npe.
- DRAM bytes: `TT_METAL_PROFILE_DRAM_COUNTERS=1` under slow dispatch; read and
  write bytes per channel per program; rate = bytes / the op's device
  duration ([dram.md](dram.md)).
- Bytes far above the tensor size: data is read more than once. Low bytes per
  request: the traffic is split into small requests.
- `noc_vs_compute_balance_pct` (Tensix L1 counters): above 50 % NoC-bound,
  below compute-bound.

## 5. Link utilisation

- Per op: `ETH BW UTIL (%)` from tt-npe (`--collect-noc-traces`).
- Per program or run: `TT_METAL_PROFILE_ETH_COUNTERS=1`; wire bytes per link
  divided by the device duration ([ethernet.md](ethernet.md)).
- Fabric routers: `TT_METAL_FABRIC_TELEMETRY` with `BANDWIDTH`;
  `elapsed_active_cycles / elapsed_cycles` is the router duty cycle
  ([telemetry.md](telemetry.md)).
- Resends, drops, CRC errors or retrains on a link: fix the link before tuning
  traffic.

## 6. Contention

- L1 ports: a Tensix L1 counter shows request and grant; back-pressure =
  `(req - grant) / req`. Sweep the L1 groups across runs (one group per run).
  `Unpacker / Packer L1 Efficiency` above 1 means ample L1 bandwidth.
- With RISC-V PMC or NoC counters on, their own L1 accesses add requests in
  short windows; compare with a run without them.
- NoC links: `NPE CONG IMPACT (%)` from tt-npe estimates how much congestion
  costs; the TT-NN Visualizer NPE tab shows the trace.
- Router VCs: [router.md](router.md) shows which port and VC carried a
  tile's packets on the first hop.
- DRAM channels: sum DRAM tile counters per channel to spot imbalance.

## 7. Hang triage

Counters do not show a hang; core state does. In order:

1. Where: `export TT_METAL_WATCHER=<seconds>` and rerun. The watcher log shows
   the last waypoint per RISC-V core, asserts, sanitized NoC addresses, CB and
   stack state (`docs/source/tt-metalium/tools/watcher.rst`).
2. What: run tt-triage (`python tools/tt-triage.py`, Inspector on,
   Python 3.10 or newer): call stacks, running ops, circular buffers
   (`dump_circular_buffers`), semaphores (`dump_semaphores`), watcher ring
   buffer.
3. Did a NoC transfer finish: `check_noc_status` compares the transaction
   counts kept in firmware with the NoC status registers; they must match when
   the NoC is idle.
4. Missing barrier: `TT_METAL_NOC_DEBUG_DUMP=1` (no kernel change; needs a
   Tracy-enabled build; not with watcher, profiler, DPRINT,
   `TT_METAL_TRACE_PROFILER` or `TT_METAL_PROFILER_ACCUMULATE`).
5. Multi-chip or system: `check_eth_status`, `check_arc`, `check_dram_health` (Blackhole),
   `device_telemetry`, and fabric router telemetry.
6. In the LLK harness, after `TENSIX TIMED OUT` or a runtime assert, reset with
   `tt-smi -r`. Do not reset for compile errors (`tt_metal/tt-llk/.claude/CLAUDE.md`).
   After a reset on Grayskull, device timers are skewed; reboot the host before
   taking profiler timings (Wormhole needs no reboot after `tt-smi` resets).

DPRINT (`TT_METAL_DPRINT_CORES`) can print any value a kernel reads, including
a counter register, but it changes timing; use it for function, not timing.
