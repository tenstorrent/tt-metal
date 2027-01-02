---
name: perf-counters
description: Pick, capture, read and act on hardware performance counters and profiler data on Wormhole, Blackhole or Quasar. Use when you need to explain where time goes in an LLK kernel or a tt-metal / ttnn op - which engine or thread bounds it, why it stalls, how close it runs to an ideal, how many bytes it moves on the NoC, DRAM or Ethernet, whether L1 or a link is contended, or where a hang sits. Covers every counter family (Tensix banks, RISC-V PMC, NoC interface, NoC router, NoC event trace, DRAM tile, Ethernet link, fabric / ARC / dispatch telemetry) at metal level (device profiler, tracy, ops_perf_results.csv) and at LLK level (perf harness, kernel API).
user_invocable: true
---

# Perf Counters

A performance counter is a hardware register that counts an event: a busy
cycle, a stall, a request, a data word, a packet. A counter alone says what
happened in a window of time. Put next to the elapsed time of the same window
it says where the time went and which resource was the limit.

Counters are reached at two levels:

- **Metal level**: any tt-metal or ttnn program. The device profiler and
  `python -m tracy` capture the counters around every kernel launch and write
  them next to `ops_perf_results.csv`. Run these commands from the tt-metal
  repo root.
- **LLK level**: one LLK kernel in the perf harness under
  `tt_metal/tt-llk/tests`. The harness captures counters per zone
  (`INIT`, `TILE_LOOP`) and per run type, so one thread can be measured alone.
  Run these commands from `tt_metal/tt-llk`.

Sources of truth on main (if a flag or name here disagrees, the files win):

- `tt_metal/tt-llk/docs/performance_counters/`: `performance_counters.md`
  (LLK harness), `hardware_reference.md` (Tensix banks, derived metrics) and one
  page per family (`riscv_pmc.md`, `noc_counters.md`, `router_counters.md`,
  `dram_counters.md`, `eth_counters.md`).
- `tech_reports/PerfCounters/perf-counters.md` (Tensix counters in tt-metal),
  `docs/source/ttnn/ttnn/profiling_ttnn_operations.rst` (ops report),
  `tools/tracy/process_ops_logs.py` (ops report column list, including `PM *`),
  `docs/source/tt-metalium/tools/` (profiler, tracy, watcher, DPRINT, tt-triage).
- Shared counter headers: `tt_metal/tt-llk/tools/include/perf_counters/`;
  decoders and metric formulas: `tt_metal/tt-llk/tools/python/tt_llk_perf/`.

## Terms

- **Window**: the cycles between the start and the stop of a capture. Every
  number is a count inside one window.
- **Bank**: a group of Tensix counters that start and stop together (FPU,
  TDMA_UNPACK, TDMA_PACK, INSTRN_THREAD, L1). `ref_cnt` is the bank's window
  length in cycles.
- **req / grant**: each Tensix counter has a request count (the event signal
  was high) and a grant count (the grant or ready signal was high).
- **L1 mux group**: the L1 bank sees one group of eight L1 client ports per run.
- **Thread**: a Tensix coprocessor thread: 0 unpack, 1 math, 2 pack, 3 SFPU
  (Quasar). **Launch**: one kernel launch on a core. **Zone**: a named kernel
  region with its own timing (in the harness, its own counters).
- **NC / WC build**: LLK harness build without / with counters; different programs.
- **Marker**: one record in `profile_log_device.csv`; counters travel as
  `TS_DATA` markers with fixed ids (device side families only; DRAM and
  Ethernet counts are host reads).
- **Slow / fast dispatch**: slow dispatch runs one program at a time from the
  host (`TT_METAL_SLOW_DISPATCH_MODE=1`); fast dispatch queues programs.

## Counter families

| Family | What it counts | Arches | Metal capture | LLK capture | Reference |
|---|---|---|---|---|---|
| Tensix banks | engine busy cycles, thread stalls and waits, L1 port requests and grants, per core | WH, BH, QSR (QSR: no L1 bank, one `l1_client` event per NEO) | `python -m tracy --profiler-capture-perf-counters=...` or `TT_METAL_PROFILE_PERF_COUNTERS` | `--perf --perf-counters`, `LLK_PERF_L1_MUX_GROUP` | [tensix](references/tensix.md) |
| RISC-V PMC | cycles, instructions retired and two programmable events of one RISC-V core | BH, QSR | `python -m tracy --profiler-capture-riscv-pmc=...` (+ `--profiler-capture-riscv-pmc-dm=...` on QSR), or `TT_METAL_PROFILE_RISCV_PMC` (+ `_DM`) without tracy | `--perf-riscv-pmc` (TRISCs, per zone) | [riscv-pmc](references/riscv-pmc.md) |
| NoC interface (NIU) | requests and data words the tile issued and served, atomics, per NoC | WH, BH, QSR | `python -m tracy --profiler-capture-noc-counters=...`, or `TT_METAL_PROFILE_NOC_COUNTERS` without tracy | `--perf-noc-counters` (WH, BH) | [noc](references/noc.md) |
| NoC router | packets per router port and virtual channel | BH; QSR with a warning | `python -m tracy --profiler-capture-router-counters=...`, or `TT_METAL_PROFILE_ROUTER_COUNTERS` without tracy | `--perf-router-counters` (BH) | [router](references/router.md) |
| NoC event trace | every NoC call a kernel issues; tt-npe turns it into link utilisation and congestion | needs tt-npe | `python -m tracy -r --collect-noc-traces` | none | [noc](references/noc.md) |
| DRAM tile | data words each DRAM channel tile served, per program | WH, BH | `TT_METAL_PROFILE_DRAM_COUNTERS` (slow dispatch) | none | [dram](references/dram.md) |
| Ethernet link | queue words, packets, resends, drops; firmware bytes, CRC, codewords, retrains | WH, BH | `TT_METAL_PROFILE_ETH_COUNTERS` | none | [ethernet](references/ethernet.md) |
| Fabric router telemetry | router state, active and elapsed cycles, words and packets sent, heartbeats | WH, BH | `TT_METAL_FABRIC_TELEMETRY` | none | [telemetry](references/telemetry.md) |
| ARC, board, dispatch telemetry | AICLK, temperatures, DRAM health (BH), ARC heartbeat; command queue utilisation | see reference | tt-triage scripts, C++ APIs | none | [telemetry](references/telemetry.md) |
| Profiler zones (time, not counters) | cycle timestamps of kernels and named zones | WH, BH, QSR | `TT_METAL_DEVICE_PROFILER=1`, `python -m tracy -r` | `START_PERF_MEASURE`, `.post.csv` | [metal-profiler](references/metal-profiler.md), [llk-harness](references/llk-harness.md) |

## Question -> family -> capture -> read

| Question | Family | Capture | Read |
|---|---|---|---|
| Which engine bounds my compute kernel? | Tensix fpu, unpack, pack, instrn; LLK run types | metal `--profiler-capture-perf-counters=fpu,unpack,pack,instrn`; LLK `--perf --perf-counters` | Compute-to-Unpack Ratio, Math-to-Pack Handoff Efficiency, FPU / MATH Util, isolate vs `L1_TO_L1` |
| Why does math stall? | Tensix unpack, pack, instrn | same | Math Pipeline Utilization, data hazard, scoreboard stall, SrcA / SrcB valid waits |
| Is a thread waiting on a semaphore or another engine? | Tensix instrn | `instrn` group | `THREAD_STALLS_n`, `WAITING_FOR_*` |
| Is L1 contended, and by which port? | Tensix L1 group, or `l1_client` on QSR | one group per run | L1 contention index, backpressure per port, NoC vs compute balance |
| Is a core waiting on a CB or a barrier? | profiler zones | `DeviceZoneScopedN` around the wait; ops report CB columns | zone time; the Tensix counters cannot see it |
| Is a TRISC held back by the Tensix? | RISC-V PMC | `0x10000000,0xA0000000` | `riscv_mem_stall_per_tti_push_ratio` (`MEM_STALL_ANY` per `MEM_INS_BUF_WRITE`), IPC |
| How many NoC bytes did a core move, in how many requests? | NIU | `--profiler-capture-noc-counters=3` | `noc_bytes_in`, `noc_bytes_out`, bytes per request |
| How busy are the NoC links? | event trace + tt-npe | `--collect-noc-traces` | `NOC UTIL (%)`, `NPE CONG IMPACT (%)` |
| Which port and channel did traffic leave on? | router | `--profiler-capture-router-counters=on` | `router_out_count` per port |
| How many DRAM bytes did a program move? | DRAM tile | slow dispatch + `TT_METAL_PROFILE_DRAM_COUNTERS=1` | bytes per program and channel, over device time |
| Is an Ethernet link moving data, dropping, retraining? | Ethernet | `TT_METAL_PROFILE_ETH_COUNTERS=1` | wire bytes, resends, drops, CRC, codewords |
| Which op in a model is slow? | profiler | `python -m tracy -r -m "pytest ..."` | `DEVICE KERNEL DURATION` vs `PM IDEAL` |
| Did my LLK change regress? | harness timing | `perf-regression-check` skill | per-tile cycles, base vs head |
| Where is a hang? | watcher, tt-triage | `TT_METAL_WATCHER=10`, `triage` | waypoints, call stacks, `check_noc_status` |

Worked recipes for each row: [interpreting](references/interpreting.md).

## The loop: pick, capture, read, act

1. **Pick.** Write the question down. Use the table above to choose the
   family. Check the arch column: an unsupported option is refused or warns.
2. **Capture time first, counters second.** Take durations from a run
   without counters (the LLK NC build, or a profiler run without counter
   options). Then capture counters in a separate run on the same commit and
   the same test ids, changing only the counter options. The LLK WC build is
   a different program, so its timing is not the NC timing
   (`performance_counters.md`, "Notes and Caveats").
3. **Read with the window in mind.** Know what the window covers (whole
   compute kernel, one zone, one launch, one host-side program) and what each
   metric divides by. `*_pct` metrics are bounded 0-100; `*_ratio` metrics
   can exceed 1 and the excess is the signal (`hardware_reference.md`,
   "Derived Metrics Reference"). Blank or N/A means not captured or not on
   this arch, never zero.
4. **Act, then re-measure.** Before a change, name the counters it should move
   and in which direction. Measure again the same way. A speedup whose
   counters do not move as predicted is not explained yet. For an LLK change
   finish with `perf-regression-check`.

## Two levels

### Metal level: profiler, tracy, ops report

- The device profiler writes cycle timestamps per RISC into
  `generated/profiler/.logs/profile_log_device.csv`. Counters ride on the same
  machinery: each family has one environment variable
  (`tt_metal/llrt/rtoptions.cpp`).
- `python -m tracy -r -m "<command>"` runs a program under the profiler and
  writes `generated/profiler/reports/<date>/ops_perf_results_<date>.csv`, one row per op, with
  counter metrics as `<label> Min|Median|Max|Avg` columns and side reports
  `riscv_pmc_report.csv`, `noc_counters_report.csv`,
  `router_counters_report.csv`.

```bash
python -m tracy -r -m --profiler-capture-perf-counters=fpu,unpack,pack,instrn "pytest path/to/test.py::test_name"
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILE_NOC_COUNTERS=3 ./build/<your_app>
TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_PROFILE_DRAM_COUNTERS=1 ./build/<your_app>
```

Details: [metal-profiler](references/metal-profiler.md).

### LLK level: perf harness and kernel API

- A perf test runs one kernel with run types `L1_TO_L1` (the full kernel)
  and `UNPACK_ISOLATE`, `MATH_ISOLATE`, `PACK_ISOLATE` (+ `SFPU_ISOLATE` on
  Quasar) (`tt_metal/tt-llk/tests/helpers/include/perf.h`). Comparing the
  isolates with `L1_TO_L1` shows which thread limits the kernel.
- Kernels mark zones with `START_PERF_MEASURE("INIT")` and
  `START_PERF_MEASURE("TILE_LOOP")`. The WC build captures the Tensix banks per
  zone, and optionally the RISC-V PMC per zone and NoC / router counters per
  launch.
- Reports land in `perf_data/runs/<tag>/<module>/`: `<module>.csv`,
  `<module>.post.csv` (per-tile `TILE_LOOP` cycles), and `<module>.counters.csv`
  with raw counts.

```bash
bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --run-tag eltwise-nc
bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --perf-counters --dump-perf-counters --run-tag eltwise-wc
```

Details: [llk-harness](references/llk-harness.md).

### How the levels differ

| | Metal | LLK harness |
|---|---|---|
| Tensix window | whole compute kernel: TRISC1 starts, BRISC stops after the TRISCs finish (QSR: DM0) | one zone, armed before the zone starts and frozen after it ends |
| Thread split | none; all threads in one window | isolate run types |
| L1 group sweep | `--perf-counter-multipass` replays the workload | one `LLK_PERF_L1_MUX_GROUP` per run |
| Output | `ops_perf_results.csv` + side CSVs | `perf_data/runs/<tag>/` CSVs |
| DRAM, Ethernet | yes (host reads) | not captured: the harness makes no DRAM or Ethernet traffic |

## Top pitfalls

- **Zero is not N/A.** Some counters read 0 on every swept op on some arches
  (`hardware_reference.md`, "Counter Set"); a metric not captured is blank.
- **The Tensix counters do not see RISC-V waits.** `cb_wait_front`,
  `cb_reserve_back` and NoC barriers issue no Tensix instruction
  (`hardware_reference.md`, "Waits the counters cannot see"). The RISC-V PMC
  has no event that marks waiting either: polling retires instructions
  (`riscv_pmc.md`). Use a profiler zone around the wait.
- **One L1 mux group per run.** The env var path refuses two L1 bits; tracy
  needs `--perf-counter-multipass` and a deterministic workload.
- **Under tracy, the `TT_METAL_PROFILE_*` counter variables of the Tensix,
  RISC-V, NoC interface and router captures are ignored** with a warning; only
  the `--profiler-capture-*` options select them (`tools/tracy/__main__.py`).
- **Every counter selection is part of the build key.** Changing it rebuilds
  firmware and kernels.
- **Free-running 32-bit counters wrap in seconds**: NIU about 3-4 s, `mcycle`
  about 3 s, DRAM about 3.2 s, Ethernet words 8.2 s (BH) / 5.5 s (WH). Read the
  `wrapped` and `WRAP_RISK` flags.
- **Captures perturb each other.** NoC counter markers move the Tensix L1
  counts; the RISC-V capture adds L1 requests in short zones; DRAM and
  Ethernet capture count each other's host reads. Capture them in separate
  runs when it matters.
- **Debug tools exclude each other.** Profiler, watcher and DPRINT cannot run
  together. The NoC debug dump turns the profiler on itself and excludes watcher
  and DPRINT ([noc](references/noc.md)). The streaming profiler excludes the
  device profiler and every counter option that turns it on (Tensix, RISC-V, NoC,
  router).
- **Short windows mislead.** Keep LLK windows above about 1k cycles with
  `LOOP_FACTOR` (`performance_counters.md`).
- **Bistable tests.** `pack_l1_acc` and `pack_untilize` land on one of two
  levels per binary, up to about 31 % apart; check both sides before calling a regression.
- **Profiler buffers fill.** Five Tensix groups hold about 19 ops per run;
  raise `--op-support-count` (`tech_reports/PerfCounters/perf-counters.md`).

## References

- [tensix.md](references/tensix.md): Tensix banks, L1 mux, Quasar `l1_client`, metrics.
- [riscv-pmc.md](references/riscv-pmc.md): RISC-V performance monitor.
- [noc.md](references/noc.md): NoC interface counters, event trace, tt-npe, NoC debug dump.
- [router.md](references/router.md), [dram.md](references/dram.md), [ethernet.md](references/ethernet.md): NoC router, DRAM tile and Ethernet link counters.
- [telemetry.md](references/telemetry.md): fabric, ARC / board, dispatch and JIT telemetry.
- [metal-profiler.md](references/metal-profiler.md): device profiler, tracy, ops report, kernel zones.
- [llk-harness.md](references/llk-harness.md): LLK perf harness capture and outputs.
- [interpreting.md](references/interpreting.md): recipes from question to action, hang triage.

## Related skills

- `perf-test` creates or repairs the perf test the harness measures; `run-test` runs it (`--perf`, `--perf-counters`, `--dump-perf-counters`).
- `perf-report`: produce and validate a report.
- `perf-regression-check`: compare a perf test between two commits.
- `perf-parameter-impact`, `perf-optimization-audit`, `instruction-latency-audit`: further perf skills in this folder.
- `debug-kernel` for WH / BH compile and runtime failures; `llk-wave-debug` for Quasar waveform diagnosis on a simulator only, not for silicon.
