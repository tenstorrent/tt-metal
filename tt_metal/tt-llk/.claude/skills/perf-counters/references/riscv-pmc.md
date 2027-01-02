# RISC-V performance monitor (PMC)

Sources on main: `tt_metal/tt-llk/docs/performance_counters/riscv_pmc.md`,
`tt_metal/tt-llk/docs/performance_counters/performance_counters.md`
("Other counter families"), `tt_metal/hw/inc/internal/profiler/riscv_pmc.hpp`,
`tt_metal/tt-llk/tools/include/perf_counters/riscv_pmc_{hw,blackhole,quasar}.h`,
`tt_metal/tt-llk/tools/python/tt_llk_perf/riscv_metrics.py`.

## What it is

A performance monitor inside each small RISC-V core (BRISC, NCRISC, TRISC0-2,
ERISC, Quasar DM cores). The core reads it itself with CSR instructions. It is
private to that core; it is not a shared Tensix resource. It sees fetch,
decode, execute, load / store, the instruction cache and that core's L1 port.

- `mcycle` (0xB00) counts cycles; `minstret` (0xB02) counts retired
  instructions. Both run freely.
- `mhpmcounter3` / `mhpmcounter4` count the events chosen in `mhpmevent3` /
  `mhpmevent4`. Quasar DM cores add counters 5 and 6.
- An event select is eight 4-bit fields, one per pipeline domain: BP, IF, DE,
  DE1, EX, LS, TTCSR, MEM. Several selected events are ORed: the counter adds
  at most 1 per cycle and cannot tell which event fired.
- Event tables: Blackhole has 93 events (`riscv_pmc_blackhole.h`); Quasar
  TRISCs add `IF_STALL_NOTHING_TO_ISSUE` and `IF_STALL_LOAD_USE`; Quasar DM cores
  use another encoding, `(event mask << 8) | event set`, with 24 events in sets
  0 (commits), 1 (interlocks, flushes), 2 (cache misses) (`riscv_pmc.md`,
  "Quasar data-movement cores").

Useful selects (`riscv_pmc.md`, "Programming model"):

| Select | Meaning |
|---|---|
| `0x10110111` | stall in any of BP, IF, DE, EX, LS, MEM (stall union) |
| `0xA0000000` | `MEM_INS_BUF_WRITE`: Tensix instructions pushed |
| `0x0000D000` | `DE1_VALID_TT_INSTR` |
| `0x00030000` | `EX_MISPRED_ANY` |
| `0xE0000000`, `0xF0000000` | instruction cache accesses and hits |
| DM `0x201`, `0x801`, `0x1001`, `0x202` | long-latency stall, icache blocked, dcache blocked, dcache miss |

## What it is for

- How busy or stalled a RISC-V core is: IPC and stall share.
- Whether a TRISC is held back by the Tensix: Tensix back-pressure shows as
  store stalls (`MEM_STALL_ANY`, `LS_STALL_STORE_BUF_FULL`), not decode stalls.
- Branch cost, instruction cache fit, where a Quasar DM core waits.

It does **not** show waiting directly. CB and semaphore waits retire
instructions (about 0.3-0.4 IPC on BRISC / NCRISC) and no event marks them.
`DE_STALL_SYNC` is a load-queue drain, not a Tensix wait (`riscv_pmc.md`,
"Interpreting the counts").

## Capture (metal)

```bash
# mhpmevent3, mhpmevent4
python -m tracy -r -m --profiler-capture-riscv-pmc=0x10110111,0xA0000000 "pytest path/to/test.py"
# Quasar: also the DM counters 3-6
python -m tracy -r -m --profiler-capture-riscv-pmc=0x10110111,0xA0000000 \
  --profiler-capture-riscv-pmc-dm=0x201,0x801,0x202,0x402 "pytest path/to/test.py"
# a program that runs without tracy; TT_METAL_PROFILE_RISCV_PMC_DM for the DM counters
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILE_RISCV_PMC=0x10110111,0xA0000000 ./build/<your_app>
```

- One or two values, hex or decimal; event 4 defaults to 0.
  tracy refuses the DM option without `--profiler-capture-riscv-pmc`; the
  runtime ignores `TT_METAL_PROFILE_RISCV_PMC_DM` with a warning unless
  `TT_METAL_PROFILE_RISCV_PMC` is set.
- The option turns the device profiler on. Both selects zero, or the same
  select twice, are refused; trace-only and streaming profiling are refused
  (`tt_metal/llrt/rtoptions.cpp`).
- Selects are compile-time constants and part of the build key: changing them
  rebuilds. One event pair per run (two on a Quasar DM); sweep with runs.
- Window: `kernel_main()` / `run_kernel()` of each core. Quasar DM0 runs no
  kernel; its window is the launch. Dispatch kernels are not captured.
- Idle Ethernet cores are read by this option (or by
  `TT_METAL_DEVICE_PROFILER_IDLE_ETH=1` alone).

## Capture (LLK)

The harness captures each TRISC per zone (Blackhole and Quasar):

```bash
PYTEST_ADDOPTS="--perf-riscv-pmc=0x10110111,0xA0000000" \
  bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --perf-counters --dump-perf-counters --run-tag eb-pmc
```

- `--perf-riscv-pmc=EV3[,EV4]` is a pytest option
  (`tests/python_tests/helpers/llk_pytest_plugin.py`); `run_test.sh` has no flag
  for it, so pass it through `PYTEST_ADDOPTS`, which pytest reads. Check that
  `<module>.counters.csv` has `RISCV_*` columns.
- Each event is a number or names joined with `+`, from different domains:
  `--perf-riscv-pmc=BP_PC_STALL_ANY,0xA0000000`.
- Each TRISC opens its window when it leaves the zone's entry rendezvous and
  closes it before the exit rendezvous: its own work, not the wait for other
  threads. It stores its block only after the Tensix counters are frozen, so
  the window adds no L1 data access.
- In an isolate run only the measured thread is captured. BRISC and the Quasar
  DM cores are not captured by the harness.
- `test_riscv_pmc_count.py` checks the counts against a known loop.

Kernel-level helpers (`riscv_pmc_hw.h`, namespace `llk::perf::riscv`):
`arm(ev3, ev4)`, `drain()` (a fence), `reference()` (reads `mcycle`,
`minstret`), `sample(...)` (deltas modulo 2^32). Pattern: arm, drain, reference,
code, drain, sample. Metal wraps it in `RiscvPmcBegin()` / `RiscvPmcEnd()`.

## Outputs

- Metal: per core per launch, markers 9092 = `(pmc4 << 32) | pmc3`,
  9093 = `(minstret << 32) | mcycle`, 9094 = the two selects; 9095 / 9096 on
  Quasar DM cores (`riscv_pmc.hpp`).
- `riscv_pmc_report.csv` next to the ops report: device, run host id, core x,
  core y, RISC, window (`kernel` or `launch`), wrapped, mcycle, minstret, event
  selects, counts, and `RISC-V <metric> (%)` / `(ratio)` columns. Written only
  if the log holds PMC markers.
- LLK: `<module>.counters.csv` banks `RISCV_UNPACK`, `RISCV_MATH`,
  `RISCV_PACK` (+ `RISCV_SFPU` on Quasar) with `cycles`, `instructions` and one
  column per armed event.
- Python: `tt_llk_perf.riscv_pmc`, `tt_llk_perf.riscv_metrics`,
  `decode_riscv_pmc_markers()` in `tools/tracy/perf_counter_analysis.py`.

## How to read it

| Metric | Formula |
|---|---|
| `riscv_ipc_ratio` | minstret / mcycle |
| `riscv_stall_pct` | stall-union count / mcycle (needs `0x10110111` on one counter) |
| `riscv_<event>_pct` | count / cycles |
| `riscv_<event>_per_instr_ratio` | count / minstret |
| `riscv_mem_stall_per_tti_push_ratio` | MEM_STALL_ANY / MEM_INS_BUF_WRITE |

- A high `mem_stall_per_tti_push` means the TRISC is held back by the Tensix
  for each instruction it pushes. Compare it between runs of the same TRISC,
  not across cores.
- `EX_INST_RET` equals `minstret`.
- Worth arming: `MEM_INS_BUF_WRITE` and `MEM_STALL_ANY` on TRISCs, the stall
  union on BRISC / NCRISC, the icache pair for large kernels, DM sets 1 and 2
  on Quasar DM cores (`riscv_pmc.md`).

## What you can do with it

- Large store stall per push on a TRISC: Tensix back-pressure. Look at what
  the Tensix is waiting on with the Tensix banks ([tensix.md](tensix.md)).
  Both can be on in one run; rows join on core coordinates.
- High mispredicts per instruction or a low icache hit share in a large
  kernel: loop and branch structure, or code size, is worth checking.
- Quasar DM: the long-latency, icache-blocked, dcache-blocked and miss counts
  say where a data-movement core waits.

## Pitfalls

- 32-bit deltas. `mcycle` wraps after about 3 s at 1.35 GHz; past 2^32 the
  report sets `wrapped` and blanks the counts. Long-lived fabric routers hit
  this.
- Events are sampled one cycle late and only while armed.
- The capture's own instructions are fetched from L1 and add requests to the
  Tensix L1 counters (TDMA bundle ports) in short zones; the run warns. CSR
  accesses serialise.
- A clock-gated TRISC's `mcycle` can freeze and show fewer cycles than wall
  time. On Quasar DM cores `mcycle` stops in WFI.
- With the L0 data cache disabled (firmware default) the MEM L1 read and local
  hit events do not track the core's own L1 reads.
- A core that runs no kernel publishes nothing. The Tensix multipass flow
  keeps PMC markers from pass 0 only.

## Arch support

| Arch | Cores captured | Notes |
|---|---|---|
| Wormhole | none | no counter CSRs; option fails, harness refuses, header `#error` |
| Blackhole | BRISC, NCRISC, TRISC0-2, active and idle ERISC0 | ERISC1 and DRAM-tile DRISC have counters but are not captured |
| Quasar | TRISC0-3 per NEO, DM0 (launch window), DM2-DM7 | DM1 not captured; silicon capture not covered (`riscv_pmc.md`, "Known limitations") |

Source: `riscv_pmc.md`, "Support matrix".
