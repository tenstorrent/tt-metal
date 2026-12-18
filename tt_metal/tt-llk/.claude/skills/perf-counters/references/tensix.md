# Tensix counter banks

Sources on main:
`tt_metal/tt-llk/docs/performance_counters/hardware_reference.md` (banks,
registers, every derived metric), `tech_reports/PerfCounters/perf-counters.md`
(metal capture), `tt_metal/tt-llk/docs/performance_counters/performance_counters.md`
(LLK harness), counter tables in
`tt_metal/tt-llk/tools/include/perf_counters/{wormhole,blackhole,quasar}.h`,
formulas in `tt_metal/tt-llk/tools/python/tt_llk_perf/metrics.py`.

## What it is

Each Tensix core has hardware counters in five banks: FPU, TDMA_UNPACK,
TDMA_PACK, INSTRN_THREAD and L1. They count cycle-level events: FPU and SFPU
active cycles, unpacker and packer busy cycles, thread stalls and waits, L1
port traffic (`hardware_reference.md`, "Overview").

- Every counter has three values: `req_cnt` (the event signal was high),
  `grant_cnt` (the grant or ready signal was high) and `ref_cnt` (cycles in the
  bank's window). Utilisation = req / ref. Backpressure = (req - grant) / req.
- Select numbers of 256 and above are the grant half of a pair.
- All counters of a bank count at the same time. Software reads one select at a
  time, so the readout reprograms the select for each value after the window
  is frozen (`tech_reports/PerfCounters/perf-counters.md`).
- The L1 bank has eight physical counters. `PERF_CNT_MUX_CTRL` routes one group
  of eight L1 client ports into them while they count: 2 groups on Wormhole,
  6 on Blackhole (`hardware_reference.md`, "L1 mux").
- Quasar has the first four banks in each NEO and no L1 bank. One `l1_client`
  event register per NEO stands in for it: selection = subport * 8 + event,
  subports 0-3 TRISC, 4 THCON, 5-24 unpacker read interfaces, 25-36 packer
  write interfaces (`hardware_reference.md`, "L1 client events (Quasar)").
- Registers: base `RISCV_DEBUG_REGS_START_ADDR` (0xFFB12000) on Wormhole and
  Blackhole; per-NEO windows on Quasar (`hardware_reference.md`,
  "Hardware Register Reference", "Quasar windows").

Bank contents (names in the arch headers):

| Bank | What is inside |
|---|---|
| FPU | `FPU_COUNTER`, `SFPU_COUNTER`, `MATH_COUNTER` (FPU or SFPU active) |
| TDMA_UNPACK | math source ready, math instruction available / started, SrcA / SrcB write requests and blocks, unpacker busy per thread |
| TDMA_PACK | packer busy, Dest read requests and grants, math not stalled on Dest or scoreboard. WH has 4 packer engines (14 entries), BH and QSR 1 (5 entries) |
| INSTRN_THREAD | per thread: instruction available per class, `THREAD_STALLS_n`, `WAITING_FOR_*` (unpack, pack, math, THCON, move, cfg, SFPU idle, non-zero / non-full semaphore), instructions issued, `ANY_THREAD_STALL`. QSR adds 15 backend stall reasons |
| L1 | requests and grants of eight L1 client ports of the selected mux group (unpackers, packers, TDMA bundles, NoC rings) |

## What it is for

- Which engine bounds a compute kernel: unpack, math (FPU or SFPU), pack.
- Whether math waits for source data, for Dest, or for the scoreboard.
- Which thread waits on which engine or semaphore.
- Whether L1 is contended, and on which port.
- On Quasar, which of the 15 backend stall reasons dominate.

It does **not** say whether a kernel waits on memory: RISC-V polls
(`cb_wait_front`, `cb_reserve_back`, NoC barriers) issue no Tensix
instruction and move no counter (`hardware_reference.md`, "Waits the counters
cannot see"). In one Blackhole SDPA example the unpack thread spent 38 % of the
kernel in `cb_wait_front` while the SrcA / SrcB valid waits read 0.

## Capture (metal)

Preferred, under tracy:

```bash
python -m tracy -r -m --profiler-capture-perf-counters=fpu,unpack,pack,instrn "pytest path/to/test.py -x -v"
python -m tracy -r -m --perf-counter-multipass --profiler-capture-perf-counters=all "pytest path/to/test.py -x -v"
python -m tracy -r -m --profiler-capture-perf-counters=all,l1_client=41 "pytest path/to/test.py"   # Quasar
```

- Groups: `fpu`, `pack`, `unpack`, `instrn`, `l1_0`, `l1_1`, on Blackhole also
  `l1_2` to `l1_5`, and `all`. On Quasar `all` = `fpu,pack,unpack,instrn` and
  `l1_*` is refused.
- One L1 group per pass. A request that needs more passes stops and prints a
  pass plan unless `--perf-counter-multipass` is given; then the workload is
  replayed once per pass and the logs are merged. Non-L1 groups ride along.

Without tracy, set a bitfield (`tech_reports/PerfCounters/perf-counters.md`,
"Environment Variable"):

```bash
export TT_METAL_PROFILE_PERF_COUNTERS=11            # FPU(1) | PACK(2) | L1_0(8)
export TT_METAL_PROFILE_PERF_COUNTERS=$((39 | 41 << 16))   # Quasar: FPU|PACK|UNPACK|INSTRN + l1_client 41
```

Bits: 0 FPU, 1 PACK, 2 UNPACK, 3 L1_0, 4 L1_1, 5 INSTRN, 6-9 L1_2 to L1_5
(Blackhole), 16-24 the Quasar `l1_client` selection. At most one L1 bit; more
throws (`tt_metal/llrt/rtoptions.cpp`). A non-zero mask turns the profiler on.
On Quasar any bit outside FPU, PACK, UNPACK, INSTRN fails.

How the window works: TRISC1 starts all enabled banks; BRISC waits for the
TRISCs to finish, stops every bank and reads them. The window is the whole
compute kernel. The stop is on BRISC because the math thread exits early on
unpack- or pack-only kernels. On Quasar DM0 starts, stops and reads all four
NEOs (`tech_reports/PerfCounters/perf-counters.md`, "How It Works").

## Capture (LLK)

From `tt_metal/tt-llk`:

```bash
bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --perf-counters --dump-perf-counters --run-tag eb-wc-l1g0
LLK_PERF_L1_MUX_GROUP=2 bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --perf-counters --dump-perf-counters --run-tag eb-wc-l1g2
LLK_PERF_L1_CLIENT_SEL=41 bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch quasar \
  --test perf_matmul_quasar.py --perf --perf-counters --run-tag mm-l1c41
```

- `--perf-counters` builds the WC variant (`-DPERF_COUNTERS_COMPILED`);
  `--dump-perf-counters` also writes raw counts.
- `LLK_PERF_L1_MUX_GROUP` (0-1 WH, 0-5 BH) and `LLK_PERF_L1_CLIENT_SEL`
  (Quasar) are compiled into the ELFs, so each value needs its own build. The
  readout fails if the group in L1 differs from the one requested.
- In the kernel, `START_PERF_MEASURE("INIT")` and
  `START_PERF_MEASURE("TILE_LOOP")` open a counted zone. Counters are armed
  before the zone starts and frozen after it ends, so `ref_cnt` is longer than
  the zone's wall clock.
- Window per run type: the pack thread arms; `L1_TO_L1` and `UNPACK_ISOLATE`
  freeze after the exit rendezvous, `MATH_ISOLATE` and `PACK_ISOLATE` freeze
  on the measured thread right after its zone ends
  (`performance_counters.md`, "PerfRunType").

More in [llk-harness.md](llk-harness.md).

## Outputs

- Metal: `ops_perf_results.csv` gets four columns per metric,
  `<label> Min|Median|Max|Avg (%)` or `(ratio)`, aggregated over cores
  (`tools/tracy/perf_counter_analysis.py`). Three more columns,
  `Avg FPU|SFPU|Math util on full grid (%)`, average over every core of the
  grid (idle cores count as 0); they are blank in device-only runs.
- Raw records: marker id 9090 in `profile_log_device.csv`
  (`tt_metal/hw/inc/internal/profiler/perf_counters.hpp`). Quasar rows are per
  NEO with `risc_type` `QUASAR_NEO<n>`; `l1_client` records are named
  `L1_CLIENT_<PORT>_<EVENT>`.
- LLK: metric columns `<RUN_TYPE>_<stat>(<metric key>)` in `<module>.csv`;
  raw counts in `<module>.counters.csv`. `tests/python_tests/helpers/counters.py`
  `read_counters()` returns `zone, bank, counter_name, counter_id, cycles,
  count, l1_mux`.

## How to read it

Denominators: "fpu / instrn / pack / l1 cycles" is that bank's `ref_cnt`. Key
metrics (full catalogue: `hardware_reference.md`, "Derived Metrics Reference"):

| Metric (tracy label / harness key) | Formula | Reading |
|---|---|---|
| FPU Util `fpu_utilization_pct` | FPU_COUNTER / fpu cycles | FPU busy share |
| MATH Util `compute_utilization_pct` | MATH_COUNTER / fpu cycles | FPU or SFPU busy |
| SFPU Util `sfpu_utilization_pct` | SFPU_COUNTER / fpu cycles | SFPU busy share |
| Math Pipeline Utilization `math_pipeline_util_pct` | MATH_INSTRN_STARTED / MATH_INSTRN_AVAILABLE | low: math instructions wait |
| `data_hazard_stall_pct` | 1 - MATH_NOT_D2S_STALLED / MATH_INSTRN_AVAILABLE | Dest-to-source hazard |
| `math_scoreboard_stall_pct` | 1 - MATH_NOT_SCOREBOARD_STALLED / MATH_INSTRN_AVAILABLE | needs the pack group |
| `pack_utilization_pct` | PACKER_BUSY / pack cycles | packer busy share |
| Compute-to-Unpack Ratio `compute_to_unpack_ratio` | MATH_COUNTER / (UNPACK0 + UNPACK1 busy, thread 0) | above 1 compute-bound, below 1 unpack-bound |
| Math-to-Pack Handoff Efficiency `math_to_pack_handoff_ratio` | MATH_NOT_SCOREBOARD_STALLED / PACKER_BUSY | above 1: packer is the handoff bottleneck |
| `unpack/math/pack_thread_stall_pct` | THREAD_STALLS_{0,1,2} / instrn cycles | stall share per thread |
| `math_wait_srca_pct`, `math_wait_srcb_pct` | WAITING_FOR_SRCA/SRCB_VALID / instrn cycles | math waits for unpack |
| `stall_overlap_t{n}_ratio` | sum of nine WAITING_FOR_* / instrn cycles | above 1: overlapping waits |
| `thread{n}_ipc_pct` | THREAD_INSTRUCTIONS_n / instrn cycles | single issue, at most 100 % |
| `l1_contention_index_pct` | mean(1 - grant / request) over five primary ports | L1 arbitration loss |
| `unpacker_l1_eff_ratio` | L1 unpacker 0 grant / UNPACK0 busy | above 1: ample L1 bandwidth |
| `noc_vs_compute_balance_pct` | NoC ring 0 traffic / (ring 0 + FPU_COUNTER) | above 50 % NoC-bound |

- `*_pct` is a fraction of a total, bounded 0-100. `*_ratio` crosses domains or
  sums overlapping events; it can exceed 1 and the excess is the signal.
- Quasar stall reasons have rate rows (reason / instrn cycles) and share rows
  (reason / sum of captured reasons; needs at least two captured).
- `L1_*_NOC_RING*_INCOMING` counts requests other cores make to this L1. The
  data of a DRAM read this core issued returns on the OUTGOING interface, so
  INCOMING stays 0 when each core reads its own data.
- The older labels `Unpacker0 Write Efficiency (%)`, `Unpacker1 Write
  Efficiency (%)` and `Unpacker Write Efficiency (%)` are gone from the
  catalogue: the two older report paths divided different counters. Each old
  column is the product of `Unpacker-to-Math Data Flow (srcA)` / `(srcB)` and
  the SrcA / SrcB Write Actual Efficiency, the third their mean
  (`hardware_reference.md`, older label table).

## What you can do with it

- Compute-to-Unpack Ratio below 1 with high unpacker busy: the kernel is
  unpack-bound, so unpack is where cycles can be won. Above 1: math is the
  limit.
- Math-to-Pack Handoff Efficiency above 1: the packer is the handoff bottleneck.
- Low Math Pipeline Utilization: split the cause into data hazard, scoreboard and
  SrcA / SrcB valid waits, then fix that wait.
- High SrcA / SrcB overwrite-blocked rate on Blackhole: unpacker-to-source
  register stalls.
- High L1 backpressure on one port: L1 contention; check read / write balance
  and NoC vs compute balance to see whether NoC traffic competes with compute.
- Stall metrics near 0 but long wall time: the wait is on a RISC-V; time it
  with a profiler zone or the RISC-V PMC ([riscv-pmc.md](riscv-pmc.md)).
- In an LLK change, name the counters that should move before measuring
  (`tt_metal/tt-llk/.claude/review-knowledge/performance-audit.md`).

## Pitfalls

- Some live counters read 0 on every swept op (for example the TRISC1 unpack
  path, `MOVE` class, `WAITING_FOR_SRCA/SRCB_CLEAR` on BH). Metrics on them read
  0, not N/A (`hardware_reference.md`, "Counter Set").
- A metric whose counters are missing on the arch or not captured is blank.
- One L1 mux group per run. The mux is set before arming; the freeze cannot
  re-aim it.
- Multipass merges separate runs. Some cross-group metrics are clamped for
  that reason; the workload must be deterministic.
- The WC build is a different program: code moves and timing shifts. Take
  time from NC.
- `TT_METAL_PROFILE_NOC_COUNTERS` writes markers while the Tensix window is
  open and can move the L1 counts; capture them separately
  (`tt_metal/llrt/rtoptions.cpp`).
- Profiler buffer: 24 bytes per counter per core per op. Five groups (101
  records) hold about 19 ops per run, three groups plus instrn about 25; beyond
  that the report fails with an op count mismatch. Raise `--op-support-count`.
- Blackhole stall count bits are not reachable; derive stall = req - grant.
- `DBG_FEATURE_DISABLE` (randomised L1 arbitration) leaks between tests; the
  harness scrubs it.

## Arch support

| | Wormhole | Blackhole | Quasar |
|---|---|---|---|
| INSTRN_THREAD | 59 entries, 3 threads | 59, 3 threads | 51, 4 threads |
| FPU / UNPACK | 3 / 18 | 3 / 18 | 3 / 18 per NEO |
| PACK | 14 (4 engines) | 5 (1 engine) | 5 |
| L1 | 2 mux groups | 6 mux groups | none; one `l1_client` selection |
| Reader (metal) | BRISC | BRISC | DM0, per NEO |

Source: `hardware_reference.md`, "Architecture Summary".
