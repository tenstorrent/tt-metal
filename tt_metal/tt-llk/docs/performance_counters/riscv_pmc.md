# RISC-V performance counters

Reference for the performance monitor inside the RISC-V cores of a Tensix tile and for `TT_METAL_PROFILE_RISCV_PMC`, the tt-metal runtime option that captures it in the device profiler. [hardware_reference.md](hardware_reference.md) covers the Tensix MMIO counters, this file the monitor that sits inside the cores themselves. Section 9 compares the two.

## 1. Support matrix

| Architecture | Core | Counters present | Captured by `TT_METAL_PROFILE_RISCV_PMC` | Window the deltas cover |
|---|---|---|---|---|
| Blackhole | BRISC, NCRISC, TRISC0, TRISC1, TRISC2 | yes: `mcycle`, `minstret`, `mhpmcounter3/4` | yes | `kernel_main()` / `run_kernel()` |
| Blackhole | active ethernet tile ERISC0 | yes: the same CSRs respond as on the baby cores (measured) | yes | `kernel_main()` |
| Blackhole | idle ethernet tile ERISC0 | yes: the same CSRs respond as on the baby cores (measured) | yes, see below | `kernel_main()` |
| Quasar | TRISC0..3 of each Neo | yes: same CSR set, two extra events (section 6) | yes | `run_kernel()` |
| Quasar | DM2..DM7 (the DMs that run a kernel) | yes: `mcycle`, `minstret`, `mhpmcounter3..6` (section 7) | yes | `kernel_main()` |
| Quasar | DM0 | yes, as above | yes | the launch: TRISC release to the end of the dataflow-buffer drain. DM0 runs no kernel |
| Quasar | DM1 | yes, as above | no | none |
| Wormhole | all RISC-V cores | no: the cores implement no performance counter CSRs | no | none |
| Blackhole | subordinate ERISC1 of an ethernet tile | same core design | no, see below | none |
| Blackhole | DRAM tile RISC (DRISC) | same core design | no, see below | none |

Every window is entered after the CRT init and the go message, so rows of different cores are comparable except DM0, whose rows carry `window` = `launch` on the host.

The Blackhole baby-core CSR list in the public ISA documentation
([BlackholeA0/TensixTile/BabyRISCV/CSRs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/TensixTile/BabyRISCV/CSRs.md))
contains `mcycle`, `minstret`, `mhpmcounter3/4`, `mhpmevent3/4` and `mcountinhibit` at the addresses used here. Quasar TRISCs use the same core design with the same CSR addresses. The Quasar data-movement cores are 64-bit cores with the standard counter CSRs. Both Quasar families run in machine mode.

Wormhole RISC-V cores have no `mcycle`, `minstret` or `mhpm*` CSRs, so the option fails the JIT build on Wormhole instead of producing empty data.

The ISA page of the Blackhole ethernet baby cores lists no CSRs ([tt-isa-documentation#92](https://github.com/tenstorrent/tt-isa-documentation/issues/92)), so the ethernet counters rest on a measurement against the kernel wall-clock zone. The device profiler reads the idle ethernet cores with the option set, or with `TT_METAL_DEVICE_PROFILER_IDLE_ETH=1` alone, and their `ERISC-IDLE-FW` and kernel zones then appear in the device log. A card without cabling has all its ethernet tiles idle. The counts cover everything the core runs during the kernel, including base-firmware work when an active ethernet kernel hands the core to it. Two cores have the counters and are not captured: the subordinate ERISC1 needs a Tracy `ERISC1` lane ([#67735](https://github.com/tenstorrent/tt-metal/issues/67735)), and the DRAM tile RISC needs device profiler support for DRISC ([#67736](https://github.com/tenstorrent/tt-metal/issues/67736)).

## 2. Where the definitions live

The headers are in tt-llk next to the Tensix counter headers (`tools/include/perf_counters/riscv_pmc_*.h`, namespace `llk::perf::riscv`) and the host side is `tools/python/tt_llk_perf/`. [The perf_counters README](../../tools/include/perf_counters/README.md) says how a record names its events and how to add one. The metal side is `tt_metal/hw/inc/internal/profiler/riscv_pmc.hpp`: marker ids, payload layout and emission.

There are two consumers, the metal profiler and the LLK perf harness; both run the capture steps of `riscv_pmc_hw.h`: `arm(event3, event4)` selects and zeroes, `reference()` takes the `mcycle` and `minstret` a window starts from and `sample(...)` reads the window (`arm_upper` and `sample_upper` for counters 5 and 6).

The second consumer is the LLK perf harness (`tests/helpers/include/counters.h`), described in [The LLK perf harness](#the-llk-perf-harness) below. Both call `arm`, `reference` and `sample`, so the capture sequence exists once.

### The LLK perf harness

The LLK perf harness captures the monitor of each TRISC per zone with `--perf-riscv-pmc=EV3[,EV4]` (Blackhole and Quasar; on Wormhole the option is refused with a message, and the device header has an `#error` for it). It uses the same tables, so an event is named as in section 6, `--perf-riscv-pmc=BP_PC_STALL_ANY,0xA0000000`, or `+` joins names that one counter ORs. Each TRISC opens a window when it leaves a zone's entry rendezvous (`arm`, `reference`) and closes it before the exit rendezvous (`sample`), and stores the `mcycle` and `minstret` deltas and the two counters in its own block of the zone in L1 once the zone's Tensix counters are frozen, so the capture adds no L1 data access to them; the select it armed is stored with the counts. In an isolate run type only the measured thread is captured. The host decodes the names with `tt_llk_perf.riscv_pmc` and writes `cycles`, `instructions` and one column per event for each of `RISCV_UNPACK`, `RISCV_MATH`, `RISCV_PACK` (and `RISCV_SFPU` on Quasar) into the counters CSV. The cores the harness runs are the TRISCs: BRISC runs no zone and is not captured, and the Quasar harness starts no data-movement core, so the four-counter data-movement variant is metal only. Details and the L1 layout: [performance_counters.md](performance_counters.md#other-counter-families).

## 3. Using it in tt-metal

```bash
export TT_METAL_PROFILE_RISCV_PMC=0x10110111,0xA0000000   # mhpmevent3, mhpmevent4
```

Under `python -m tracy` pass `--profiler-capture-riscv-pmc=EV3[,EV4]` instead, and `--profiler-capture-riscv-pmc-dm` for the Quasar data-movement cores. They take the same selects, and tracy ignores the variables with a warning when the option is not given.

One or two selects, hex or decimal, comma separated. `mhpmevent4` defaults to 0. The selects use the nibble layout of section 5 and apply to every core except the Quasar data-movement cores, which take their own one to four selects in `TT_METAL_PROFILE_RISCV_PMC_DM` (section 7). Without it their counters stay idle and only `mcycle` and `minstret` are captured. `TT_METAL_PROFILE_RISCV_PMC_DM` alone does nothing and logs a warning. Setting the option forces the device profiler on. The selects are compile-time constants of the kernel and firmware builds and are part of the build key (the DM selects only on Quasar), so changing them rebuilds. Both selects zero is rejected, as are trace-only and streaming profiling.

Each core emits three `TS_DATA` markers per launch (five on a Quasar data-movement core with counter 5 or 6 armed), payload in the `data` column of `profile_log_device.csv`: the counter deltas, the `mcycle` and `minstret` deltas and the selects. `tools/python/tt_llk_perf/riscv_pmc.py` has the layout. The selects are re-emitted every launch so each capture says which events it counted. A core that runs no kernel in a launch publishes nothing for it, and dispatch kernels are not captured.

The room for the markers is held back from the kernel's own zones, and `TT_METAL_PROFILER_ACCUMULATE` flushes early enough to leave it, so only a buffer that was already full before the launch drops them. The Tensix counter multi-pass flow keeps the markers from pass 0 only, which is correct because the selects do not change between passes.

Only one event pair is captured per run (two pairs on a Quasar data-movement core), so a sweep over several pairs needs one run per pair. Without the option the hooks compile to nothing.

The monitor is read twice per launch: `begin()` writes four CSRs and reads two, `end()` reads four, which is about 10 serializing CSR accesses per launch (16 on a data-movement core with counter 5 or 6 armed). Each one waits for the previous instruction to retire unless `cfg0.DisCsrSync` is set, see [cfg0](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/TensixTile/BabyRISCV/CSRs.md#cfg0).

## 4. CSR map

| Address | CSR | Notes |
|---|---|---|
| `0xB00` / `0xB80` | `mcycle` / `mcycleh` | Free-running, writable, not gated by `mcountinhibit`. `0xC00` is a read/write alias. |
| `0xB02` / `0xB82` | `minstret` / `minstreth` | Instructions retired. Not gated by `mcountinhibit`. `0xC02` is an alias. |
| `0xB03` / `0xB83` | `mhpmcounter3` / `3h` | Programmable counter. |
| `0xB04` / `0xB84` | `mhpmcounter4` / `4h` | Programmable counter. |
| `0xB05`, `0xB06` | `mhpmcounter5`, `mhpmcounter6` | Programmable counters of the Quasar data-movement cores only. |
| `0x323`, `0x324` | `mhpmevent3`, `mhpmevent4` | Event selects, section 5. |
| `0x325`, `0x326` | `mhpmevent5`, `mhpmevent6` | Event selects of the Quasar data-movement cores only, section 7. |
| `0x320` | `mcountinhibit` | Not written by tt-metal. |
| `0x7C0` | `cfg0` (custom) | Counter wrap and clear-on-read bits, see [cfg0](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/TensixTile/BabyRISCV/CSRs.md#cfg0). The capture reads deltas and never writes it. |

## 5. Programming model

**Not in the public ISA.** The public ISA lists `mhpmevent3/4` with no notes. Everything about the event select in this document is a gap there: the layout below, the meaning of the individual events in `riscv_pmc_blackhole.h`, and the Quasar data-movement encoding of section 7. The tables describe each event by its observable behaviour.
The gaps are reported in [tt-isa-documentation#92](https://github.com/tenstorrent/tt-isa-documentation/issues/92).

An `mhpmevent` value on the baby cores and Quasar TRISCs is eight 4-bit nibbles, one per pipeline stage group. Each nibble selects one event index of that group.

| `mhpmevent` bits | Group |
|---|---|
| `[3:0]` | BP: branch prediction |
| `[7:4]` | IF: instruction fetch |
| `[11:8]` | DE: decode stalls, hazards, memory dispatch |
| `[15:12]` | DE1: decode instruction mix |
| `[19:16]` | EX: retire and mispredict |
| `[23:20]` | LS: load/store |
| `[27:24]` | TTCSR: Tensix status CSRs held high |
| `[31:28]` | MEM: local memory, L1, instruction cache port |

Index 0 of every group is unused, and a zero nibble selects nothing. The selected events are combined with OR before the increment, so a counter advances by at most 1 per cycle and cannot tell which of several selected events fired.

Examples: `0x10110111` selects stall-any in BP, IF, DE, EX, LS and MEM, a union of every stall. `0xA0000000` is MEM index 10, `MEM_INS_BUF_WRITE`, one Tensix instruction pushed. `0x0000D000` is DE1 index 13, `DE1_VALID_TT_INSTR`. `0x00030000` is EX index 3, all mispredicts. `0xE0000000` and `0xF0000000` are the instruction cache access and hit events.

## 6. Events

`riscv_pmc_blackhole.h` lists every event of the baby cores with its select and a one-line meaning. Quasar TRISCs have the same events plus the two in `trisc_extra_events` of `riscv_pmc_quasar.h` (IF 7 and 8). The select of an event is its group index shifted into the group's nibble.

## 7. Quasar data-movement cores

The DM cores use the standard 64-bit counters at the same CSR addresses as above, four programmable counters instead of two. Counters 3 and 4 use markers 9092 and 9094 like every other core. Counters 5 and 6 use markers 9095 and 9096, emitted only when select 5 or 6 is non-zero. The select encoding is not in the public ISA and differs from the baby cores:

- `mhpmevent` is `(event mask << 8) | event set`. The counter advances when any masked event of the set fires. Set them with `TT_METAL_PROFILE_RISCV_PMC_DM=<mhpmevent3>[,<mhpmevent4>[,<mhpmevent5>[,<mhpmevent6>]]]`. A missing select leaves its counter idle.
- `mcycle` does not count while the core waits in WFI.
- The HPM counters are 40 bits and are not reset, so the capture zeroes them at the start of each launch.
- A counter increments one cycle after its event.

The select of one event is `((1 << bit) << 8) | set`. OR the masks of events of the same set. `dm_events` in `riscv_pmc_quasar.h` lists the events of sets 0 (commits by class), 1 (pipeline interlocks and flushes) and 2 (cache misses and releases). Examples: `0x201` counts long-latency stalls, `0x801` instruction cache blocked cycles, `0x1001` data cache blocked cycles, `0x202` data cache misses. Four counters read two event sets at once, for example `0x201,0x801,0x202,0x402`.

## 8. Semantics and traps

- **Increment is an OR.** Several selected events count at most 1 per cycle.
- **Deltas are 32 bits.** The capture keeps the low words of the 64-bit counters, so a delta is modulo 2^32 and `mcycle` wraps after about 3 s at 1.35 GHz. The host decoder compares each launch with its enclosing kernel zone and, past 2^32 ticks, sets `wrapped`, which turns the counts and metrics of that row into None. Long-lived kernels such as fabric routers on active ethernet hit this.
- **Clear-on-read is per half-word** and a 64-bit read cannot be atomic, so the capture takes deltas of the low words instead.
- **Events are sampled one cycle late and only while armed.** Ignore the first cycle after arming.
- **Counter control bits** (`mcountinhibit` bits 3 and 4, the reset value of `mcountinhibit`, the counter overflow bit, CSRs that read zero when unimplemented, counters 5 and 6 reading zero on the baby cores) are not documented in the public ISA either. The capture relies on the behaviour listed in section 11 and never writes `mcountinhibit`.
- **Clock gating.** A TRISC's `mcycle` can freeze while the core is gated, see the idle-core entry of [ClockGating.md](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/TensixTile/ClockGating.md), which applies only when the matching `RISCV_DEBUG_REG_CG_CTRL_EN` bits are set. A gated core shows fewer cycles than wall time.

## 9. Not the same thing as the Tensix perf counters

| | RISC-V PMC (this document) | Tensix perf counters |
|---|---|---|
| Access | CSR instruction from the core itself | MMIO debug registers |
| Scope | per core, private | shared Tensix resource, banked by unit |
| Observes | fetch, decode, execute, load/store, instruction cache, L1 port of one core | FPU, packers, unpackers, instruction path, L1 |
| Option | `TT_METAL_PROFILE_RISCV_PMC` | `TT_METAL_PROFILE_PERF_COUNTERS` |

Both can be on in one run. Rows join on core coordinates.

## 10. Reading the markers on the host

```python
from tt_llk_perf import riscv_pmc

launch = riscv_pmc.unpack_launch(counts_9092, cycles_9093, events_9094)
kind = riscv_pmc.core_kind("blackhole", "TRISC_1")        # "baby"
riscv_pmc.decode_launch("blackhole", kind, launch)         # event names, mcycle, minstret, derived metrics
```

`unpack_launch` takes the two upper payloads as optional fourth and fifth arguments and `decode_launch` then also names `event5` and `event6` on data-movement cores. `riscv_metrics.compute_riscv_metrics(cycles, instret, counts)` gives `riscv_ipc_ratio`, `riscv_stall_pct`, `riscv_mem_stall_per_tti_push_ratio` and, per armed event, `riscv_<event>_pct` (per cycle) and `riscv_<event>_per_instr_ratio`. Absent inputs read `None`. `riscv_stall_pct` needs the stall union of section 5 armed on one counter. `perf_counter_analysis.decode_riscv_pmc_markers(rows, arch)` pairs the marker streams of every core on every device and returns a dataframe with the `window` and `wrapped` columns. It takes marker rows from a device log with the `PCIe slot` column as `device_id`, optionally with the `zone_name` and `type` columns for the wrap check.

`tools/tracy/process_ops_logs.py` runs it through `perf_counter_analysis.write_riscv_pmc_report` and writes `riscv_pmc_report.csv` next to the ops report, only when the device log holds RISC-V monitor markers. Each row is one launch of one core, with the columns `device`, `run host id`, `core x`, `core y`, `RISC`, `window`, `wrapped`, `mcycle`, `minstret`, `event3`, `event4` (plus `event5` and `event6` on data-movement cores), the matching `count3` to `count6`, and one column per metric named `RISC-V <metric> (%)` or `RISC-V <metric> (ratio)`. A wrapped launch reads empty counts and metrics.

### Interpreting the counts

- Tensix back-pressure shows as a store stall (`MEM_STALL_ANY`, `LS_STALL_STORE_BUF_FULL`, `LS_STALL_ANY`), not as a decode or execute stall.
- Circular buffer and semaphore waits retire instructions (about 0.3 to 0.4 IPC on BRISC and NCRISC) and no event marks them, so whether a core is waiting cannot be read off these counters directly.
- `DE_STALL_SYNC` is a load-queue drain, not a wait on the Tensix, despite its name.
- Normalize per Tensix instruction pushed and compare across configurations, not across cores.
- A `fence` (`llk::perf::riscv::drain`) retires the loads and stores in flight before each edge of the window, so `EX_INST_RET` and the `minstret` delta over a window agree on nearly every capture. Without it they differed by one count that followed the surrounding code. The first launch of a run, which starts with cold instruction fetch, can still differ by one on a core, and the public ISA does not describe either effect.

| Question | Selects (`PMC`, or `PMC_DM` on Quasar DMs) | Metric | Caveat |
|---|---|---|---|
| Is a TRISC held back by the Tensix? | `0x10000000,0xA0000000` | `riscv_mem_stall_per_tti_push_ratio` | a ratio per push, compare between runs of one TRISC |
| How busy is a core overall? | `0x10110111` | `riscv_stall_pct`, `riscv_ipc_ratio` | the union cannot say which stall |
| What do branches cost? | `0x00030000` | `riscv_ex_mispred_any_per_instr_ratio` | mispredict count only, not their cycles |
| Does the instruction cache fit the kernel? | `0xE0000000,0xF0000000` | hits over accesses from the two counts | accesses and hits arm in one MEM nibble each, so use both counters |
| Where does a Quasar DM wait? | `0x201,0x801,0x202,0x402` | `riscv_dm_*_pct` | one launch per event set pair |

Worth arming: `MEM_INS_BUF_WRITE` and `MEM_STALL_ANY` on TRISCs, the stall union on BRISC and NCRISC, the instruction cache pair when a kernel is large, and the DM sets 1 and 2 on Quasar data-movement cores.

## 11. Known limitations

- Quasar capture on silicon is not covered. The validation evidence is in the pull request description.
- ERISC1 capture needs an `ERISC1` lane in the tracy submodule ([#67735](https://github.com/tenstorrent/tt-metal/issues/67735)). DRISC capture needs a DRISC device profiler first ([#67736](https://github.com/tenstorrent/tt-metal/issues/67736)).
- The capture relies on counters 5 and 6 reading zero on the baby cores and on `mcountinhibit` leaving the counters running at reset, neither of which the public ISA states.
- The MEM L1 read request and local cache hit events do not follow the core's own L1 reads while the L0 data cache is disabled, which is the firmware default.
