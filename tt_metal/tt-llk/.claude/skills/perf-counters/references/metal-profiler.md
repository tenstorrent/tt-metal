# Metal level: device profiler, tracy, ops report

Sources on main: `docs/source/tt-metalium/tools/device_program_profiler.rst`,
`docs/source/tt-metalium/tools/tracy_profiler.rst`,
`docs/source/ttnn/ttnn/profiling_ttnn_operations.rst`,
`tech_reports/PerfCounters/perf-counters.md`, `tools/tracy/__main__.py`,
`tools/tracy/process_ops_logs.py`, `tools/tracy/perf_counter_analysis.py`,
`tt_metal/llrt/rtoptions.cpp`, `tt_metal/hw/inc/api/debug/kernel_profiler.hpp`.

## What it is

- **Device profiler**: a scope-based timer for kernels. Each RISC-V core
  writes begin and end markers (cycle timestamps) into an L1 buffer; the host
  reads them out to a CSV and to Tracy. Default zones per core are the firmware
  loop (for example `BRISC-FW`) and the kernel main (`BRISC-KERNEL`).
- **Tracy**: host-side zones plus the viewer. Device data is pushed to the
  Tracy GUI when a client is connected.
- **`python -m tracy`** (`tools/tracy`): a wrapper that sets the environment,
  runs your command and post-processes the logs into the ops report.
- The device side counter families (Tensix, RISC-V PMC, NoC, router) ride on the
  profiler machinery as `TS_DATA` markers, each turned on by its own option.
  DRAM and Ethernet counters are host reads written to their own CSVs
  (`dram_traffic.csv`, `eth_traffic.csv`).

## What it is for

- How long an op, a kernel or a zone took, per core and per RISC-V core.
- Which op in a model is slow, with its shapes, memory config and core count.
- Where time goes inside a kernel (custom zones).
- Why an op is slow in hardware terms (counter columns).

## Capture (metal)

The default build has the profiler and Tracy on (`./build_metal.sh`). Without
a Tracy-enabled build `TT_METAL_DEVICE_PROFILER` fails.

```bash
# any app: device zones only
TT_METAL_DEVICE_PROFILER=1 ./build/<your_app>

# a ttnn test or model: ops report
python -m tracy -r -m "pytest path/to/test.py::test_name"
# older wrapper, to be phased out in favour of tracy -r
./tools/tracy/profile_this.py -n <short_name> -c "pytest path/to/test.py::test_name"
```

- `-r` writes the ops report, `-m` runs a module. `profile_this.py` makes a
  timestamped `ops_perf_results_<date>.csv`; `-o` sets the folder, `-n` the
  name suffix.
- Tensix counter groups (`--profiler-capture-perf-counters`,
  `--perf-counter-multipass`): [tensix.md](tensix.md). NoC event trace
  (`--collect-noc-traces`): [noc.md](noc.md). RISC-V PMC, NoC interface and
  router counters (`--profiler-capture-riscv-pmc`, `-riscv-pmc-dm`,
  `-noc-counters`, `-router-counters`): tracy ignores their variables below.

Counter options without tracy (`rtoptions.cpp`):

| Variable | Family | Reference |
|---|---|---|
| `TT_METAL_PROFILE_PERF_COUNTERS=<bits>` | Tensix banks | [tensix.md](tensix.md) |
| `TT_METAL_PROFILE_RISCV_PMC=EV3[,EV4]`, `_RISCV_PMC_DM` | RISC-V PMC | [riscv-pmc.md](riscv-pmc.md) |
| `TT_METAL_PROFILE_NOC_COUNTERS=<mask>` | NoC NIU | [noc.md](noc.md) |
| `TT_METAL_PROFILE_ROUTER_COUNTERS=<mask>` | NoC router | [router.md](router.md) |
| `TT_METAL_PROFILE_DRAM_COUNTERS=1\|raw` | DRAM tiles, slow dispatch | [dram.md](dram.md) |
| `TT_METAL_PROFILE_ETH_COUNTERS=1\|raw` | Ethernet links | [ethernet.md](ethernet.md) |
| `TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1` | NoC event trace | [noc.md](noc.md) |

Other profiler switches (`tools/tracy/__main__.py`, `rtoptions.cpp`):
`--profile-dispatch-cores` (`TT_METAL_DEVICE_PROFILER_DISPATCH`),
`--op-support-count` (`TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT`),
`--dump-device-data-mid-run`, `--enable-sum-profiling`,
`--enable-accumulate-profiling` (cannot be used with `-r`),
`--no-runtime-analysis`, `--device-trace-profiler`,
`--device-memory-profiler`, `--sync-host-device`. Output folder:
`TT_METAL_PROFILER_DIR`.

Streaming profiler: `TT_METAL_STREAMING_PROFILER=1` (with `_TRACY`,
`_SYNC_EVENTS`, `_DRAM_MB`, `_FIFO_MB` and others).

### One op inside a model

1. Put signposts around it:
   `from tracy import signpost; signpost(header="before_op")` ...
   `signpost(header="after_op")`. Each becomes a row with `OP TYPE` = `signpost`.
2. Run it at least twice in the same process and read the second run (warm
   program cache).
3. Filter the report on `OP CODE` or between the two signposts.
4. Above 1000 ops per device, call `ttnn.ReadDeviceProfiler(device)` from time
   to time (C++: `ReadMeshDeviceProfilerResults(*mesh_device)`).

## Capture (LLK)

Kernel zones (`kernel_profiler.hpp`; include `<api/debug/kernel_profiler.hpp>`):

```cpp
{
    DeviceZoneScopedN("my-loop");
    // code to time
}
```

Also `DeviceZoneScopedNIf(name, active)` (compile-time gate),
`DeviceTimestampedData(name, data)`, `DeviceRecordEvent(id)`,
`DeviceZoneScopedSumN1/N2`, `DeviceValidateProfiler`. They compile to nothing
when the profiler is off.

The LLK harness has its own zones and counter capture: [llk-harness.md](llk-harness.md).

## Outputs

- `generated/profiler/.logs/profile_log_device.csv` (`$TT_METAL_PROFILER_DIR/.logs/` if set):
  first line `ARCH: <arch>, CHIP_FREQ[MHz]: <n>, Max Compute Cores: <n>`; columns
  PCIe slot, core_x, core_y, RISC processor type, timer_id, time[cycles since reset],
  data, run host ID, trace id, trace id counter, zone name, type, source line,
  source file, meta data.
- Counter marker ids in that file: 9090 Tensix banks, 9092-9096 RISC-V PMC,
  9100 and up NoC NIU, 9120 router header.
- `generated/profiler/reports/<date>/ops_perf_results_<date>.csv`, one row per op:
  - `DEVICE FW DURATION [ns]`, `DEVICE KERNEL DURATION [ns]`,
    `DEVICE KERNEL FIRST TO LAST START [ns]`, per-RISC kernel durations.
  - `DEVICE COMPUTE CB WAIT FRONT [ns]` (average total `cb_wait_front` time on
    TRISC0) and `DEVICE COMPUTE CB RESERVE BACK [ns]` (TRISC2).
  - `PM IDEAL [ns]`, `PM COMPUTE [ns]`, `PM BANDWIDTH [ns]`, `PM REQ I BW`,
    `PM REQ O BW`, `PM FPU UTIL (%)` (column list in
    `tools/tracy/process_ops_logs.py`; the rst does not describe them).
  - tt-npe utilisation columns: [noc.md](noc.md).
  - Host: `HOST DURATION [ns]`; op metadata: `OP CODE`, `OP TYPE`,
    `CORE COUNT`, `MATH FIDELITY`, tensor shapes and memory.
  - Tensix counter metrics: [tensix.md](tensix.md), "Outputs".
- Viewers: the Tracy GUI for timelines; TT-NN Visualizer for the report
  (Performance tab, NPE tab with `--collect-noc-traces`).

## How to read it

- Times in `profile_log_device.csv` are cycles; divide by `CHIP_FREQ` for time.
- Compare `DEVICE KERNEL DURATION` with `PM IDEAL`; the `UTIL` columns say
  which resource is under-used.
- A large `CB WAIT FRONT` means compute waited for input; a large
  `CB RESERVE BACK` means it waited for output space (from the column
  definitions).

## What you can do with it

- Pick the dominant op, then turn on counters to classify it as compute,
  unpack, pack, L1, NoC or DRAM bound ([interpreting.md](interpreting.md)).
- For NoC or DRAM bound ops add `--collect-noc-traces` and read tt-npe columns.
- Wrap suspect kernel regions in `DeviceZoneScopedN`.

## Pitfalls

- 125 scopes per core fit in the L1 buffer. Above 1000 ops without a read,
  data is dropped with a warning; dispatch cores fill first. Counter records
  use the program support count budget.
- Many zones distort the timing they measure.
- Clocks: RISC-V cores of one core are in sync, cores of one chip have minor
  skew, devices are not in sync.
- The first run of an op includes host compile and cache cost.

## Arch support

The profiler, tracy, watcher, DPRINT and tt-triage code paths cover Wormhole,
Blackhole and Quasar. Counter families differ per arch; see each family
reference.
