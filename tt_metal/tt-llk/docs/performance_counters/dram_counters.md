# DRAM tile traffic counters

Reference for the counters that sit in a DRAM channel tile and for `TT_METAL_PROFILE_DRAM_COUNTERS`, the tt-metal runtime option that turns them into a measured DRAM traffic number per slow-dispatch program. The Tensix counters ([hardware_reference.md](hardware_reference.md)) and the RISC-V monitor ([riscv_pmc.md](riscv_pmc.md)) live in worker cores; these belong to the DRAM tile, so a core cannot read them with a CSR or an MMIO load, the host reads them over PCIe.

## 1. Support matrix

| Architecture | NIU slave counters | Captured |
|---|---|---|
| Blackhole | yes, one data word is 64 B | yes |
| Wormhole | yes, one data word is 32 B | yes |
| Quasar | how a host reaches a DRAM tile is not known | no, the option logs a warning |

On Blackhole the memory controller behind the tiles of a channel has its own activity monitor. `TT_METAL_PROFILE_DRAM_CONTROLLER` captures it per program next to the tile counters, see section 6.

## 2. The counters

The counters of a DRAM tile are the slave side NoC interface counters of [noc_counters.md](noc_counters.md): data words and requests the tile served, per NoC, free running 32-bit registers read as wrapping deltas. They count NoC traffic into and out of the tile, not what the memory controller does behind it, so bytes are exact for aligned transfers and an upper bound otherwise. The ISA counter pages ([Blackhole](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Counters.md), [Wormhole](https://github.com/tenstorrent/tt-isa-documentation/blob/main/WormholeB0/NoC/Counters.md)) give the register width and what a data word is. A bank is reachable through several tiles, so the totals over all tiles, or over the tiles of a channel, are the robust number; the per-tile split follows the NoC endpoint each core used.

A counter moves at most one word per AI clock, so it can wrap after 2^32 / AICLK, about 3.2 s at 1.35 GHz. The delta is taken modulo 2^32, which is right for one wrap. A window that can have wrapped twice or more carries `words_may_have_wrapped` and its words are a lower bound; windows that end only when the host next waits, or when the device closes, can be that long.

The runtime reads three of them on every tile and NoC: `SLV_RD_DATA_WORD_SENT` and the two write data word counters. The headers are in `tools/include/perf_counters/dram_counters_*.h` (namespace `llk::perf::dram`): `Layout` says where the host reads the registers of a tile on each architecture (`niu_address(arch, noc, tile_noc0_y, reg)`), and `dram_counters_types.h` holds the file names and flag bits of the capture. The READMEs there list the rest.

The LLK perf harness is not a consumer of this family: the DRAM tile counters are read by the host, and the harness issues no DRAM traffic, so there is nothing for it to capture.

## 3. Capture

`TT_METAL_PROFILE_DRAM_COUNTERS=1` makes the runtime read the counters of every DRAM tile before a program is launched and after it is done, and write the differences. `raw` does the same without the idle calibration. The option does not need the device profiler, nothing is compiled into firmware, and with the option unset no code of the feature runs.

The window opens in the slow-dispatch launch, after the host writes are fenced and right before the go signal, and closes where the host observes the program's cores idle: a blocking enqueue, `Finish`, or the wait before a later program on the same cores. Before the end snapshot the write counters are re-read until two consecutive readings agree (at most 8), so posted writes still in flight when the cores report done are counted.

Two corrections:

- **Own reads.** A host read of a DRAM tile register counts as one read word on one NoC of that tile. The runtime counts the reads it issues to each tile and subtracts them from that tile's read counter on the NoCs where reads count (measured per tile at start-up); `self_words` holds what was removed.
- **Other agents.** On an idle card the read counters still move, driven by agents other than the runtime. With the option value `1` the runtime fits `per_pair + per_second * seconds` per register from back-to-back and 20 ms snapshot pairs before the first program and writes it to `dram_idle.csv`; the decoder subtracts it and clamps at zero. The rate is a mean, so short programs on a busy card have the largest relative error.

Limits:

- The option is a slow dispatch tool. Fast dispatch runs programs asynchronously, so a host snapshot cannot be attributed to one; the option logs a warning there.
- Anything else that touches DRAM in the window is counted: another host thread, other processes, a second program in flight on the device (`overlapped`) or a service workload (`service_active`). Measure on an otherwise quiet device.
- With the device profiler on (`TT_METAL_DEVICE_PROFILER`, which the RISC-V and NoC options turn on), the profiler's own posted writes of every RISC's marker buffer to its DRAM buffer land in the window, so the write words include them. Rows of such launches carry `device_profiler`. The pushes grow with the markers per RISC, the RISCs and the cores, and are not removed.
- With a non-blocking enqueue the window ends when the host next waits; enqueue blocking, or call `Finish` right after the program, for the tightest window.
- A snapshot is one PCIe read per counter (tiles x NoCs x 3), and devices are captured independently. A mesh workload opens the window of every local chip, including a chip's one-time calibration, before the first go signal, and closes them after the last chip is idle.
- A DRISC kernel's DMA transfers between its own L1 and its own channel do not pass through the NoC interface of the tile and are not counted. Only traffic that arrives over the NoC is.

## 4. Output

The files go to the profiler log directory (`TT_METAL_PROFILER_DIR` or `generated/profiler/.logs`), recreated by the first program of a process.

`dram_traffic.csv`, one row per launch, DRAM tile, NoC and counter with a nonzero corrected delta (`NONE` row when nothing moved):

| Column | Meaning |
|---|---|
| `device_id`, `program_id` | chip and the program runtime id, the id the device profiler logs as the op identifier |
| `launch_seq` | launch number, unique in the process |
| `flags` | bit 0 `overlapped`: another program was in flight; bit 1 `unsettled`: write counters were still moving after 8 reads; bit 2 `interval_wrapped` (controller rows); bit 6 `controller_preempted` (controller rows); bit 3 `not_finished`: nobody waited for the program, closed when the device closed; bit 4 `service_active`: a service workload or an internal program (profiler sync, tensor prefetcher) ran on the device during the window; bit 5 `words_may_have_wrapped`: a 32-bit tile counter can have wrapped twice or more (traffic rows); bit 8 `device_profiler`: the device profiler was on, so its own DRAM writes are in the window |
| `elapsed_ns` | host time from the start snapshot to the final snapshot, which includes the go writes, the idle polling, the settle loop and, with a non-blocking enqueue, whatever the host does before it next waits |
| `channel`, `dram_x`, `dram_y`, `noc` | DRAM channel of the tile, its translated coordinates and the NoC |
| `counter`, `delta_words`, `self_words` | counter name, its wrapped difference with the capture's own reads removed, and the words removed |

`dram_idle.csv`: `device_id, dram_x, dram_y, noc, counter, words_per_snapshot_pair, words_per_second`.

`dram_controller.csv`, one row per launch, channel and nonzero monitor counter: the first five columns of `dram_traffic.csv` (same `launch_seq`), then `channel`, the `dram_x, dram_y` the registers were read through, `counter` and `value`.

## 5. Python decode

`tt_llk_perf.dram_counters` (stdlib only):

```python
from tt_llk_perf import dram_counters
rows = dram_counters.read_traffic("generated/profiler/.logs/dram_traffic.csv")
idle = dram_counters.read_idle("generated/profiler/.logs/dram_idle.csv")
for p in dram_counters.per_program(rows, "blackhole", idle):
    print(p.program, p.read_bytes, p.write_bytes)
```

`per_program` returns per launch the read and write bytes per DRAM tile and per channel, totals and the flags. There is no GB/s: `elapsed_ns` is host time around the launch and not the time the program ran, so a rate over it can be orders of magnitude below what the program reached. For a rate divide the bytes by the op's device duration from the device profiler, joined on `program_id`. `read_controller` and `per_program_controller` do the same for `dram_controller.csv`: counters per channel, commands and activations over all channels, an approximate row hit rate (`1 - ACT / commands`, which also counts the activations after a refresh or a power-down exit) and an upper bound of the bytes. `python -m tt_llk_perf.dram_counters <log dir> --arch blackhole` prints both tables. Join with the op table on `program_id`. `tools/dram_counters_probe/dram_validate.py` checks a known workload end to end.

## 6. Memory controller activity monitor (Blackhole)

`TT_METAL_PROFILE_DRAM_CONTROLLER=1` adds, per program, the counts of one activity monitor interval of every GDDR controller: commands, row activations, refreshes, power states and the AXI port handshakes and stalls. The registers and the counters are listed in [gddr_mc_regs.h](../../../hw/inc/internal/tt-1xx/blackhole/gddr_mc_regs.h); the public ISA has no Blackhole DRAM tile page that covers them. A command moves 64 B and a narrower host access is still one command, so `commands * 64` is an upper bound of the bytes.

The option works only together with `TT_METAL_PROFILE_DRAM_COUNTERS` and uses its windows. Before the tile snapshot that starts a program the runtime saves each controller's interval and AXI control values, changes them for the window and starts an interval of the longest length; after the end snapshot it latches and reads the counts and writes the saved values back. The controller writes stay outside the tile window.

Limits:

- The firmware owns these registers and there is no handshake with it. The capture hands back only what it changed, the interval and the clock gating bits of the AXI control word, so a write the firmware made during the window stays. A window in which the firmware set its own interval carries `controller_preempted`.
- The saved values wait in a file only the user can use (`$XDG_RUNTIME_DIR`, else a per-user directory in the temp directory) until they are written back, so if a process dies in a window the next capture on that card puts them back. When that file cannot be written the controller capture is off.
- A window long enough for the interval to run out carries `interval_wrapped`. The clock the interval counts is not published, so the bound is conservative: windows from about 1.1 s on are flagged.
- With the option unset no controller register is touched.
