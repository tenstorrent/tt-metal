# DRAM tile counters

Sources on main: `tt_metal/tt-llk/docs/performance_counters/dram_counters.md`,
`tt_metal/tt-llk/tools/include/perf_counters/dram_counters_*.h`
(namespace `llk::perf::dram`), `tt_metal/tt-llk/tools/python/tt_llk_perf/dram_counters.py`,
`tt_metal/tt-llk/tools/dram_counters_probe/`.

## What it is

The slave-side NoC interface (NIU) counters of each DRAM channel tile: the
data words and requests the tile served, per NoC. They count NoC traffic into
and out of the DRAM tile, not what the memory controller does behind it. They
are free-running 32-bit counters read as wrapping deltas.

- The runtime reads three counters per tile and NoC: `SLV_RD_DATA_WORD_SENT`
  and the two write data word counters.
- A word is 32 B on Wormhole, 64 B on Blackhole. Bytes are exact for aligned
  transfers and an upper bound otherwise.
- A core cannot read these registers; the host reads them over PCIe. A DRAM
  bank is reachable through several tiles, so totals over all tiles or over a
  channel are the robust numbers.

## What it is for

- How many bytes a program read from and wrote to DRAM, per channel.
- With the op's device duration from the profiler, the achieved DRAM
  bandwidth.
- Whether the op moves the bytes its tensor shapes predict.

## Capture (metal)

```bash
export TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_PROFILE_DRAM_COUNTERS=1      # with idle calibration; "raw" = without
./build/<your_app>                            # or pytest
```

- Slow dispatch only: fast dispatch runs programs asynchronously, so a host
  snapshot cannot be tied to one program; the option warns there
  (`dram_counters.md`, "Capture").
- It does not need the device profiler.
- Window: opens right before the go signal of a slow-dispatch launch and closes
  where the host sees the cores idle (blocking enqueue, `Finish`, or the wait
  before a later program on the same cores).
- Write counters are re-read until two readings agree (at most 8).
- The runtime's own host reads are subtracted (`self_words`). With `=1` an idle
  rate is fitted before the first program and written to `dram_idle.csv`.

To check a card: `tt_metal/tt-llk/tools/dram_counters_probe/dram_validate.py`
runs an example with known DRAM traffic with the option off and on (idle card;
`--device` picks the card; see its `README.md`).

## Capture (LLK)

None. The LLK harness makes no DRAM traffic, so there is nothing to capture
(`performance_counters.md`, "What is not in the harness"). For a kernel that
reads DRAM, run it as a tt-metal program with the option above, and use the
Tensix banks and RISC-V PMC for the in-core cost.

## Outputs

In `TT_METAL_PROFILER_DIR` or `generated/profiler/.logs/`:

- `dram_traffic.csv`: device_id, program_id, launch_seq, flags, elapsed_ns,
  channel, dram_x, dram_y, noc, counter, delta_words, self_words. One row per
  launch, tile, NoC and counter with a non-zero corrected delta; a `NONE` row
  if nothing moved.
- Flags: bit 0 overlapped, 1 unsettled, 3 not finished, 4 service active,
  5 words may have wrapped, 8 device profiler on.
- `dram_idle.csv`: device_id, dram_x, dram_y, noc, counter,
  words_per_snapshot_pair, words_per_second.

## How to read it

```python
from tt_llk_perf import dram_counters
rows = dram_counters.read_traffic("generated/profiler/.logs/dram_traffic.csv")
idle = dram_counters.read_idle("generated/profiler/.logs/dram_idle.csv")
for p in dram_counters.per_program(rows, "blackhole", idle):
    print(p.program, p.read_bytes, p.write_bytes)
```

```bash
python -m tt_llk_perf.dram_counters generated/profiler/.logs --arch blackhole
```

- Bytes = words x word size.
- No GB/s is printed: `elapsed_ns` is host time around the launch. Rate =
  bytes / the op's device duration from the device profiler, joined on
  `program_id`.
- When flag bit 8 is set, write bytes include the device profiler's own marker
  pushes.

## What you can do with it

- Read bytes well above the tensor size: data is read more than once
  (reuse, sharding or blocking is worth checking).
- Rate well below what the op needs: the op is not DRAM-bound, or it is
  latency-bound; compare with the tt-npe `DRAM BW UTIL (%)` column
  ([noc.md](noc.md)).
- Sum per channel to spot channel imbalance.

## Pitfalls

- The window is a host window: anything else touching DRAM in it is counted
  (another process, an overlapped program, a service workload). Measure on a
  quiet device.
- A non-blocking enqueue ends the window at the next wait; use a blocking call
  or `Finish`.
- Wrap: 2^32 words at AICLK, about 3.2 s at 1.35 GHz. Flag bit 5 marks a
  lower bound.
- The device profiler (turned on by the RISC-V, NoC and router options) adds
  its own DRAM writes.
- Host reads cost PCIe reads (tiles x NoCs x 3 per snapshot). With Ethernet
  counters on too, each counts the other's reads.
- A DRAM-tile kernel's DMA between its own L1 and the channel is not counted.

## Arch support

| Arch | Status |
|---|---|
| Wormhole | yes, 32 B words |
| Blackhole | yes, 64 B words |
| Quasar | no; the option warns |

Source: `dram_counters.md`, "Support matrix".
