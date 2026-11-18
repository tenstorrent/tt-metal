# NoC interface counters

Reference for the event counters of the NoC interface unit (NIU) of a tile and for `TT_METAL_PROFILE_NOC_COUNTERS`, the tt-metal runtime option that captures them per launch in the device profiler. [hardware_reference.md](hardware_reference.md) covers the Tensix MMIO counters and [riscv_pmc.md](riscv_pmc.md) the monitor inside the RISC-V cores; the NIU counters are a third, separate set. The option reads hardware counter totals per launch; `TT_METAL_DEVICE_PROFILER_NOC_EVENTS` is a different tool that records each NoC call a kernel makes.

## 1. Support matrix

| Architecture | Tile | NoCs | Capturing core | Captured by `TT_METAL_PROFILE_NOC_COUNTERS` |
|---|---|---|---|---|
| Blackhole | Tensix | 2 | BRISC | yes |
| Wormhole | Tensix | 2 | BRISC | yes |
| Quasar | Tensix | 1 | DM0 | yes |
| Wormhole, Blackhole | Ethernet | 2 | none | no |

Ethernet tiles are left out: their firmware has no launch window that spans every core of the tile, and fabric
and dispatch traffic through the NIU would swamp the kernel's own transfers.

## 2. What the counters are

Each NIU has a file of 32-bit counters per NoC, read as plain loads from the tile's own register space; any core of
the tile can read them. Nothing resets them, so a capture is a delta modulo 2^32. A data word counter moves once per
flit, so at one flit per NoC clock it wraps after 2^32 flits: about 3 s and 256 GiB on Blackhole, about 4 s and
128 GiB on Wormhole. A longer launch aliases to a small delta without any sign of it. The counters count events,
requests and data words, and never stalls: a counter that does not move says the NIU saw no such event, not how long
a core waited.

Master side counters (`MST_*`) count what the tile issues, slave side counters (`SLV_*`) what the tile serves for
other tiles. A read request issued by this tile moves data in as `MST_RD_DATA_WORD_RECEIVED`; a read of this tile's
L1 by another tile moves data out as `SLV_RD_DATA_WORD_SENT`.

The counters are in three groups, master (mask bit 1), slave (2) and atomic (4); `noc_counters_types.h` lists the
counters of each and the arch headers next to it hold the register addresses, so neither is repeated here.

When each counter moves is in the ISA documentation ([Blackhole](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Counters.md), [Wormhole](https://github.com/tenstorrent/tt-isa-documentation/blob/main/WormholeB0/NoC/Counters.md)). Three rules from there shape the numbers:

- A data word is one flit at the destination: a transfer of `n` bytes to address `a` is `ceil(((a % F) + n) / F)`
  words, with `F` 64 bytes on Blackhole and 32 on Wormhole (256 on Quasar). Words times `F` is the byte count of an
  aligned transfer and an upper bound otherwise.
- `*_REQ_SENT` counts request packets. The hardware splits a read or write larger than 16 KiB (Blackhole) or 8 KiB
  (Wormhole) into several, so a request count is not the number of `noc_async_read` or `noc_async_write` calls, and
  bytes per request saturates at the packet size.
- An inline write (`NOC_CMD_WR_INLINE`) adds one to the issuer's write request counter and nothing to its write data
  word counter, and one data word at each target. For kernels that use inline writes the issued write bytes are
  therefore a lower bound, the bytes per issued write request ratio is diluted, and every inline write counts as a
  full word of served write bytes.

The ISA documentation marks reading `MST_RD_DATA_WORD_RECEIVED` as unsupported. The issued read bytes and everything
built on them are derived from it, see the open questions.

## 3. Where the definitions live

The headers are in tt-llk (`tools/include/perf_counters/noc_counters_*.h`, namespace `llk::perf::noc`) and the host
side is `tools/python/tt_llk_perf/`; the two READMEs there list what each file holds. There are two consumers,
`tt_metal/hw/inc/internal/profiler/noc_counters.hpp` (marker ids, payload layout and emission) and the LLK perf harness;
both read the counters with `capture<GroupMask>(values, delta)` of `noc_counters_hw.h`.

The second consumer is the LLK perf harness, described in [The LLK perf harness](#the-llk-perf-harness) below.

Adding a counter: append the enumerator to `NocCounter`, add one `{NocCounter::NAME, index, NocGroup::GROUP}` entry to
the `noc_counters` table and bump the array size. Keep the counters of every group an even number per NoC (they are
emitted in pairs). The host parsers read the headers, so nothing else changes.

### The LLK perf harness

`--perf-noc-counters=GROUPS` makes the LLK perf harness capture the same counters (Wormhole and Blackhole; refused on Quasar, where the harness has no BRISC and no TRISC is known to read the tile's NoC registers). The harness reads them once per launch from BRISC with `capture<GroupMask>`: the start readings go into the launch block in L1 before BRISC releases the TRISCs, and after the TRISCs are done the second call turns them into deltas, so the window is the whole launch and not one zone. The host decodes the block with `tt_llk_perf.noc_counters`, checks the echoed group mask against the requested one, and writes one row per counter and NoC, plus the byte totals of `noc_metrics`, under the marker `LAUNCH_<zone>` of the zone the launch counted. The perf tests move data between L1 buffers of the tile only, so the counts are near zero; the capture is there for tests that use the NoC. Details: [performance_counters.md](performance_counters.md#other-counter-families).

## 4. Using it in tt-metal

```bash
export TT_METAL_PROFILE_NOC_COUNTERS=3     # master and slave counters
```

The value is a group mask, hex or decimal (1 master, 2 slave, 4 atomic), or `on` for master and slave. `0` or unset
leaves the capture out entirely. Setting it forces the device profiler on. The mask is a compile-time
constant of the kernel and firmware builds and part of the build key, so changing it rebuilds both; the key is
unchanged when the option is off.

The counters belong to the tile, so one core captures once per launch. On Wormhole and Blackhole the BRISC firmware
reads the start values before it starts the TRISCs and NCRISC, and the BRISC kernel entry closes the window once NCRISC
and the TRISCs have finished, so it covers the whole launch; a launch in which BRISC runs no kernel, or runs a dispatch
kernel, publishes no capture. On Quasar the DM0 firmware opens the window before the other cores are started, ahead
of the Tensix counter window and the RISC-V monitor window, and closes it after they have finished. It also covers the
DFB setup and the wait for the go signal, and it captures launches in which DM0 runs no kernel. Where the firmware
reloads kernels within one launch, each round publishes its own capture under the same run host id, told apart by the
timestamp.

Everything the tile's NIU serves while the window is open is counted, not only the kernel's transfers. In fast
dispatch every launch is preloaded: the firmware leaves its wait loop before the go signal arrives, so the go write can
fall inside the window. The dispatcher also writes the launch message, run-time arguments and binaries of later
programs into the tile while this one runs, and those writes count in this launch's slave write counters
(`SLV_*_WR_*`); for a short op they can be most of them. The master counters and the slave read counters are not
affected. The profiler's own writes to DRAM when its buffer fills, and host reads of the
tile during the launch, are not separated from the kernel's transfers either.

With `TT_METAL_PROFILE_PERF_COUNTERS` also set, the capture's marker writes land in L1 while the Tensix counter window
is still open and can move its L1 counters; the runtime warns when both are set.

Each launch emits one header marker and one marker per pair of counters, all `TS_DATA` with the payload in the
`data` column of `profile_log_device.csv` and the same timestamp; `tools/python/tt_llk_perf/noc_counters.py` has the
layout. The room for them is held back from the kernel's own zones, so a kernel that fills the profiler buffer still
gets them, and with `TT_METAL_PROFILER_ACCUMULATE` the flush threshold keeps the same room free.

## 5. Reading the markers on the host

```python
from tt_llk_perf import noc_counters

launch = noc_counters.unpack_launch(header_9100, {0: pair_9101, 1: pair_9102})
noc_counters.decode_noc_launch("blackhole", launch)   # counts per NoC, bytes and request totals
```

`noc_metrics.compute_noc_metrics(counts, word_bytes)` gives, per NoC: `noc_issued_read_bytes`,
`noc_issued_write_bytes` (this tile's own transfers), `noc_served_read_bytes`, `noc_served_write_bytes` (other
tiles' transfers with this tile), `noc_bytes_in` (data arriving: issued reads plus served writes), `noc_bytes_out` (data leaving: issued writes plus served reads),
the issued request counts and bytes per issued request. A metric whose group was off reads `None`.
`perf_counter_analysis.decode_noc_counter_markers(rows, arch)` returns one row per launch and NoC. `tools/tracy/process_ops_logs.py` runs it through `perf_counter_analysis.write_noc_counters_report` and writes `noc_counters_report.csv` next to the ops report, one row per launch, core and NoC with the columns of the decoder (`device`, `run host id`, `core x`, `core y`, `RISC`, `record time`, `noc`, `word_bytes`, the named counters and the metrics above). A run without the option writes no file.

For example, `metal_example_eltwise_binary` (64 tiles of 2 KiB per buffer, core 0,0) reads 2 x 128 KiB on NoC 0,
`MST_RD_REQ_SENT` 128 and `MST_RD_DATA_WORD_RECEIVED` 4096, and writes 128 KiB on NoC 1, `MST_NONPOSTED_WR_REQ_SENT` 64
and `MST_NONPOSTED_WR_DATA_WORD_SENT` 2048.

## 6. Open questions

- Capturing Ethernet tiles.
- The ISA documentation marks reading `MST_RD_DATA_WORD_RECEIVED` as unsupported, while the register is defined in the
  tt-metal NoC headers and counted flits on a Blackhole card. The question is open as
  [tt-isa-documentation#92](https://github.com/tenstorrent/tt-isa-documentation/issues/92). Wormhole has not been checked, so `noc_issued_read_bytes` and what is built on it
  (`noc_bytes_in` and the read ratio) are unverified there.
