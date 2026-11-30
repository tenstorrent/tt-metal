# NoC router counters

Reference for the packet and flit counters of the NoC router of a tile and for `TT_METAL_PROFILE_ROUTER_COUNTERS`, the tt-metal runtime option that captures them per launch in the device profiler. [noc_counters.md](noc_counters.md) covers the counters of the tile's NoC interface unit (NIU), [riscv_pmc.md](riscv_pmc.md) the monitor inside the RISC-V cores and [hardware_reference.md](hardware_reference.md) the Tensix MMIO counters. The router counters are a fourth, separate set, and the only one that sees traffic passing through a tile.

## 1. Support matrix

| Architecture | Counters | Ports | Count | Capturing core | Captured by `TT_METAL_PROFILE_ROUTER_COUNTERS` |
|---|---|---|---|---|---|
| Blackhole | 16 virtual channels per port, two words per channel (lower, upper) | 2 output ports | one count per packet | BRISC | yes |
| Quasar | 32-bit, 16 virtual channels per port | 4 output and 4 input ports | not measured | DM0 | yes, with a warning: not measured on silicon |
| Wormhole | none in the register map | none | none | none | no, the option is refused |

Ethernet tiles are left out for the reason given in [noc_counters.md](noc_counters.md). Quasar has one NoC in the register headers.

## 2. What the counters are

Each counter bank is one router port with one free running register per virtual channel (VC), 16 per port. The register addresses are the `PORT*_FLIT_COUNTER` macros of `noc_parameters.h`; the bank offsets and the address formula `ROUTER_REGS_BASE + noc * 0x10000 + bank offset + vc * stride` are in the `router_counters_<arch>.h` tables. Nothing in tt-metal resets the counters, so a capture is a delta. They are plain loads from the tile's own register space, so any core of the tile can read them. Blackhole is read as the lower word of each counter, so a delta is modulo 2^32; the upper word is not read and was not checked.

What was measured on a p100a with the eltwise check of section 6, on core (0,0):

- A 2 KiB write is one count, so a Blackhole count is one packet and not a byte count.
- Requests the tile issues are counted on the output port they leave through; the responses and acknowledgements that came back to this tile were not.
- Counts on the router of a tile also include packets that pass through it and the profiler's own traffic around the launch, and the counters do not tell them apart.

Not measured: whether a transfer from a tile to itself is counted, and any Quasar behaviour.

The Blackhole ports are called 1 and 2 after the `PORT1` and `PORT2` macros. Which of them is the row direction and which the column direction is not confirmed, so do not infer it from `NOC_PORT_X` and `NOC_PORT_Y`: send a transfer to a tile in the same row on a quiet device to find out.

### Virtual channel numbers

In the public ISA description a VC number has four bits (a dateline bit, two class bits and a buddy bit) and can change from hop to hop: the dateline bit flips at fixed points of a route, and a router can flip the buddy bit unless the request is static. Software picks `NOC_UNICAST_WRITE_VC` (1), multicast writes (4) and dispatch multicast writes (5), and Quasar uses 1, 8 and 9. Only the first hop out of the issuing tile was measured, and there the writes and read requests counted on VC 1. What a counter's VC index is on a hop in the middle of a route, after a dateline point or for a request without a static VC has not been checked, so the same traffic can show up under other VC numbers there. The ISA description puts responses in class `0b11`, which with software numbering is VCs 6 and 7 and their dateline variants; that is not measured here either.

So the default, every channel added up per port, is the safe choice. Keeping channels apart is meant for the first hop of a known transfer. To separate kinds of traffic, select every VC that can carry it, including the variants with the dateline and buddy bits flipped.

## 3. Where the definitions live

The tables are in tt-llk `tools/include/perf_counters/` (namespace `llk::perf::router`), described in its [README](../../tools/include/perf_counters/README.md). The python reader is `tools/python/tt_llk_perf/`, see its [README](../../tools/python/tt_llk_perf/README.md). The metal consumer is `tt_metal/hw/inc/internal/profiler/router_counters.hpp`, hooked in the BRISC kernel entry (through `tile_counters.hpp`) and the Quasar DM0 firmware.

## 4. Using it in tt-metal

```bash
export TT_METAL_PROFILE_ROUTER_COUNTERS=on          # every port, the 16 channels added up per port
export TT_METAL_PROFILE_ROUTER_COUNTERS=0x30002     # both Blackhole ports, VC 1 only
export TT_METAL_PROFILE_ROUTER_COUNTERS=0x1030012   # both ports, VC 1 and VC 4 kept apart
```

The value is `on` or a mask, hex or decimal:

| Bits | Meaning |
|---|---|
| 0 to 15 | virtual channels to count |
| 16 to 23 | ports to capture; bit 16 is the first entry of the architecture's table (Blackhole: output port 1, 2; Quasar: output ports 1 to 4, then input ports 1 to 4). Bits beyond the table are ignored |
| 24 | keep every selected channel apart; without it the selected channels of a port are added up into one value |

- `on` is every channel and every port, added up per port: 4 values on Blackhole (2 NoCs x 2 ports) and 8 on Quasar.
- A capture is at most 32 values, so on Blackhole 8 channels kept apart on both ports and both NoCs fill it. A larger mask fails the firmware build.
- A mask that selects no channel or no port is refused. `0` or unset leaves the capture out of the firmware.
- Setting the option turns the device profiler on. Wormhole is refused when the options are parsed, Quasar logs a warning.
- The mask is a compile-time constant of the firmware and part of the firmware build key, so changing it rebuilds the firmware.

The router belongs to the tile, so one core captures once per launch: BRISC on Blackhole, DM0 on Quasar, the same core that captures the NoC interface counters. The window opens before the other cores of the tile are started and closes after they have finished. On Blackhole the BRISC kernel closes it, so a launch in which BRISC runs no kernel publishes no capture.

Each launch emits one header marker and one marker per pair of values, all `TS_DATA` with the payload in the `data` column of `profile_log_device.csv`, all with the same timestamp. The ids and the payload layout are in `router_counters_types.h`: the header is `(noc count << 32) | option mask`, pair k is `(value[2k + 1] << 32) | value[2k]`. The values are the per-launch deltas, NoC 0 first, then the selected ports in table order, and inside a port one value (channels added up) or one value per selected channel in ascending order. An odd value count leaves the high half of the last pair at 0. A capture is dropped as a whole when the profiler buffer has no room.

## 5. Reading the markers on the host

```python
from tt_llk_perf import router_counters

launch = router_counters.unpack_launch(header_payload, {0: pair_0_payload, 1: pair_1_payload})
router_counters.decode_router_launch("blackhole", launch)   # counts per NoC and port, totals, what a count is
```

Labels are the port name (`OUT_PORT1`) or the port name with the channel (`OUT_PORT1_VC1`) when the channels were kept apart. `router_metrics.compute_router_metrics(counts)` gives `router_out_count` and `router_in_count`, the sums over the captured output and input ports; a side that was not captured reads `None`. `decode_router_launch` also returns `count_kind` (`HEAD_FLIT` or `ALL_FLIT`) so that a count is never read as bytes. `perf_counter_analysis.decode_router_counter_markers(rows, arch)` returns one row per launch and NoC.

## 6. Checking on a card

`metal_example_eltwise_binary` runs on core 0,0 with reads on NoC 0 and non-posted writes on NoC 1, 64 tiles of 2 KiB per buffer, two read buffers and one write buffer. Run with the NoC interface counters on as well (`TT_METAL_PROFILE_NOC_COUNTERS=3`), so the request counts are known:

- NoC 0: `MST_RD_REQ_SENT` is 128, so the router of core 0,0 must show at least 128 output counts on NoC 0. Observed: 128 on port 2 VC 1, and 130 to 132 on port 2 with every channel added up (the host polls of the run add to it), none on port 1.
- NoC 1: `MST_NONPOSTED_WR_REQ_SENT` is 64, so at least 64 output counts on NoC 1 on VC 1. Observed: 64 on port 1 VC 1, none on port 2.
- Anything above those numbers is traffic from other tiles passing through the router, which a single-core run on a quiet device should keep small.
- The sum over all channels is at least the VC 1 total.

## 7. Open questions

- Quasar: counts, width and port directions are from the register map only, nothing is measured on silicon or on the emulator.
- Blackhole: which port is the row direction and which the column direction.
- Blackhole: the VC index on a hop in the middle of a route, and the VCs of responses (section 2).
- Blackhole: whether the upper word is the carry of one 64-bit counter.
- Whether anything else on the tile touches the counters: nothing in tt-metal resets them.
