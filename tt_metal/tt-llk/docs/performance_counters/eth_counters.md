# Ethernet link counters

Reference for the counters of an ethernet core and for `TT_METAL_PROFILE_ETH_COUNTERS`, the tt-metal runtime option that turns them into measured link traffic per slow-dispatch program and per device lifetime. The Tensix counters ([hardware_reference.md](hardware_reference.md)), the RISC-V monitor ([riscv_pmc.md](riscv_pmc.md)), the NoC interface counters ([noc_counters.md](noc_counters.md)) and the DRAM tile counters ([dram_counters.md](dram_counters.md)) cover other blocks. These belong to the ethernet core: the TX and RX queue controllers in front of the MAC, and values the base firmware keeps in the L1 of the core. The host reads them over PCIe or the NoC.

## 1. Support matrix

| Architecture | Queue registers | Firmware link counters in L1 | Captured |
|---|---|---|---|
| Blackhole | 3 TX and 3 RX queues; packets, words, transfers, resends, drops, payload bytes; one TX or RX word is 96 B | frames, bytes, bad FCS, dropped, corrected and uncorrected codewords, retrain, flap, TX resend and RX drop copies; ethernet firmware 1.5.0 or newer | yes |
| Wormhole | 2 TX and 2 RX queues; packets, words, transfers, resends, drops; one word is 16 B | retrain count, CRC errors, corrected and uncorrected codewords; ethernet firmware 6.14.0 or newer | yes |
| Quasar | register map not known | not validated | no, the tables are empty and the option logs a warning |

Not captured, on any architecture:

- The MAC statistics block: reads can clear counters the base firmware relies on, so the runtime does not touch it.
- Back-pressure and flow-control durations, which only that block has.
- Per-lane SerDes error counters.

Wormhole `RXQ_PKT_START_CNT` (`0x24`) is taken from the Blackhole table; the Wormhole ISA RX table does not list it and it has not been confirmed on a Wormhole board ([tt-isa-documentation#92](https://github.com/tenstorrent/tt-isa-documentation/issues/92)).

## 2. Where the definitions live

Headers in `tools/include/perf_counters/`, namespace `llk::perf::eth`, self-contained:

| Header | Holds |
|---|---|
| `eth_counters_types.h` | `EthCounter` (names, append only), `Arch`, `QueueEntry` = `{counter, offset in the queue register space}`, `L1Entry` = `{counter, queue, words, word order, L1 address}`, `Layout`, and the file names, CSV headers and flag bits of the capture |
| `eth_counters_blackhole.h`, `eth_counters_wormhole.h`, `eth_counters_quasar.h` | `layout` (TX and RX queue base, queue stride, queue counts, word bytes, link rate) and the tables `tx_queue_counters`, `rx_queue_counters`, `l1_counters` |
| `eth_counters_inventory.h` | `tables_for(arch)` (both queue tables, the L1 table and the layout), `tx_queue_address(arch, queue, offset)`, `rx_queue_address(...)`; the host picks the architecture at run time, so there is no `ARCH_*` switch |

### Queue registers

Every queue register is a free-running 32-bit counter; reading it has no side effect and the host reads them without involving the ERISC. Deltas use wrapping subtraction. The queue bases, the stride between queues, the queue counts and every counter offset are in `eth_counters_blackhole.h` and `eth_counters_wormhole.h`. The hardware-free tests check the TX side against `tt_eth_ss_regs.h`; that header has no RX queue base or RX offsets, so the RX side follows the ISA tables and nothing checks it.

| Counter | Meaning |
|---|---|
| `TXQ_TRANSFER_CNT` | transfers (commands) the ERISC issued to the queue |
| `TXQ_PKT_START_CNT` | packets started |
| `TXQ_PKT_END_CNT` | packets sent |
| `TXQ_WORD_CNT` | words sent to the MAC, headers and padding included |
| `TXQ_RESEND_CNT` | resend start events: a drop notification from the receiver or an ack timeout while packets were unacknowledged; defined in `tt_eth_ss_regs.h`, not in the ISA table of either architecture ([tt-isa-documentation#92](https://github.com/tenstorrent/tt-isa-documentation/issues/92)) |
| `RXQ_WORD_CNT` | words received, frame overhead included |
| `RXQ_PKT_START_CNT` | frames started; on Wormhole see the note under the support matrix |
| `RXQ_PKT_END_CNT` | frames ended |
| `RXQ_PKT_DROP_CNT` | packets dropped: a sequence number mismatch or a full receive buffer |
| `RXQ_BYTE_CNT` | Blackhole only: bytes the RX queue wrote to L1, as the ISA describes it, with the unit not confirmed on a cabled board ([tt-isa-documentation#92](https://github.com/tenstorrent/tt-isa-documentation/issues/92)) |

The word size is the width of the MAC data path: 96 B on Blackhole, where a keepalive is one TX word and a packet of up to 64 B of payload is one word, and 16 B on Wormhole. A resend is the retransmission signal of the reliable packet mode: `TXQ_RESEND_CNT` on the sender and `RXQ_PKT_DROP_CNT` on the receiver of the same link usually move together, but a resend that starts on an ack timeout has no matching drop. The queues count what a program sends and also keepalives and sequence number updates, so an idle link moves them too.

Time a register needs to go round once at the nominal link rate, taking one count per word (per byte for `RXQ_BYTE_CNT`, as the ISA describes it):

| Counter | Blackhole (50 GB/s) | Wormhole (12.5 GB/s) |
|---|---|---|
| words, packets, transfers | 8.2 s | 5.5 s |
| `RXQ_BYTE_CNT` | 86 ms | not present |

A window longer than the shortest word counter period can advance a register by a full period, which the wrapped difference cannot see, so the capture sets `FLAG_WRAP_RISK` and the counts of that window are lower bounds. A window longer than the `RXQ_BYTE_CNT` period sets `FLAG_BYTE_COUNT_WRAP_RISK` instead and does not mark the word counters, which are the ones the decoder uses. The link rates are nominal, not measured.

### Values the base firmware keeps in L1

On Blackhole the base firmware refreshes a live status block, `boot_results_t::eth_live_status` at `0x7CE00`, about once a second, and the capture reads it as one block per core. Its 64-bit counters are cumulative and stored low word first. The queue counts in it are 64-bit copies of the queue registers. The firmware rewrites the block while the host reads it, so the host reads it until two reads agree. `FW_LINK_POLL_ALIVE_COUNT` moves each time the firmware polls; a delta of 0 over a window means the block of that core was not refreshed, and the runtime drops that core's `FW_` rows and sets `FLAG_STALE` instead of reporting zeros. Other cores keep their rows. `FW_` values are exact over windows of several seconds, not per program.

On Wormhole the base firmware keeps four values: `FW_RETRAIN_COUNT` (`0x1EDC`), `FW_CRC_ERR` (`0x1F7C`), `FW_CORR_CW` (`0x1F90`) and `FW_UNCORR_CW` (`0x1F98`), the 64-bit ones as high word, then low word. There is no poll counter, so staleness cannot be detected and their rows carry `FLAG_FW_UNCHECKED`.

The capture takes these addresses from the firmware itself (the Blackhole `eth_fw_api.h` layout, the Wormhole values the HAL publishes). The table in the tt-llk header is the decoder's copy. `test_perf_eth_counters.py` checks it against the firmware headers when run from a metal checkout, and a C++ test checks it against what the capture reads.

The LLK perf harness is not a consumer of this family: the ethernet counters are read by the host, and the harness runs no ethernet traffic, so there is nothing for it to capture.

## 3. Capture

`TT_METAL_PROFILE_ETH_COUNTERS=1` makes the runtime read every queue register and the L1 values of every active ethernet core of a device through host reads and write the differences. `raw` does the same without the idle measurement. The option does not need the device profiler, nothing is compiled into firmware, and with the option unset no code of the feature runs. Active ethernet cores are the ones of `get_active_ethernet_cores`: cores whose link is connected to another chip. Ethernet firmware older than the first one with the L1 values keeps only the queue registers, with a warning. The first versions are the ones `tools/triage/check_eth_status.py` uses (Blackhole `QUEUE_COUNTERS_MIN_ETH_FW_VERSION`, Wormhole `MIN_ETH_FW_VERSION`). One firmware version is assumed for the whole cluster, as device discovery requires.

Two kinds of window:

- Per program (slow dispatch): right before the go signal and where the host observes the cores idle. Meant for programs that use ethernet, such as the ethernet kernels of the unit tests. It is not recommended for CCL or fabric kernels until the ethernet firmware owners confirm that the reads are safe against running routers (see the limits). A program nobody waited for is closed when its device closes and flagged `FLAG_NOT_FINISHED`.
- Per run: one snapshot when the run starts and one when the device is about to close, plus one per program under slow dispatch. The run starts when the idle rate has been measured after the fabric and dispatch firmware started, or at device open with `raw`. This works under fast dispatch, where per-program windows do not exist. At the close the command queues are drained and the fabric still runs, so the total has neither undelivered traffic nor router teardown.

Limits:

- Under fast dispatch no host call runs per program, so a run has only its first and last snapshot and the run total is exact only if no register advanced by a full period in between, see the periods in section 2. A longer run on a busy link is flagged `FLAG_WRAP_RISK` and its totals are lower bounds. The 64-bit `FW_BYTES_TXD` and `FW_BYTES_RXD` do not wrap: on Blackhole, when the firmware block is live, the decoder sets `register_shortfall` for a core whose firmware byte count exceeds the bytes of its queue word counters by more than half a register period, which confirms a lost period. Under slow dispatch every program adds a snapshot, so a run is flagged only when two snapshots were further apart than the period, for example after a pause of more than 8.2 s between programs on Blackhole.
- Other traffic in the window lands in the number, including links that carry a second program of another process or traffic of other chips that cross this chip.
- On a chip without PCIe, such as the second chip of an N300 or the chips of a T3K or Galaxy that the host reaches through other chips, every host read or write goes over ethernet through the cores set for remote transfers, and those links are active links. The window therefore counts the capture's own snapshots of that chip, the DRAM capture's snapshots and settle loop when both options are on, and the polling that waits for the program to be idle, which grows with the program's duration and is not in the idle rate. The same packets are counted at the PCIe chip's end of the link. Every row of a cluster with such a chip carries `remote_host_traffic`. The links that carry the host traffic are not singled out, so for a link measurement use a program whose traffic is large against it, or compare with the run totals of an idle window.
- A mesh workload opens the window of every local chip before the first go signal and closes them after the last chip is idle, so no chip starts later than another by a snapshot. A window therefore also holds the snapshots of the chips opened after it, up to one snapshot per chip. The snapshot time is why per-program wire rates are not given: `elapsed_ns` is host time around the launch, and a program of a few milliseconds is dominated by the snapshot. For a rate divide the bytes by the op's device duration from the device profiler, joined on `program_id`.
- Receive counters on the far chip of a link are read when that chip's own program ends, so a transfer is complete on both sides only in the run totals, or when both chips' programs end together.
- No settle loop is used, unlike the DRAM capture: the receiving side of a link is on another chip and keeps moving.
- Each snapshot reads one L1 block and, per queue, five TX and four or five RX registers for every active core: tens of milliseconds on a 16-link chip, more over a remote chip. Cores are read one after another and `elapsed_ns` of a row is the time between the two reads of that core, so the idle rate is taken off for the span that core was watched. Traffic that crosses cores inside a window shorter than a snapshot is attributed with a skew of up to the snapshot duration. The reads are plain NoC or PCIe reads that do not involve the ERISC; they have not been checked with the ethernet firmware owners against running fabric routers.
- `FW_` rows are exact over seconds, so per-program rows of short programs on Blackhole are usually flagged stale; they are kept for long windows, such as the run totals and CCL or fabric tests that run for seconds.

### Idle rate

Keepalives and sequence number updates move the queue registers with no program running, and the fabric routers change their timing, so the rate depends on what firmware runs. With option value `1` the runtime measures it once per device after the fabric and dispatch firmware started (three snapshot pairs 50 ms apart, median per register), logs when it ran and writes `eth_idle.csv`. The run window starts at the same moment, so one rate describes all of it. A device whose firmware start did not go through the device manager is measured at its first program instead. The decoder subtracts `rate * elapsed` from each queue register of each program and of each run, clamped at zero. `FW_` values are not corrected. Use `1`, not `raw`, for per-program numbers on a quiet link. A link that carries traffic of another agent is not idle: pass `raw` and subtract your own baseline.

### Firmware-side capture

A snapshot taken by the ERISC around its kernel is not built: the queue registers are reachable from the host and a firmware hook would change the ERISC image with the option off.

## 4. Output

All files are written to the profiler log directory (`TT_METAL_PROFILER_DIR` or `generated/profiler/.logs`), recreated by the first write of a process.

`eth_traffic.csv`, one row per program launch, ethernet core and counter with a nonzero delta (a `NONE` row when nothing moved):

| Column | Meaning |
|---|---|
| `device_id`, `program_id` | chip and the program runtime id, the id the device profiler logs as the op identifier |
| `launch_seq` | counter of launches in this process, shared by every device |
| `flags` | see below |
| `elapsed_ns` | host time between the start and final reads of this core |
| `eth_x`, `eth_y`, `channel` | translated coordinates and ethernet channel of the core |
| `counter`, `queue`, `delta` | `EthCounter` name, the queue (`-1` when the value has none), its wrapped difference |

`eth_run.csv`: `device_id, run_id, flags, elapsed_ns, eth_x, eth_y, channel, counter, queue, delta`, one set of rows per device open and close. `eth_idle.csv`: `device_id, eth_x, eth_y, channel, counter, queue, counts_per_second`.

Flag bits, defined in `eth_counters_types.h` and `host_capture_types.h`:

| Bit | Name | Meaning |
|---|---|---|
| 0 | `FLAG_OVERLAPPED` | another program was in flight on the device |
| 1 | `FLAG_RESET` | a 64-bit counter went down in the window (a link reset), its row is dropped |
| 2 | `FLAG_STALE` | the firmware poll counter did not move, no `FW_` row of that core is written |
| 3 | `FLAG_NOT_FINISHED` | nobody waited for the program, closed when the device closed |
| 4 | `FLAG_SERVICE_ACTIVE` | a service workload or an internal program ran on the device in the window |
| 5 | `FLAG_WRAP_RISK` | the window is long enough for a 32-bit word counter to advance by a full period, counts are lower bounds |
| 6 | `FLAG_FW_UNCHECKED` | the arch has no poll counter, `FW_` rows may be stale |
| 7 | `FLAG_BYTE_COUNT_WRAP_RISK` | the same for `RXQ_BYTE_CNT`, whose period is far shorter |
| 8 | `FLAG_REMOTE_HOST_TRAFFIC` | the cluster has chips without PCIe, whose host reads and writes cross ethernet links and are in the window |

## 5. Python decode

`tt_llk_perf.eth_counters` (stdlib only) reads the files:

```python
from tt_llk_perf import eth_counters
rows = eth_counters.read_traffic("generated/profiler/.logs/eth_traffic.csv")
idle = eth_counters.read_idle("generated/profiler/.logs/eth_idle.csv")
for p in eth_counters.per_program(rows, "blackhole", idle):
    print(p.program, p.tx_wire_bytes, p.rx_wire_bytes, p.resends, p.drops)
runs = eth_counters.read_run("generated/profiler/.logs/eth_run.csv")
for r in eth_counters.per_run(runs, "blackhole", idle):
    print(r.device, r.tx_wire_bytes, r.cores[(25, 25)].get("FW_UNCORR_CW"))
```

`per_program` and `per_run` return per launch or run: TX and RX wire bytes (queue words times the word size, summed over queues, headers and padding included, so link occupancy and not payload) per ethernet core and in total, resend and drop totals, every counter per core and per queue, the flags, and `register_shortfall`. `python -m tt_llk_perf.eth_counters <log dir> --arch blackhole` prints both tables. Join with the op table on `program_id`.

## 6. Checks on hardware

`tools/eth_counters_probe/README.md` lists the scripts. They need a system with active ethernet links:

1. `eth_idle_drift.py` on a connected system: queue registers readable (never `0xFFFFFFFF`) and monotonic, the idle rate, and the refresh of the firmware block.
2. `eth_validate.py --arch blackhole|wormhole --binary <unit_tests_eth>` under slow dispatch: option off writes no `eth_*.csv`; option on shows at least four programs with sender bytes, receiver bytes of the same order, no drops, no reset flag, and per-device run totals at least the sum of that device's program rows.
3. A fabric or CCL run with known bytes under fast dispatch: the run totals summed over the ring match the expected transfer within the idle and start-up traffic. A run shorter than the word counter period carries no `FLAG_WRAP_RISK` and no `register_shortfall`. With the option on, compare `eth_idle.csv` of that run with `eth_idle_drift.py` run while the fabric is up.
