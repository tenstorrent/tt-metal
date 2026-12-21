# Ethernet link counters

Sources on main: `tt_metal/tt-llk/docs/performance_counters/eth_counters.md`,
`tt_metal/tt-llk/tools/include/perf_counters/eth_counters_*.h`
(namespace `llk::perf::eth`), `tt_metal/tt-llk/tools/python/tt_llk_perf/eth_counters.py`,
`tt_metal/tt-llk/tools/eth_counters_probe/`.

## What it is

Two sources per active Ethernet core:

1. **Queue registers** of the TX and RX queue controllers in front of the MAC.
   Free-running 32-bit; the host reads them without involving the ERISC.
   `TXQ_TRANSFER_CNT`, `TXQ_PKT_START_CNT`, `TXQ_PKT_END_CNT`, `TXQ_WORD_CNT`,
   `TXQ_RESEND_CNT`, `RXQ_WORD_CNT`, `RXQ_PKT_START_CNT`, `RXQ_PKT_END_CNT`,
   `RXQ_PKT_DROP_CNT`, and `RXQ_BYTE_CNT` (Blackhole only).
   A word is the MAC data path width: 96 B on Blackhole, 16 B on Wormhole.
2. **Firmware values** the base firmware keeps in Ethernet L1. Blackhole: a
   live-status block refreshed about once a second with 64-bit counters
   (`FW_LINK_POLL_ALIVE_COUNT`, `FW_BYTES_TXD`, `FW_BYTES_RXD`, frames, bad FCS,
   dropped, corrected and uncorrected codewords, retrains, flaps). Wormhole:
   `FW_RETRAIN_COUNT`, `FW_CRC_ERR`, `FW_CORR_CW`, `FW_UNCORR_CW`.

The queues also count keepalives and sequence number updates, so an idle link
moves them.

## What it is for

- Wire bytes (queue words x word size, headers and padding included) a program
  or a run sent and received: link occupancy, not payload.
- Resends and drops.
- Link health: CRC errors, corrected and uncorrected codewords, retrains.

## Capture (metal)

```bash
export TT_METAL_PROFILE_ETH_COUNTERS=1     # with idle-rate calibration; "raw" = without
./build/<your_app>
```

- Host reads of every active Ethernet core (a connected link); nothing is
  compiled into firmware.
- Two windows (`eth_counters.md`, "Capture"):
  - **Per program** (slow dispatch): from right before the go signal to where
    the host sees the cores idle. Not recommended for CCL or fabric kernels
    until the reads are confirmed safe against running routers.
  - **Per run**: a snapshot at run start, one at device close, plus one per
    program under slow dispatch. This is the mode that works under fast
    dispatch.
- With `=1` an idle rate is measured once per device (three snapshot pairs
  50 ms apart, median per register). Use `raw` and your own baseline if
  another agent uses the link.
- Older firmware without the L1 values gives queue registers only, with a
  warning.

To check a system with active links:
`tt_metal/tt-llk/tools/eth_counters_probe/eth_validate.py` and
`eth_idle_drift.py` (they refuse to start if a card is open; see the
`README.md`).

## Capture (LLK)

None. The LLK harness makes no Ethernet traffic, and a firmware-side
snapshot is not built because it would change the ERISC image with the option
off.

## Outputs

In `TT_METAL_PROFILER_DIR` or `generated/profiler/.logs/`:

- `eth_traffic.csv` (per program): device_id, program_id, launch_seq, flags,
  elapsed_ns, eth_x, eth_y, channel, counter, queue, delta.
- `eth_run.csv` (per run): device_id, run_id, flags, elapsed_ns, eth_x, eth_y,
  channel, counter, queue, delta.
- `eth_idle.csv`: idle rates, `counts_per_second`.
- Flags: 0 overlapped, 1 reset (a 64-bit counter went down; row dropped),
  2 stale (firmware poll counter did not move; no `FW_` rows), 3 not finished,
  4 service active, 5 wrap risk, 6 firmware unchecked (Wormhole), 7 byte count
  wrap risk, 8 remote host traffic.

## How to read it

```python
from tt_llk_perf import eth_counters
# per program: tx_wire_bytes, rx_wire_bytes, resends, drops
for p in eth_counters.per_program(rows, "blackhole", idle): ...
# per run: read_run / per_run; firmware values per core, e.g.
# r.cores[(25, 25)].get("FW_UNCORR_CW")
```

```bash
python -m tt_llk_perf.eth_counters generated/profiler/.logs --arch blackhole
```

- Wire bytes = queue words x word size, summed over queues.
- `TXQ_RESEND_CNT` on the sender and `RXQ_PKT_DROP_CNT` on the receiver usually
  move together; a resend after an ack timeout has no matching drop.
- On a healthy link, sender and receiver bytes are of the same order, with no
  drops and no reset flag.
- The decoder subtracts the idle rate x elapsed per queue register, clamped at
  zero. `FW_` values are not corrected.
- `register_shortfall`: firmware byte count exceeds queue-word bytes by more
  than half a period, which confirms a lost wrap.
- Rate: bytes / the op's device duration from the device profiler, as for DRAM.

## What you can do with it

- Link occupancy per program or run, to tune CCL and fabric traffic.
- Resends, drops, CRC errors and uncorrected codewords localise a bad cable or
  link; retrain and flap counts show link stability.
- For per-op Ethernet bandwidth utilisation see the tt-npe `ETH BW UTIL (%)`
  column ([noc.md](noc.md)); for fabric router activity see
  [telemetry.md](telemetry.md).

## Pitfalls

- Host window: other traffic on the link in the window is counted. On a chip
  without PCIe, every host read goes over Ethernet and is counted (flag 8).
  With DRAM counters on too, each counts the other's reads.
- Snapshots cost tens of ms on a 16-link chip.
- Wrap: word counters 8.2 s on Blackhole (50 GB/s), 5.5 s on Wormhole
  (12.5 GB/s); `RXQ_BYTE_CNT` 86 ms. Flagged windows are lower bounds.
- Under fast dispatch there are no per-program rows; run totals are exact only
  if no register advanced a full period.
- Per-program `FW_` rows of short programs on Blackhole are usually stale; the
  firmware values are exact over seconds.
- Receive counters of the far chip are read when that chip's program ends.
- Not captured: the MAC statistics block (reads can clear counters the
  firmware relies on), back-pressure durations, per-lane SerDes errors.

## Arch support

| Arch | Queues | Firmware values |
|---|---|---|
| Wormhole | 2 TX + 2 RX, 16 B words | needs Ethernet firmware 6.14.0 or later |
| Blackhole | 3 TX + 3 RX, 96 B words | live-status block needs Ethernet firmware 1.5.0 or later |
| Quasar | register map unknown; option warns | - |

Source: `eth_counters.md`, "Support matrix".
