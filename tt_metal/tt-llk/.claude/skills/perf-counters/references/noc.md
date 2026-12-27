# NoC interface counters, NoC event trace, NoC debug dump

Sources on main: `tt_metal/tt-llk/docs/performance_counters/noc_counters.md`,
`tt_metal/tt-llk/docs/performance_counters/performance_counters.md`
("Other counter families"), `tt_metal/tt-llk/tools/include/perf_counters/noc_counters_*.h`,
`tt_metal/tt-llk/tools/python/tt_llk_perf/noc_metrics.py`,
`docs/source/tt-metalium/tools/noc_debug_dump.rst`,
`tools/tracy/process_ops_logs.py`. Router counters: [router.md](router.md).

## What it is

The NoC interface unit (NIU) of each tile counts the requests and data words
that pass through it, one set per NoC. The counters are 32-bit, shared by the
whole tile, and never reset, so a capture is a delta modulo 2^32. Any core of
the tile can read them with plain loads. They count events, requests and data
words, never stalls.

- `MST_*` counters: what this tile issued. `SLV_*`: what it served for others.
- Groups: MASTER (mask 1), SLAVE (2), ATOMIC (4):

| Group | Counters |
|---|---|
| MASTER | `MST_RD_REQ_SENT`, `MST_RD_DATA_WORD_RECEIVED`, `MST_NONPOSTED_WR_REQ_SENT`, `MST_NONPOSTED_WR_DATA_WORD_SENT`, `MST_POSTED_WR_REQ_SENT`, `MST_POSTED_WR_DATA_WORD_SENT` |
| SLAVE | `SLV_RD_REQ_RECEIVED`, `SLV_RD_DATA_WORD_SENT`, `SLV_NONPOSTED_WR_REQ_RECEIVED`, `SLV_NONPOSTED_WR_DATA_WORD_RECEIVED`, `SLV_POSTED_WR_REQ_RECEIVED`, `SLV_POSTED_WR_DATA_WORD_RECEIVED` |
| ATOMIC | `MST_NONPOSTED_ATOMIC_SENT`, `MST_POSTED_ATOMIC_SENT`, `SLV_NONPOSTED_ATOMIC_RECEIVED`, `SLV_POSTED_ATOMIC_RECEIVED` |

- A data word (flit) is 64 B on Blackhole, 32 B on Wormhole, 256 B on Quasar.
  The largest request packet is 16 KiB on Blackhole, 8 KiB on Wormhole.

Two related tools:

- **NoC event trace**: the device profiler records every NoC call a kernel
  issues (type, source, destination, size). tt-npe turns the trace into link
  and congestion numbers. Event types are in
  `tt_metal/hw/inc/internal/profiler/noc_event_profiler.hpp`.
- **NoC debug dump**: compares the traced calls with barriers and reports
  issues such as a missing write barrier at kernel end
  (`noc_debug_dump.rst`).

## What it is for

- How many bytes a tile read and wrote over the NoC in one launch, and how many
  others moved with it.
- How many requests, and bytes per request: is traffic split into small
  requests?
- Posted vs non-posted write mix, atomics.
- Per-op NoC link utilisation, multicast utilisation and congestion impact
  (event trace + tt-npe).
- Whether a NoC transfer never finished (hang triage, see
  [interpreting.md](interpreting.md)).

## Capture (metal)

```bash
export TT_METAL_PROFILE_NOC_COUNTERS=3      # 1 master, 2 slave, 4 atomic; "on" = master + slave
python -m tracy -r -m "pytest path/to/test.py"
```

- Values above 7 are refused. The option turns the device profiler on. The mask
  is part of the build key: changing it rebuilds firmware and kernels.
- Window on WH / BH: BRISC firmware reads start values before it starts the
  TRISCs and NCRISC; BRISC closes it after they finish. A launch where BRISC
  runs no kernel, or runs a dispatch kernel, publishes nothing. On Quasar DM0
  opens the window before the other cores start and captures even when it runs
  no kernel.
- Kernel reloads in one launch each publish a capture under the same run host
  id, told apart by timestamp.

NoC event trace and tt-npe:

```bash
python -m tracy -r -m --collect-noc-traces "pytest path/to/test.py"
# or by hand
export TT_METAL_DEVICE_PROFILER_NOC_EVENTS=1
export TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH=<report dir>   # optional
```

`--collect-noc-traces` sets both and runs tt-npe. tt-npe is imported from
`PYTHONPATH`; if it is missing a warning is logged and the utilisation columns
are not produced (`tools/tracy/process_ops_logs.py`).

NoC debug dump (experimental, no kernel change):

```bash
TT_METAL_NOC_DEBUG_DUMP=1 ./build/<your_app>
```

It cannot run together with watcher, profiler or DPRINT
(`docs/source/tt-metalium/tools/noc_debug_dump.rst`). It needs a
Tracy-enabled build (`ENABLE_TRACY=ON`); otherwise the variable is ignored
with a warning. It cannot be combined with `TT_METAL_TRACE_PROFILER` or
`TT_METAL_PROFILER_ACCUMULATE` (`tt_metal/llrt/rtoptions.cpp`).

## Capture (LLK)

```bash
PYTEST_ADDOPTS="--perf-noc-counters=MASTER+SLAVE" \
  bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --perf-counters --dump-perf-counters --run-tag eb-noc
```

- `--perf-noc-counters=GROUPS` takes a mask or `MASTER`, `SLAVE`, `ATOMIC`,
  `ALL` joined with `+` (Wormhole and Blackhole; refused on Quasar because the
  harness does not start DM0). `run_test.sh` has no flag for it; pass it in
  `PYTEST_ADDOPTS` and check for `NOC0` / `NOC1` banks in the counters CSV.
- BRISC reads the counters just before it releases the TRISCs and after they
  finish (`llk::perf::noc::capture`). The window is the whole launch, not a
  zone; the row has marker `LAUNCH`.
- Current perf tests move data only between L1 buffers of the tile, so counts
  are near zero apart from host polls.

Kernel-level status registers (software view, not a capture): the Blackhole
NoC API keeps issued counts in firmware globals (`noc_reads_num_issued`,
`noc_nonposted_writes_acked`) and barriers compare them with NIU status
registers such as `NIU_MST_RD_RESP_RECEIVED` and `NIU_MST_WR_ACK_RECEIVED`
(`tt_metal/hw/inc/internal/tt-1xx/blackhole/noc_nonblocking_api.h`). A kernel
can read these registers itself with `NOC_STATUS_READ_REG(noc, reg)`.

## Outputs

- Markers 9100 (header) and 9101.. (one per counter pair) in
  `profile_log_device.csv`, same timestamp.
- `noc_counters_report.csv`: one row per launch, core and NoC; columns device,
  run host id, core x, core y, RISC, record time, noc, word_bytes, the named
  counters and metrics. No file when the option is off.
- tt-npe columns in `ops_perf_results.csv`: `NOC UTIL (%)`,
  `MULTICAST NOC UTIL (%)`, `DRAM BW UTIL (%)`, `DRAM BW UTIL PER CTRL (%)`,
  `ETH BW UTIL (%)`, `NPE CONG IMPACT (%)`. The TT-NN Visualizer shows the
  trace in its NPE tab.
- LLK: banks `NOC0`, `NOC1` with counter names and byte totals; the `.cycles`
  column is empty because NIU counters have no reference.
- NoC debug dump: console summary only.

## How to read it

- Bytes: a transfer of n bytes to address a takes
  ceil(((a % F) + n) / F) words of F bytes. Words x F is exact for aligned
  transfers and an upper bound otherwise.
- Metrics (`compute_noc_metrics`): `noc_issued_read_bytes`,
  `noc_issued_write_bytes`, `noc_served_read_bytes`, `noc_served_write_bytes`,
  `noc_bytes_in` (issued reads + served writes), `noc_bytes_out` (issued writes
  + served reads), request counts, bytes per issued request.
- Bandwidth: bytes divided by the launch's device time from the profiler. Main
  gives no NoC peak to compare with; use tt-npe's `NOC UTIL (%)` for a
  utilisation figure.
- Bytes per request saturates at the packet size. A low value means many small
  requests. Request counts are not API call counts: hardware splits large
  requests.
- An inline write is one write request and no data word at the issuer, one
  data word at the target.
- A counter that does not move means no such event, not how long a core waited.

Worked example (`noc_counters.md`, "Reading the markers on the host"):
`metal_example_eltwise_binary`, 64 tiles of 2 KiB per buffer, core (0,0) on
Blackhole: reads 2 x 128 KiB on NoC 0 (`MST_RD_REQ_SENT` 128,
`MST_RD_DATA_WORD_RECEIVED` 4096 = 256 KiB at 64 B), writes 128 KiB on NoC 1
(`MST_NONPOSTED_WR_REQ_SENT` 64, `MST_NONPOSTED_WR_DATA_WORD_SENT` 2048).

## What you can do with it

- Compare bytes in and out per core with the traffic the op should move. A
  large excess means re-reads.
- Low bytes per request: batch into larger transfers, up to the packet size.
- High `SLV_*_WR_*` on a short op is likely dispatcher writes, not kernel
  traffic; do not optimise on it.
- tt-npe utilisation and congestion: find hot links and rebalance core
  placement or DRAM bank assignment.
- NoC debug dump: add the missing barrier it reports.

## Pitfalls

- 32-bit wrap: about 3 s / 256 GiB on Blackhole, 4 s / 128 GiB on Wormhole at
  one flit per clock. Longer launches alias silently.
- The window includes everything the NIU serves: under fast dispatch, writes
  for later programs (launch message, runtime args, binaries), profiler DRAM
  pushes and host reads land in the SLAVE write counters. MASTER and SLAVE read
  counters are not affected.
- With `TT_METAL_PROFILE_PERF_COUNTERS` on as well, the NoC marker writes move
  the Tensix L1 counters; the runtime warns.
- LLK harness: host polls add one slave read request and one data word on NoC 1
  per poll to every `LAUNCH` row; they are not subtracted. On Wormhole the NoC
  option can shift some Tensix counter values (the same every run).
- Reading `MST_RD_DATA_WORD_RECEIVED` is marked unsupported in the ISA
  documentation; it was checked on a Blackhole card, not on Wormhole.
- Ethernet tiles are not captured.

## Arch support

| Arch | NIU counters | Reader | LLK harness |
|---|---|---|---|
| Wormhole | 2 NoCs | BRISC | yes |
| Blackhole | 2 NoCs | BRISC | yes |
| Quasar | 1 NoC | DM0 | refused |

Source: `noc_counters.md`, "Support matrix"; `performance_counters.md`.
