# NoC router counters

Sources on main: `tt_metal/tt-llk/docs/performance_counters/router_counters.md`,
`tt_metal/tt-llk/tools/include/perf_counters/router_counters_*.h`,
`tt_metal/hw/inc/internal/profiler/router_counters.hpp`,
`tt_metal/tt-llk/tools/python/tt_llk_perf/router_counters.py` and
`router_metrics.py`.

## What it is

Packet counters of the tile's NoC router, one per router port and virtual
channel (VC). They run freely; nothing in tt-metal resets them, so a capture
is a delta. Any core of the tile can read them with plain loads.

- Blackhole: 2 output ports, 16 VCs per port, one count per packet (the head
  flit). Only the lower word is read; deltas are modulo 2^32.
- Quasar: 4 output and 4 input ports; the count unit is unknown and not
  measured on silicon, so the option warns.
- A VC number is 4 bits (dateline, 2 class bits, buddy). Software picks VC 1
  for unicast writes, 4 for multicast writes, 5 for dispatch multicast writes
  (Quasar 1, 8, 9) (`router_counters.md`, "Virtual channel numbers").

## What it is for

- How many packets left the tile on each NoC, port and VC.
- A sanity check of the NIU request counts ([noc.md](noc.md)).
- Which port and VC a known transfer used on its first hop, for example
  whether multicast traffic used the multicast VC.

It is not a link map: only routers of tiles that run a kernel in the launch
are read, so routers along a cross-grid route do not report.

## Capture (metal)

```bash
export TT_METAL_PROFILE_ROUTER_COUNTERS=on          # all ports, 16 VCs summed per port
export TT_METAL_PROFILE_ROUTER_COUNTERS=0x30002     # both BH ports, VC 1 only
export TT_METAL_PROFILE_ROUTER_COUNTERS=0x1030012   # both ports, VC 1 and VC 4 kept apart
```

- Mask bits: 0-15 VCs, 16-23 ports (Blackhole output ports 1 and 2; Quasar
  out 1-4 then in 1-4), bit 24 keeps channels apart.
- `on` gives 4 values on Blackhole (2 NoCs x 2 ports), 8 on Quasar. At most 32
  values per capture; a mask with no channel, no valid port or more than 32
  values is refused.
- The option turns the device profiler on and is part of the firmware build
  key. Same reader and window as the NIU counters: BRISC on Blackhole, DM0 on
  Quasar.
- Wormhole has no router counters; the option is refused
  (`tt_metal/llrt/rtoptions.cpp`).

## Capture (LLK)

```bash
PYTEST_ADDOPTS="--perf-router-counters=ALL" \
  bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --perf-counters --dump-perf-counters --run-tag eb-router
```

- `--perf-router-counters=OPTION` takes the mask above or `ALL`, optionally
  `+PER_VC`; the word `on` is not accepted (Blackhole only). `run_test.sh` has
  no flag for it; pass it in `PYTEST_ADDOPTS` and check for `ROUTER0` /
  `ROUTER1` banks in the counters CSV.
- BRISC captures once per launch (`llk::perf::router::capture`), outside
  every zone; marker `LAUNCH`.

## Outputs

- Markers in `profile_log_device.csv`: one header `(noc count << 32) | option
  mask` and one per value pair `(v[2k+1] << 32) | v[2k]`, per-launch deltas,
  NoC 0 first, ports in table order, channels ascending. A capture is dropped
  whole if the profiler buffer has no room.
- `router_counters_report.csv`: device, run host id, core x, core y, RISC,
  record time, noc, port labels (`OUT_PORT1` or `OUT_PORT1_VC1`),
  `router_out_count`, `router_in_count`.
- Python: `router_counters.unpack_launch(header, pairs)`,
  `decode_router_launch("blackhole", launch)` (returns `count_kind`
  `HEAD_FLIT` or `UNKNOWN`), `router_metrics.compute_router_metrics(counts)`.

## How to read it

- A count is a packet, not bytes or flits. A 2 KiB write is one count.
- Worked check (`router_counters.md`, "Checking on a card"): in
  `metal_example_eltwise_binary` core (0,0) issues 128 read requests on NoC 0,
  so NoC 0 VC 1 shows at least 128 output counts; NoC 1 at least 64. The sum
  over all VCs is at least the VC 1 total; a few extra counts are expected.
  With every VC selected, they sit on the response channels (class 3, dateline
  variants VC 14 and 15), which fits the tile answering host polls, and on
  VC 9, a dateline variant of the request channel, whose extra counts are not
  attributed.
- To separate traffic kinds, select every VC that can carry it, including the
  dateline and buddy variants.

## What you can do with it

- Confirm unicast vs multicast VC choice for a transfer.
- Cross-check NIU request counts.
- For link-level utilisation use the NoC event trace and tt-npe instead
  ([noc.md](noc.md)).

## Pitfalls

- Self-transfers and pass-through packets are not measured. On Blackhole,
  responses and acks to this tile are not counted.
- The VC index can change hop by hop; do not attribute by VC beyond the first
  hop. Keep the default (channels summed) unless you know the transfer.
- Blackhole port 1 / port 2 direction (row or column) is not confirmed.
- Wrap: about 3 s per 2^32 on Blackhole.
- LLK harness: each host poll adds one packet out of router 1 on Blackhole.

## Arch support

| Arch | Router counters |
|---|---|
| Wormhole | none; option refused |
| Blackhole | 2 output ports x 16 VCs; metal and LLK harness |
| Quasar | 4 out + 4 in ports, count unit unknown, warns; LLK harness refuses |

Source: `router_counters.md`, "Support matrix".
