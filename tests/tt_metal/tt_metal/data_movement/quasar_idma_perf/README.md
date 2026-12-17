# Quasar IDMA Performance Sweeps (test ids 913-917, 919-921)

Bandwidth and latency of L1 -> L1 copies on one Quasar Tensix through the IDMA engine, with
NOC loopback writes as the reference. All points use one kernel,
`kernels/idma_perf_sweep.cpp`, run by the gtests in `test_quasar_idma_perf.cpp`
(fixture `QuasarIdmaPerf`).

## What is measured

Every DM thread of the kernel copies `num_tiles` tiles of `tile_size` bytes from its own src
region to its own dst region:

- **IDMA**: one IDMA transaction per tile, addresses from the hardware address generator
  (`push_both_addrgen_0()` + `issue_cmdbuf_0()`). The request VC auto-increments and wraps
  over the 8 IDMA VCs, so transactions round-robin across the 8 IDMA engines; each thread
  starts on a different VC. Optionally `MAX_BYTES_IN_PACKET` splits every tile into packets,
  and the request VC then advances per packet, spreading one tile over several engines.
- **NOC**: `noc_async_write` of each tile to the core's own L1 (loopback), completed by
  `noc_async_write_barrier`.
- **Pipelined**: every tile is issued, then one wait for completion (throughput).
- **Serialized**: every transaction is waited for before the next is issued, so one
  transaction is in flight and `cycles / tiles` is the latency of one transaction.

Timing is `rdcycle` on the DM core (overlay clock), taken by thread 0 between two
`sync_threads()` barriers around the copy loop. Bandwidth is
`threads * tiles * tile_size / cycles` in bytes per DM cycle. The kernel writes the cycle
count to L1. The host checks `dst == src` for every thread, and that each thread saw all of
its tiles land by the time the completion wait returned. A point that fails either check
fails the gtest.

| Test id | gtest | What |
|---------|-------|------|
| 913 | `IDMA_Sweep_SingleCore` (+`_LargeTiles`) | pipelined IDMA, 1 DM core, tile 16 B .. 64 KB |
| 914 | `IDMA_Sweep_AllCores` (+`_LargeTiles`) | pipelined IDMA, 6 DM cores (DM2..DM7), tile 16 B .. 64 KB |
| 915 | `IDMA_PacketSweep_SingleCore` (+`_LargeTiles`) | pipelined IDMA, 1 DM core, every `MAX_BYTES_IN_PACKET` from 16 B (1 KB for tiles >= 8 KB) up to the tile size, VC per packet |
| 916 | `IDMA_PacketSweep_AllCores` (+`_LargeTiles`) | as 915 with 6 DM cores |
| 917 | `IDMA_Serialized_SingleCore` (+`_LargeTiles`) | one IDMA transaction in flight, default packet size and every packet size |
| 919 | `NOC_Serialized_SingleCore` (+`_LargeTiles`) | one NOC loopback write in flight, default and every packet size |
| 920 | `NOC_Sweep_SingleCore` (+`_LargeTiles`) | pipelined NOC loopback writes, 1 DM core |
| 921 | `NOC_Sweep_AllCores` (+`_LargeTiles`) | pipelined NOC loopback writes, 6 DM cores |

DM0 and DM1 run the runtime, so 6 DM cores is the most a user kernel gets. Each point uses
100 tiles per thread, capped at 192 KB per thread (96 KB for the packet and serialized
sweeps). The `_LargeTiles` gtests (8 KB .. 64 KB) share a 1152 KB budget (576 KB for packet
and serialized) across the threads, so a 64 KB point has between 3 and 18 tiles. With so few
tiles, ramp-up and drain are a visible part of the time: the same 1-core 64 KB unsplit copy
measures 92 B/cycle with 18 tiles (913) and 69 B/cycle with 9 tiles (915). The large tiles
run as separate gtests so every emulator session stays under the 180 s wall-clock cap.

## Results (emu-quasar-1x3, aether `release_Quasar_A0_1.0.0_v2026.W39.0`)

- **Pipelined IDMA reaches 110-119 B/cycle** (86-93 % of the 128 B/cycle limit of 8 engines x
  16 B/cycle) for 2-16 KB tiles, and 100-107 B/cycle at 1 KB. Below that it is issue-bound at
  about 7.4 DM cycles per transaction from one core (16 B: 2.1 B/cycle). Six cores issue
  about 6x faster, so they help small tiles (16 B: 7.6, 128 B: 58 B/cycle) but add little
  once tiles reach 1 KB.
- **IDMA vs NOC loopback, pipelined:** NOC issue costs about 22 DM cycles per write and
  plateaus at 55-60 B/cycle from 2 KB tiles up, with 1 or 6 cores. IDMA moves 2.5-3x more for
  tiles up to 512 B, about 2x more for 1-16 KB, and 1.5x more for unsplit 64 KB tiles.
- **Large tiles need packetizing.** An unsplit transaction goes to one engine, so with few
  tiles in flight bandwidth drops for the largest tiles (1 core: 32 KB = 91-108,
  64 KB = 69-92 B/cycle; 6 cores: from 16 KB).
  `MAX_BYTES_IN_PACKET` = 2 KB with the request VC advancing per packet holds 117 B/cycle
  flat for 8-64 KB tiles (+10 % at 16 KB, +69 % at 64 KB). With 6 cores, the best packet
  size is 1-8 KB (+25 to +31 % at 16-64 KB).
- **Small tiles must not be split.** The packetizer costs about 5 DM cycles per packet per
  issuing core, so a packet of P bytes caps one core at about P/5 B/cycle. Splitting a
  <= 4 KB tile never helps (the best split is within 2 % of no split).
- **One transaction in flight:** IDMA latency is 54 DM cycles for <= 64 B and NOC is about
  100. Unsplit IDMA is faster up to 512 B and even at 1 KB. An unsplit IDMA transaction is
  capped at one engine (16 B/cycle), so from 2 KB the NOC wins (64 KB: NOC 54 vs IDMA
  15.7 B/cycle). Splitting into 256 B-1 KB packets (8 KB at 64 KB) with the VC per packet
  spreads one transaction over the engines. IDMA then beats the NOC at every size:
  4 KB = 35 vs 24, 64 KB = 102 vs 54 B/cycle. Splitting NOC writes changes nothing.

Caveats:

- These are emulator numbers.
- The emulator runs the reset-default L1 hash, not the performant hash silicon uses.
  An earlier (2026-09) run with a temporarily patched performant-hash harness changed IDMA
  results by at most a few percent. The NOC serialized 64 KB point, however, was 162
  B/cycle there against 54 B/cycle here. Treat the NOC bulk-bandwidth numbers as a lower
  bound.
- Cycles are DM (overlay) cycles, not NOC cycles (nominally 2 GHz vs 1.35 GHz).

## Running

`emu-quasar-1x3` has no fast-dispatch cores, so run with slow dispatch.
`TT_METAL_SIMULATOR` is the path of the emulator build, not `1`.

```bash
export TT_METAL_SIMULATOR=<path>/emu-quasar-1x3 TT_METAL_SLOW_DISPATCH_MODE=1
./build/test/tt_metal/unit_tests_data_movement --gtest_filter="QuasarIdmaPerf.IDMA_Sweep_SingleCore:QuasarIdmaPerf.IDMA_Sweep_AllCores"
```

Bring-up of the emulator takes 70-130 s of the 180 s session cap. The batches in
`tests/scripts/quasar/quasar_regression_tests.yaml` each take 20-60 s of test time.

Every gtest writes its points to `$TT_METAL_HOME/generated/quasar_idma_perf/<name>.csv`. Plot
all of them with:

```bash
python tests/tt_metal/tt_metal/data_movement/quasar_idma_perf/plot_idma_perf.py \
    [--csv-dir $TT_METAL_HOME/generated/quasar_idma_perf] [--out-dir <dir>]
```

which writes, each with a CSV of the plotted values:

| Figure | Tests | Content |
|--------|-------|---------|
| `Quasar IDMA vs NOC Bandwidth` | 913, 914, 920, 921 | pipelined bandwidth vs tile size, IDMA vs NOC, 1 and 6 cores |
| `Quasar IDMA Packet Size Sweep` | 915, 916 | heatmap of bandwidth over tile size x `MAX_BYTES_IN_PACKET`, best per tile size outlined |
| `Quasar IDMA Optimal Packet Size` | 915, 916 | best packet size per tile size against no split |
| `Quasar IDMA vs NOC Serialized` | 917, 919 | one transaction in flight: latency per transaction and bandwidth |
