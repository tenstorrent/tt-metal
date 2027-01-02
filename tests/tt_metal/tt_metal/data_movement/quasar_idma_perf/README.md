# Quasar IDMA Performance Sweeps (test ids 913-917, 919-922)

Bandwidth and latency of L1 -> L1 copies on one Quasar Tensix through the IDMA engine, with
NOC loopback writes as the reference. All points use one kernel,
`kernels/idma_perf_sweep.cpp`, run by the gtests in `test_quasar_idma_perf.cpp`
(fixture `QuasarIdmaPerf`).

## What is measured

Every DM thread of the kernel copies `num_tiles` tiles of `tile_size` bytes from its own src
region to its own dst region. Both modes issue the same way, so they pay the same RISC-V cost:
the hardware address generator produces src and dst, and each tile costs one
`push_both_addrgen_0()` plus one command-buffer issue. The issue loop is the same five
instructions in both modes, in its own 128 B-aligned function (see Caveats).

- **IDMA**: one IDMA transaction per tile (`issue_cmdbuf_0()`), completion via
  `idma_acked_cmdbuf_0()`. The request VC auto-increments and wraps over the 8 IDMA VCs, so
  transactions round-robin across the 8 IDMA engines; each thread starts on a different VC.
  Optionally `MAX_BYTES_IN_PACKET` splits every tile into packets, and the request VC then
  advances per packet, spreading one tile over several engines.
- **NOC**: one non-posted NOC write per tile to the core's own L1 (loopback,
  `issue_write_cmdbuf_0()`) on the NOC write VC, completion via the command buffer's write-ack
  counter (`noc_nonposted_writes_acked_cmdbuf_0()`). `MAX_BYTES_IN_PACKET` is 8 KB unless the
  test sets it, as for `noc_async_write`. The command buffer is set up with the overlay
  command-buffer API, not the `noc_async_write` path, which costs about 22 DM cycles per
  write against about 7 here.
- **Pipelined**: every tile is issued, then one wait for completion (throughput).
- **Serialized**: every transaction is waited for before the next is issued, so one
  transaction is in flight and `cycles / tiles` is the latency of one transaction.

Each thread reads `rdcycle` on its DM core (overlay clock) right before its first issue and
right after its completion wait, inside the issue function. The `sync_threads()` barriers
before and after stay outside that window, and each issue function runs once with zero tiles
first, so it is in the instruction cache when timed. The kernel writes every thread's start
and end to L1. The host takes the interval from the earliest start to the latest end: the DM
harts share a cycle count, and their starts land within 60-80 cycles of each other. Bandwidth
is `threads * tiles * tile_size / cycles` in bytes per DM cycle. The host checks `dst == src` for every thread, and that each thread saw all of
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
| 922 | `Fixed2KPacket_Sweep` (+`_LargeTiles`) | pipelined IDMA and NOC, 1 and 6 DM cores, `MAX_BYTES_IN_PACKET` = 2 KB for every tile size (IDMA: VC per packet) |

DM0 and DM1 run the runtime, so 6 DM cores is the most a user kernel gets. Each point uses
100 tiles per thread, capped at 192 KB per thread (96 KB for the packet and serialized
sweeps). The `_LargeTiles` gtests (8 KB .. 64 KB) share a 1152 KB budget (576 KB for packet
and serialized) across the threads, so a 64 KB point has between 3 and 18 tiles. With so few
tiles, ramp-up and drain are a visible part of the time: the same 1-core 64 KB unsplit copy
measures 90 B/cycle with 18 tiles (913) and 69 B/cycle with 9 tiles (915). The large tiles
run as separate gtests so every emulator session stays under the 180 s wall-clock cap.

## Results (emu-quasar-1x3, aether `release_Quasar_A0_1.0.0_v2026.W42.0`, performant L1 hash)

- **Issue cost.** With one core, 100 small transactions take 670-690 DM cycles on the IDMA
  and 700-715 on the NOC, about 7 cycles each with the drain: the same five-instruction loop
  costs the same in both modes. Six cores together issue 600 IDMA transactions in about
  760 cycles, 5.4x one core, but 600 NOC writes take about 2490 cycles, 1.7x one core. For
  comparison, `noc_async_write` costs about 22 cycles per write.
- **Pipelined NOC loopback is the faster bulk path.** It reaches 144 B/cycle at 1 KB,
  183-196 for 2-4 KB and 216-221 from 8 KB with one core (six cores: 163 at 1 KB, 197-214
  for 2-4 KB, 219-221 from 8 KB), well above the 128 B/cycle limit of the 8 IDMA engines.
- **Pipelined IDMA reaches 108-114 B/cycle** (85-89 % of 8 engines x 16 B/cycle) for 2-16 KB
  tiles from one core, 104 at 1 KB, and 112-114 from six cores for 512 B-8 KB.
- **IDMA vs NOC.** With one core the two are within 5 % up to 512 B, where both are
  issue-bound. With six cores the IDMA wins for small tiles because its issue scales across
  cores: 3.3x the NOC up to 64 B, 2.9x at 128 B and 1.7x at 256 B. From 512 B with six cores
  and from 1 KB with one, the NOC wins: one core 1.4x at 1 KB, 1.7-1.8x at 2-4 KB, 1.9x for
  8-16 KB, 2.5x against unsplit 64 KB tiles (1.9x against the best split).
- **Large IDMA tiles need packetizing.** An unsplit transaction goes to one engine, so with few
  tiles in flight bandwidth drops for the largest tiles (1 core: 32 KB = 90-107,
  64 KB = 69-90 B/cycle; 6 cores: from 16 KB). `MAX_BYTES_IN_PACKET` = 2 KB with the request
  VC advancing per packet holds 113-116 B/cycle for 8-64 KB tiles (+13 % at 16 KB, +67 % at
  64 KB). With 6 cores, the best packet size is 1-8 KB (+8 to +32 % at 8-64 KB).
- **One packet size for every tile (922).** With `MAX_BYTES_IN_PACKET` = 2 KB everywhere, IDMA
  holds 107-116 B/cycle from 2 KB to 64 KB tiles from one core and 113-114 from six (64 KB:
  113 vs 90 default, 113 vs 92). Below 2 KB nothing is split and the numbers match the
  default within 2 %. 2 KB packets cost the NOC 6-11 % from 4 KB tiles up (one core: 183 vs
  196 B/cycle at 4 KB, 195-197 vs 216-221 from 8 KB; six cores: 197-198 vs 214-221): leave
  the NOC at its 8 KB default.
- **Small IDMA tiles must not be split.** The packetizer costs about 5 DM cycles per packet per
  issuing core, so a packet of P bytes caps one core at about P/5 B/cycle. Splitting a
  <= 4 KB tile gains at most 5 % over no split.
- **One transaction in flight:** IDMA latency is 53-54 DM cycles for <= 64 B and NOC is 83.
  Unsplit IDMA is faster up to 512 B (85 vs 89 cycles). From 1 KB the NOC is faster (119 vs
  90 cycles), even against IDMA split into packets with the VC per packet: 4 KB = 37 vs 32,
  16 KB = 97 vs 67, 64 KB = 168 vs 99 B/cycle. Unsplit IDMA is capped at one engine
  (16 B/cycle). Splitting NOC writes changes little.

Caveats:

- These are emulator numbers.
- The emulator runs every clock at the same frequency, so a DM cycle is also a NOC cycle.
  On silicon the NOC runs at 1.35 GHz and the DM cores at 2 GHz, so NOC bandwidth per DM
  cycle there is up to 0.68x the numbers here (220 -> about 150 B/cycle). These tests do
  not establish the IDMA's clock domain.
- The runs use the performant L1 hash (`PERF_L1_HASH=1`, the tt-umd-simulators default).
  With the reset-default hash, NOC loopback plateaued at 56-60 B/cycle and the IDMA was
  within a few percent of the numbers here.
- The issue-bound numbers depend on where the issue loop lands in the binary, even with
  identical instructions. Across builds the same loop measured IDMA 7.5-8.3 and NOC
  7.8-9.2 cycles per transaction, and a function that straddled a 128 B boundary added
  about 110 cycles to every point. The kernel puts each loop, with its timestamps, in its
  own 128 B-aligned function that fits in one 128 B block and warms it before timing, so
  both modes see the same layout. Within one build, reruns agree within 2 %. The NOC
  write-ack wait and the IDMA ack wait are different instructions, though.

## Running

`emu-quasar-1x3` has no fast-dispatch cores, so run with slow dispatch.
`TT_METAL_SIMULATOR` is the path of the emulator build, not `1`.

```bash
export TT_METAL_SIMULATOR=<path>/emu-quasar-1x3 TT_METAL_SLOW_DISPATCH_MODE=1
./build/test/tt_metal/unit_tests_data_movement --gtest_filter="QuasarIdmaPerf.IDMA_Sweep_SingleCore:QuasarIdmaPerf.IDMA_Sweep_AllCores"
```

Use the emulator builds of tt-umd-simulators main (aether W42, performant L1 hash on by
default). Bring-up of the emulator takes 70-130 s of the 180 s session cap. The batches in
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
| `Quasar IDMA vs NOC 2KB Packets` | 922 (913, 914, 920, 921 dashed) | one packet size for every tile size, against the default |
