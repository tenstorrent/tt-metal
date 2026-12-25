# Platform probes (QB2, 4 x p300c, mesh 1x4), 2026-12-25

Checkout fed06402716 + the probes of this commit; firmware 19.8.1.0, KMD 2.10.0. AICLK 1350 MHz on chip 0 through
the DRAM read runs (sysfs `tt_aiclk`, every 5 ms; 800 with the device closed); NOT measured under a compute (matmul) load.
One open logged 1337 MHz. Times are the chip's wall clock
(`get_timestamp()`) / 1.35 GHz; numbers are medians over rounds, and equal on the 4 chips unless a range is given.
Run: `tools/djob.sh -- python tools/probes/<probe>.py`.

## a. Platform (`a_info.py FABRIC_1D_RING`)
| | |
|---|---|
| worker grid | 11 x 10 = 110 on every chip; logical (0,0) = NoC (1,2) (translated coordinates) |
| logical columns 0-5 / 6-10 | west / east of the DRAM column at physical x = 9; column 0 is physical x = 1, column 6 is x = 10 on all 4 chips (the harvested columns differ in between) |
| DRAM bank -> worker, NOC0 | b0 (0,9) b1 (0,0) b2 (0,7) b3 (0,3) b4 (6,9) b5 (6,1) b6 (6,6) b7 (6,4) |
| DRAM bank -> worker, NOC1 | b0 (0,0) b1 (0,8) b2 (0,2) b3 (0,5) b4 (6,0) b5 (6,8) b6 (6,2) b7 (6,5) |
| free DRAM per chip | 8 x 4,272,341,376 B (31.83 GiB) with no trace region; the largest single tensor takes all of it (4,271.9 MB per bank tried) |
| L1 per core for buffers + CBs | 1,460,224 B (default 69 KB kernel-config ring), L1 top 1,572,864 |
| mesh | `P300_X2`; tt-metal's default descriptor `p300_x2` (physical 2x2). Mesh columns 0,1,2,3 = fabric nodes D0,D1,D3,D2: a physical RING, 0-1-2-3-0, 2 links per hop, wrap 3-0 included |
| fabric | `FABRIC_1D_RING` works (multicast over 2 hops round the corners, both ways). Default payload 4352 B, settable up to 15232 (`FabricRouterConfig.max_packet_payload_size_bytes`) |

## b. DRAM reads (`b_dram.py`, checked by `b_check.py`; reusable `kernels/dram_stream.hpp`)
Contiguous streams, 16 KB bursts, one transaction id per burst, 4 bursts in flight. `b_dram.py` places the readers
(`place(n0, n1, "same")`: n0 readers per bank on NOC0, n1 on NOC1, beside the DRAM column).

| readers | NOC0 + NOC1 per bank | GB/s per chip |
|---|---|---|
| 8 | 1 + 0 (or 0 + 1 with the reader at the far end of the other half, "wrap") | 509-511 |
| 16 | 1 + 1 / 2 + 0 / 0 + 2 | 511 / 433-455 / 307-318 |
| 24 | 2 + 1 / 1 + 2 / 3 + 0 / 0 + 3 | 510-512 / 427 / 410 / 236-241 |
| 32 | 3 + 1 / 2 + 2 / 4 + 0 / 1 + 3 / 0 + 4 | 509-511 / 489-511 / 467-470 / 412-432 / 252 |

- 509-511 GB/s = the 512 GB/s nominal. Checked: every burst's first / middle / last word compared with a pattern (0
  wrong), 40 passes over 16 MB per bank, and the host clock agrees (504-507 GB/s with the launch included). Pure
  streaming, nothing else on the NoCs, no compute.
- In flight per reader (32 readers, 2 + 2): 2-4 bursts 486-507, 6: 484-496, 8: 474-484, 12: 439. 4 KB bursts x 8: 464-489;
  8 KB x 8: 452-455.
- At most one NOC1 reader per bank unless paired 2 + 2; NOC1-heavy splits are slow.
- With 2 + 2 or 3 + 1 the readers of one bank finish at different times (NOC1's one reader at half time in 3 + 1).

## c. NoC (`c_noc.py`, `c_noc.py x`, `c_noc.py runs`)
From the agreed start to the last receiver seeing the flag; data multicast linked with a 4 B flag multicast.

| | path reservation (the API default) | without (`multicast_path_reserve=false`) |
|---|---|---|
| multicast to 110 cores, 64 B | 0.57-0.60 us | 0.31-0.33 us |
| 6 KB | 0.65-0.68 | 0.37-0.39 |
| 12 KB | 0.72-0.75 | 0.44-0.47 |
| 6 / 12 KB to an 8x4 box, root in its corner, NOC0 | 0.42 / 0.50 | - |
| 6 / 12 KB to 32 scattered readers as 20 row runs | 4.8-5.4 / 6.3-7.0 | 2.1-2.2 / 3.6-3.7 |
| 6 / 12 KB to 32 cores by unicasts | 3.1 / 5.4 | |
| barrier 50 cores, flat (atomics to one core + multicast) | 1.05 | 0.77 |
| barrier 50 cores, row tree | 0.83 | 0.55 |
| barrier 110 cores, flat / row tree | 1.61 / 0.84 | - / 0.55 |

- Scattered receivers: multicast once to the full box and reserve that L1 address on every core of it.
- Without the reservation two multicasts that cross can deadlock: only with ONE multicast sender at a time on that NoC,
  and the dispatcher's own multicasts were not tested against it (these programs ran alone, not back to back).
- Gather into one core (31 pieces + atomics, 8x4 box): 64-256 B 0.60-0.65 us, 512 B 0.69-0.71, 1 KB 0.92.
- Semaphore round trip: neighbours 0.19 us, opposite corners 0.27 us. An atomic costs its receiver ~8-10 ns.

## d. Fabric (`d_fabric.py [payload]`; `kernels/fab_ring.hpp`, `d_ag.cpp`, `d_ar_*.cpp`)
FABRIC_1D_RING, persistent connections, each worker core holds one link (right + left connection). Every packet goes two
hops one way and one hop the other. Chained: step i+1 starts from step i's result, so time / steps = latency from the
input ready on all chips to the output ready on all chips.

| | us |
|---|---|
| one hop, 64 B / 4 KB | 1.09 / 1.25 |
| two hops, 64 B / 4 KB | 1.76 / 2.16 |
| all-gather, 1 core and link: 256 / 512 / 1024 / 2048 / 4096 B per chip | 1.71 / 1.72 / 1.76 / 1.85 / 2.03 |
| all-gather on 2 links, 2048 / 4096 B per chip (half per link) | 1.76 / 1.85 |
| **all-reduce 3072 bf16** (2 lane cores, 3 KB each, one packet; fp32 add on the lane) | **2.31** (lane 1: 2.21) |
| all-reduce 16 x 3072 bf16 (96 KB, 2 lanes), 4 KB packets, a counter bump per 3 packets and way | 7.9-8.0 |
| the same, 8 KB packets (payload 8192) | 7.4 |
| all-gather 48 KB per lane (= its transport), 4 KB / 8 KB packets | 5.7 / 4.9-5.3 |

- Of the 2.31 us: ~0.30 send, the 2-hop packet lands ~1.9 after the start, ~0.36 for the adds.
- Values checked exactly (integer patterns, 0 wrong). Slots are added in chip order, so the replicas are bitwise equal.
- Lanes were cores (5,0) and (6,0), with idle NoCs; no other placement was tried.
- One link, one hop, 112 KB streamed (the 1.1 us hop latency subtracted): 4 KB packets 26 GB/s, 8 KB 39 GB/s, 14 KB no better. A fused write + atomic with flush
  on EVERY packet halves that (4 KB: 10 GB/s): bump the counter only on the last packet of a group.
- 96 KB: 2-2.6 us are the adds of 24 tiles on each lane core; land the packets on more adding cores instead.
- Pitfall: packets sent round the two ways have no order between them: one counter per way (the first version read
  data that had not landed; the value check caught it).

## e. Consecutive programs in a trace (`e_gap.py [ring growth KB]`)
Last kernel end of program i to the first / last kernel start of program i+1, 110 cores, 8 programs.

| per-core kernel bytes | ring 69 KB (default) | 101 KB | 165 KB | 197 KB |
|---|---|---|---|---|
| ~1.3 KB x 2 | 0.60 / 0.76 us | 0.60 / 0.76 | 0.60 / 0.76 | 0.60 / 0.76 |
| 43 KB (5 kernels) | 2.6 / 2.7 | 0.60 / 0.76 | 0.60 / 0.76 | 0.60 / 0.76 |
| 84 KB (5 kernels, 60 args) | does not fit (TT_THROW) | 3.2 / 3.4 (max 6.2) | 3.3 / 3.5 (max 5.8) | 0.58 / 0.75 |
| 84 KB, 4 core groups with own binaries (334 KB to send) | does not fit | 23.5 / 23.7 | 23.5 / 23.7 | 0.58 / 0.75 behind a 100 us body, 7 behind a 20 us body |

- 0.6 us whenever TWO consecutive programs fit in the kernel-config ring together and the running program is longer than
  the next one's dispatch (~14-26 GB/s of kernel bytes); otherwise the whole load is waited for.
- The ring grows by what `worker_l1_size` takes from L1: `open_mesh_device(worker_l1_size=1460224 - extra)`.
- Pitfalls: generic_op's program cache ignores runtime-arg counts: a later program with equal kernels and MORE args is fatal
  (named_kernel_args.cpp); make the count part of the kernel (a define). A nop is 4 bytes (no compressed code).
