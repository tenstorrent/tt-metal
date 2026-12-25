# Prefill

Status: single layers verified against the fp32 goldens (0, 1, 3, 7, 27, 51 on 256 tokens; 0 and 3 on 3008 tokens). Speed
not worked on yet. Numbers are marked measured or computed.

## Floors (computed, `tt/prefill_floor.py`)

Per chip, 52 layers, bfp8 weights, HiFi2 (32 cycles per tile matmul), 110 cores at 1.35 GHz, 510 GB/s (measured rate),
weights read once per 512-token chunk (128-token chunk for the first line). ms.

| tokens | FPU weights matmuls | FPU attention | weight reads | KV reads | floor = max(FPU, DRAM) |
|---|---|---|---|---|---|
| 128 | 5.3 | 0.0 | 13.2 | 0.0 | 13.2 |
| 4096 | 170.6 | 4.8 | 105.6 | 0.3 | 175.4 |
| 32768 | 1365.2 | 128.4 | 844.7 | 9.8 | 1493.6 |
| 131072 | 5460.7 | 1644.9 | 3378.8 | 126.7 | 7105.6 |
| 1048576 | 43685.4 | 97389.2 | 27030.3 | 7528.1 | 141074.6 |

LoFi halves the FPU columns and HiFi4 doubles them. The exp of the attention weights (8 tiles per query row and KV tile
row) is not in the table. The program has 104 matmul cores, so its own FPU bound is 110/104 = 1.06x the floor.

## Design

One program per chip loops over all layers for a chunk of 128 R tokens (R tile rows per core; buckets R = 1, 2, 4).

- 104 matmul cores = 4 teams x 26 weight streams. A stream's tiles are read from DRAM once, by the first core of a chain
  of four (one core per team), and forwarded core to core. Same DRAM tensors as decode, no second copy.
- A team holds R tile rows; core s holds 8 of the 208 residual columns (fp32). Each matmul is a SUMMA: the owner of a
  K block multicasts it to its team, every core multiplies it with its own weight columns.
- Norms: per-core sums of squares, reduced and multicast within the team.
- Attention: core s < 24 has head s / 3 and the KV blocks with logical position % 3 == s % 3. All KV, the chunk's own
  included, is written to DRAM first and comes back through one broadcaster core, so a resumed prefill runs the same
  arithmetic as a full one.
- All-reduce over the ring: bf16 reduce-scatter + all-gather through 4 fabric cores (2 links x 2 directions).
- Remaining cores: 4 fabric, 1 KV broadcaster, 1 unused.

| stage (per layer) | cores | tile matmuls per tile row | bytes from DRAM (bfp8) |
|---|---|---|---|
| q, k, v, gate columns | 96 | 14976 | 16.3 MB |
| attention | 96 (+ 1 broadcaster) | 64 per visible KV tile row | 34816 B per KV block |
| o_proj | 104 | 6656 | 7.2 MB |
| gate + up | 104 | 64896 | 70.6 MB |
| down | 104 | 32448 | 35.3 MB |
| 2 all-reduces | 4 fabric cores | - | - |

## Ethernet link (measured, `tests/test_prefill_link.py`)

GB/s per direction and link, one worker core per direction.

| packet | write only | write + atomic, flush=0 | write + atomic, flush=1 |
|---|---|---|---|
| 8 KB | 21.5-22.7 | 22.4 | 14.7 |
| 4 KB | ~18 | 15.5 | 9.1 |

One worker driving both directions gets ~18 GB/s each. Multicasting whole partials costs 3 units of traffic per link
against 1.75 for reduce-scatter + all-gather, hence the choice above.

## Accuracy of one layer (measured, `tests/test_prefill_layer.py`)

bfp8 weights and KV, HiFi2 matmuls, fp32 residual, bf16 activations, input = the reference's layer input. The four chips
return identical bits. "Update" is output minus input. K and V are read back from DRAM, worst of chips 0 and 2.

| layer | tokens | R | output rel. error | gain - 1 | update rel. error | K | V |
|---|---|---|---|---|---|---|---|
| 0 (sliding) | 256 | 2 | 5.6e-3 | -6e-4 | 5.4e-3 | 1.0e-2 | 9.9e-3 |
| 1 (sliding) | 256 | 2 | 5.7e-3 | -7e-4 | 8.1e-3 | 8.2e-3 | 1.1e-2 |
| 3 (global) | 256 | 2 | 4.9e-3 | -6e-4 | 8.4e-3 | 8.4e-3 | 1.1e-2 |
| 7 (global) | 256 | 2 | 4.4e-3 | -4e-4 | 6.6e-3 | 9.9e-3 | 1.2e-2 |
| 27 (global) | 256 | 2 | 5.7e-3 | +2e-4 | 1.5e-2 | 1.2e-2 | 1.1e-2 |
| 51 (global) | 256 | 2 | 6.0e-3 | +5e-4 | 1.2e-2 | 1.1e-2 | 1.6e-2 |
| 0 (sliding) | 3008 in 6 chunks | 4 | 5.3e-3 | -7e-4 | 5.7e-3 | 9.7e-3 | 9.7e-3 |
| 3 (global) | 3008 in 6 chunks | 4 | 4.6e-3 | -4e-4 | 8.6e-3 | 8.9e-3 | 1.2e-2 |

Not separated yet: how much of this comes from bfp8 weights and how much from HiFi2 and bf16.

## Stage times, first version (measured, layer 0, median over the cores, us)

R = 4: last chunk of 3008 tokens. R = 1: second chunk of 256 tokens. FPU = the stage's tile matmuls per core x 32 cycles.

| stage | R = 4 | FPU, R = 4 | R = 1 | FPU, R = 1 |
|---|---|---|---|---|
| pre-attention norm | 16 | - | 8 | - |
| q, k, v, gate columns | 457 | 59 | 109 | 15 |
| scatter to the attention cores | 14 | - | 4 | - |
| attention, KV write and read | 157 | | 114 | |
| o_proj | 128 | 24 | 44 | 6 |
| all-reduce | 116 | - | 72 | - |
| post + pre norm | 45 | - | 11 | - |
| gate | 491 | 118 | 162 | 30 |
| up | 472 | 118 | 221 | 30 |
| down | 451 | 118 | 187 | 30 |
| all-reduce | 215 | - | 73 | - |
| post norm + output write | 57 | - | 14 | - |
| layer | about 2620 | | about 1019 | |

## Attempts

| what | expected | measured |
|---|---|---|
