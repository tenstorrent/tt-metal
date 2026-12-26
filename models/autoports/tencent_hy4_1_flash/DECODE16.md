# Decode, bucket 16: design

Same items, table, DRAM image and step interface as the one-user program (`tt/kernels/dec*`); own kernels `tt/kernels/u_*`,
own host side `tt/decode16`. Math in rows: an activation tile is [16 users x 32], bf16 or fp32, users in rows.

## Floors (per chip, 512 GB/s nominal)
| Item | DRAM | Note |
|---|---|---|
| MoE half-layer | 13 us static + 1.94 us per distinct expert; 180-194 distinct for 16 unrelated texts (layers 1, 2, 5, 11) = 350-376 us | 80% of the step |
| SWA attention half-layer | 79 us | |
| Mix matrices and norm weights streamed (18 KB x 32 cores per item) | 1.2 us | see below |
| Matmul at 16 rows | static weights ~24 cycles per bfp8 tile = 26 us per SWA layer; experts HiFi2 | below the read time everywhere |

The read-ahead ring covers what is not reading: 38 slots of 16 KB per core = 39 us of the bank's rate (26 before the host's engram
rows moved to one core). Latencies between
stages cost nothing while they fit in it: X -> experts' ids (~20 us) and the boundary (~25 us) are designed for that, not for
the one-user program's ~17 us.

## What 16 times the data changes against the one-user program
| One user | 16 users | Why |
|---|---|---|
| 48 owners of 64 hidden values, mix matrix F resident (8 KB per item) | 32 owners of 96; F and the norm weights streamed from DRAM one item ahead | cores are needed for the user cores; 12.8 KB x 84 items = 1.07 MB would not leave room for 192 KB of partial sums |
| one root: sums, scalars, top-k beside it | 16 user cores, one per user: top-k, routing weights, HC scalars, engram gates | 16 x 9.4 us of top-k on one RISC; 896 scalars from every owner into one core |
| products of 12 rows per user | tiles of 8 users x 4 streams; matmuls compute all pairs, the SFPU keeps each user's own block | one call does 8 users |
| lanes receive and hand out | lanes only send; packets land in the core that uses them on the remote chip | 96 KB through two cores twice |
| experts' sum all-gathered | each quarter goes only to the chip that uses it | 12 KB instead of 48 KB per peer |
| expert k of a user -> reader k % 4 | expert id -> reader id % 4, ascending ids | a user's sum must not depend on the neighbours. Cost: busiest reader 1.12x, busiest NoC pair 1.045x of the mean |

## Cores (110)
32 W (readers + matmuls), 32 owners, 16 user cores, 1 hub (the only multicast sender, query norm, rotary values; the same core as
the one-user program's root, because the host's engram loop writes to it), 2 lanes,
16 reserved for the sliding-window K cores, 11 spare (sparse attention).

## Engram rows
The host writes flag and rows to the hub only (`EVR + g EVS`); its own multicasts have no path reservation and can deadlock with the
dispatcher's. The hub waits for the feed number (all bits set: the host's loop has ended) and sends the 48 KB of the layer at hand to
all cores at `EVB`, a different address than its own copy. Each W core lays out its chip's quarter as tiles.

## State and constants
Constants: weight images and boundary constants in DRAM; tables, biases, query norms in L1 (reloaded with the program). State
kept in L1 between steps: running counters, step header, V only within a step. Rings and page tables belong to the attention blocks.

## Hours
| Item | Estimated h | Actual h | Expected gain | Measured |
|---|---|---|---|---|
