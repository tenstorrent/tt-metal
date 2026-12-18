# In-program TP4 reduction

The layer API in `fabric.py` keeps the serving mesh at 1×4 and opens one 1D sender in each direction on both physical links. On this QB2 auto-discovery orders the four ranks around the perimeter of a square. Each of two transport workers handles 36 channel tiles. The two data movement processors send the same local FP32 rows to different neighbors. They then relay disjoint halves of the opposite neighbor's rows. The workers pull all four rank slots into CB4 and the SFPU adds (rank 0 + 1) + (rank 2 + 3) in that order on every chip. No intermediate result is rounded to BF16.

The sender reuses the in-tree Qwen Flash Next connection and barrier primitives. Program semaphores 3 and 4 connect transport and local workers. The `Fabric` instance owns three global semaphore words per phase on each transport worker and must remain live through trace replay. The caller publishes one tile to CB16, consumes CB17, and only then starts the next phase. The transport resets the exchange counts before exit. This protects shared scratch across phases and trace replays.

## Isolated measurements

| Valid rows | Payload bytes per link and direction per phase | Payload floor per phase at 50 GB/s (µs) | Measured two-phase probe (µs) |
|---:|---:|---:|---:|
| 1 | 6,912 | 0.138 | 21.056 |
| 16 | 110,592 | 2.212 | 64.447 |
| 32 | 221,184 | 4.424 | 118.017 |

The bound counts one local stripe and one half-stripe forwarded to the diagonal. It excludes startup, two-hop dependency, barriers and the transfer between transport and compute cores. The traced measurement also includes a DRAM read of synthetic inputs, an FP32 copy and a DRAM result write at each phase. The relatively large full-batch gap merits measuring larger packets and the worker-to-transport NoC traffic separately in the layer.

Run on 2026-12-18 under `tools/job.py` at e30da49c7d with module `models.autoports.thinkingmachines_inkling_2_mini.tt.fabric_probe` and default arguments. All valid elements across 4 chips × 72 producer tiles × 2 phases had maximum absolute error 0.0 for all three sizes. Each comparison ran in eager mode, after trace timing, and after each of four further replays with changed input tensors.

| Attempt | Estimated hours | Actual hours including queue | Outcome |
|---|---:|---:|---|
| 2553aed9c71 | 1.00 | 0.10 | Mesh discovery rejected the assumed linear physical ordering. |
| f2a002088f8 | 0.20 | 0.11 | Reworked for perpendicular directions on a square. JIT lacked the tile register API include. |
| e30da49c7d | 0.10 | 0.085 | Added the register API header. Passed all changed-input and replay checks. |
