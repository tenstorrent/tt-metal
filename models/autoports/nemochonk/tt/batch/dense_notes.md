# Batched dense FFN

Started 2026-12-18 02:10:50 UTC. Estimate 0.5 agent hours implementation
and 0.5 for checks including a low-L1 output head. TP4 BF16 reads
2 × 3072² × 2 bytes per chip, 73.728 µs at 512 GB/s. The tensor FPU
floor at 24 readers, HiFi4, 1.35 GHz is 96² × 2 × 16 / (24 × 1350) =
9.10 µs per 8-row group. A 32-tile weight chunk with four buffers costs
256 KiB. Two input banks, one local conversion buffer and one output
buffer bring the total to 456 KiB per worker at B16 and three readers
per bank. Each worker pulls one contiguous 256-byte stripe per row, packs
tiny tiles once and shares them over NoC. The hidden activation uses the
same gather arrangement after the clamped ReLU². The 24 workers scatter
the resulting partials directly to row cores for the fused exchange.

## 02:21 UTC

All 16 cases at df0304bd38 (.work/1797560470-df0304bd38/output.log) passed
including equality of all four ranks and eager versus traced outputs.
Minimum PCC and maximum relative L2 were 0.9999955 and 0.003008 on
normalized inputs, 0.9999942 and 0.003521 on updates, 0.9999914 and
0.003381 on residuals. Gain ranged from 1.000023 to 1.002286. Median
traced times across layers 1/3/69/71 were 92.572, 94.456, 98.842 and
121.014 µs for B2/4/8/16, respectively 79.64%, 78.06%, 74.59% and 60.93%
of peak weight bandwidth. All include both wide operations and the TP4
reduction. Elapsed agent time through queue confirmation 0.18 h,
overlapping endpoint work.
