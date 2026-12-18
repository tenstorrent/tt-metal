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
