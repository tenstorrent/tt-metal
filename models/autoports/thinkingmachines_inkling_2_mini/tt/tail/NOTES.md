# Embedding and output projection

## Design before the device probe

- Each call processes 1–32 rows. Embedding indexes the replicated BF16 table with the device token ID, then applies weighted RMS norm in FP32 on the pack RISC vector unit. One worker per token keeps reductions independent across the batch. The table uses 926,318,592 bytes per chip. Reads (ID page, embedding and FP32 gamma) plus FP32 output total 23,168 bytes per row, at least 0.045 µs per row at 512 GB/s. Expect synchronization, launch and vector arithmetic to dominate.
- A single output program reads the four completed blocks and last partial block from separate FP32 buffers. One producer per row computes normalized block attention and final weighted RMS norm using the same FP32 vector code as the layers. It multicasts BF16 rounded hidden rows to all 72 cores using rectangles over translated worker coordinates. Diagnostic runs also store the FP32 hidden rows directly to DRAM before rounding.
- Each chip owns 50,016 columns of the output projection (1,563 tiles). The final six padded logits are excluded at host readback and must be excluded by a device sampler. No cross-chip reduction is needed. Stream the checkpoint's BF16 weights with the reduction dimension contiguous. Reuse the local hidden tiles for 21–22 columns of tiles per core. Accumulate in FP32 with HiFi4, apply 30 tanh(x/30), and store only the active rows in FP32.
- Per chip, streaming 230,473,728 bytes once costs at least 450.14 µs at 512 GB/s, or 577.54 µs at the measured 399.06 GB/s for 72 readers. Add 200,064 bytes of local output per row (0.39 µs floor). At 1,350 MHz the busiest worker has 22 × 72 × 64 cycles = 75.09 µs of matrix work, below the DRAM floor even for a full batch. The bound excludes the later host copy of 800,256 bytes per row across four chips.
- Compare the embedding, final hidden rows and logits to the 32-token FP32 reference at batches 1, 16 and 32. Record KL mean/p95 and top-1 agreement, time both launches under trace, and check the results after replay. This isolates the tail by injecting reference layer outputs.

Start 15:49:40 UTC. Estimate 1.0 agent hour for the initial implementation and probe, including shared hardware wait.

The first probe, 4c3c376c20, hit the 45 s watchdog while loading the two large weights before executing any kernels. Elapsed 0.13 h through triage. Estimate 0.12 h to bound each transfer to around 75 MB per chip, time sections and rerun. The projection splits each shard into three groups of 521 tiles. The embedding uses 16,384 rows per section.
