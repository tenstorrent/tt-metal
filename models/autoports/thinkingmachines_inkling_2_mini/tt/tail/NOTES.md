# Embedding and output projection

## Design before the device probe

- Each call processes 1–32 rows. Embedding indexes the replicated BF16 table with the device token ID, then applies weighted RMS norm in FP32 on the pack RISC vector unit. One worker per token keeps reductions independent across the batch. The table uses 926,318,592 bytes per chip. Reads (ID page, embedding and FP32 gamma) plus FP32 output total 23,168 bytes per row, at least 0.045 µs per row at 512 GB/s. Expect synchronization, launch and vector arithmetic to dominate.
- A single output program reads the four completed blocks and last partial block from separate FP32 buffers. One producer per row computes normalized block attention and final weighted RMS norm using the same FP32 vector code as the layers. It multicasts BF16 rounded hidden rows to all 72 cores using rectangles over translated worker coordinates. Diagnostic runs also store the FP32 hidden rows directly to DRAM before rounding.
- Each chip owns 50,016 columns of the output projection (1,563 tiles). The final six padded logits are excluded at host readback and must be excluded by a device sampler. No cross-chip reduction is needed. Stream the checkpoint's BF16 weights with the reduction dimension contiguous. Reuse the local hidden tiles for 21–22 columns of tiles per core. Accumulate in FP32 with HiFi4, apply 30 tanh(x/30), and store only the active rows in FP32.
- Per chip, streaming 230,473,728 bytes once costs at least 450.14 µs at 512 GB/s, or 577.54 µs at the measured 399.06 GB/s for 72 readers. Add 200,064 bytes of local output per row (0.39 µs floor). At 1,350 MHz the busiest worker has 22 × 72 × 64 cycles = 75.09 µs of matrix work, below the DRAM floor even for a full batch. The bound excludes the later host copy of 800,256 bytes per row across four chips.
- Compare the embedding, final hidden rows and logits to the 32-token FP32 reference at batches 1, 16 and 32. Record KL mean/p95 and top-1 agreement, time both launches under trace, and check the results after replay. This isolates the tail by injecting reference layer outputs.

Start 15:49:40 UTC. Estimate 1.0 agent hour for the initial implementation and probe, including shared hardware wait.

The first probe, 4c3c376c20, hit the 45 s watchdog while loading the two large weights before executing any kernels. Elapsed 0.13 h through triage. Estimate 0.12 h to bound each transfer to around 75 MB per chip, time sections and rerun. The projection splits each shard into three groups of 521 tiles. The embedding uses 16,384 rows per section.

The second probe, 3e5639a665, loaded all weights in under 6 s, and the B1 embedding matched exactly. A C++20 expression in the shared multicast header failed to compile with the C++17 device toolchain. Elapsed 0.084 h, including cooldown for the earlier timeout and queue wait. Estimate 0.06 h for the C++17 fix and rerun.

## Successful isolated probe

At 150bd0480ce, the C++17-compatible header from e0564fceb57 built successfully. Elapsed 0.045 h after the previous failure, including reset and waiting. Run under `tools/job.py` using module `models.autoports.thinkingmachines_inkling_2_mini.tt.tail.probe` with default options and the 32-token FP32 reference. Timings are medians of three sets of 64 launches in a trace, after warmup. Projection includes diagnostic hidden output. Host logit readback is outside the timing loop.

| Rows | Embedding (µs) | Projection (µs) | Weight GB/s | Max abs embedding | Max abs hidden | Max abs logits | KL mean | KL p95 | Top-1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.173 | 649.717 | 354.73 | 0 | 7.63e-6 | 0.02812 | 2.22e-6 | 2.22e-6 | 1.00 |
| 16 | 19.460 | 737.456 | 312.53 | 7.63e-6 | 3.05e-5 | 0.03674 | 1.11e-6 | 2.28e-6 | 1.00 |
| 32 | 22.193 | 814.914 | 282.82 | 7.63e-6 | 3.05e-5 | 0.03773 | 6.38e-7 | 2.11e-6 | 1.00 |

Logits were bitwise equal across batch sizes on the shared prefix and on eager versus replay. A CPU control rounding only the golden hidden tensor to BF16 before FP32 projection measured KL mean 5.92e-7, p95 2.01e-6 and 100% top-1 over all 32 rows. The injected layer states isolate the output program from any decoder errors.

## Wide prefill

Plan one core per embedding row up to 72 cores, repeating over the input in strides of 72 for wider prefill. Each token still reads a 128-byte aligned page of 32 IDs. The DRAM bound scales linearly to 92.67 µs at 2,048 rows. The projection uses per-core runtime arguments to pick one arbitrary source row for each requested output. Estimate 0.08 h to implement and test on the same 32-token goldens repeated across input pages.

578947ccdb passed through 32 rows and mismatched 37.8% of embedding elements at 131 rows. Elapsed 0.039 h. Estimate 0.05 h to gate repeated reads by the completion of each pack RISC row through a writer-to-reader credit. The unpack side can pop the input CB while pack still uses its L1 address.

bd49b57c475 passed the narrow probes and the widened inputs. Time under trace was 45.704 µs for 131 rows and 474.673 µs for 2,048, with max error 7.63e-6. The arbitrary-index projection returned bitwise identical logits for selected, reordered and repeated source indices. Elapsed 0.022 h.
