# MoE prompt projection experiments

## Projection fast path, estimated 0.18 h starting 04:06 UTC

In the baseline T2048 run at ce6b97fbfb, 1797566279, the shortcut completed after 765 µs and rank-median gate/latent projection cores after 2595/2672 µs. Loading 40 × 2048 × 6144 bytes from DRAM has a 983 µs minimum at 512 GB/s. Each worker computes 96 × 64 matmul tiles on HiFi4, an FPU floor of 291 µs at 1.35 GHz. Lower the 1830–1907 µs gap from shortcut through projection by using the Blackhole fast tilizer and row MOP. Also pack output rows contiguously and halve the number of write packets. The shared first projection has a further 786 µs input-traffic floor for 32 workers, and the second and third projections each read a third as many bytes. Their upper bounds are affected by overlap with routing and experts. Initial overall target is 200–400 µs at T2048, retaining the original CB storage. Require exact replay, router self-consistency and numerical checks with --parallel.

## Overlap shortcut and gate, estimated 0.15 h starting 04:09 UTC

At T2048 gate and latent cores currently wait ~765 µs for all shortcut rows before projecting the first. Release one panel per 128 rows. Sixteen steady-state panels and a first-panel startup of 765/16 ≈48 µs give a savings ceiling of 717 µs, before DRAM contention. The shared FFN still waits for its own complete input to avoid adding a second contender on the critical path. Reserve semaphore slots 8 to 11 on row helpers and projection workers only. The 16 panel arrival counts occupy independent bytes. Partial panels need only the helpers assigned at least one row. No CB changes. Target 300–500 µs at T2048.

## Distribute tiled activations, estimated 0.2 h starting 04:13 UTC

Sixteen idle up workers hold 192 KiB each in CB27 until expert dispatch. Each can tile 192 BF16 elements per row, then serve 40 gate and latent workers from local memory. This takes 503 MB of repeated DRAM reads down to 12.6 MB per T2048 chip. The data distribution floor at 16 × 32 B/cycle and 1.35 GHz is 728 µs versus 983 µs for the baseline DRAM transfers alone. Aim for 250 µs savings versus the panel experiment, before L1/NoC contention. Cyclic source ordering distributes the readers. Use CB27 as a ring of four 128-row panels, and acknowledge each panel from all consumers before reuse. Same CB storage plus semaphore IDs 12–15. Make this path optional for T>256 and check both partial and re-used panels.

## Timings and shared FFN diagnostics

At 59d6729848, with parallel routing, T512/2048 took 6725.533/19519.850 µs. At 998ee5ef41, the fast projection reduced these to 6635.763/19121.188 µs. Adding the panel shortcut reached 6523.546/18695.096 µs, saving 202/825 µs versus the parallel baseline. The latter test also passed T513 in 7137.811 µs. All three runs reported exact replay and passed the numerical checks. First two changes took ~0.11 h together plus board queue, elapsed ~0.34 h through both validations.

At T512 the first six shared-worker timestamps are invalid in the parallel baseline and both fast variants. Slot 6 remains valid. Short, T513 and T2048 profiles do not show this. Add a profile-only sentinel and report which shared projection pass first changes the bytes reserved for those slots. Estimated 0.08 h starting 04:27. No timing from a guarded run should be used for throughput comparisons.

At 649b6c0273, T512/513/2048 with the L1 option passed and took 6252.639/6846.055/17526.375 µs, saving 472.894 and 1993.475 µs at T512 and T2048 over parallel routing alone. The first T2048 gate worker completed at 1306.08 µs, down from 2570.98 µs.

The guard at f1c50b1fbd confirmed an overlap on all four ranks. On shared workers, CB25 through CB28 started at 112576, 178112, 374720 and 767936. Those four regions are contiguous. The output buffer CB28 ends at 776128. Allocating the profiling buffer CB29 on the union of groups placed it at 770688, overlapping the last 5440 bytes of output. The guard recorded exactly 1360 altered words after each pass. The non-profiled shared kernels had no CB29 or other buffer following CB28. Reserve profiling slots per worker group and assert both placement and unchanged guard data. Diagnosis took ~0.21 h elapsed including the queue.
