# MoE prompt projection experiments

## Projection fast path, estimated 0.18 h starting 04:06 UTC

In the baseline T2048 run at ce6b97fbfb, 1797566279, the shortcut completed after 765 µs and rank-median gate/latent projection cores after 2595/2672 µs. Loading 40 × 2048 × 6144 bytes from DRAM has a 983 µs minimum at 512 GB/s. Each worker computes 96 × 64 matmul tiles on HiFi4, an FPU floor of 291 µs at 1.35 GHz. Lower the 1830–1907 µs gap from shortcut through projection by using the Blackhole fast tilizer and row MOP. Also pack output rows contiguously and halve the number of write packets. The shared first projection has a further 786 µs input-traffic floor for 32 workers, and the second and third projections each read a third as many bytes. Their upper bounds are affected by overlap with routing and experts. Initial overall target is 200–400 µs at T2048, retaining the original CB storage. Require exact replay, router self-consistency and numerical checks with --parallel.
