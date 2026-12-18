# Sparse MQA prefill: attempts, hours, expected vs measured

| # | attempt | est. h | actual h | expected gain | measured | kept |
|---|---|---|---|---|---|---|
| 1 | read ARCH/README/prefill/decode/cache, design + floors (README.md) | 1.5 | 2.5 | - | - | yes |
| 2 | v1 kernels: idx_pass (5 radix passes, SFPU histograms, FPU bit packing, union records), attn_unit (flash over union records), combine; card test | 3 | (running) | 32K per-layer 215 ms -> ~20-30 ms; chunk time flat in position | | |
