# matmul_block_k — device report

matmul_block_k  box=bh-qbge-21-special-malimpic-for-reservation-181347  arch=Arch.BLACKHOLE  sha=ed68f488ef2  cores=1  placement=single-core sharded-L1  M=8t N=8t K=16t  DEST=bf16  kernel-iters=10 (steady-state)  N=3 (median)

- per subblock: 16 K steps accumulated in DEST, then packed; 1024 tile-matmuls per iteration
- metric: DEVICE KERNEL DURATION [ns] / kernel-iters (ns per full C = A @ B), median; ±% = pstdev/median
- every variant's C is bit-identical to block_loop's (checked before measuring)

| subblock | fidelity | variant | ns/iter | ±% | vs block_loop |
|---|---|---|---:|---:|---:|
| 1x8 | LoFi | block_loop | 13330 | 0.0 | 1.000x |
| 1x8 | LoFi | block_k | 13331 | 0.0 | 1.000x |
| 1x8 | LoFi | block_loop_row_mop | 13705 | 0.0 | 0.973x |
| 1x8 | LoFi | block_k_row_mop | 13256 | 0.0 | 1.006x |
| 1x8 | HiFi2 | block_loop | 26230 | 0.0 | 1.000x |
| 1x8 | HiFi2 | block_k | 26229 | 0.0 | 1.000x |
| 1x8 | HiFi2 | block_loop_row_mop | 25269 | 0.0 | 1.038x |
| 1x8 | HiFi2 | block_k_row_mop | 24646 | 0.0 | 1.064x |
| 1x8 | HiFi4 | block_loop | 50505 | 0.0 | 1.000x |
| 1x8 | HiFi4 | block_k | 50504 | 0.0 | 1.000x |
| 1x8 | HiFi4 | block_loop_row_mop | 49539 | 0.0 | 1.019x |
| 1x8 | HiFi4 | block_k_row_mop | 48920 | 0.0 | 1.032x |
| 2x4 | LoFi | block_loop | 13438 | 0.0 | 1.000x |
| 2x4 | LoFi | block_k | 13438 | 0.0 | 1.000x |
| 2x4 | LoFi | block_loop_row_mop | 13714 | 0.0 | 0.980x |
| 2x4 | LoFi | block_k_row_mop | 13268 | 0.0 | 1.013x |
| 2x4 | HiFi2 | block_loop | 26333 | 0.0 | 1.000x |
| 2x4 | HiFi2 | block_k | 26332 | 0.0 | 1.000x |
| 2x4 | HiFi2 | block_loop_row_mop | 25375 | 0.0 | 1.038x |
| 2x4 | HiFi2 | block_k_row_mop | 24836 | 0.0 | 1.060x |
| 2x4 | HiFi4 | block_loop | 50609 | 0.0 | 1.000x |
| 2x4 | HiFi4 | block_k | 50609 | 0.0 | 1.000x |
| 2x4 | HiFi4 | block_loop_row_mop | 49644 | 0.0 | 1.019x |
| 2x4 | HiFi4 | block_k_row_mop | 49113 | 0.0 | 1.030x |
