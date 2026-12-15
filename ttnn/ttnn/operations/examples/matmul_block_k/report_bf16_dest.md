# matmul_block_k — device report

matmul_block_k  box=P300_X2  arch=Arch.BLACKHOLE  sha=ed61244809b  cores=1  placement=single-core sharded-L1  M=8t N=8t K=16t  DEST=bf16  kernel-iters=10 (steady-state)  N=3 (median)

- per subblock: 16 K steps accumulated in DEST, then packed; 1024 tile-matmuls per iteration
- metric: DEVICE KERNEL DURATION [ns] / kernel-iters (ns per full C = A @ B), median; ±% = pstdev/median
- every variant's C is bit-identical to block_loop's (checked before measuring)

| subblock | fidelity | variant | ns/iter | ±% | vs block_loop |
|---|---|---|---:|---:|---:|
| 1x8 | LoFi | block_loop | 13330 | 0.0 | 1.000x |
| 1x8 | LoFi | block_k | 13331 | 0.0 | 1.000x |
| 1x8 | LoFi | block_loop_row_mop | 13706 | 0.0 | 0.973x |
| 1x8 | LoFi | block_k_row_mop | 13257 | 0.0 | 1.006x |
| 1x8 | HiFi2 | block_loop | 26230 | 0.0 | 1.000x |
| 1x8 | HiFi2 | block_k | 26229 | 0.0 | 1.000x |
| 1x8 | HiFi2 | block_loop_row_mop | 25270 | 0.0 | 1.038x |
| 1x8 | HiFi2 | block_k_row_mop | 24647 | 0.0 | 1.064x |
| 1x8 | HiFi3 | block_loop | 38367 | 0.0 | 1.000x |
| 1x8 | HiFi3 | block_k | 38368 | 0.0 | 1.000x |
| 1x8 | HiFi3 | block_loop_row_mop | 37406 | 0.0 | 1.026x |
| 1x8 | HiFi3 | block_k_row_mop | 36784 | 0.0 | 1.043x |
| 1x8 | HiFi4 | block_loop | 50502 | 0.0 | 1.000x |
| 1x8 | HiFi4 | block_k | 50503 | 0.0 | 1.000x |
| 1x8 | HiFi4 | block_loop_row_mop | 49540 | 0.0 | 1.019x |
| 1x8 | HiFi4 | block_k_row_mop | 48921 | 0.0 | 1.032x |
| 2x4 | LoFi | block_loop | 13437 | 0.0 | 1.000x |
| 2x4 | LoFi | block_k | 13438 | 0.0 | 1.000x |
| 2x4 | LoFi | block_loop_row_mop | 13712 | 0.0 | 0.980x |
| 2x4 | LoFi | block_k_row_mop | 13270 | 0.0 | 1.013x |
| 2x4 | HiFi2 | block_loop | 26335 | 0.0 | 1.000x |
| 2x4 | HiFi2 | block_k | 26335 | 0.0 | 1.000x |
| 2x4 | HiFi2 | block_loop_row_mop | 25372 | 0.0 | 1.038x |
| 2x4 | HiFi2 | block_k_row_mop | 24837 | 0.0 | 1.060x |
| 2x4 | HiFi3 | block_loop | 38468 | 0.0 | 1.000x |
| 2x4 | HiFi3 | block_k | 38468 | 0.0 | 1.000x |
| 2x4 | HiFi3 | block_loop_row_mop | 37512 | 0.0 | 1.025x |
| 2x4 | HiFi3 | block_k_row_mop | 36975 | 0.0 | 1.040x |
| 2x4 | HiFi4 | block_loop | 50608 | 0.0 | 1.000x |
| 2x4 | HiFi4 | block_k | 50609 | 0.0 | 1.000x |
| 2x4 | HiFi4 | block_loop_row_mop | 49643 | 0.0 | 1.019x |
| 2x4 | HiFi4 | block_k_row_mop | 49113 | 0.0 | 1.030x |
