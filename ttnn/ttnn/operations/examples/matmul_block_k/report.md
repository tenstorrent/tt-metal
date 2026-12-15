# matmul_block_k — device report

matmul_block_k  box=P300_X2  arch=Arch.BLACKHOLE  sha=ed61244809b  cores=1  placement=single-core sharded-L1  M=8t N=8t K=16t  DEST=fp32  kernel-iters=10 (steady-state)  N=3 (median)

- per subblock: 16 K steps accumulated in DEST, then packed; 1024 tile-matmuls per iteration
- metric: DEVICE KERNEL DURATION [ns] / kernel-iters (ns per full C = A @ B), median; ±% = pstdev/median
- every variant's C is bit-identical to block_loop's (checked before measuring)

| subblock | fidelity | variant | ns/iter | ±% | vs block_loop |
|---|---|---|---:|---:|---:|
| 1x1 | LoFi | block_loop | 21645 | 0.0 | 1.000x |
| 1x1 | LoFi | block_k | 19082 | 0.0 | 1.134x |
| 1x1 | LoFi | block_loop_row_mop | 25084 | 0.0 | 0.863x |
| 1x1 | LoFi | block_k_row_mop | 19083 | 0.0 | 1.134x |
| 1x1 | HiFi2 | block_loop | 27287 | 0.0 | 1.000x |
| 1x1 | HiFi2 | block_k | 27285 | 0.0 | 1.000x |
| 1x1 | HiFi2 | block_loop_row_mop | 30221 | 0.0 | 0.903x |
| 1x1 | HiFi2 | block_k_row_mop | 25252 | 0.0 | 1.081x |
| 1x1 | HiFi3 | block_loop | 39415 | 0.0 | 1.000x |
| 1x1 | HiFi3 | block_k | 39415 | 0.0 | 1.000x |
| 1x1 | HiFi3 | block_loop_row_mop | 42368 | 0.0 | 0.930x |
| 1x1 | HiFi3 | block_k_row_mop | 37377 | 0.0 | 1.055x |
| 1x1 | HiFi4 | block_loop | 51538 | 0.0 | 1.000x |
| 1x1 | HiFi4 | block_k | 51537 | 0.0 | 1.000x |
| 1x1 | HiFi4 | block_loop_row_mop | 54502 | 0.0 | 0.946x |
| 1x1 | HiFi4 | block_k_row_mop | 49499 | 0.0 | 1.041x |
| 1x2 | LoFi | block_loop | 13738 | 0.0 | 1.000x |
| 1x2 | LoFi | block_k | 13736 | 0.0 | 1.000x |
| 1x2 | LoFi | block_loop_row_mop | 15203 | 0.0 | 0.904x |
| 1x2 | LoFi | block_k_row_mop | 13438 | 0.0 | 1.022x |
| 1x2 | HiFi2 | block_loop | 26616 | 0.0 | 1.000x |
| 1x2 | HiFi2 | block_k | 26614 | 0.0 | 1.000x |
| 1x2 | HiFi2 | block_loop_row_mop | 27328 | 0.0 | 0.974x |
| 1x2 | HiFi2 | block_k_row_mop | 24833 | 0.0 | 1.072x |
| 1x2 | HiFi3 | block_loop | 38736 | 0.0 | 1.000x |
| 1x2 | HiFi3 | block_k | 38732 | 0.0 | 1.000x |
| 1x2 | HiFi3 | block_loop_row_mop | 39462 | 0.0 | 0.982x |
| 1x2 | HiFi3 | block_k_row_mop | 36952 | 0.0 | 1.048x |
| 1x2 | HiFi4 | block_loop | 50860 | 0.0 | 1.000x |
| 1x2 | HiFi4 | block_k | 50859 | 0.0 | 1.000x |
| 1x2 | HiFi4 | block_loop_row_mop | 51584 | 0.0 | 0.986x |
| 1x2 | HiFi4 | block_k_row_mop | 49076 | 0.0 | 1.036x |
| 1x4 | LoFi | block_loop | 13435 | 0.0 | 1.000x |
| 1x4 | LoFi | block_k | 13436 | 0.0 | 1.000x |
| 1x4 | LoFi | block_loop_row_mop | 14170 | 0.0 | 0.948x |
| 1x4 | LoFi | block_k_row_mop | 13275 | 0.0 | 1.012x |
| 1x4 | HiFi2 | block_loop | 26328 | 0.0 | 1.000x |
| 1x4 | HiFi2 | block_k | 26330 | 0.0 | 1.000x |
| 1x4 | HiFi2 | block_loop_row_mop | 25924 | 0.0 | 1.016x |
| 1x4 | HiFi2 | block_k_row_mop | 24679 | 0.0 | 1.067x |
| 1x4 | HiFi3 | block_loop | 38466 | 0.0 | 1.000x |
| 1x4 | HiFi3 | block_k | 38465 | 0.0 | 1.000x |
| 1x4 | HiFi3 | block_loop_row_mop | 38064 | 0.0 | 1.011x |
| 1x4 | HiFi3 | block_k_row_mop | 36814 | 0.0 | 1.045x |
| 1x4 | HiFi4 | block_loop | 50602 | 0.0 | 1.000x |
| 1x4 | HiFi4 | block_k | 50603 | 0.0 | 1.000x |
| 1x4 | HiFi4 | block_loop_row_mop | 50197 | 0.0 | 1.008x |
| 1x4 | HiFi4 | block_k_row_mop | 48950 | 0.0 | 1.034x |
| 2x2 | LoFi | block_loop | 13648 | 0.0 | 1.000x |
| 2x2 | LoFi | block_k | 13648 | 0.0 | 1.000x |
| 2x2 | LoFi | block_loop_row_mop | 14180 | 0.0 | 0.962x |
| 2x2 | LoFi | block_k_row_mop | 13288 | 0.0 | 1.027x |
| 2x2 | HiFi2 | block_loop | 26523 | 0.0 | 1.000x |
| 2x2 | HiFi2 | block_k | 26524 | 0.0 | 1.000x |
| 2x2 | HiFi2 | block_loop_row_mop | 26121 | 0.0 | 1.015x |
| 2x2 | HiFi2 | block_k_row_mop | 25053 | 0.0 | 1.059x |
| 2x2 | HiFi3 | block_loop | 38660 | 0.0 | 1.000x |
| 2x2 | HiFi3 | block_k | 38658 | 0.0 | 1.000x |
| 2x2 | HiFi3 | block_loop_row_mop | 38254 | 0.0 | 1.011x |
| 2x2 | HiFi3 | block_k_row_mop | 37189 | 0.0 | 1.040x |
| 2x2 | HiFi4 | block_loop | 50796 | 0.0 | 1.000x |
| 2x2 | HiFi4 | block_k | 50796 | 0.0 | 1.000x |
| 2x2 | HiFi4 | block_loop_row_mop | 50391 | 0.0 | 1.008x |
| 2x2 | HiFi4 | block_k_row_mop | 49329 | 0.0 | 1.030x |
| 4x1 | LoFi | block_loop | 13430 | 0.0 | 1.000x |
| 4x1 | LoFi | block_k | 13435 | 0.0 | 1.000x |
| 4x1 | LoFi | block_loop_row_mop | 14166 | 0.0 | 0.948x |
| 4x1 | LoFi | block_k_row_mop | 13279 | 0.0 | 1.011x |
| 4x1 | HiFi2 | block_loop | 26328 | 0.0 | 1.000x |
| 4x1 | HiFi2 | block_k | 26328 | 0.0 | 1.000x |
| 4x1 | HiFi2 | block_loop_row_mop | 25922 | 0.0 | 1.016x |
| 4x1 | HiFi2 | block_k_row_mop | 24678 | 0.0 | 1.067x |
| 4x1 | HiFi3 | block_loop | 38465 | 0.0 | 1.000x |
| 4x1 | HiFi3 | block_k | 38466 | 0.0 | 1.000x |
| 4x1 | HiFi3 | block_loop_row_mop | 38058 | 0.0 | 1.011x |
| 4x1 | HiFi3 | block_k_row_mop | 36816 | 0.0 | 1.045x |
| 4x1 | HiFi4 | block_loop | 50601 | 0.0 | 1.000x |
| 4x1 | HiFi4 | block_k | 50600 | 0.0 | 1.000x |
| 4x1 | HiFi4 | block_loop_row_mop | 50197 | 0.0 | 1.008x |
| 4x1 | HiFi4 | block_k_row_mop | 48950 | 0.0 | 1.034x |
