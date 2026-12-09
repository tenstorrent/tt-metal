# matmul_block_k — device report

matmul_block_k  box=bh-qbge-21-special-malimpic-for-reservation-181347  arch=Arch.BLACKHOLE  sha=ed68f488ef2  cores=1  placement=single-core sharded-L1  M=8t N=8t K=16t  DEST=fp32  kernel-iters=10 (steady-state)  N=3 (median)

- per subblock: 16 K steps accumulated in DEST, then packed; 1024 tile-matmuls per iteration
- metric: DEVICE KERNEL DURATION [ns] / kernel-iters (ns per full C = A @ B), median; ±% = pstdev/median
- every variant's C is bit-identical to block_loop's (checked before measuring)

| subblock | fidelity | variant | ns/iter | ±% | vs block_loop |
|---|---|---|---:|---:|---:|
| 1x1 | LoFi | block_loop | 21645 | 0.0 | 1.000x |
| 1x1 | LoFi | block_k | 19082 | 0.0 | 1.134x |
| 1x1 | LoFi | block_loop_row_mop | 25083 | 0.0 | 0.863x |
| 1x1 | LoFi | block_k_row_mop | 19084 | 0.0 | 1.134x |
| 1x1 | HiFi2 | block_loop | 27287 | 0.0 | 1.000x |
| 1x1 | HiFi2 | block_k | 27285 | 0.0 | 1.000x |
| 1x1 | HiFi2 | block_loop_row_mop | 30222 | 0.0 | 0.903x |
| 1x1 | HiFi2 | block_k_row_mop | 25251 | 0.0 | 1.081x |
| 1x1 | HiFi4 | block_loop | 51538 | 0.0 | 1.000x |
| 1x1 | HiFi4 | block_k | 51537 | 0.0 | 1.000x |
| 1x1 | HiFi4 | block_loop_row_mop | 54501 | 0.0 | 0.946x |
| 1x1 | HiFi4 | block_k_row_mop | 49497 | 0.0 | 1.041x |
| 1x2 | LoFi | block_loop | 13742 | 0.0 | 1.000x |
| 1x2 | LoFi | block_k | 13737 | 0.0 | 1.000x |
| 1x2 | LoFi | block_loop_row_mop | 15203 | 0.0 | 0.904x |
| 1x2 | LoFi | block_k_row_mop | 13439 | 0.0 | 1.022x |
| 1x2 | HiFi2 | block_loop | 26612 | 0.0 | 1.000x |
| 1x2 | HiFi2 | block_k | 26614 | 0.0 | 1.000x |
| 1x2 | HiFi2 | block_loop_row_mop | 27330 | 0.0 | 0.974x |
| 1x2 | HiFi2 | block_k_row_mop | 24836 | 0.0 | 1.072x |
| 1x2 | HiFi4 | block_loop | 50861 | 0.0 | 1.000x |
| 1x2 | HiFi4 | block_k | 50860 | 0.0 | 1.000x |
| 1x2 | HiFi4 | block_loop_row_mop | 51587 | 0.0 | 0.986x |
| 1x2 | HiFi4 | block_k_row_mop | 49076 | 0.0 | 1.036x |
| 1x4 | LoFi | block_loop | 13437 | 0.0 | 1.000x |
| 1x4 | LoFi | block_k | 13436 | 0.0 | 1.000x |
| 1x4 | LoFi | block_loop_row_mop | 14170 | 0.0 | 0.948x |
| 1x4 | LoFi | block_k_row_mop | 13279 | 0.0 | 1.012x |
| 1x4 | HiFi2 | block_loop | 26328 | 0.0 | 1.000x |
| 1x4 | HiFi2 | block_k | 26329 | 0.0 | 1.000x |
| 1x4 | HiFi2 | block_loop_row_mop | 25922 | 0.0 | 1.016x |
| 1x4 | HiFi2 | block_k_row_mop | 24677 | 0.0 | 1.067x |
| 1x4 | HiFi4 | block_loop | 50602 | 0.0 | 1.000x |
| 1x4 | HiFi4 | block_k | 50603 | 0.0 | 1.000x |
| 1x4 | HiFi4 | block_loop_row_mop | 50196 | 0.0 | 1.008x |
| 1x4 | HiFi4 | block_k_row_mop | 48952 | 0.0 | 1.034x |
| 2x2 | LoFi | block_loop | 13651 | 0.0 | 1.000x |
| 2x2 | LoFi | block_k | 13648 | 0.0 | 1.000x |
| 2x2 | LoFi | block_loop_row_mop | 14182 | 0.0 | 0.963x |
| 2x2 | LoFi | block_k_row_mop | 13288 | 0.0 | 1.027x |
| 2x2 | HiFi2 | block_loop | 26524 | 0.0 | 1.000x |
| 2x2 | HiFi2 | block_k | 26524 | 0.0 | 1.000x |
| 2x2 | HiFi2 | block_loop_row_mop | 26121 | 0.0 | 1.015x |
| 2x2 | HiFi2 | block_k_row_mop | 25056 | 0.0 | 1.059x |
| 2x2 | HiFi4 | block_loop | 50795 | 0.0 | 1.000x |
| 2x2 | HiFi4 | block_k | 50797 | 0.0 | 1.000x |
| 2x2 | HiFi4 | block_loop_row_mop | 50391 | 0.0 | 1.008x |
| 2x2 | HiFi4 | block_k_row_mop | 49327 | 0.0 | 1.030x |
| 4x1 | LoFi | block_loop | 13432 | 0.0 | 1.000x |
| 4x1 | LoFi | block_k | 13434 | 0.0 | 1.000x |
| 4x1 | LoFi | block_loop_row_mop | 14166 | 0.0 | 0.948x |
| 4x1 | LoFi | block_k_row_mop | 13277 | 0.0 | 1.012x |
| 4x1 | HiFi2 | block_loop | 26329 | 0.0 | 1.000x |
| 4x1 | HiFi2 | block_k | 26328 | 0.0 | 1.000x |
| 4x1 | HiFi2 | block_loop_row_mop | 25923 | 0.0 | 1.016x |
| 4x1 | HiFi2 | block_k_row_mop | 24676 | 0.0 | 1.067x |
| 4x1 | HiFi4 | block_loop | 50603 | 0.0 | 1.000x |
| 4x1 | HiFi4 | block_k | 50602 | 0.0 | 1.000x |
| 4x1 | HiFi4 | block_loop_row_mop | 50199 | 0.0 | 1.008x |
| 4x1 | HiFi4 | block_k_row_mop | 48954 | 0.0 | 1.034x |
