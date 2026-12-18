# GDP stage: attempts, estimated vs actual agent-hours

Actual hours include waiting for the shared device queue (30-40 min per job before card lanes existed).

| # | attempt | est. h | actual h | outcome |
|---|---|---|---|---|
| 1 | CPU precision emulation (tf32 FPU operands vs fp32, sequential and WY form, 768 steps, real block-0 inputs) | 0.3 | 0.3 | kept: tf32 errors bounded (S ~1.6e-3, no growth); bf16 state drifts (2e-3 -> 3.6e-2); FPU (tf32) chosen |
| 2 | decode stage v1: WY-form item kernel (reader/compute/writer stage headers), generic_op wrapper, test | 1.5 | 2.5 | kept: correct on first device run; 300-step drift flat (S 2.3e-3, p median 1.9e-3); 53.7 us/launch at batch 1 (device span) |
| 3 | prefill v1: proj + qkv_causal_conv1d_silu + chunk_gated_delta_rule (3T expanded steps) + gate/norm + wo, state hand-off, n_valid | 1.0 | 1.2 | kept: y 6.6e-3, state 9e-3 (op-internal), decode continuation p 2.3e-3 median; 3.9 ms at 2048, 15.8 ms at 8192 |
| 4 | tests on any 1xN mesh (card lanes), device-profiler zones + summarizer, prefill matmul bench | 0.5 | 0.6 | kept |
| 5 | decode: partial-tile SFPU (face 0 gate math + broadcast, rows 0-15 for norms/silu(z)), reader prefetch order | 0.5 | 0.6 | kept: gates 4.9 -> 2.1 us, out 6.3 -> 4.6 us |
| 6 | prefill: HiFi4 + packer L1 acc for the projection, recurrence-variant precision diag | 0.3 | 0.4 | kept: proj 1.64 -> 0.71 ms at 2048 with 5x better accuracy; recurrence error is the op's own |
| 7 | lead API: slot ops (snapshot/restore/reset/move/remap), n_valid >= 1, chunk test, rect core sets, package exports | 0.5 | 0.6 | kept: all tests pass |
| 8 | decode: merged pack/unpack round trips (conv+square, transpose+V, R+NA, 2-step Horner), NOC zero fill | 0.5 | 0.5 | kept: span 47 -> 37 us at batch 1 (mostly reader zero fill); compute x->p ~15 us unchanged |
