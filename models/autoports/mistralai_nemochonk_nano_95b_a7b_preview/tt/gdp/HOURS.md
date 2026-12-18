# GDP stage: attempts, estimated vs actual agent-hours

| # | attempt | est. h | actual h | outcome |
|---|---|---|---|---|
| 1 | CPU precision emulation (tf32 FPU operands vs fp32, sequential and WY form, 768 steps, real block-0 inputs) | 0.3 | 0.3 | kept: errors bounded, no drift; FPU (tf32) chosen |
| 2 | decode stage v1: WY-form item kernel (reader/compute/writer stage headers), generic_op wrapper, device test | 1.5 | (running) | |
| 3 | prefill v1: projection + qkv_causal_conv1d_silu + chunk_gated_delta_rule (3T expanded steps) + gate/norm + wo, state hand-off | 1.0 | (running) | |
