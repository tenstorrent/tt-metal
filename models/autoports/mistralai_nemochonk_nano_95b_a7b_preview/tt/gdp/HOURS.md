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
| 9 | decode: SFPU passes on rows 0..3 only (ITERATIONS=2) for gates, NA / WY masks, output row; 4-row gate expansion; NoC (not RISC word) copies for the item build | 0.5 | 0.4 | see README "Measured (round 2)" |
| 10 | GDP decode stage as a FusedProgram role: role.py (placement, landing contract, AliasCB), gdp_role.cpp (multi-user prefetch, landing build, wo Dest, p rounded to srcB precision), feeder/sink device test; hand-off agreed with the framework agent | 1.5 | 1.3 | see README |
| 11 | prefill expansion rework: bench of layout variants (tests/bench_gdp_expand.py), q by repeat_interleave, k through ROW_MAJOR from T=4096 | 0.5 (lead: 2) | 0.4 | kept: q-expand 1.30 -> 0.45 ms, k 0.92 -> 0.56 ms at 8192 (bench); 2048 unchanged for k |
| 12 | chunked prefill recurrence: design + floor (README), CPU model, matrix-engine probe, 3 device programs (transfer pairs, scan, outputs), tests; then the device fixes: tf32 rounding before srcA/srcB, exact gate tiles on the RISC-V (decay spikes), t-major rows with a stable block-triangular inverse (doubling was unstable on real keys), reader/writer split, cached descriptors | 6-10 (lead) | 3.3 | kept, default: GDP layer 2.97 -> 2.45 ms at 2048, 11.31 -> 8.29 ms at 8192; y relerr 6.0e-3 -> 5.5e-3 |
| 13 | decode role: GdpResident (model-lifetime L1 landing + layer-independent constants: -1.7 MB DRAM reads per layer at B=16), free (h, g) -> core placement map for the fused block (framework request), CB id 20 freed | 0.5 | 0.4 | kept: role tests pass at B=1 and B=16 (p median 3.4e-3, S 1.6e-3) |
| 14 | chunked: descriptors cached per T (addresses as common runtime args); gate / RMSNorm fused into P3's output stage | 0.5 | 0.5 | kept: host 0.47 -> 0.04 ms per call; layer 8.29 -> 7.45 ms at 8192, 2.45 -> 2.27 at 2048; y 5.7e-3 |
| 15 | GDP stage hand-off to the fused mixer (placement API, resident constants, contract replies); one 4-chip run of the mixer (LANE=all) | 0.3 | 0.3 | PASS on 4 chips; B=1 74.2 us, B=16 203.8 us per program |
| 16 | GDP mixer B=1 critical path: role trace marks (0x620, 0x640 + 8k + stage), trace run, analysis (trace units = AICLK cycles; launch gap 16-19 us outside the span) | 0.5 | 0.6 | path: act 6.9, proj DRAM done 32.7, landing 33.9, p 47.9, CCL 53.3 us; head-first projection order bounded at ~2.5 us (skipped) |
| 17 | prefill projection fidelity bench (bench_gdp_proj): HiFi3 = HiFi4 accuracy for bf16 x bf16, bfp8 weights rejected (7.7e-3) | 0.3 | 0.3 | HiFi3 kept: 2.64 -> 2.27 ms at 8192 (bench); program-config sweep queued |
| 18 | decode role cuts: gates / z land first and the gate stage + silu(z) run while x is built; G = K4 K4^T and K3 moved into the state update; state updates after every item's p | 1.0 (expected landing -> p 14.0 -> ~11 us B=1; B=16 item 1 p -3.5 us) | (running) | |
