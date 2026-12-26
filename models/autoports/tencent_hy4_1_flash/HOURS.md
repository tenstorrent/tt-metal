# Hours per attempt (agent time; UTC)
| Item | Estimated h | Actual h | Expected gain | Measured |
|---|---|---|---|---|
| Decode design, roofline, matmul bench | 0.5 | 0.4 | floors known | b1 32K floor 4.77 ms |
| Weight packer, layout, layer image | 0.5 | 0.15 | - | byte-equal to ttnn, every element placed once |
| W stream (DRAM to matmul in place) | 1.0 | 0.15 | within 1.1x of the read floor | 1.02-1.04x on layers 0, 2, 5 |
| Reader split 2+2 against 3+1 | 0.1 | 0.05 | even stage ends | slowest core at end of gate 26 us, was 35 (layer 5) |
| Layer boundary, 1 user (reduce over 32 cores x 4 chips, norm, streams, next mix and norm, broadcast) | 1.0 | 0.25 | ~9 us | 17.9 us, correct (errors <= 2e-3, replicas identical). Excess: lane hand-out 1.2, sums sent 2.6, root sums 1.6, root scalars 2.5 (RISC copies), root send 1.4 |
| MoE half-layer as part of the resident program (router, top-16, experts, shared expert, two reduces, boundary), one user, 4 chips | 1.5 | 0.35 | DRAM time of the item (about 60 us) | passes, 74.4 us per chained item, unoptimised; critical path: top-k 9.2, boundary 17, latent+router 7 |
| Embedding, engram layer, dense MLP, LM head and device sampler as items of the resident program | 1.5 | 0.25 | - | all pass against goldens; KL of the head 3e-8; engram item 58 us, dense 69 us (unoptimised) |
| Boundary: chips' packets as lane multicasts, product sums at half size, owners' message built in the SFPU | 0.5 | 0.15 | 8-10 us per item | attention item 94.5 -> 82 us, MoE item 71.5 -> 68.5 us; chips' exchange 7.7 -> 1.3 us, root's part 6 -> 3.5 us |
| Engram rows to the root by plain writes instead of host multicasts | 0.1 | 0.1 | removes a NoC deadlock | see test_step eng |
| Ring snapshots, serving backend on the one-user program | 0.5 | 0.1 | prefix reuse | copies exact (test_snapshots.py) |
| Attention over the latents, one user, in the decode program (subagent) | 2 | 1.4 | ~3 us stage | 4.1 us; off the critical path (the gate's matmul ends 8 us later); all decode tests pass |
| Whole sliding-window layers chained (3 layers, values checked) | 0.5 | 0.4 | near the DRAM floor, 124 us | 134 us per layer; a lane counting bug (deadlock from step 2 with engram) found and fixed |
| W cores' matmuls at three fidelity phases | 0.1 | 0.05 | 6-8 us per layer | 134 -> 130 us, same error; two phases: 126 us, to be judged on the whole model |
| Later: decode program that stays resident between steps (gate by a host word) | 1 | | 73 us of dispatch per step, ~1.2 % | bound measured (test_step stamps), not built |
| Later: q_a and kv_a split over the chips instead of replicated | 1.5 | | up to 7.6 us per layer of DRAM (0.32 ms per step, 6 %) for one more exchange (~3 us) in front of the scores; pays only while DRAM, not latency, bounds the layer | not built |
| Drafter (DFly2.1) bound for one user, on the CPU reference (subagent) | 1.5 | 1.6 | maybe 2x tokens/s for one user | 304 tokens/s greedy, 292 at temperature 0.9 expected, against 171 assumed (154 measured since) |
| Weights: host tensors made in the reader threads | 0.2 | 0.2 | 2.0 s -> about 0.5 s per layer when the files are in memory | 3 layers in 5.7 s, bytes checked on the devices (tests/test_weights.py); with the CPU shared by the reference jobs the whole load still took 270 s |
| Sliding-window and global attention mixed in one program | 0.3 | 0.1 | | layers 4-6 PASS, 132 us per layer |
| Whole model, first runs | 0.5 | 1.0 | | hang found: at positions below 12 chips without tokens deliver their sums before their part of the query, and the lane left the item; fixed. Layers 0-3 with embedding and head run traced. All 42 layers: 6.45-6.79 ms per step (floor 4.79: 0.71-0.74), KL mean 0.010-0.013 on the assistant's tokens of the hand-written texts |
| First server on the device backend (prompts through decode, 16 users row by row) | 1.0 | 0.2 | functional | 152 tokens/s for one user, first token 0.87 s at 128 tokens; started at the first try |
| 32K accuracy and time per step at every context | 0.5 | 0.3 | | 6.49 / 6.55 / 6.91 / 8.29 ms at 4K / 32K / 128K / 1M; KL mean 0.018, top-1 95.8 % at 32768-33151 |
| Speculative decoding with DFly2.1: verify pass, drafter, serving (SPECULATIVE.md) | 13.5 | | 1.7-1.8x for one user (from acceptance measured on the CPU; device times computed) | bound done (1.6 h); to be built after 16 users and prefill are served |
| Better bfp4 rounding of the experts (GPTQ), gate on two layers (subagent) | 1.5 | 1.7 | gate for going on: error of the experts' sum <= 0.6x of plain bfp4 | missed: 0.625x (layer 2), 0.767x (layer 5); no image built. KL goes about with the square of the error, so this would still be worth about half of the KL: to be tried once more with the served model's own replies as calibration text, judged by the KL of the whole model |
| fp32 references from token files (ids + mask of what the served model wrote) (subagent) | 0.3 | 0.2 | references on the model's own replies | works, resumes; heads of two golden texts agree (KL at most 2e-11 and 1.3e-3, the latter from a tie for the 16th expert); 131072 tokens: 3-4 h extrapolated, CPU mostly free |
| API parameter tests on the first server build | 0.3 | 0.3 | | 22 of 22 |
| Choice of groups in the sparse layers wrong when the cut lies below -16 (found by the 16-user selection agent, fixed in d_b.hpp) | | 0.3 | correctness past 2,048 tokens | host check: 74 of 400 random low cuts wrong before, none after; it was active in the 32K run, with little effect (KL mean 0.022 before, 0.023 after) |
| Selection for 16 users (v_*): floor on paper, design, first version, checked in a host simulation of the data-movement kernels (subagent) | 1.5 | 0.65 | list of the certain groups 5.5 / 13.1 / 39 us at 4K / 32K / 128K tokens per user (floor) | lists exact in the simulation in 11 cases (4K-256K, ties, cuts outside the histogram); board run waiting in the queue |
| Selection for 16 users: probable scores noted while scoring, only they are looked at after the cut (subagent) | 0.3 | 0.1 | the scan of all scores after the cut leaves the critical path | exact in the simulation, all scores needed again only with ties or few cases; board run waiting |
| Selection for 16 users: new tokens' keys and pooled keys on the spare K cores (subagent) | 0.5 | 0.1 | off the critical path | compiles; board run waiting |
| Prefill, whole model at 128 tokens (three agents) | 8 | about 9 | first token about 0.1 s instead of 0.87 s | correct: 88 ms, 96 ms with the first token from decode; KL against the same prompt forced through decode 0.004 |
| Prefill at 128 tokens served | 0.3 | 0.3 | first token 0.87 s -> 0.1 s | 98 ms, 157 tokens/s, determinism probe passes: on by default |
| 16-user program: first correct whole model (sliding window all users at once, sparse attention one user after the other) | 6 | about 4.5 | 16 users | passes: rows bit-exact, accuracy as one user; 26.4 ms per step on copies of four texts |
