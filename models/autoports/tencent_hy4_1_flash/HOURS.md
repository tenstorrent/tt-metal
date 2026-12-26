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
