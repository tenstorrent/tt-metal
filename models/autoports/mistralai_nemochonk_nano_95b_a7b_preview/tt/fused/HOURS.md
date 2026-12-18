# Fused framework: attempts and hours

Agent-hours (wall time of the agent, device-queue waits included). Session start 2026-12-18 02:40 UTC.

| # | item | estimate h | actual h | expected | measured | notes |
|---|---|---|---|---|---|---|
| 1 | design study (deepseek_v3_b1 dram_streaming_matmul, all_reduce, qwen38 fused/gr_fold), framework design | 0.5 | 0.4 | | | |
| 2 | program builder, streamer (reader/writer/compute, job table), feeder test | 1.0 | 0.6 | | | |
| 3 | hub (read+norm, write; flat-tile layout, SFPU passes), line all-gather (fabric), dense-FFN block, tests | 1.0 | 0.5 | | | layout trick checked in torch (exact) |
| 4 | first device runs: TRISC compile fixes (offline replay of the JIT commands), streamer test B=1/16 + expert-indexed | 0.3 | 1.5 | correct, ~45 us | PCC 0.9998 vs bfp8 golden; 135 us (B=1), 172 us (B=16) | device queue waits ~1 h of the 1.5 h. Timeline: w1 at DRAM speed (~21 us for 10 MB), w1->w2 hand-off 96 us: 64 multicasts (32 producers x data+sem to a 100-core box) serialise at ~1.5 us each |
| 5 | relay core: producers unicast to one core, one multicast of act2 | 0.2 | 0.1 | 135 -> ~45 us | 54.4 us (32 cores), 49.5 (24), 44.5 (16) | ring depth 6..48 and 4 reads in flight: no change |
| 6 | kernel-config ring +32/64/128 KB (worker_l1_size) | 0.1 | 0.1 | gap 14 -> 0.5 us | no change | the gap is not the config ring |
| 7 | steady-state kernel span from the trace buffer after replay | 0.1 | 0.1 | | kernel 40.8 us at 16 and at 32 cores (491 GB/s, 1.04x floor); per-program overhead 3.7 us (16 cores) / 13.6 us (32 cores); 8 cores: 68 us | streamer itself within 1.05x of the DRAM floor at B=1; B=16 at 16 cores compute-bound (53 us) |
| 8 | core sets as merged rectangles (32 single-core ranges -> 8) | 0.1 | 0.1 | overhead 13.6 -> ~4 us | 42.3 us B=1 (1.08x floor), 42.8 us B=16 (1.09x); kernel 40.8 us, launch ~1.5 us | streamer path meets the 1.15x target |
| 9 | dense FFN block on the QB2 (hub + CCL + write), first runs | 0.5 | 1.5 | correct; ~50 us | B=1 wrong (update gain 10, PCC 0.3), 73 us/program; B=16: static CBs clash with L1 tensors (z slots 0.5 MB per hub core at H=3) | device waits ~1 h. Hub debugged in steps 10-12 |
| 10 | hub unit test (tests/test_hub.py) and debug modes; operands bf16 -> fp32 | 0.5 | 0.6 | find the norm bug | write path exact (4.8e-7); gamma fixed by fp32 (bf16 next to unpack-to-dest operands unpacked as pairs); stats still wrong | |
| 11 | hub stats dump (tensor-backed CBs read by the host) | 0.3 | 0.6 | locate it | sq, J, P exact; `part` = sq@J garbage (0, x, 0, x pattern) | cause: compute inits rely on the sentinel to reconfigure unpack formats, compiled out: matmul unpacked the fp32 operands with the unpack-to-dest config. Fix: explicit reconfig_data_format around the matmuls (verification queued) |
| 12 | precision rule (lead): producers round matvec inputs to 1+6 mantissa bits; gain checks vs fp64 in tests | 0.5 | 0.7 | gain within 1e-3 | w1 matvec (with csr): raw bf16 x 0.99635, rounded x 0.99906; chain w1+w2 0.9967 (B=1), 0.9962 (B=16); weight pre-rounding to 5/6 bfp8 bits: no change | remaining -0.1%/matvec: epilogue-free run queued (SFPU tanh suspect) |
| 13 | snapshot device jobs (tools/snapjob.sh), absolute KERNEL_DIR, per-core-set CB ids | 0.2 | 0.2 | | | an edit leaked into a queued job once (JIT compiles from disk at run time) |
| 14 | embed role, LM head program, DRAM tile destination, vectorized weight build, tile_map | 1.0 | 0.8 | LM head ~1.1x floor | LM head B=1 65536/chip bfp8: 462 us vs 418 us floor (1.106x); embed B=1 exact, B>1 wrong (DRAM 32 B reads misaligned: fixed by staging rows) | LM head values wait for the hub fix |
| 15 | per-core streamer job tables (uneven N splits), Dest row-tile mask, 8 dests | 0.3 | 0.3 | GDP projection 145 tiles | | for the GDP block |
| 16 | fix verification (fix1): hub reconfig, embed staging, epilogue-free precision run | 0.1 | 0.1 | | hub norm PCC 0.999997 gain 1.0005 (B=1 H=3, B=16 H=12); embed B=5/B=16 exact; LM head 4096/chip PASS (gain 0.9991); epilogue-free w1 matvec gain 0.9986 | the bias is in the matvec, not the SFPU tanh |
| 17 | stage-agent contracts (MoE role, MQA budget, GDP placement), trace core-order fix, grid-wide landings (resident.py) | 0.4 | 0.5 | | | |
| 18 | HiFi2 custom_mm variant (kernels/custom_mm_hifi2.h, per-job flag), fidelity probe | 0.4 | 0.4 | gain within 1e-3 for BF16-ckpt weights | (queued) | LoFi multiplies 1+4 bits of the weight: all BF16-checkpoint weights (GDP, gate, routed up/down, LM head) need HiFi2 |
| 19 | GdpMixer program (hub -> proj -> GDP role -> relay -> wo -> CCL -> hub) and its test on real weights | 0.6 | 0.5 | ~1.1x floor | (queued) | |
| 20 | fidelity probe results; phase-major HiFi2 (the pair variant has a back-to-back DEST hazard) | 0.4 | 0.5 | gain within 1e-3 | HiFi2 exact (random bf16 W: gain 1.00000, relerr 5e-5); dense chain gain 1.00001 (B=1) / 1.00006 (B=16), same time (42.6 / 49.5 us); HiFi2 default for every job | LoFi: weight 1+4 bits truncated, activation 1+6 |
| 21 | dense FFN on a card after the hub fix (hifi1) | 0.1 | 0.1 | | PCC 0.99998; B=1 110 us (floor 78, TP=2), B=16 212 us: hub prologue 24 us (B=1) / 93 us (B=16): NCRISC filled the J/P tiles with 1024 volatile stores each | J/P made resident (ResidualState.consts) |
