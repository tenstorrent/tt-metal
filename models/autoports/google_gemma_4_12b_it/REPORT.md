Status: current item: decode accuracy spikes (KL 3–8 at isolated positions; bfp8 simulation running on CPU) + b16 attention throughput | started: 2026-12-18T05:15 | next: served path on the real core, API tests, gpqa10 | decode DRAM util (b1, 32K): 0.864 (29.66 ms traced, floor 25.61 ms)

# google/gemma-4-12B-it on one Blackhole chip (p150 target: chip 2 of a QB2 p300c card)

Work in progress. Sections below are filled as items finish.

## Attempts log (estimated vs actual agent-hours)

| # | Item | Expected gain / goal | Est h | Actual h | Result |
|---|---|---|---|---|---|
| 1 | DRAM read-rate probe | floor input: reader count / NoC / packet size | 0.2 | 0.3 | 16 bank-adjacent NOC0 readers ~500 GB/s; 8 readers 443; spread 340–360; NOC1 190–265 |
| 2 | Prefill matmul layout probe (interleaved vs DRAM width-sharded weights) | can prefill and decode share one weight copy | 0.2 | 0.3 | width-sharded gives wrong results (PCC 0.36) at K=3840 → interleaved, bank-strided ownership in decode |
| 3 | Matmul compute probe (matmul_block, TH 8/16/32, LoFi/HiFi2/HiFi4, bfp8/bfp4) | M-core count | 0.2 | 0.3 | HiFi2 TH=16 ≈21 ns/tile → 16 cores ≈1.66× DRAM rate: 16 M cores suffice |
| 4 | Fused decode layer M-core engine v1 (kernels + builder + test) | first correct version | 3 | 1.6 | correct vs fp32 on real weights (all intermediates PCC ≥ 0.9998); 594 µs sliding device span (0.78 of floor) |
| 5 | Per-core wall-clock timestamps in the M kernels | find the gap | 0.3 | 0.3 | stalls at gathers (8–16 µs each), half-1 cores ~10% slower DRAM, 45 µs tail |
| 6 | All-gather probe (unicast/multicast × NOC0/NOC1 × 2–32 KB) | gather cost | 0.2 | 0.2 | NoC-bound: 8 KB/owner 12 µs either way; multicast pays only ≥ 16 KB |
| 7 | gate/up split 32/28 per bank | −20 µs at act join | 0.3 | 0.2 | sliding 594 → 565 µs device |
| 8 | Activation tile height TH = bucket (2/4/8/16) instead of 16 | gathers ∝ TH | 0.5 | 0.5 | TH 2–16 correct, TH 1 not supported by the compute path; TH 2: 538 µs |
| 9 | DRAM probe, partners on NOC1 | +15% bank rate | 0.2 | 0.2 | 16 readers: partners NOC0 357–371 GB/s, NOC1 428–459 GB/s |
| 10 | Half-1 cores read on NOC1 / write on NOC0 | −30 µs/layer | 0.3 | 0.2 | TH 2 device span: sliding 485 µs (floor 465, 0.96), full 526 µs (floor 502, 0.95), attention from DRAM |
| 11 | Gemma4Core decode chain (48 layer programs + LM head, embedding in layer 0), traced | step near the weight floor | 0.5 | 0.4 | attention from DRAM: b1 26.05 ms traced vs 24.71 ms floor (12.65 GB) = 0.95; b16 27.27 ms |
| 12 | Math fidelity HiFi2 → HiFi3 | remove gain bias | 0.2 | 0.2 | HiFi2 q/k/v gains 0.992; HiFi3 0.9998 at +4 µs/layer; HiFi4 +80 µs/layer. Default HiFi3 |
| 13 | Norm scale and residual in fp32 on the SFPU (was FPU eltwise) | remove −0.6% row-scale bias | 0.5 | 0.4 | device row scale was below even bf16-truncated rsqrt; now x_next gain 0.9992–1.0001 (was 0.9936–0.996), +4–8 µs/layer at TH 2 |
| 14 | Attention stage integrated (subagent kernels), L1 arena shared with the M engine | full decode | 2 | 0.5 (lead) | b1 4K 28.79 ms (0.873), b1 32K 29.66 ms (0.864), b16 4K 42.08 ms (0.746), b16 32K 55.55 ms (0.706); teacher-forced decode KL vs fp32: agentic mean 0.039 p95 0.20 top-1 92.7%, code 0.016/0.029/98.3%, reasoning 0.064/0.085/96.4% (300 positions) — spikes at isolated positions, same as prefill |
