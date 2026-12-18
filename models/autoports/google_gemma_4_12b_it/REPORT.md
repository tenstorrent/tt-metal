Status: current item: fused decode layer v1 — M-core engine on device (test m1 queued) | started: 2026-12-18T02:40 | next: attention-stage integration, LM head program, Gemma4Core | decode DRAM util (b1, 32K): not measured yet

# google/gemma-4-12B-it on one Blackhole chip (p150 target: chip 2 of a QB2 p300c card)

Work in progress. Sections below are filled as items finish.

## Attempts log (estimated vs actual agent-hours)

| # | Item | Expected gain / goal | Est h | Actual h | Result |
|---|---|---|---|---|---|
| 1 | DRAM read-rate probe | floor input: reader count / NoC / packet size | 0.2 | 0.3 | 16 bank-adjacent NOC0 readers ~500 GB/s; 8 readers 443; spread 340–360; NOC1 190–265 |
| 2 | Prefill matmul layout probe (interleaved vs DRAM width-sharded weights) | can prefill and decode share one weight copy | 0.2 | 0.3 | width-sharded gives wrong results (PCC 0.36) at K=3840 → interleaved, bank-strided ownership in decode |
| 3 | Matmul compute probe (matmul_block, TH 8/16/32, LoFi/HiFi2/HiFi4, bfp8/bfp4) | M-core count | 0.2 | 0.3 | HiFi2 TH=16 ≈21 ns/tile → 16 cores ≈1.66× DRAM rate: 16 M cores suffice |
| 4 | Fused decode layer M-core engine v1 (kernels + builder + test) | first correct version | 3 | (running) | |
