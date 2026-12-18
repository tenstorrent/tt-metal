# MQA stage: attempts, estimated vs actual agent-hours

| # | attempt | est. h | actual h | outcome |
|---|---|---|---|---|
| 1 | read ARCH/DESIGN/skills, in-tree DSA ops survey, op probe (topk_large_indices, indexer_score_dsa, sparse_sdpa) | 0.5 | 0.7 | in-tree topk/indexer too slow for decode (17-67 us per op at 4K-32K), sparse_sdpa too slow for prefill (5 us/query row) |
| 2 | fp32 golden split into stage parts, checked vs reference | 0.2 | 0.2 | exact match |
| 3 | paged caches + page copy kernel, ttnn prefill (dense masked SDPA), prefill test | 1.0 | 1.0 | correct (L1 overflows of layer_norm 3072 and SDPA k-chunk 512 fixed: ops LN with folded affine, k chunk 256) |
| 4 | decode fused stage v1 (replicated caches: scoring, 16-bit radix select with NoC histogram merge, gather + flash attention, combine) | 2.0 | 1.6 | correct after the CB-wrap fix (LLK tile indices past the CB end do not wrap) |
| 5 | prefill at any start_pos / n_valid >= 1, chunked-vs-one test | 0.4 | 0.4 | caches bit-identical, y PCC 0.99998 |
| 6 | caches sharded by sequence (block 32*ND), page copy chip filter, prefix all-gather; prefill on it | 0.6 | 0.5 | all prefill cases pass on the card |
| 7 | decode v2 for the sharded caches: CCL core, mesh histograms over the fabric, per-chip attention of all heads, flash-decoding combine | 2.0 | 1.5 | correct first device run (card and 1x4 mesh) |
| 8 | 32K prefill selection check + prefill timings | 0.2 | 0.2 | PCC >= 0.996 on sampled rows; 1.5 / 10.4 / 215 ms per layer at 128 / 4K / 32K (card) |
| 9 | decode latency, round 1: trace breakdown, unicast slice increments (64-producer multicast serialized), q tilize on TRISC, untilized partial rows | 1.0 | 0.8 | b1 4K 319 -> 143 us per layer |
| 10 | decode latency, round 2: BRISC loops (face-order keys, plain loads), zero fills by NoC, leader loops | 0.5 | 0.4 | b1 ~ unchanged (not the bottleneck at short context); see README for the phase breakdown |
| 11 | decode phase chain v3a: slice-total threshold scan (leader 12 K -> ~2 K ticks per round), row-major keys, max exchange removed (combiners weight the cores' rows by exp(m - R) inside the selection matmul; weights built on TRISC from tiles the cores write: column max-reduce + row-indexed broadcast) | 1.5 | 1.6 | b1/32K G=64: 160 -> 121 us; a BRISC-side weight scatter first cost +35 K ticks (BRISC L1 loops ~20 ticks/element), moved to TRISC |
| 12 | partials as tile faces (no untilize / combiner tilize), inactive rows (pos < 0) with test, tf32-exact empty max | 0.5 | 0.5 | b1/32K G=64: 121 -> 111 us; b16/32K 314 us; 1M 384 us; all correctness cases pass (card, 1x4) |
