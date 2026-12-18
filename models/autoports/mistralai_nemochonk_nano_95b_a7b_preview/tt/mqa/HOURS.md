# MQA stage: attempts, estimated vs actual agent-hours

| # | attempt | est. h | actual h | outcome |
|---|---|---|---|---|
| 1 | read ARCH/DESIGN/skills, in-tree DSA ops survey, op probe (topk_large_indices, indexer_score_dsa, sparse_sdpa) | 0.5 | 0.7 | in-tree topk/indexer too slow for decode (17-67 us per op at 4K-32K), sparse_sdpa too slow for prefill (5 us/query row) |
| 2 | fp32 golden split into stage parts, checked vs reference | 0.2 | 0.2 | exact match |
| 3 | paged caches + page copy kernel, ttnn prefill (dense masked SDPA), prefill test | 1.0 | 0.8 | (device result pending) |
| 4 | decode fused stage v1 (scoring, 16-bit radix select with NoC histogram merge, gather + flash attention, combine) | 2.0 | 1.2 | (device result pending) |
