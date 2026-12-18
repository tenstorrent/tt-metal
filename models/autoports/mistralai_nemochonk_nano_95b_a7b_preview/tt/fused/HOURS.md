# Fused framework: attempts and hours

Agent-hours (wall time of the agent, device-queue waits included). Session start 2026-12-18 02:40 UTC.

| # | item | estimate h | actual h | expected | measured | notes |
|---|---|---|---|---|---|---|
| 1 | design study (deepseek_v3_b1 dram_streaming_matmul, all_reduce, qwen38 fused/gr_fold), framework design | 0.5 | 0.4 | | | |
| 2 | program builder, streamer (reader/writer/compute, job table), feeder test | 1.0 | 0.6 | | | |
| 3 | hub (read+norm, write; flat-tile layout, SFPU passes), line all-gather (fabric), dense-FFN block, tests | 1.0 | 0.5 | | | layout trick checked in torch (exact) |
