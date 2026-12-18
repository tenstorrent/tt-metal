# Fused framework: attempts and hours

Agent-hours (wall time of the agent, device-queue waits included). Session start 2026-12-18 02:40 UTC.

| # | item | estimate h | actual h | expected | measured | notes |
|---|---|---|---|---|---|---|
| 1 | design study (deepseek_v3_b1 dram_streaming_matmul, all_reduce, qwen38 fused/gr_fold), framework design | 0.5 | 0.4 | | | |
| 2 | program builder, streamer (reader/writer/compute, job table), feeder test | 1.0 | 0.6 | | | |
| 3 | hub (read+norm, write; flat-tile layout, SFPU passes), line all-gather (fabric), dense-FFN block, tests | 1.0 | 0.5 | | | layout trick checked in torch (exact) |
| 4 | first device runs: TRISC compile fixes (offline replay of the JIT commands), streamer test B=1/16 + expert-indexed | 0.3 | 1.5 | correct, ~45 us | PCC 0.9998 vs bfp8 golden; 135 us (B=1), 172 us (B=16) | device queue waits ~1 h of the 1.5 h. Timeline: w1 at DRAM speed (~21 us for 10 MB), w1->w2 hand-off 96 us: 64 multicasts (32 producers x data+sem to a 100-core box) serialise at ~1.5 us each |
| 5 | relay core: producers unicast to one core, one multicast of act2 | 0.2 | 0.1 | 135 -> ~45 us | (pending) | |
