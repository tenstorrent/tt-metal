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
