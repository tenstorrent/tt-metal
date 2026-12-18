# MoE stage hours (agent-hours, estimated vs actual)

| item | est h | actual h | notes |
|---|---|---|---|
| study (ARCH/DESIGN, deepseek b1 streaming experts, custom_mm, gemma4/qwen generic_op patterns, prefill survey) | 0.5 | 0.6 | |
| expert layout + host bfp packer + converter (28 blocks) | 0.7 | 0.5 | conversion wall time ~1 h in 2 background processes |
| expert decode stage kernel + test | 1.0 | 0.5 | correct on first device run |
| router stage kernel + test | 0.7 | 0.3 | |
| combine stage kernel + test | 0.5 | 0.3 | |
| U>1 workers, pattern-B timing, act-rounding variant | 0.3 | 0.2 | |
| prefill v1 (host plan, expert generic_op, combine/up/shared in ttnn) + test | 1.5 | 0.6 | |
| prefill v2 (device router + bucketing, expert kernel over token lists, no host plan) | 1.5 | 1.0 | host routing alone cost ~30 ms at T=8192 |
| offline kernel compile checker (kcheck.py) | 0.3 | 0.3 | saves board resets on compile errors |
| decode gap analysis (wall-clock ticks per worker, ne slope, router scan unroll, opt level) | 0.5 | 0.4 | |
| device queue waits (not agent work) | - | ~1.5 | jobs wait 20-40 min for the lock |
| prefill v2 first device runs, API fixes, merged core ranges, gate/down column split | 0.5 | 0.4 | correct on the first run that reached the device |
| prefill profiling (stage marks, reader phase ticks), slot-sum kernel, shared-expert precision study | 1.0 | 0.8 | slot sum 12.8 -> 0.8 ms at T=8192 |
| prefill experts reader: chunk list pages, W2 double buffer, batched bucket reads, W1 two in flight | 0.7 | 0.5 | |
