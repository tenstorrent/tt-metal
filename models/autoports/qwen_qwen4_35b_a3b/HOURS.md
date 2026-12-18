# Hours record (agent-hours; est = estimate before, act = actual)
| item | start UTC | end UTC | est h | act h | notes |
|---|---|---|---|---|---|
| setup, host check, read reference code | 04:46 | 05:05 | 0.3 | 0.3 | |
| decode design, HC-mix fused stage (first fused program) | 05:05 | 05:27 | 1.0 | 0.4 | 3 device runs to debug |
| subagents: serving stand-in / eval harness (parallel) | 04:49 | 05:24 | 1.0 / 1.0 | 0.6 / 0.5 | |
| fused GDN core stage | 05:28 | 06:40 | 1.5 | 1.2 | 2 device runs |
| 2-chip in-kernel all-reduce (tile + row-compact) | 06:40 | 07:58 | 1.0 | 1.3 | 4 hangs: sem race, slot size, arg offset |
| fused GDN layer attention half (correct + first speed passes) | 08:00 | 08:40 | 3.0 | 0.7 | 9 device runs; 2 hangs (go/ss deadlock, AR sem reset race) |
| GDN attn half speed: conv to proj cores, builder module, trace test, user step v2 | 08:40 | 09:07 | 1.5 | 0.45 | conv move −31k ticks (exp −34k); v2 step −2k/user (exp −7k: unpack-bound, not pack) |
| subagent: fused MoE stage | 08:00 | 09:00 | 3.0 | 3.3 (agent clock) | B=1 2.0×, B=32 1.30× floor |
| subagent: final mixer + LM head + device sampler | 08:00 | 09:00 | 3.0 | 1–2 | B=1 1.15×, B=32 1.34× floor |
| integration prep: device embedding, b|a bf16 (precision), fp32 hyper state, decoder module, commit.sh fix | 09:10 | 10:50 | 2.0 | 1.7 | ~1 h of it lost to a proj_n self-recursion hang (bisect) |
| subagent: MoE layer half + fp32 hyper | 09:10 | 10:20 | 3.0 | 2.3 | B=1 2.8×, B=32 1.47× floor |
| subagent: LmHead module, PLE program, fp32 hyper, PLE split | 09:10 | 10:29 | 3.0 | 2.3 | PLE 2.4×; LmHead B=32 found at 1.7 ms (scan) |
| decoder chain (layers 0–4 incl. QSA), routing-flip diagnosis, config-ring finding, whole-model decode timing | 10:50 | 12:20 | 1.5 | 1.5 | 0.25 h lost to a test bug (positions past capacity) |
| subagent: GDN HC mix v2 port + packed all-reduce + bank map | 10:50 | 11:50 | 1.5 | 2.3 | GDN −16 µs, AR −4 µs per half |
| subagent: LM head bound board + PLE mask + WLATE | 10:30 | 12:00 | 2.0 | 1.7+1.2 | LM head B=32 1.7 → 0.76 ms |
| subagent: QSA races/poisoning, quant study, radix | 11:20 | 12:20 | 2.0 | ~2 | 2 races fixed; outliers = near-ties |
| decoder serving interface, served-loop repro (HOST=n), card outage recovery + devjob post-reset check, exit barriers PLE/LM, ROUTES/ALIAS timing, measured-union floor, coordination | 12:20 | 16:40 | 2.5 | 4.3 | hang repro first misled by cache pollution |
| subagent: GDN speed (NOC split, scalar decay) + mask + token clamp | 12:20 | 13:00 | 2.0 | 2.0 | B=1 150 → 129 µs, B=32 730 → 561 µs |
| subagent: MoE speed + hang root cause (exit ack) + DRAM bench + GDN B=32 pass 2 | 13:00 | 16:25 | 4.0 | 3.4 | NOC balance: MoE B=32 −64 µs; hang fixed |
| subagent: decode accuracy harness, bisect, long-context localization | 11:00 | 16:40 | 4.0 | 5.7 (ongoing) | bisect slowed by cache pollution (own) |
| subagent: QSA defects (stale rows), mask, HC v2, coalescing, gather select | 12:20 | 16:30 | 3.0 | 4.2 | both decode defects one root cause |
| subagent: prefill analysis, fast paths, shape-stable prefill | 12:20 | 16:40 | 5.0 | 4.3 (ongoing) | 0 compiles after warm-up |
| subagent: vLLM adapter on fused decoder (offline), blockers | 12:30 | 14:00 | 2.0 | 1.5 | then resumed 15:30 for serving |
