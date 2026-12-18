Current item: platform probe and runner | started 2026-12-18 15:25:23 UTC | next: layer graph and floor model | latest B1 32768 DRAM utilization: unmeasured

# Inkling 2 Mini on QB2

Text only. The supplied [run spec](run_spec.json) selects a 1×4 mesh, TP4, B1 and up to B16. The 48-hour budget began on 18 December at 15:22:31 UTC. Long evals open at 24 active hours or measured 50% DRAM utilization at B1 with 32,768 cached tokens.

## Platform

- Host qb2-120-p02t05, four p300c chips with firmware 19.15.0.0 on two cards. Slurm reports this exact node allocated in job 294137 (vk-release) since 14:43:17 UTC, before checkout preparation at 15:05. The run service uses the local ttuser account, distinct from the allocation owner. Treat the supplied whole-node target as scoped to that active allocation. Verify it remains active and check the four nodes for other holders before every device job. No scheduler or other session changes.
- At entry, 224 GiB available RAM and 1.2 TiB local free disk. All four device nodes idle. Idle AICLK 800 MHz.
- Codex gpt-6.3-astra, bringup plugin 0.2.0. See the spec for stack sources and bases. Checkout after preparation 2973d14fe89e41806072a554b0c42d2a721720f7 and vLLM TT plugin 0.1.0 at 4349966094f9327d60762a6810b9216bb406ef3d. vLLM 0.32.0+empty, installed version file has no commit. TTNN 0.75.0rc10.dev4821+g047ade5eb65, torch 2.11.0+cpu, Transformers 5.16.1.
- No changes outside this model directory.

## Work log

| Attempt | Estimate (agent h) | Actual (h) | Finding |
|---|---:|---:|---|
| Survey | 0.05 | 0.04 | Studied DeepSeek B1 decoder_block's unified RISC roles, CB reuse and in-program fabric and Qwen Flash Next gr_fold's two-phase TP4 line. The checkpoint requires relative bias, sinks, causal conv, residual attention and cross-pass messages. |
| Platform probe and runner | 0.2 | in progress | Measure the read ceiling with the weight tile size and a traced replay. |
