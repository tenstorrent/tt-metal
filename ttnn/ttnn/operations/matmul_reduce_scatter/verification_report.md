# matmul_reduce_scatter — verification report (Stage 3, solo)

## Self-review findings (and what was fixed)

| Area | Finding | Action |
|------|---------|--------|
| Registry | `INPUT_TAGGERS` (`alignment` only, `(inputs, axes)`), `SUPPORTED` == TARGET, `EXCLUSIONS = []`, `validate()` first line of the entry point, refusals via `_op_contract`; no INVALID; caller errors (links, Ring on a non-wrapping config, scattered dim not in G tile blocks) are `ValueError` | ok |
| One dispatch | one `MeshProgramDescriptor` per call, one `ttnn.generic_op`; no ttnn matmul / CCL ops | ok |
| Design conformance | bidirectional ring (RingBalanced) with relay adds on separate worker cores; Line schedule for `Linear`; compute in transport order (owner `s - sign(1+t)`); each piece sent as soon as it is complete; `num_links` ports per direction (one producer per link and direction); C is a knob | ok |
| Grid fill | 108-110 matmul cores in two lane rectangles; worker strip = last column | ok |
| Performance (found while measuring) | worker gather did one NoC barrier + `done` per matmul core | batched: one barrier per 4-packet batch, `done` for all completed cores |
| | per-loop profiler zones overflowed the marker budget (perf protocol saw 512/600 programs) | zones moved to stage level (permanent) |
| | large-K FFN re-read A from DRAM every piece (residency lost to a large K-block) | `_fit_l1` prefers residency over K-block size; W residency added for dim -2 |
| | chunk rule compared each lane to its own C = 1 | cost model: max over lanes of matmul whole-tile time and DRAM traffic |
| Ledger | `op_design.md ## L1 ledger` updated: W resident option, 8-packet worker CBs | ok |
| Calculator match | `pipeline_spec.json` spec matches the op (bf8b x for the focus case, bf16 out, DRAM interleaved); the pipeline itself is refused by `pipeline_spec.py` (ring relays) | recorded |
| Helper usage | matmul: `compute_kernel_lib::matmul_block`; adds: `add` / `copy` / `eltwise_chain` (DEST-blocked); multicast: `ttnn.Mcast` + `McastArgs`; raw only for fabric sends, remote-L1 gathers and per-tile output writes (no helper covers them; reasons at the top of each kernel) | ok |

## Golden suite (`generated/solo_golden/matmul_reduce_scatter/stage3`)

85/85 passed. `eval.verify_supported`: supported_pass 82, supported_fail 0, xfail_expected 0, xpass_drift 0,
xfail_wrong_mode 0, no_axes_found 3 (the regression tests: rank identity, block placement, determinism — all pass).

## Precision (`test_matmul_reduce_scatter_precision_baseline.py`, 1x4 ring, worst device)

| Case | PCC | max abs | mean abs | rel RMS | got/true median | IQR |
|------|-----|---------|----------|---------|-----------------|-----|
| deepseek_v3_o_proj (bf8b x, HiFi2, Ring) | 0.999996 | 0.0556 | 0.00488 | 0.00340 | 1.0016 | 0.0037 |
| kimi_k3_kda_o_proj (bf16 x, HiFi3, Linear) | 0.999995 | 0.0565 | 0.00470 | 0.00317 | 1.0002 | 0.0038 |
| mimo_v26_flash_o_proj (bf16 x, HiFi4, Ring) | 0.999996 | 0.0740 | 0.00501 | 0.00349 | 1.0018 | 0.0037 |

Gate (helpers.TOLERANCES, bf8b weights): PCC >= 0.998, rel RMS <= 0.03.

## Recommendations

Perf, in order (changelog `## Perf candidates`): split the matmul reader (W path on the writer RISC), the worker tail
(last relay + final), the Line schedule, port placement under the Ethernet cores.

## After the perf tournament (final, `generated/solo_golden/matmul_reduce_scatter/final`)

Golden 85/85; verify_supported: supported_pass 82, supported_fail 0, xfail_expected 0, xpass_drift 0,
xfail_wrong_mode 0, no_axes_found 3 (regression tests, passing). SUPPORTED unchanged and honest.
Perf 1 graduated two changes (final arrival reads on the writer RISC; alternating Line schedule); Perf 2 was all
null. Best measured (fastest chip): DS-V3 o_proj 230.8 us (SOL 123.6; ttnn matmul_reduce_scatter_prefill ~200 us
with bf16 x), DFlash fc 247.4, MiMo MLP down 236.4, GLM FFN 207.6, K3 o_proj (Linear) 264.7. Remaining lever: worker
chain throughput (changelog `## Perf 2`).
