# Verification report: relu2_expert_ffn (Phase 0)

## Fixed during review
- `RED_DEPTH` was a literal in the writer and a host constant → routed through one CT arg (`red_depth`).
- op_design.md Work Distribution / Dataflow updated to the implemented core layout (rectangular gather groups, x multicast over the full compute+prep rectangle) and the measured perf baseline.
- l1_ledger.md: cb_x row now records why it is declared on prep cores.

## Registry / rules
- Four declarations present; tagger `(inputs, axes)`; `validate()` first line, SUPPORTED then EXCLUSIONS with typed refusals; no INVALID in the op file.
- Prompt rules: one device program per call ✓ (one `generic_op`); offsets/counts never read on host and not in CT/RT args ✓ (one compile serves all counts — the golden suite reuses one program across count sets); no gate/up second projection ✓; x stays ROW_MAJOR and is tilized in-program ✓.

## Golden suite + verify_supported (`generated/solo_golden/relu2_expert_ffn/stage3`)
| category | count |
|---|---|
| supported_pass | 8 |
| supported_fail | 0 |
| xfail_expected | 0 |
| xpass_drift / xfail_wrong_mode | 0 / 0 |

Note: `eval/eval_test_runner.sh` refuses this worktree (its `_ttnn.so` is the parent checkout's shared build); the suite was run with the same pytest plugins (`eval.metrics_plugin`, `eval.axes_plugin`) + JUnit through `scripts/run_safe_pytest.sh` and fed to `eval.verify_supported`.

## Precision (`test_relu2_expert_ffn_precision_baseline.py`)
| shape | PCC | max abs | mean abs | rel RMS | got/true median (IQR) |
|---|---|---|---|---|---|
| 256×512, 16×32 rows | 0.99968 | 0.962 | 0.1157 | 0.0304 | 0.983 (0.970–0.998) |
| 1536×7168, 16×32 rows | 0.99959 | 0.750 | 0.1129 | 0.0292 | 0.997 (0.981–1.013) |
| 1536×7168, typical 1600 | 0.99959 | 0.756 | 0.1126 | 0.0292 | 0.997 (0.981–1.013) |

## Perf (Phase 0)
See op_design.md "Perf baseline": typical 1.79 ms (target ≤ 1.333), hot 2.62 ms (target ≤ 2.933, met).

## Recommendations (not refinements)
- Matmul work runs on 112 cores; `speed-of-light.md` advises ≤ 110 cores for matmul on Blackhole (di/dt). Not observed as a problem; a G=14 alternative within 110 cores needs a different group size.
- Helper gaps recorded in the kernels: `matmul_block` has no per-k in0 index hook (mm2 is raw LLK); no kernel_lib many-to-one gather (partial reduce-scatter is raw NoC); the activation chain has no packer-thread Activation alias (runs as PostComputeFn).
