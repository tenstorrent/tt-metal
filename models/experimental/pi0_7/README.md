# π0.7 on Blackhole (bring-up)

π0.7 VLA policy (Physical Intelligence, arXiv 2604.15483), minimal variant: 4 cameras at 448 px, prompt, state,
50×32 actions in 5 flow-matching steps. No official weights exist yet, so the Gemma3-4B parts use the public Gemma3
weights and the action expert / heads are seeded random. History, decisions and every number are in
[`post_mortem.md`](post_mortem.md).

| File | What |
|---|---|
| `reference/torch_pi07.py` | PyTorch reference (Gemma3-4B backbone, verified bit-exact against HF; adaRMS action expert) |
| `reference/inputs.py` | deterministic example inputs |
| `tt/ttnn_pi07.py` | TTNN model: one chip, or a 1×2 / 1×4 / 1×8 mesh (vision one camera per chip, tensor-parallel prefix) |
| `tt/pipeline_16.py` | 16-chip socket pipeline: row 0 vision + TP=8 prefix, row 1 the expert split over 8 chips |
| `tests/pcc/test_pcc_pi07_pipeline16.py` | 16-chip pipeline: actions PCC (eager, traced, new noise) and traced latency |
| `tests/pcc/test_pcc_pi07_tt.py` | stage-by-stage PCC vs the reference, then eager and traced latency |
| `tests/perf/bench_pi07_stages.py` | traced latency per stage |
| `tests/pcc/check_reference_vs_hf.py` | reference vs HF Gemma3 (CPU) |

## Run

```bash
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD ARCH_NAME=blackhole HF_MODEL=/path/to/gemma-3-4b-it
# one chip
TT_VISIBLE_DEVICES=0 pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_tt.py
# 1x4 mesh (FABRIC_1D, linear topology)
PI07_TP=4 TT_VISIBLE_DEVICES=0,1,2,3 pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_tt.py
PI07_TP=4 TT_VISIBLE_DEVICES=0,1,2,3 python models/experimental/pi0_7/tests/perf/bench_pi07_stages.py
# 16 chips (rows 0-1 of the Galaxy, picked like pi0.5's 16-chip pipeline; leave TT_VISIBLE_DEVICES unset)
tt-smi -glx_reset
TT_METAL_OPERATION_TIMEOUT_SECONDS=120 pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_pipeline16.py
```

Knobs: `PI07_MM_FIDELITY` / `PI07_MM_FP32ACC` (matmul accuracy, default HiFi2 + fp32 accumulation),
`PI07_CCL_LINKS` (default 2), `PI07_RESID=fp32`. The SigLIP tower's knobs (`PI0_SIGLIP_*`) are set by the model.

## Status (traced, 2026-12-08)

4 cameras, 1,088 prefix tokens:

| | 1 chip | 1×8 mesh | 16-chip socket pipeline |
|---|---|---|---|
| Full forward | 228.2 ms | 145.8 ms | 146.1 ms |
| Actions PCC vs reference | 0.99954 | 0.99954 | 0.99921 |
