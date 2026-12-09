# DeepSeek V3: Disaggregated prefill

This directory will contain the implementation of prefill stage for DeepSeek V3 model. More details TBD.

## Multiple models

The prefill runner is a model-agnostic engine in the common package
(`models/demos/common/prefill/`). It drives any model through a `PrefillModelAdapter`; the
DeepSeek-V3 family's concrete adapters live here in `tt/runners/adapters/`, selected by the
**`PREFILL_MODEL`** env var (default `kimi_k2_7`). To integrate a new
model, see
[models/demos/common/prefill/docs/ADDING_A_PREFILL_MODEL.md](../common/prefill/docs/ADDING_A_PREFILL_MODEL.md).

## Environment Variables

- **`PREFILL_MODEL`** — Which model adapter the runner / producers use (`deepseek_v3_d_p` | `deepseek_v32` | `glm_5_2` (runner-only) | `glm_5_3` | `kimi_k2_7` | `minimax_m3` | `gpt_oss_d_p` | `mistral_small_4`). Defaults to `kimi_k2_7`. Replaces the former `PREFILL_MODEL_VARIANT`.

- **`DEEPSEEK_V3_HF_MODEL`** — Path to DeepSeek-R1-0528 weights directory. Falls back to `models/demos/deepseek_v3/reference/` then `/proj_sw/user_dev/deepseek-ai/DeepSeek-R1-0528`.
- **`TT_DS_PREFILL_TTNN_CACHE`** — Directory for cached TTNN weight tensors (`.tensorbin` files). First run writes cache, subsequent runs load directly. Defaults to `{model_path}/tensor_cache_{arch}_{num_devices}dev/`.
- **`TT_DS_PREFILL_HOST_REF_CACHE`** — Directory for cached host reference snapshots used in PCC validation. Defaults to `/tmp/deepseek_v3_d_p_transformer_ref_cache`.
- **`TT_DS_PREFILL_INFINITEBENCH_CACHE`** — Directory for cached InfiniteBench prompt data. Defaults to `/tmp/deepseek_v3_transformer_inputs`.
- **`PREFILL_DFLASH_TAPS`** — Comma-separated layer ids whose final residual output (post-FFN, the next layer's input) the traced one-chunk prefill streams to the host in bf16 for DFlash 2 drafter training. Each stage exports only the layers it runs, through one D2H stream service per stage (`PREFILL_DFLASH_TAPS_SERVICE_PREFIX`, default `dflash_taps_`, plus `stage<k>`), one transfer per chunk framed with its `(slot, pos_start, pos_end)` record; `tt/dflash_prefill/tap_reader.py` on each host drains every local service and keeps the real rows. Knobs: `PREFILL_DFLASH_TAPS_FIFO_TRANSFERS` (default 2), `PREFILL_DFLASH_TAPS_WORKER_GRID` (default `1x1`), `PREFILL_DFLASH_TAPS_GATE_TIMEOUT_S` (default 600). See `tt/dflash_prefill/tap_export.py`; `tests/dflash_prefill/glm53_tap_pcc_gate.py` checks GLM-5.3's taps against the incoai DFlash2 golden.
- **`TT_DS_PREFILL_DEBUG_TOKEN_COUNT`** — Enable debug output for per-expert token counts in MoE forward pass. Set to `1`, `true`, or `yes` to enable. Defaults to disabled. Warning: enabling this adds device-to-host transfer overhead on every MoE layer forward.

## Weight Loading and TTNN Cache

See [tt/WEIGHTS_AND_CACHE.md](tt/WEIGHTS_AND_CACHE.md) for the weight loading contract that every TT module implements.
