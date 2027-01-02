# Disaggregated MLA prefill

This package contains shared MLA, MoE and KV-cache code for GLM, Kimi and Mistral.
The [common registry](../common/prefill/adapter.py) also serves Llama, GPT-OSS and MiniMax.

## Launch selection

Set `PREFILL_MODEL` on every runner and producer or use a [manifest](tt/runners/manifests/)
that supplies it. Explicit and manifest selections must agree. A missing or retired selection
fails before device startup. There is no default checkpoint.

The supported keys are `glm_5_3`, `glm_5_4`, `kimi_k3`, `kimi_k3_1`,
`mistral_large_4`, [`mistral_5_flash`](tt/mistral_5_flash/README.md), `llama_3p1_8b`, `gpt_oss_d_p` and `minimax_m3`.

For example, set `PREFILL_MANIFEST=$TT_METAL_HOME/models/demos/deepseek_v3_d_p/tt/runners/manifests/glm53.json`
inside each rank's launch environment. See the [launch guide](../common/prefill/runners/RUN_COMMANDS.md)
and [adapter guide](../common/prefill/docs/ADDING_A_PREFILL_MODEL.md).
When migrating a launcher, select a supported model and its matching checkpoint, topology and cache.
Old checkpoints and golden traces are not interchangeable. No stored data needs to be deleted.

## Reference and component test settings

These variables also support independent component tests. They do not select a serving model.

- **`DEEPSEEK_V3_HF_MODEL`** — Path to DeepSeek-R1-0528 weights directory. Falls back to `models/demos/deepseek_v3/reference/` then `/proj_sw/user_dev/deepseek-ai/DeepSeek-R1-0528`.
- **`TT_DS_PREFILL_TTNN_CACHE`** — Directory for cached TTNN weight tensors (`.tensorbin` files). First run writes cache, subsequent runs load directly. Defaults to `{model_path}/tensor_cache_{arch}_{num_devices}dev/`.
- **`TT_DS_PREFILL_HOST_REF_CACHE`** — Directory for cached host reference snapshots used in PCC validation. Defaults to `/tmp/deepseek_v3_d_p_transformer_ref_cache`.
- **`TT_DS_PREFILL_INFINITEBENCH_CACHE`** — Directory for cached InfiniteBench prompt data. Defaults to `/tmp/deepseek_v3_transformer_inputs`.
- **`TT_DS_PREFILL_DEBUG_TOKEN_COUNT`** — Enable debug output for per-expert token counts in MoE forward pass. Set to `1`, `true`, or `yes` to enable. Defaults to disabled. Warning: enabling this adds device-to-host transfer overhead on every MoE layer forward.

## Weight Loading and TTNN Cache

See [tt/WEIGHTS_AND_CACHE.md](tt/WEIGHTS_AND_CACHE.md) for the weight loading contract that every TT module implements.
