# MiniMax-M3 — Prefill bring-up

TTNN implementation of **MiniMax-M3** and **MiniMax-M3.1** prefill inference for Tenstorrent Blackhole.
Target: one Blackhole Galaxy (8×4 mesh) running **SP=8 × TP=4 + EP=32**.
Configs: [`configs/MiniMax-M3/config.json`](configs/MiniMax-M3/config.json),
[`configs/MiniMax-M3.1/config.json`](configs/MiniMax-M3.1/config.json) (see [Model variants](#model-variants)).

## Architecture

| | |
|---|---|
| Decoder layers | 60; MLP: layers **0–2 dense**, **3–59 MoE** (`moe_layer_freq`); attention: M3 **0–2 dense, 3–59 MSA**, M3.1 **MSA on all 60** (`sparse_attention_freq`). Every layer takes its type from the config. |
| Hidden / MoE intermediate | 6144 / 3072 (dense MLP intermediate 12288) |
| Attention | GQA: 64 q / 4 kv heads, head_dim 128, **partial RoPE** (rotary_dim 64), θ=5e6 (M3) / 1e7 (M3.1), per-head gemma QK-norm |
| Sparse attention (MSA) | block_size 128, top-16 blocks, 4 index heads, index_dim 128, forced-local block |
| MoE (layers 3–59) | 128 experts / top-4 (sigmoid + correction bias, routed scale 2.0) + 1 always-on shared expert |
| Activation | clamped **swigluoai** (gpt-oss): α=1.702, clamp limit=7.0 |
| Vocab | 200064 |

## Model variants

Both releases share the architecture and this implementation; each has its own repo config (the checkpoint's
`text_config`, flattened) and default paths ([`utils/model_variant.py`](utils/model_variant.py)):

| | MiniMax-M3 | MiniMax-M3.1 |
|---|---|---|
| Repo config | [`configs/MiniMax-M3/config.json`](configs/MiniMax-M3/config.json) | [`configs/MiniMax-M3.1/config.json`](configs/MiniMax-M3.1/config.json) |
| Text architecture | `MiniMaxM3SparseForCausalLM` | `MiniMaxM3TinyForCausalLM` |
| RoPE θ | 5e6 | 1e7 |
| MSA layers | 3–59 (0–2 dense attention) | all 60 |
| Checkpoint format | bf16 | MXFP8 linears + NVFP4 routed experts (dequantized to bf16 at load) |
| Checkpoint (weka) | `/mnt/weka/model-weights/llm/minimax/MiniMax-M3` | `/mnt/weka/model-weights/llm/minimax/m3` |
| Tilized cache root | `/mnt/weka/model-cache/scratch/minimax/MiniMax-M3-cache/prefill` | `/mnt/weka/model-cache/scratch/minimax/m3-cache/prefill` |
| Golden traces | `<cache root>/golden` | `<cache root>/golden` |

Selection:

- With a checkpoint (`HF_MODEL`), its `config.json` decides: the text config's `architectures` entry, else an exact
  match of the model-defining fields. The model always runs on the checkpoint's own config values.
- Without one (random-weight unit tests, `ModelArgs(dummy_weights=True)`, harness defaults), `M3_MODEL_VARIANT`
  picks the repo config: `MiniMax-M3` (default) or `MiniMax-M3.1`. Setting it to a variant that contradicts
  `HF_MODEL` is an error.
- Config values the kernels or code fix (routed-expert swigluoai α/limit, sigmoid routing, one shared expert,
  per-head QK-norm, MSA forced-local block / no init block / max score / one index head per KV head / index dim =
  head dim, untied LM head, plain RoPE, no index value branch or KV share) are checked on load
  (`utils/checkpoint.py::check_supported_config`); anything else fails with the offending field.

## Deployment path (Galaxy, 8×4)

- **Sequence-parallel prefill** (SP=8) over the mesh rows, **tensor-parallel** (TP=4) over the columns, **expert-parallel** (EP=32) MoE.
- **Dense attention:** `ring_joint` SDPA (first-chunk + block-cyclic SP-sharded KV-cache read).
- **Sparse attention (MSA):** `indexer_score_msa` → top-k blocks → `sparse_sdpa_msa` (per-core L1 block cache, auto-sized), token-level causal mask, per-device causality via mesh-coord `cluster_axis`. On-device indexed RoPE (whole-cache block-cyclic cos/sin built once).
- **MoE:** DeepSeek EP dispatch/combine + the fused `unified_routed_expert_ffn` kernel with M3's clamped swigluoai activation (`RoutedExpertActivation.SwiGluOai`).
- **KV cache:** SP-sharded, block-cyclic; chunked prefill reads the accumulated prefix on-device.

All ttnn C++ ops and fabric mesh descriptors this model uses are upstreamed and consumed from `main`; this directory is Python only.

## Status

MiniMax-M3 verified on a Blackhole Galaxy against the torch golden KV-cache, per-layer, **race-free** (3 runs bit-identical):

| Run | min PCC across 60 layers (K / V / index_k) |
|---|---|
| 5k one-shot | 0.96289 / 0.87884 / 0.97573 |
| 10k chunked (2×5120, cache-read path) | 0.96380 / 0.88037 / 0.97607 |
| 55k chunked (11×5120, cache-read path) | 0.96738 / 0.88542 / 0.97836 |

Decode is not part of this bring-up.

## Run

MiniMax-M3 is a `trust_remote_code` model: install a `transformers` new enough to carry the `minimax_m3_vl` modeling code, and download the checkpoint (safetensors weights + `config.json` + tokenizer) into a local dir that `HF_MODEL` points at. A tilized weight cache (`M3_WEIGHTS_FROM_CACHE=1`) avoids re-conversion after the first load.

```bash
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
export HF_MODEL=/path/to/MiniMax-M3
export TT_MESH_GRAPH_DESC_PATH=$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_mesh_graph_descriptor.textproto
export EXPERT_DTYPE=bf4 M3_WEIGHTS_FROM_CACHE=1   # bf4 experts (default); EXPERT_DTYPE=bf8 trades ~20% more memory for higher PCC

# Per-layer KV-cache PCC vs golden (one-shot 5120):
PREFILL_CHUNKED=0 PREFILL_TRACE_DIR=/path/to/golden/longbook_5120 \
  python3 models/demos/minimax_m3/tests/galaxy_prefill_kv_pcc.py

# Chunked (2 chunks -> exercises the cache-read path):
PREFILL_CHUNKED=1 PREFILL_CHUNK_SIZE=5120 PREFILL_TRACE_DIR=/path/to/golden/longbook_10240 \
  python3 models/demos/minimax_m3/tests/galaxy_prefill_kv_pcc.py

# Packed (4 x 1024-token chunks per forward):
PREFILL_CHUNKED=1 PREFILL_CHUNK_SIZE=1024 PREFILL_FORWARD_TOKENS_BUDGET=4096 PREFILL_TRACE_DIR=/path/to/golden/longbook_56320 \
  python3 models/demos/minimax_m3/tests/galaxy_prefill_kv_pcc.py
```

Module-level PCC tests (vs torch reference / HF) live under [`tests/unit/`](tests/unit/); golden generation is in [`scripts/`](scripts/). The unit tests that model real dims (RoPE θ, MoE routing, MSA parameters) read them from the selected variant's config, so `M3_MODEL_VARIANT=MiniMax-M3.1 pytest ...` runs them for M3.1; tests that need particular layer types set an explicit schedule (`utils/model_variant.with_layer_schedule`).

The vision encoder (`tt/vision/`, one image per forward) has its own tests on one card, with seeded random weights and no checkpoint: its device tests compare each module and the whole encoder with Hugging Face's vision tower and projector (transformers' `minimax_m3_vl`), and its host tests need no device.

```bash
# The vision tests at the CI grids; M3_VISION_ALL_GRIDS=1 runs every grid of VISION_GRIDS (tests/unit/vision_helpers.py),
# the L1 clash test and the MLP test with fuse_gelu on
pytest models/demos/minimax_m3/tests/unit/ -k test_vision_
# Wall time of the 32-layer encoder on one 672x672 image on an idle chip, on the device and end to end
M3_VISION_TIMING=1 pytest -s models/demos/minimax_m3/tests/perf/test_vision_encoder_timing.py
```

### Images: the media module

The encoder service turns each image into vision tokens through the media module, `MiniMaxM3Media` in
[`multimodal/media.py`](multimodal/media.py). The service opens one chip and calls:

```python
import ttnn
from models.demos.minimax_m3.multimodal import format as media_format
from models.demos.minimax_m3.multimodal.media import MiniMaxM3Media

media = MiniMaxM3Media(hf_config)  # the checkpoint's config.json, as a dict
item = media.prepare("image", rgb)  # rgb: a decoded uint8 [height, width, 3]; resized as Hugging Face's processor does
runs = media.expansion(item)  # [(IMAGE_START, 1), (image_token_index, item.n_tokens), (IMAGE_END, 1)]
value = memoryview(bytearray(media.stored_nbytes(item)))  # or a slot of shared memory of that size

mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), **media.device_params)
media.load(mesh_device, weights_path, "image", {})  # weights_path: the checkpoint directory
media.encode([item], [value])  # writes a header, then the image's bf16 vision tokens
media.close()  # frees the encoder; the caller closes the chip
ttnn.close_mesh_device(mesh_device)

rows = media_format.embeddings(value, 6144)  # what prefill reads: [item.n_tokens, 6144] bf16 bit patterns
```

- An image gives at most 576 vision tokens, at 672x672 after the resize.
- `load` compiles the chip's programs for the resized sizes in `model_options["warmup_sizes"]`, [height, width] pairs,
  by default 672x672 and 560x756, so the first images of those sizes do not wait for a compile.
- `model_options["stub_embeddings"]` makes `encode` write stand-in rows with no chip and no weights, to test the
  serving path.
- One call at a time: `load`, `encode` and `close` are not thread safe. Tested on P150 cards.
- Without the media module, `TtMiniMaxM3VisionEncoder` in [`multimodal/encoder.py`](multimodal/encoder.py) runs the
  encoder directly: `from_weights_path` once, then `forward(pixels)` and `read_embeddings(tokens, out)` per image.

### Compute precision

Two switches ([`tt/compute_configs.py`](tt/compute_configs.py)), each on for MiniMax-M3.1 and off for MiniMax-M3 by
default, and set either way with `=1` / `=0`:

- `M3_PRECISE_MATMULS`: the non-expert matmuls (QKV, index_q/k, o_proj, dense MLP, shared expert) run HiFi3 with
  fp32 accumulation, and o_proj takes the bf16 attention output instead of a bf8 cast.
- `M3_PRECISE_NORMS`: every RMSNorm computes its statistics in fp32.

Off, they run ttnn's default configs. The residual adds are bf16 either way. The routed experts keep their kernels'
own configs (`unified_routed_expert_moe` is fixed at LoFi with bf16 accumulation).

### MiniMax-M3.1 and quantized checkpoints (MXFP8 / NVFP4)

The MiniMax-M3.1 checkpoint's `config.json` carries an MXFP8 `quantization_config` (MXFP8 linears, block
[1, 32]; compressed-tensors NVFP4 routed experts, group 16). It loads through the same path:
`ModelArgs.load_state_dict` and the torch reference (`reference/model.py`) dequantize every weight to bf16 on
read ([`utils/checkpoint.py`](utils/checkpoint.py)), and the tilized cache is then built from those bf16 weights
exactly as for the bf16 checkpoint. The MoE router tensors are stored fp32 and stay fp32 on the host: the gate
weight is rounded to bf16 for the device, and the correction bias is cached fp32 and mean-centered
(`mlp/router/e_score_correction_bias_centered*`; see [`tt/topk.py`](tt/topk.py)). Each variant's default checkpoint dir defaults to its own cache root; any
other checkpoint needs `TT_CACHE_PATH` (cache files do not record their source, so a checkpoint never shares
another's cache):

```bash
# MiniMax-M3.1 from its default checkpoint / cache root / golden dir (HF_MODEL unset; a bare trace name
# resolves under the golden dir)
M3_MODEL_VARIANT=MiniMax-M3.1 PREFILL_CHUNKED=1 PREFILL_TRACE_DIR=longbook_10240 \
  python3 models/demos/minimax_m3/tests/galaxy_prefill_kv_pcc.py

# any other checkpoint of the architecture
HF_MODEL=/path/to/checkpoint TT_CACHE_PATH=/path/to/fresh-cache-root \
  PREFILL_CHUNKED=1 PREFILL_TRACE_DIR=/path/to/golden/<trace> \
  python3 models/demos/minimax_m3/tests/galaxy_prefill_kv_pcc.py
```

The first run reads and dequantizes the source and populates the cache (as slow as the bf16 first run); later
runs load from the cache. The golden trace must come from the same checkpoint
(`scripts/generate_golden_kv_cache.py` records the variant and RoPE θ in its `metadata.json`).

### Environment variables

Every variable the M3 prefill code and its harnesses read. The production runner
(`models/demos/common/prefill/`) has its own `PREFILL_*` set, documented there; the ones the M3 adapter /
runtime consume are listed here.

A multi-turn continuation may resume mid-chunk at any 32-token boundary (the KV-cache writer's tile grid),
which the runner's `PREFILL_PRODUCER_MULTI_TURN_PROB` mode (off by default) exercises.

**Model / weights** (read by `tt/`, apply to every harness and the production runner)

| Variable | Default | Effect |
|---|---|---|
| `HF_MODEL` | unset (required by `ModelArgs`; the KV-PCC harness, golden script and production runner default to the variant's checkpoint dir) | MiniMax-M3 / MiniMax-M3.1 checkpoint dir (bf16 or MXFP8/NVFP4 safetensors + `config.json` + tokenizer); its config decides the variant. Also the tilized-cache root unless `TT_CACHE_PATH` is set. `PREFILL_HF_MODEL` overrides it in the production runner. |
| `M3_MODEL_VARIANT` | `MiniMax-M3` | Model variant when no checkpoint config is given: `MiniMax-M3` or `MiniMax-M3.1`. Picks the repo config for random-weight tests / `ModelArgs(dummy_weights=True)` and the default checkpoint, cache root and golden dir (see [Model variants](#model-variants)). With `HF_MODEL` set it must agree with the checkpoint (or is only used when the checkpoint config is not recognized). |
| `TT_CACHE_PATH` | variant cache root / `$HF_MODEL` | Root for the tilized weight cache `tensor_cache_bfp8_MeshShape([sp, tp])`. Point it at a dir you own when the checkpoint dir is read-only. A variant's default checkpoint dir falls back to that variant's shared cache root on weka; any other checkpoint to its own dir. |
| `EXPERT_DTYPE` | `bf4` | MoE routed-expert weight dtype: `bf4` or `bf8` (~20% more memory, higher PCC). |
| `M3_WEIGHTS_FROM_CACHE` | unset | `1` = load every tilized weight from the cache and skip the source read (also automatic when the cache is complete for the requested layers). |
| `M3_FORCE_LOAD_WEIGHTS` | unset | `1` = read the source weights even if the cache is complete (cache populate / refresh). |
| `M3_LOAD_NLAYERS` | unset (all) | Read only the safetensors shards holding layers `[M3_LOAD_LAYER_START, +N)` plus embed/norm/lm_head. Set by the harnesses from `PREFILL_NUM_LAYERS` / `PROFILE_NUM_LAYERS` / `NLAYERS`. |
| `M3_LOAD_LAYER_START` | `0` | First global layer of the `M3_LOAD_NLAYERS` window (a pipeline rank's adapter sets its `first_layer_idx`). |
| `M3_SHARDED_RESIDUAL` | `1` | Residual-stream layout (`tt/residual.py`): `1` = `emb/tp`-sharded per TP column (attention and the MLPs close with a reduce-scatter only); `0` = full-emb replicated (the layout older baselines were measured on, kept for bisects). |
| `M3_SHARDED_RESIDUAL_NORM` | `gather_first` | Only with a sharded residual: `gather_first` = all-gather the residual shard, then one single-pass norm (measured fastest); `distributed` = 3-op distributed RMSNorm on the shard, then all-gather (the DeepSeek/Kimi/GLM shape, kept for A/Bs). |
| `PREFILL_OVERLAP_SHARED_EXPERT` | `1` | Common prefill runner knob (`PrefillRunParams.overlap_shared_expert_with_dispatch` -> `TtPrefillRuntimeConfig.overlap_shared_expert`), honored by M3's MoE layers (`tt/moe/shared_overlap.py`): `1` = the shared expert runs on its own Tensix sub-device (rows 1-9) concurrently with the routed-expert dispatch (row 0); `0` = it runs before the MoE on the full grid. The standalone harnesses build the runtime with the default. |
| `PREFILL_MEDIA_MAX_REFS` | `0` | Common prefill runner knob: most media refs per forward in the first rank's H2D metadata; every rank and the engine must use the same value. Above `0` the first rank fetches each forward's image embeddings and splices them over the image positions after the token embedding (`tt/tt_prefill_runtime.py`). |
| `PREFILL_MEDIA_STORE_MASTER`, `PREFILL_MEDIA_STORE_*` | unset | Only with `PREFILL_MEDIA_MAX_REFS > 0`, first rank: the media embedding store to read image embeddings from; setting the master turns it on (the rest is listed in `models/common/multimedia_store/config.py`). |
| `PREFILL_MEDIA_STUB_EMBEDDINGS` | unset | Only with `PREFILL_MEDIA_MAX_REFS > 0` and no store: `1` = build each image's rows from its stub key (`models/demos/common/prefill/media/stub_reader.py`), for tests and the producer's synthetic images. With neither, the adapter refuses to start. |
| `M3_MOE_FUSE_SHARED_RS` | `1` | MoE layers: `1` = the shared expert's un-reduced partial is added to the routed output before the MoE's TP reduce-scatter, saving its own collective (mathematically equivalent, the RS is linear; not bit-identical, the added bf16 add rounds before the collective); `0` = it runs its own reduce-scatter / all-reduce. |
| `M3_MOE_HYBRID_THRESHOLD` | `128` on Blackhole with bf4 experts, else off | MoE routed experts (`tt/moe/tt_minimax_moe.py`): experts with at most this many tokens run `moe_fused_swiglu`, the rest `unified_routed_expert_moe`; `0` = every expert on `unified_routed_expert_moe` (the only path off Blackhole; `moe_fused_swiglu` does not fit L1 with bf8 experts). |
| `M3_EMBED_SHARD_VOCAB` | `1` | Embedding table sharding (`tt/parallel_embedding.py`): `1` = 2D vocab + hidden; `0` = 1D hidden only. Each layout has its own cache entry. |
| `M3_INDEX_CACHE_BF16` | unset | `1` = cache the MSA `index_k` in bf16 instead of the K/V cache dtype (bf8), keeping the indexer's hard top-16 block selection stable across chunks. |
| `M3_PROFILE_ZONES` | `0` | `1` = emit the Tracy zone signposts (`utils/profiler_utils.py`); read at import, the profiler harness sets it. |
| `M3_PROFILE_LEVEL` | `2` | Zone detail: `1` attn vs mlp, `2` every block that costs real time, `3` everything incl. norms and sub-splits. |
| `M3_PROFILE_HOST_ZONES` | `1` | `0` = skip the host-side Tracy zones (cosmetic; the signposts are what the parser reads). |

**Fabric / collectives** (harness-side; the production runner uses `PREFILL_FABRIC_MODE`, default `1d` for SP<=8)

| Variable | Default | Effect |
|---|---|---|
| `TT_MESH_GRAPH_DESC_PATH` | script-picked | Mesh graph descriptor. `FABRIC_1D` runs on `single_bh_galaxy_mesh_graph_descriptor.textproto`; ring / torus fabrics need `single_bh_galaxy_torus_xy_graph_descriptor.textproto` (the scripts pick it). |
| `M3_FABRIC` | `1d` | Fabric for both harnesses and their wrapper scripts: `1d`, `1d_ring`, `2d`, `2d_torus_xy` (`utils/fabric_env.py`; same names as the runner's `PREFILL_FABRIC_MODE`). The MSA `high_bw_all_gather` rings by itself on a ring/torus fabric (measurements in PR #55668). |
| `M3_CCL_TOPOLOGY` | `linear` | Topology of the legacy CCLs (`all_gather_async`, `reduce_scatter_minimal_async`) in both harnesses: `linear` or `ring`. `ring` needs a ring/torus fabric. |

**KV-PCC / perf harness** (`tests/galaxy_prefill_kv_pcc.py`, driven by `scripts/run_prefill_perf.sh`)

| Variable | Default | Effect |
|---|---|---|
| `PREFILL_TRACE_DIR` | unset (required in single-run) | Golden trace dir (`metadata.json` with `token_ids`, plus `kv_cache/` for the PCC check), or a bare trace name under the variant's golden dir. In multi-run mode it only seeds the initial capacity and the default `PREFILL_GOLDEN_ROOT`. |
| `PREFILL_CHUNKED` | `0` | `1` = chunked prefill (exercises the cache-read path); `0` = one-shot. |
| `PREFILL_CHUNK_SIZE` | `5120` | Tokens per chunk: whole 128-token MSA blocks per SP rank (a multiple of 1024 at SP=8). |
| `PREFILL_FORWARD_TOKENS_BUDGET` | `PREFILL_CHUNK_SIZE` | Chunked mode: tokens per forward, a multiple of the chunk size. Each forward packs `PREFILL_FORWARD_TOKENS_BUDGET / PREFILL_CHUNK_SIZE` consecutive chunks of the prompt (`TtPrefillRuntime.prefill_forward`); the last forward ends in empty chunks. |
| `PREFILL_NUM_LAYERS` | all 60 | Build / run only the first N layers (sets `M3_LOAD_NLAYERS`). |
| `PREFILL_TPS_ITERS` | `1` | Timed whole-sequence repetitions. |
| `PREFILL_SKIP_PCC` | unset | `1` = perf only, skip the per-layer KV PCC (synthetic traces carry no golden). |
| `PREFILL_EXPECTED_TPS` / `PREFILL_PERF_MARGIN` | unset / `0.05` | Perf gate: assert whole-sequence tok/s within `EXPECTED +/- MARGIN`. |
| `PREFILL_REQUIRE_HIGH_POWER` | `0` | `1` = skip unless the galaxy is at its high-power TDP (perf CI only). |
| `PREFILL_STANDALONE_CHUNKED_PCC` | `0.88` | Per-layer KV PCC floor (also read by `tt/runners/prefill_kv_validation.py`). |
| `PREFILL_STANDALONE_CHUNKED_RECORD_ONLY` | `0` | `1` = record PCCs without asserting (`prefill_kv_validation.py`). |
| `GOLDEN_DIR`, `SRC_TRACE`, `LOGDIR`, `PERF_WORKDIR` | see script header | `run_prefill_perf.sh` trace synthesis and logging paths. |
| `PREFILL_RUNS` | unset | Multi-run mode: load weights once, then run many specs against the resident model. `<file>` (one spec per line, batch), `-` (stdin) or `fifo:<path>` (FIFO server; `quit` exits). Spec keys: `trace= isl= capacity= iters= skip_pcc= expected_tps= perf_margin= pcc_threshold= label=`. Chunked only. |
| `PREFILL_GOLDEN_ROOT` | `dirname(PREFILL_TRACE_DIR)`, else the variant's golden dir | Directory bare `trace=` names resolve under. |
| `PREFILL_MAX_SEQ_LEN` | unset (fit) | Multi-run only: pin the KV-cache capacity for runs without `capacity=`; unset fits the cache to each run's padded length (re-allocates cache + rebuilds RoPE, no weight reload). On a 1D fabric the MSA index_k gather moves close to the whole slot capacity per chunk, so an over-sized cache costs time. |
| `PREFILL_ISL` | trace length | Prefill N tokens: the trace's real tokens tiled cyclically (truncated if shorter). KV PCC still checks the first `min(N, trace)` tokens. Per-spec `isl=` overrides. |
| `PREFILL_WARMUP_ITERS` | `0` | Untimed whole-sequence passes before the timed iterations (iteration 0 carries the per-ISL JIT). |
| `PREFILL_COMPILE` | `1` | `0` = skip `compile()`'s warm-up (three forward variants: first / cache-read / ragged; per-chunk offsets are runtime args, so no per-ISL JIT exists). |
| `PREFILL_RESULTS_JSONL` | unset | Append one JSON line per run (perf, min PCC, status). |

**Zone profiler** (`tests/perf/profile_prefill.py`, driven by `scripts/run_prefill_profile.sh`): `PROFILE_CHUNK`,
`PROFILE_CACHE`, `PROFILE_NUM_LAYERS`, `PROFILE_LAYER_IDS`, `PROFILE_READ_EVERY`, `PROFILE_READ_IN_CHUNK`,
`PROFILE_SKIP_PREFIX`, `PROFILE_STAGES`, `PROFILE_STAGE`, `PROFILE_FABRIC`, `PROFILE_DRY_RUN` and the script's
short aliases (`CHUNK`, `CACHE`, `LAYERS`, `LAYER_IDS`, `LEVEL`, `STAGES`, `STAGE`, `FABRIC`, `NOC_TRACES`,
`SKIP_PREFIX`, `RESULTS_DIR`) are documented in the harness docstring and the script header; see
[`tests/perf/README_profiling.md`](tests/perf/README_profiling.md).

**Other harnesses and tests**

| Variable | Where | Effect |
|---|---|---|
| `NUM_GEN`, `TARGET_LEN`, `NLAYERS`, `FORCE_DENSE`, `EP_SEQ_PER_CHIP`, `NO_SP` | `tests/galaxy_generate_m3.py` | Tokens to generate, prompt length (`5120`), layers to build, all-dense attention (`1`), per-chip EP token count, disable SP (`1`). |
| `PERF_SEQ`, `PERF_LAYERS`, `PERF_EXPERTS`, `PERF_REPS`, `REAL`, `TRACE_REGION` | `tests/perf/test_model_perf.py` | Synthetic model perf test shape / repetitions / real-weights switch / trace region bytes. |
| `M3_CKPT` | `tests/unit/test_msa_layer_vs_ref.py` | Checkpoint dir for the real-weights MSA test (falls back to `HF_MODEL`; the test skips without either). Its config picks the variant whose dims / RoPE the test uses. |
| `RUN_INDEXER_ACCURACY` | `tests/unit/test_indexer_score_msa_accuracy.py` | `1` = run the opt-in indexer accuracy sweep. |
| `M3_VISION_ALL_GRIDS` | `tests/unit/test_vision_*_vs_ref.py` | `1` = run the vision device tests on every image grid of `VISION_GRIDS` (`tests/unit/vision_helpers.py`), not only the CI grids, the L1 clash test of `test_vision_tower_vs_ref.py` and the `fuse_gelu` case of `test_vision_mlp_vs_ref.py`. |
| `M3_VISION_TIMING` | `tests/perf/test_vision_encoder_timing.py` | `1` = run the opt-in vision encoder timing test (builds the 32-layer encoder with random weights). |
| `M3_VISION_ACTIVATIONS` | `tests/perf/test_vision_encoder_timing.py` | The timed encoder's `M3VLVisionModel.activations`: `l1` (the default), `l1_interleaved` or `dram`. The test fails if the L1 check sends the forward to DRAM. |
| `REF_ATTN_Q_CHUNK`, `REF_FFN_TOKEN_CHUNK` | `reference/model.py` | Torch reference chunking (`256` query rows, `4096` FFN tokens) to bound host memory. |
| `OFFLOAD_DIR` | `tests/golden_hf_first_token.py` | HF `accelerate` offload dir for the first-token golden (`/tmp/m3_offload`). |
| `CI` | `tests/test_factory.py` | `true` = parametrize only the largest mesh shape that fits the runner. |

Multi-galaxy pipeline-parallel prefill (2 / 4 galaxies) — running, KV-cache accuracy, and throughput/overlap measurement — is documented in [`docs/PIPELINE_PREFILL_TESTING.md`](docs/PIPELINE_PREFILL_TESTING.md).

## Layout

```
tt/attention/     dense SP (ring_joint) + sparse MSA (indexer + sparse_sdpa_msa), RoPE, KV-cache
tt/moe/   EP MoE (TtMiniMaxMoE + fused swigluoai routed expert), activation
tt/               dense_mlp, layer, model, rms_norm, topk, mlp, weight_cache, tt_prefill_runtime
tt/vision/        vision encoder (ViT tower + projector), its input checks, RoPE tables and program configs; loader.py reads its weights from the checkpoint
multimodal/       media module (media.py), the stored value's format (format.py) and the vision encoder's entry point (encoder.py)
reference/        torch reference model + sparse GQA prefill
scripts/          golden KV-cache generation + verification
scripts/prefill_matrix/  repeatable (new x cached) prefill perf matrix on the 16-stage pipeline (see its README)
docs/             multi-galaxy pipeline-parallel prefill running & testing
configs/<variant>/config.json     MiniMax-M3 / MiniMax-M3.1 text configs (modeling code loaded from the checkpoint via HF_MODEL)
tests/unit/       module-by-module PCC tests
tests/perf/test_vision_encoder_timing.py  opt-in vision encoder timing (M3_VISION_TIMING=1)
tests/            galaxy harnesses (prefill KV-cache PCC, first-token, smoke)
```
