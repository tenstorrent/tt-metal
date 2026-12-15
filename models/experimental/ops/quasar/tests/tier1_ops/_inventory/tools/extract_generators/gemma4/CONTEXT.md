# gemma4 extraction — shared context for helpers (written by the cluster owner)

Repo: /localdev/bbradel/tt-metal. Read and follow
models/experimental/ops/quasar/tests/tier1_ops/_inventory/EXTRACT_BRIEF.md and SCHEMA.md (same dir).
Style reference: _inventory/extract/gpt_oss.json (look at a few records). STATIC ANALYSIS ONLY: never run
pytest / never import ttnn or model code. Read code. (python3 only for json validation / your own text scripts.)

## Models (configs checked in: models/demos/gemma4/configs/<name>/config.json, use text_config)
manifest "model" values: gemma-4-12b, gemma-4-26b-a4b, gemma-4-31b
- 12B  (gemma-4-12B-it): hidden 3840, inter 15360, heads 16, kv 8 (sliding, head_dim 256), global: kv 1, global_head_dim 512,
  attention_k_eq_v true, 48 layers, no MoE, vision = gemma4_unified_vision (encoder-free embedder, mm_embed_dim 3840,
  patch 16, model_patch_size 48, num_soft_tokens 280), audio = gemma4_unified_audio (hidden 640).
- 26B-A4B (MoE): hidden 2816, inter 2112 (shared MLP), moe_intermediate 704, 128 experts top-8, heads 16, kv 8 (sliding,
  hd 256), global kv 2 hd 512, 30 layers; vision = SigLIP gemma4_vision (1152 hidden, 27 layers, 16 heads hd 72,
  inter 4304); no audio.
- 31B: hidden 5376, inter 21504, heads 32, kv 16 (sliding hd 256), global kv 4 hd 512, 60 layers; SigLIP vision like 26B; no audio.
All: vocab 262144, tie_word_embeddings, final_logit_softcapping 30, sliding_window 1024, layer_types: 5 sliding then 1
full (layer 5 = first global), rope: sliding theta 1e4 default; full theta 1e6 proportional partial_rotary 0.25.

## Hardware / mesh
All entries run on bh_quietbox_2 = 4 Blackhole chips. Assume CI=true.
tests/test_factory.py::parametrize_mesh_with_fabric: default shapes [(1,1),(1,2),(1,4),(1,8),(1,32)] filtered to
<=4 devices, and with CI=true ONLY THE LARGEST fitting shape is kept -> default => (1,4); explicit
mesh_shapes=[(1,1)] => (1,1); [(1,1),(1,4)] => (1,4). FABRIC_1D for multi-device. GEMMA4_TEST_MESH_SHAPES is NOT set.
mesh_tp_and_axis / ccl.mesh_tp_axis: (1,4) row mesh -> TP=4 on axis 1 (GEMMA4_TP_AXIS unset).
Text demo opens (1,4) (row mesh) -> mesh_orientation.dispatch_prefill_default is FALSE (only true for BH (4,1)),
so the MoE token-dispatch prefill / local-routed prefill paths are OFF unless a test explicitly opens (4,1) or sets env.
Mesh in records: {"shape":[1,4],"skus":["bh_quietbox_2"]} (or [1,1]).
Unit entries use HF_MODEL=models/demos/gemma4/configs/<name> (config-only => random weights; tests with markers
gemma4_prefill_trace / gemma4_batched_prefill / gemma4_hf_direct_parity are SKIPPED there via
tests/conftest.py skip_if_config_only_checkpoint; check other uses of skip_if_config_only_checkpoint /
uses_ci_config_only_checkpoint inside tests too). E2E entries use real HF weights (HF_MODEL=google/gemma-4-*-it).
--max-prefill default 8192 (PREFILL_BUCKETS = [128,1024,4096] all run unless test-specific skips).

## Manifest invocations (honour exactly)
26B unit:  -k "not test_bridge_ and not test_full_model_parity and not test_attention_decode_paged_batched and not test_sampling_"
           --deselect tests/unit/test_model.py::test_full_model ; files: test_experts, test_moe, test_router, test_shared_mlp, test_layer, test_model
12B unit:  same -k + same deselect; files: custom_ops/test_sdpa_decode_lse.py, test_attention, test_layer, test_model,
           test_vision_encoder.py::{test_unified_vision_embedder,test_merge_orders_modalities_by_prompt_position,
           test_merge_single_modality_and_two_images,test_merge_rejects_count_mismatch_and_missing_id,
           test_merge_cached_prefix_fills_trailing_placeholders}, test_unified_audio_embedder.py
31B unit (env GEMMA4_TEST_MESH_REUSE=1): whole tests/unit/ dir with --ignore-glob='*/tests/unit/test_vision_*.py',
           --ignore test_lm_head.py, test_prefill_trace.py, test_packed_verify.py, custom_ops/test_sdpa_decode_lse.py;
           same --deselect and same -k.
   (pytest -k is case-insensitive substring over the item name, parametrize ids AND parent names incl. module file
    name, e.g. test_sampling_trace.py is fully excluded by "not test_sampling_".)
E2E (real weights):
  all 3 models: demo/text_demo.py::test_demo (CI: only prefill_128; mesh (1,4); 200 decode tokens, decode trace,
           paged, page_block_size 64), tests/unit/test_lm_head.py
  31B + 12B: tests/unit/test_packed_verify.py (deselect test_packed_verify_batch_perf), tests/unit/test_model.py::test_full_model,
           tests/test_prose_accuracy.py
  31B: tests/test_token_accuracy.py -k batch_1
  12B e2e: tests/unit/test_mm_prefill_vision_device.py
Host-only (*_host.py) files are already confirmed host-only by the owner — ignore them.

## Custom ops (models/demos/gemma4/custom_ops/*)
Every custom_ops/*/op.py dispatches via ttnn.generic_op. Do NOT record generic_op; list it in "skipped" with
source and the custom-op name. DO record any real ttnn ops the custom op wrapper calls around it (allocate
tensors -> ttnn.allocate_tensor_on_device is setup? record ttnn.empty/zeros/reshape/to_memory_config/typecast etc.).

## Output
Write a partial JSON file to the path you are given, top-level {"cluster":"gemma4","records":[...],
"skipped":[...],"notes":"..."} exactly per SCHEMA.md (records with op, source, reached_from, models, phase, mesh,
multi_device, ccl (only when multi_device), args, kwargs, outs, count_hint, confidence, notes). Validate with
python3 -c "import json; json.load(open(PATH))". Collapse identical records (same op+encoded args/kwargs+mesh),
merging sources/reached_from/models. Record per-model variants where shapes differ (separate records).
In "notes" include: covered tests (test::name[params] per model) and skipped tests with reason.
Return a <=300-word summary (record count, ops list, coverage, uncertainties). Do not paste JSON.
