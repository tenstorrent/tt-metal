<!-- template-version: 4 -->

# Qwen3.8-Flash-Next

Qwen3.8-Flash-Next (`model_type: qwen4_exp`) is a hybrid Gated DeltaNet / gated full-attention model with a 512-expert sparse MoE in every layer. On top of the Qwen3.5/3.6 skeleton it adds four parallel residual streams (hyper-connections), a hashed n-gram embedding injected in one layer (PLE), a sparse-attention indexer (QSA) on the full-attention layers, and a sigmoid GDN output gate. This directory implements text-only inference on a Blackhole Galaxy (32 × P150) with TT-NN, reusing the GDN and attention blocks of [`models/demos/blackhole/qwen36`](../blackhole/qwen36).

**Status: bring-up in progress.** The building blocks below are implemented and tested against the HF reference. The full model and the demo run end to end on a Galaxy with the real checkpoint (48 layers); performance is not tuned yet. The vLLM wrapper serves one request at a time and is host-tested only; long contexts rely on the chunked prefill, which matches HF on hardware with random weights (up to 4096 tokens in chunks) but has not yet run the real checkpoint above ~3K tokens.

## Variants

| Variant | HuggingFace card |
|---|---|
| Qwen3.8-Flash-Next | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |

## Tested Configurations

No CI configuration yet. The tests below pass with random weights, the block tests on a 32-chip Blackhole Galaxy simulator (ttsim v1.10.9) and the decoder layer tests on a 32-chip Blackhole Galaxy:

| Test | Mesh | Result |
|---|---|---|
| TP-axis all-reduce / all-gather | 8×4 | exact match |
| MoE dispatch / combine (512 experts, top-10) | 8×4 | exact match |
| GDN prefill (128 tokens), 2D TP | 8×4 | PCC ≥ 0.99 vs HF |
| MoE router (64 experts, 32 tokens) | 8×4 | same experts and weights as HF |
| Full MoE block (64 experts, 32 tokens) | 8×4 | PCC ≥ 0.99 vs a torch transcription of the HF block |
| Hyper-connections + final mixer (17, 32, 100, 128 tokens) | 8×4 | PCC ≥ 0.999 vs HF |
| Attention prefill, 2D TP | 8×4 | hardware only [^attn] |
| Decoder layer 0: GDN + hyper-connections + MoE (64 experts), prefill 128 tokens + 3 decode steps | 8×4 | PCC ≥ 0.99 vs HF (residual 0.999997, GDN ≥ 0.9997, MoE ≥ 0.9998) |
| Decoder layer 3: gated attention + hyper-connections + MoE (64 experts), prefill 64 tokens + 3 decode steps | 8×4 | PCC ≥ 0.99 vs HF (residual ≥ 0.999997, attention ≥ 0.9994, MoE ≥ 0.9998); hardware only [^attn] |
| Decoder layer 1: PLE + GDN + hyper-connections + MoE (64 experts), prefill 128 tokens + 3 decode steps | 8×4 | PCC ≥ 0.99 vs HF (residual ≥ 0.99997, GDN ≥ 0.9996, MoE ≥ 0.9996) |
| QSA indexer: off at/below the budget (128, 2048, 2051 tokens) | 1×1, 8×4 | no mask, as HF |
| QSA indexer prefill (2070, 2176, 4096 tokens; 8×4: 2176) | 1×1, 8×4 | same block selection as HF [^sel] |
| QSA indexer decode (prefill + steps: 128+4, 2048+5, 2176+4, 2070+4) | 1×1 | same block selection as HF [^sel] |
| Attention + QSA, prefill (budget 256: 64, 384 tokens) [^budget] | 8×4 | PCC ≥ 0.999 vs HF |
| Attention + QSA, decode (budget 256: 256+5, 384+4) [^budget] | 8×4 | PCC ≥ 0.9998 vs HF given the device's selection [^sel] |
| Attention + QSA, decode at the real budget (2176+4, also with a 4096-position KV cache) | 8×4 | PCC ≥ 0.99 vs HF given the device's selection [^sel]; hardware only [^attn] |
| Attention + QSA with YaRN, prefill + 8 decode steps at positions up to 1,048,575 | 8×4 | PCC ≥ 0.99 vs HF [^sel]; plain RoPE fails the same checks; hardware only [^attn] |

## Code Support Matrix

What the *code* in this directory supports, independent of what CI exercises.

Legend: 🟢 fully supported · 🟡 supported with known issues / limitations · 🔴 not supported · — not applicable

| Component | Galaxy (8×4 logical mesh on the 4×8 torus) |
|---|:-:|
| Config and per-layer streaming weight loading | 🟢 |
| Gated DeltaNet (sigmoid gate), 2D TP | 🟢 |
| Gated full attention, 2D TP | 🟡 [^qsa] [^attn] |
| Expert-parallel MoE + shared expert | 🟢 |
| Hyper-connections | 🟢 |
| N-gram embedding + PLE | 🟡 [^ple] |
| Decoder layer (PLE + hyper-connections + GDN / attention + MoE) | 🟡 [^layer] |
| QSA sparse-attention indexer, prefill and decode | 🟡 [^qsa-limits] |
| YaRN 1M context | 🟡 [^yarn] |
| Full model + generator (chunked prefill, batched decode) | 🟡 [^model] |
| Independent users, one per chip (up to 32) | 🟡 [^slots] |
| Demo script | 🟡 [^model] |
| vLLM serving | 🟡 [^vllm] |

[^attn]: Implemented; not testable on the simulator: the SDPA kernel packs with L1 accumulation in its softmax row reductions regardless of the compute config, which ttsim does not model (`Disable_pack_zero_flags`). The attention tests are skipped there.
[^layer]: `tt/decoder_layer.py` (`Qwen38FlashNextDecoderLayer`). Attention layers are `Qwen38Attention` (gated attention + QSA indexer) [^qsa-limits].
[^ple]: One user per mesh row (`max_batch_size` 1). Tested inside the decoder layer (layer 1), with a small random n-gram table instead of the real one.
[^model]: `tt/model.py` (`Qwen38FlashNextModel`), `tt/generator.py`, `demo/demo.py`. One user per mesh row (8); every row prefills the same length, a multiple of 128 (the demo left-pads, unmasked), then decodes in lockstep; greedy sampling on the host; no tracing or paging. The prompt goes through the layers in chunks of `prefill_chunk` (2048) tokens (see [Chunked prefill and memory](#chunked-prefill-and-memory-1m-context)); chunked prefill matches HF on hardware with random weights (4096 tokens in chunks of 1024, padded prompts included), not yet with the real checkpoint. Before it, the whole prompt went through each layer at once and the full 48-layer model ran on hardware up to 3072 tokens (above ~3K the GDN conv1d runs out of L1).
[^qsa]: The qwen36 `TPAttention` has no QSA indexer, which is exact for contexts up to 2048 tokens (the indexer keeps every token below its budget). `tt/attention.py` (`Qwen38Attention`) adds it.
[^qsa-limits]: Sparse attention (`ttnn.transformer.sparse_sdpa` over the indexer's token indices) is validated on hardware: the indexer and attention tests at the real budget, YaRN positions up to 1,048,575, and the model `cycle` stacks. On the simulator, attention is computed from plain ops (the indices as a dense host mask) because ttsim cannot run the kernel. Decode keeps one user per mesh row in the internal (non-paged) KV caches and runs `sparse_sdpa` on a single core (work is split by query token). A prefill chunk continues the key caches (`start`); its block scores are computed in groups of queries bounded by `SCORE_BYTES`.
[^yarn]: Static YaRN from the served config (see [YaRN](#yarn-1m-context)); validated per layer on hardware up to position 1,048,575. Full-model runs above ~3K tokens need the chunked prefill, not yet run with the real checkpoint. Open: which YaRN correction range the GPU references use (HF or vLLM 0.24).
[^slots]: `Qwen38FlashNextModel(slot_users=True)`: `prefill_slots` / `decode_slots`, `tt/slots.py`, `tt/slot_attention.py`. See [One user per chip](#one-user-per-chip-up-to-32-users). Not yet run on hardware.
[^vllm]: `tt/qwen38_vllm.py` (`Qwen38FlashNextForCausalLM`), registered by vllm-tt-plugin for `Qwen4ExpForConditionalGeneration`; lane DP, up to 32 requests (one per chip), host sampling, no tracing. See [vLLM serving](#vllm-serving). Host-tested only.
[^sel]: A top-k selection is only defined up to ties (with random weights relu zeroes many block scores), so the selection is checked against the fp32 HF block scores: no block is kept or dropped against them by more than 1% of the top score (bf16).
[^budget]: Attention over the real 2048-token budget does not finish on the 32-chip simulator, so these tests lower the indexer budget to 256 on both HF and the device; the real-budget cases are kept for hardware.

## Prerequisites

- Cloned [tt-metal](https://github.com/tenstorrent/tt-metal) with submodules.
- TT-Metalium / TT-NN installed: see [INSTALLING.md](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md).
- transformers with `qwen4_exp` (the HF reference the tests compare against). It is not in a release yet, so install it from main (tt-metal uses [`uv`](https://docs.astral.sh/uv/)):
  ```
  uv pip install -r models/demos/qwen38_flash_next/requirements.txt
  ```
- HuggingFace access, or `HF_HOME` populated and `HF_HUB_OFFLINE=1`. The tests read only the config and tokenizer (~23 MB), not the weights.

## How to Run

### Host tests (no device)

```bash
pytest models/demos/qwen38_flash_next/tests/test_weight_loading.py
pytest models/demos/qwen38_flash_next/tests/test_rope_yarn.py
pytest models/demos/qwen38_flash_next/tests/test_vllm_wrapper.py models/demos/qwen38_flash_next/tests/test_qwen4_exp_config.py
pytest models/demos/qwen38_flash_next/tests/test_slots.py
```

### Block tests on a Blackhole Galaxy (8×4)

`TT_MESH_GRAPH_DESC_PATH` defaults to the 4×8 torus descriptor (`single_bh_galaxy_torus_xy_graph_descriptor.textproto`). The tests are skipped on systems with fewer than 32 chips.

```bash
pytest models/demos/qwen38_flash_next/tests/test_galaxy_collectives.py
pytest models/demos/qwen38_flash_next/tests/test_galaxy_gdn_attention.py
pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe.py
pytest models/demos/qwen38_flash_next/tests/test_galaxy_decoder_layer.py
```

### Model test and demo on a Blackhole Galaxy (8×4)

`test_galaxy_model.py::test_model_matches_hf` compares a bounded stack with random weights against HF `Qwen4ExpForCausalLM` (logits of every prefill token and of `QWEN38_DECODE_STEPS` decode steps, per mesh row): `gdn_ple` (layers 0-2, also on the simulator), `cycle` (layers 0-3, with the attention layer) and `cycle_qsa` (layers 0-3, QSA budget lowered to 256 on both sides and a 384-token prefill, so the attention layer is sparse) [^budget], and the chunked prefill: `cycle_qsa_chunked` (the same in chunks of 128) and `cycle_chunked` (a 4096-token prefill at the real budget in chunks of 1024; the last prefill token and the decode steps are compared). `test_model_real_weights_matches_hf` compares the first layers of the real checkpoint with HF after a 128-token prefill (`dense`) and a 2176-token one (`qsa`, above the real 2048-token budget). `test_model_real_weights` runs the real checkpoint at `HF_MODEL` (opt-in, ~360 GB): decode from carried state must reproduce the prefill logits, and the full 48-layer model must reach a perplexity below 20 on English prose.

```bash
pytest models/demos/qwen38_flash_next/tests/test_galaxy_model.py -k matches_hf
QWEN38_REAL_WEIGHTS=1 QWEN38_N_LAYERS=48 pytest models/demos/qwen38_flash_next/tests/test_galaxy_model.py -k real_weights
```

The demo generates greedily for up to 8 prompts (one per mesh row). The first run converts the weights and caches them; `--n-layers` runs a bounded stack.

```bash
python models/demos/qwen38_flash_next/demo/demo.py --prompt "The capital of France is" --max-new-tokens 32
python models/demos/qwen38_flash_next/demo/demo.py --prompts-file prompts.json --chat --max-new-tokens 256
python models/demos/qwen38_flash_next/demo/demo.py --prompts-file long_prompts.json --max-seq-len 4096  # QSA above 2048
```

With `--chat`, the chat template opens a `<think>` block, so short `--max-new-tokens` show only reasoning.

Measured on a Blackhole Galaxy (8×4) with the real checkpoint, 48 layers, `--chat --max-new-tokens 48`: the first load (weight conversion and caching) takes ~26 min, later loads from the cache ~20 s; prefill of 128 tokens × 8 users takes 6.0 s and decode 1.49 s/step (5.4 tok/s over 8 users), without tracing. "The capital of France is" is answered "Paris" after the reasoning block. Above the QSA budget (`perf/bench.py`, 2560 tokens × 8 users, 3072-position cache): prefill 6.5 s, decode 1.54 s/step.
### QSA indexer and attention

Host checks of the HF reference (no device):

```bash
pytest models/demos/qwen38_flash_next/tests/test_qsa_indexer.py -k "test_hf_"
```

Indexer on one chip (`[...-1x1]` cases) and on Galaxy, attention on Galaxy:

```bash
pytest models/demos/qwen38_flash_next/tests/test_qsa_indexer.py
pytest models/demos/qwen38_flash_next/tests/test_galaxy_qsa_attention.py
```

On the 32-chip simulator, run the Galaxy tests through [`sim/run_sim.sh`](sim/README.md); an attention test takes about an hour. The single-chip cases run on the 1-chip simulator (`libttsim_bh.so`), which no script sets up yet. From the tt-metal root:

```bash
mkdir -p build/qwen38-sim-1chip
ln -sfn "$PWD/sim/v1.10.9/libttsim_bh.so" build/qwen38-sim-1chip/libttsim.so
cp tt_metal/soc_descriptors/blackhole_140_arch.yaml build/qwen38-sim-1chip/soc_descriptor.yaml
export TT_METAL_HOME="$PWD" TT_METAL_RUNTIME_ROOT="$PWD" PYTHONPATH="$PWD"
export TT_METAL_SIMULATOR_HOME="$PWD/build/qwen38-sim-1chip" TT_METAL_SIMULATOR="$PWD/build/qwen38-sim-1chip/libttsim.so"
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_SLOW_DISPATCH_MODE=1
# tests/conftest.py defaults to the Galaxy descriptor; a single chip needs the P150 one.
export TT_MESH_GRAPH_DESC_PATH="$PWD/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto"
pytest "models/demos/qwen38_flash_next/tests/test_qsa_indexer.py::test_qsa_indexer_decode_matches_hf[blackhole-2048+5-1x1]" -sv --timeout=3600
```

Run one test per process, as `run_sim.sh` does.

### YaRN (1M context)

The checkpoint has plain RoPE up to 262,144 positions. The served config extends it to 1,048,576 with static YaRN (factor 4) through vLLM `--hf-overrides`, for every request. The model takes the RoPE parameters of the served config: `Qwen38FlashNextModelArgs(hf_config=...)` (vLLM's config, overrides applied); without vLLM, `QWEN38_HF_OVERRIDES` (the same JSON as `--hf-overrides`; only `text_config.rope_parameters` is supported), else the same YaRN the server runs (`run_config.DEFAULT_HF_OVERRIDES`, the model card's override). So the bench, demo and tests run the served RoPE without any variable; the HF references in the tests take the same one. `QWEN38_HF_OVERRIDES=none` runs `config.json`'s plain RoPE instead (262,144 positions), e.g. to compare with the checkpoint as shipped.

The resolved RoPE is logged at startup (`Flash-Next RoPE from ...: rope_type=yarn ... correction_max_position=1048576 (low, high)=(16, 24) mscale=1.1386294`), and a `max_seq_len` beyond the positions of the resolved RoPE raises.

The YaRN correction range (the dims whose frequency is blended between the plain one and the plain one / 4) is the one the GPU references ran with. They were served by vLLM 0.30, whose `MRotaryEmbedding` computes the range from 4 x `original_max_position_embeddings` (1,048,576): dims (16, 24). HF Transformers computes it from `original_max_position_embeddings` itself (262,144): dims (14, 22). The two differ in `inv_freq` of dims 15-23 of 32, at every context length; the factor and the attention scaling are the same. `--hf-overrides` cannot express the difference, so it is a switch of its own: `QWEN38_MROPE_POSITIONS_FACTOR` (`4` by default, `1` for HF's range), applied by every entry point, the vLLM server included. The HF references of the tests take the same range (`tests/hf_reference.py` `rotary_embedding`), and the active-configuration line shows it as `yarn_range`.

```bash
pytest models/demos/qwen38_flash_next/tests/test_galaxy_rope_yarn.py   # RoPE ops on one chip, up to position 1,048,575
pytest models/demos/qwen38_flash_next/tests/test_galaxy_qsa_attention.py -k yarn   # one attention layer, long positions
```

### Chunked prefill and memory (1M context)

`Qwen38FlashNextModel.prefill` sends the prompt through the layers `prefill_chunk` tokens at a time (default 2048, `PREFILL_CHUNK_TOKENS`), each chunk continuing the state of the previous one: GDN recurrent and conv state (qwen36's cross-chunk carry), the attention KV cache and indexer key caches (written at the chunk's `start`), and the PLE n-gram context and conv history. Only the last chunk produces logits. Per pass, memory then depends on the chunk, not on the prompt.

```bash
pytest models/demos/qwen38_flash_next/tests/test_qsa_indexer.py -k chunk
pytest models/demos/qwen38_flash_next/tests/test_galaxy_qsa_attention.py -k chunked
pytest models/demos/qwen38_flash_next/tests/test_galaxy_model.py -k chunked
```

Per-chip DRAM, measured on the Galaxy with the real checkpoint (`perf/bench.py`, 8 users, bf16 caches; after a run, so prefill transients are not included):

| | DRAM per chip |
|---|---|
| Total | 31.8 GiB |
| After loading the weights | 6.6 GiB |
| With the caches for `max_seq_len` 65,792 | 8.05 GiB (+1.44 GiB, ~23 KiB per position) |
| Extrapolated to `max_seq_len` 1,048,576 | ~29.6 GiB (+~23 GiB of caches) |

The breakdown below is estimated from the tensor shapes; the measurement is ~45% above it, so the extra (allocator padding, per-chunk buffers kept on device) is still to be identified:

| | Per token | One 1M user per mesh row |
|---|---|---|
| Sparse KV cache, 12 layers × `[V \| K]` bf16 row (512 values: one KV head per chip) | 12 KiB | 12 GiB |
| Indexer key cache + pooled block cache, 12 layers, bf16 | 3.75 KiB | 3.75 GiB |
| Prefill transients at a 2048-token chunk (MoE expert outputs ~1.3 GB, one indexer score group ≤ 512 MB plus its mask and bf16 copies, padded `sparse_sdpa` queries 64 MB) | — | ~3 GB |

The caches are allocated for `max_seq_len` whatever the prompt length, so a 1M `max_seq_len` takes ~16 GiB per chip from the start by this estimate, ~23 GiB as measured. That leaves ~2 GiB per chip, less than the ~3 GB of prefill transients estimated below, so one 1M user per mesh row (8 in total) may not fit as it is today. It does not fit 32 users × 1M (the serving spec's 33,554,432-token pool): the 2 KV heads of 12 layers take 24 KiB per token in bf16 and the indexer keys 3.75 KiB, ~888 GiB in all, more than the ~805 GiB free on the 32 chips; today each KV head is also held twice in a mesh row and the indexer keys four times. With fp8 KV (`sparse_sdpa`'s `FP8_E4M3`), one copy of each KV head and the users spread over all 32 chips (one user per chip, or each user's sequence split across chips), the pool is ~504 GiB, ~15.75 GiB per chip (bfp8 indexer keys: ~450 GiB). The one-user-per-chip layout below fits it.

### One user per chip (up to 32 users)

`Qwen38FlashNextModel(slot_users=True)` serves independent users: slot `4 r + c` is chip `(r, c)` (`tt/slots.py`). A mesh row carries its 4 users' tokens side by side in its residual; GDN and PLE run each user's segment with that user's state, MoE and hyper-connections are per token, and the attention (`tt/slot_attention.py`, `Qwen38SlotAttention`) runs whole on each chip for its own user (weights replicated over the row, the outputs gathered back over it).

- `prefill_slots({slot: prompt})` prefills new users together from position 0, 1024 tokens per user and pass (`SLOT_PREFILL_CHUNK_TOKENS`), any prompt length; a user drops out after its last token, and the other slots keep their state: the cache writes go to per-chip positions (`update_padded_kv_cache(direct_offset=True)`, `0xFFFFFFFF` skips a chip), the GDN zeroes `beta` / `g` past each row's last valid token (the state update becomes the identity) and takes the conv state there, and the PLE takes its history at the same point. It returns each new user's last-token logits.
- `decode_slots(tokens, active)` advances every active slot at its own position (per-chip RoPE, KV row and QSA selection).

Per-chip memory with one user per chip at 1M (estimated, not measured): fp8 KV for both KV heads 12 GiB (1 KiB per token per layer), the QSA block cache 0.75 GiB (decode pools the block in progress from a per-chip running sum, so no raw token keys are kept), the replicated attention weights ~0.6 GB, prefill transients ~3 GB (4 users × 1024 tokens per row through the MoE). About 17 GB of the ~27 GB free; ~410 GiB of caches for 32 users × 1M.

```bash
pytest models/demos/qwen38_flash_next/tests/test_row_cache_write.py   # the per-chip cache write
pytest models/demos/qwen38_flash_next/tests/test_galaxy_slots.py      # users of different lengths, added and reused, vs HF
```

### vLLM serving

vllm-tt-plugin registers `Qwen4ExpForConditionalGeneration` to `tt/qwen38_vllm.py` (`Qwen38FlashNextForCausalLM`); the serving spec is tt-inference-server's `qwen4_exp` impl on `BLACKHOLE_GALAXY` (`FABRIC_2D_TORUS_XY`). `initialize_vllm_model` passes vLLM's `hf_config` (with the YaRN `--hf-overrides`) to the model args, so the model runs the served RoPE, and accepts `--max-model-len` up to the positions of that RoPE (1,048,576). The model owns its RoPE (`supports_model_owned_rope_deltas`): it is text only, so there are no M-RoPE deltas, and `prefill_forward` returns logits only. The wrapper declares lane DP (`supports_tt_lane_dp`): the spec's `data_parallel_size: 8` gives one vLLM lane per mesh row with `max_num_seqs` 4 (= `max_concurrency` 32 / 8), and vLLM slot `lane * 4 + i` is chip `(lane, i)` of the model's one-user-per-chip layout. `prefill_forward` prefills the new requests (`empty_slots`) together; prompts are chunked inside the call (no `supports_chunked_prefill`). `decode_forward` steps every slot with `start_pos >= 0`.

### End-to-end benchmark

[`perf/`](perf/README.md) runs the reproducible benchmark: a timing matrix (input length × batch × trace) with warm-up and repetitions, a Tracy profile split by module, an accuracy guard against a golden file, and op counts on the simulator.

### Run configuration

The vLLM server, the bench and the demo run the same path: one user per chip (`slot_users=True`, `prefill_slots` / `decode_slots`), traced decode. The one-user-per-mesh-row path (`prefill()`, `decode()`, `prefill_one_prompt()`) is used by tests only, so a speedup that only works there does not reach serving. Compare numbers from `perf/bench.py`, whose default (`--trace on`) runs what the server runs.

Every switch that changes what the model runs is read in one place, [`tt/run_config.py`](tt/run_config.py) (`tests/test_run_config.py` fails if another module reads one). `Qwen38FlashNextModelArgs` takes a `RunConfig` (`RunConfig.from_env()` by default), so every entry point applies the same values the same way:

| Variable | Switch | Default |
|---|---|---|
| `QWEN38_GDN_DECODE_FUSED` | Fused `gdn_decode` kernel for the GDN decode | `1` |
| `QWEN38_GDN_CONV_FUSED` | With the fused GDN decode: the decode conv (window shift, depthwise conv, SiLU) as one op (`gdn_conv_decode`), and `gdn_decode_qkv` reading q / k / v straight from its output (no slices, head repeats or typecasts before the recurrence). `0`: the ttnn conv chain before `gdn_decode`. Needs `QWEN38_GDN_DECODE_FUSED=1` | `1` |
| `QWEN38_GDN_NORM_FUSED` | With the fused GDN conv: the output RMS norm and `sigmoid(z)` gate as one op (`gdn_rms_norm_gated`). `0`: the ttnn norm and gate (reshape, `rms_norm`, reshape, sigmoid, multiply). Needs `QWEN38_GDN_CONV_FUSED=1` | `1` |
| `QWEN38_GDN_DRAM_READERS` | GDN input projection ([qkv \| z \| a \| b]) as a DRAM-sharded decode matmul with this many readers per DRAM bank (`1`-`3`); unset: the interleaved weight. The weight is zero-padded to full bank shards. The output projection keeps the 1D decode config (`QWEN38_DECODE_MATMUL_1D`), faster there. Needs `QWEN38_FUSED_PROJ=1`. **Off by default: with 2 readers the input projection is ~20% faster (46.7 → 37.4 us per chip), but that is ~0.33 ms of an ~89 ms decode step, below the noise, and the padded weight makes prefill 1.4-2% slower. Turn it on (with `2`) only when decode is more DRAM-bound, so that the ~9 us per GDN layer shows in the full model** | unset |
| `QWEN38_SPARSE_PREFILL` | Sparse MoE experts in prefill | `1` |
| `QWEN38_BATCH_POST_COMBINE` | Batch NoC reads and skip non-local expert slots in sparse MoE post-combine reduce. Off by default: approximately 2.8x kernel speedup was measured, but no measurable full-model TTFT improvement was demonstrated, and batching increases L1 circular buffer usage. | `0` |
| `QWEN38_SPARSE_MIN_TOKENS` | Fewest tokens per mesh row of a prefill pass that takes the sparse experts (a multiple of 64) | `1024` |
| `QWEN38_MULTICORE_ROUTER` | Multicore TopK MoE router | `1` |
| `QWEN38_FUSED_SHARED_EXPERT` | Shared expert gate / up / scale as one linear | `1` |
| `QWEN38_FUSED_HC` | Fused hyper-connections in decode (`tt/fused/`): the read as two programs, the write as one (bitwise equal to the chain), instead of about 33 ttnn programs per hyper-connection; prefill keeps the chain. On the 4-layer profile, decode hyper-connection device time 1.34 → 0.97 ms and 977 → 737 programs per chip | `1` |
| `QWEN38_FUSED_BOUNDARY` | Decode block boundaries through `tt/fused/boundary.py` (`DecodeBoundary`): the TP reduce of the block output, the hyper-connection write and the next read behind one call (the mixer -> MoE boundary so far). Needs `QWEN38_FUSED_HC=1`. Stage 1 (`fused_write`): the write runs inside the read's first program (one program and the residual's DRAM round trip fewer per boundary; about 1.2 % of the residual's elements round to the neighbouring bf16 value, 1 ulp). Off until the boundary profile and the 48-layer fused vs staged model test have run (TEN-122) | `0` |
| `QWEN38_ASYNC_TP_REDUCE` | Asynchronous TP all-reduce in decode. It needs one decode token per mesh row, so it works in the one-user-per-row layout only; with one user per chip (server, bench, demo) it is logged as not supported and stays off | `0` |
| `QWEN38_ROW_SPLIT` | Row-split prefill on the vLLM server: one request alone, longer than `QWEN38_SPLIT_MIN_TOKENS`, on all 8 mesh rows | `1` |
| `QWEN38_SPLIT_MIN_TOKENS` | Shortest prompt that takes the row split | `2048` |
| `TT_QWEN38_TRACE_SPLIT` | Traced row-split steps (`tt/split_trace.py`). The server and the generator capture them at start-up, after the prefill warm-up and before the decode traces (`Qwen38FlashNextModel.capture_split_traces`): the key of the shortest prompt first, up to `QWEN38_MAX_SPLIT_TRACES` and the trace region minus the decode traces' reserve; then no split trace is captured while serving, and a step without a trace runs eagerly. The start-up log lists every key as traced or eager (and why). Without the start-up capture (tests, scripts that call `warm_up_prefill` only) a key is captured after the first prompt that runs it | `1` |
| `QWEN38_MAX_SPLIT_TRACES` | Most row-split traces kept | `8` |
| `QWEN38_DECODE_TRACE_RESERVE_MB` | Trace region the start-up split captures leave for the decode traces. When the decode capture still does not fit, the split traces are released (their steps run eagerly) and the decode traces captured again | 72 MiB per decode QSA width |
| `QWEN38_SERVING_DRAM_HEADROOM_MB` | Largest free DRAM block per chip the start-up row-split captures leave for serving: the capture stops before a key that would leave less (the remaining keys run eagerly, logged as `dram_headroom`). `0` turns the check off | `4096` |
| `QWEN38_DRAM_CENSUS` | Diagnostic: log which model attributes hold device memory, and what changed, over the start-up row-split capture and after every served prefill (`tt/device_memory.py`) | `0` |
| `QWEN38_SPARSE_FABRIC2D` | The sparse prefill MoE's dispatch / combine through `dispatch_fabric2d` / `combine_fabric2d`. Its ops need larger fabric packets: `demo.open_galaxy` (and so the bench) opens the mesh with `sparse_moe.fabric2d_router_config()`; a vLLM server must pass the same router config in its device parameters (vllm-tt-plugin's fabric_router_config hook) | `1` |
| `QWEN38_FABRIC_PAYLOAD_BYTES` | Fabric packet payload `demo.open_galaxy` opens the mesh with, instead of the default or the fabric-2D one (experiments) | unset |
| `QWEN38_TRACE_REGION_SIZE` | Trace region of the traced decode (bytes). The server opens the mesh with the spec's `override_tt_config` `trace_region_size` (vllm-tt-plugin's default is 50 MB): the vLLM wrapper checks it against this value before the start-up captures and stops with an error when they differ | 700 MB |
| `QWEN38_HF_OVERRIDES` | RoPE without vLLM (bench, demo, tests); `none` runs `config.json`'s plain RoPE. The server passes `--hf-overrides` instead (see [YaRN](#yarn-1m-context)) | the server's YaRN |
| `QWEN38_MROPE_POSITIONS_FACTOR` | The YaRN correction range is computed from this many times `original_max_position_embeddings`: `4` as vLLM 0.30, the server of the GPU references (dims 16-24), `1` as HF Transformers (dims 14-22); see [YaRN](#yarn-1m-context) | `4` |
| `QWEN38_PREFIX_CACHE` | Prefix caching on the vLLM server (`tt/prefix_cache.py`): declares it to vllm-tt-plugin and resumes a cached prefix from GDN / PLE state snapshots. Opt-in until it is validated on the Galaxy | `0` |
| `QWEN38_PREFIX_CACHE_SNAPSHOTS` | GDN / PLE state snapshots per user with prefix caching (DRAM per chip: the model logs it); at least 1 | `4` |
| `QWEN35_GDN_STATE_BF16`, `QWEN35_GDN_DECODE_BF16` | bf16 GDN state / decode math; read by the inherited qwen36 GDN as well, not supported: keep unset (bf16 state needs `QWEN38_GDN_DECODE_FUSED=0`) | `0` |

The defaults are what serving runs, so the serving spec sets none of these and the bench, demo and server agree without any variable; a variable is for an experiment against the default. A switch takes `0` or `1` (`QWEN38_GDN_DRAM_READERS`: `1`-`3`, `QWEN38_MROPE_POSITIONS_FACTOR`: `4` or `1`); any other value raises. Always on, with no switch: the fused GDN prefill, QSA sparse attention above 2048 tokens, the fp32 GDN g-gate, the fp8 KV cache of the one-user-per-chip attention. The checkpoint is always `Qwen/Qwen3.8-Flash-Next` at its pinned revision (`QWEN38_HF_REVISION` selects another one).

Every entry point logs what the built model actually runs, read from its layers, once at start-up and again when it changes:

```
Flash-Next config: traced_decode=on sample_on_device=unsupported layout=slot sparse_prefill=off multicore_router=off fused_shared_expert=off async_tp_reduce=n/a gdn_decode_fused=on gdn_state=fp32 tiled_ple=off kv_cache=fp8_e4m3 trace_region_mb=700 prefill_chunk=1024 max_seq_len=204800 layers=48 rope=yarn(hf_config) yarn_range=16-24 tt_metal=<commit>
```

On the server `sample_on_device` is what vllm-tt-plugin set up: `unsupported` (the model class declares no device sampling, as today), `off` or `on` (its `sample_on_device_mode`, passed to the warmup as `can_sample_on_device`). The vLLM server's line also lists its row split before `tt_metal`: `row_split` is `on`, `off` (`QWEN38_ROW_SPLIT=0`) or `unsupported(<why>)` when the model can never take it (bf16 GDN state, or a QSA budget that is not a multiple of rows × 128 tokens), with `split_min_tokens`; each prefill's log line says which path it took. The generator (and so the demo and the bench) decides the same way (`row_split.takes_row_split`): a batch of one prompt longer than `split_min_tokens` takes the row split, so the bench measures the server's prefill path; the bench stores it as `prefill_path`. It also lists the `vllm_tt_plugin` and `tt_inference_server` commits. The line also shows `sparse_fabric2d` (`QWEN38_SPARSE_FABRIC2D`), read from the built MoE layers. The generator (and so the demo and the bench) logs it at each prefill, the vLLM wrapper at `warmup_model_decode` and whenever the decode mode changes. The bench stores it with every result (`active_config`, plus the `run_config` switches at load), and `perf/compare.py` lists the switches in which a variant differs from the baseline.

Benchmark command (the baseline is the same command on `main`); no model variable is needed, the defaults are the server's:

```bash
export HF_HUB_OFFLINE=1
python models/demos/qwen38_flash_next/perf/bench.py --label <name> \
    --isl 128,1024,4224 --batch 1,32 --osl 32 --reps 3 --trace on
python models/demos/qwen38_flash_next/perf/compare.py <baseline>/timing <new>/timing
```

- Keep the default `--trace on`: `--trace off` runs an eager decode, which the server never does.
- A change counts only beyond the run-to-run spread (`compare.py`, at least 2 repetitions); check accuracy with `--golden` (recorded once on the baseline with `--record-golden`, `min_pcc` ≥ 0.95).
- `trace events` must show `timed_captures: 0`: a trace captured inside a measured step adds seconds.
- On the server the log must show `replaying the captured decode trace`, not `running op by op`, and the same `Flash-Next config` line.

The serving spec (tt-inference-server, `qwen4_exp` on `BLACKHOLE_GALAXY`) needs `data_parallel_size: 8` (one vLLM lane per mesh row, 4 users each), the YaRN `hf-overrides`, `trace_region_size` equal to `QWEN38_TRACE_REGION_SIZE` (checked at start-up), `fabric_config: FABRIC_2D_TORUS_XY` and `l1_small_size: 24576`, with vllm-tt-plugin at `d6f3df2` or newer (an older one runs `data_parallel_size` as separate processes).

## Details

- **Entry points:** `tt/generator.py` (`Qwen38FlashNextGenerator.from_pretrained`) and `demo/demo.py`. `tt/model.py` (`Qwen38FlashNextModel`) stacks embedding -> decoder layers -> final hyper-connection mixer -> lm_head; HF has no separate final RMSNorm (the mixer's zero-centred norm is the final norm, and the checkpoint has no `norm.weight`). The embedding is sharded over the row's columns on the hidden dim (all-gathered), lm_head on the vocab dim. `weight_mapping.check_weight_coverage` fails on any checkpoint tensor the model does not read or explicitly ignore (the n-gram hash constants). `tt/decoder_layer.py` (`Qwen38FlashNextDecoderLayer`) assembles one decoder layer from the building blocks: `tt/moe.py` (`Qwen38MoE`) `tt/gdn.py` (`Qwen38GatedDeltaNet`: the qwen36 `TPGatedDeltaNet` with an fp32 g-gate) and `tt/attention.py` (`Qwen38Attention`: the qwen36 `TPAttention` plus the QSA indexer), configured by `tt/model_config.py` (`Qwen38FlashNextModelArgs`).
- **Parallelism (logical mesh 8×4):** tensor parallel 4 along mesh axis 1 for GDN, attention and the shared expert. Data parallel 8 along axis 0, where each row serves its own users. Routed experts are expert parallel over all 32 chips, with dispatch/combine along axis 0 and one all-reduce along axis 1.
- **Weights:** read straight from safetensors, never through the HF model. `Qwen38FlashNextModelArgs.checkpoint()` streams them layer by layer: `layer(i)` and `globals()` are lazy (a tensor is read only when looked up), and `ngram_table()` reads n-gram rows through a memory map instead of loading the 102 GB table. A hub id is snapshotted without weights; shards are downloaded on demand. `load_state_dict()` loads the first `n_layers` eagerly, for small runs.
- **Architecture:**
  - 48 layers: 3 Gated DeltaNet layers per gated full-attention layer.
  - GDN output gate `sigmoid` (`output_gate_type`).
  - 24 query / 2 KV heads, head dim 256, partial RoPE (0.25) with text-only M-RoPE, plain or YaRN (`tt/rope.py`: one host table of every position, sliced per prefill / decode step; the YaRN attention scaling is baked into cos / sin). KV heads are replicated to one per TP device.
  - MoE: 512 experts, top-10, softmax router with renormalised weights, sigmoid-gated shared expert.
    Prefill runs the routed experts sparsely (`tt/sparse_moe.py`: only each expert's own tokens) from 1024 tokens per row (a multiple of 64), in both layouts; shorter prefills and decode run them densely. `QWEN38_SPARSE_PREFILL=0` forces the dense path, and the path each prefill size takes is logged once.
  - QSA on the full-attention layers (`tt/qsa_indexer.py`, `tt/attention.py`): keys mean-pooled into blocks of 4, each query keeps its 512 best-scoring complete blocks plus its partial tail block (2048-token budget); a query that sees at most 512 complete blocks keeps every token. The indexer emits each query's token indices, and attention gathers only those rows of the KV cache (`tt/sparse_kv_cache.py`, `ttnn.transformer.sparse_sdpa`; rows stored as `[V | K]`, query heads padded to 32) in prefill and decode; decode caches the pooled block keys. A prefill chunk scores its queries against every block so far in groups whose fp32 scores stay below `SCORE_BYTES` (512 MB), so no prefill buffer grows with the square of the prompt.
- **Tests:** compare every chip's output against the official HF `qwen4_exp` modules (`tests/hf_reference.py`) with seeded bf16 random weights. Each mesh row gets its own input.

## Notes

- Device weights are cached under `$TT_CACHE_PATH/BHGLX/tensor_cache_bfp8_mesh8x4/layers.<i>/` (`args.layer_cache_dir(i)`). Once cached, the MoE loads its weights from the cache without reading the experts from the checkpoint.

### Full-mesh cached prefill (experimental)

| Environment variable | Description | Default |
|---|---|---|
| `QWEN38_SLOT_PREFILL_CACHE` | Enable persistent slot prefill traces | `0` |
| `QWEN38_PREFILL_CACHE_C32` | Enable full-mesh 32-user prefill trace capture | `0` |
| `QWEN38_PREFILL_CACHE_C32_LENGTHS` | Comma-separated physical trace lengths | `128,256,512,1024,1152,2048` |

Both cache switches must be enabled to capture full-mesh prefill traces.
The configuration is read through RunConfig during model initialization.

The configured lengths control startup trace capture and residency,
independently of the eager prefill chunk size.

Full-mesh cached prefill currently requires all 32 slots to participate
in an isolated, position-zero prefill. Partial batches, incompatible
trace shapes and requests with unrelated live users retain eager execution.

Production enablement remains subject to full-model memory,
correctness and serving cache-hit validation.
