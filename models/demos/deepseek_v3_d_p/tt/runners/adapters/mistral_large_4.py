# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Mistral Large 4 prefill adapter.

A DSA (sparse-attention) MLA + MoE model on the GLM-5.3 path, so it subclasses ``MLAPrefillAdapter``.
Its config is hand-built by ``mistral_large_4_hf_config`` (see ``reference/mistral_large_4_config.py``),
which also carries the per-layer schedules (``indexer_types``, ``no_rope_layers``, ``kv_source_layers``)
the device code reads at construction.

It does not subclass ``GLM53Adapter``: that class's defaults name GLM's checkpoint, weight cache, golden
trace, PCC bars and checkpoint key layout, and every one of them would apply here without an error.

``check_binding`` accepts the 4x4 tray-half stage with SP on axis 0 only, and only the layers of one of the two stages
of one Galaxy (``is_galaxy_stage``): [0, 35) or [35, 72), the manifest's ``PREFILL_PP_LAYER_COUNTS``. Layer 35, the KV
source, sits on stage 1 with all its consumers, so only the activation crosses the cut; any other split is refused. It
validates the stage's chunk and KV window (against the measured ``MAX_KV_TOKENS`` and ``MAX_CHUNK_SIZE``).
``allocate_kv_cache`` is the shared DSA one (one KVPE slot per layer, KV-sharing consumers included).

Select it with ``PREFILL_MODEL=mistral_large_4``.
"""

from __future__ import annotations

import os
from typing import Callable

from loguru import logger

from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.common.prefill.runners.kv_bank_alignment import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter

# The stage mesh this model runs on (manifests/mistral_large_4_4x4.json): a 4x4 Galaxy tray half, [LINE, RING], SP on
# the line (axis 0) and TP on the ring (axis 1); two stages on one Galaxy, one a tray half (is_galaxy_stage).
STAGE_MESH_SHAPE = (4, 4)
STAGE_SP_AXIS = 0
# The one split this model runs: stage 1 starts at layer 35, the KV source, so its KV record never crosses the cut.
STAGE_CUT = 35
# The KV tokens a stage holds (user slots x window) and the chunk size its 4x4 stages ran at (the manifest's).
MAX_KV_TOKENS = 1_064_960
MAX_CHUNK_SIZE = 2560


def is_galaxy_stage(first_layer: int, num_layers: int, model_layers: int) -> bool:
    """Whether layers [first_layer, first_layer + num_layers) are one of the two stages of one Galaxy: [0, STAGE_CUT)
    or [STAGE_CUT, model_layers)."""
    return (first_layer, num_layers) in ((0, STAGE_CUT), (STAGE_CUT, model_layers - STAGE_CUT))


class MistralLarge4Adapter(MLAPrefillAdapter):
    # --- identity & runner defaults ---
    name = "mistral_large_4"
    model_config = MistralLarge4Config
    hf_model_default = "/mnt/models/mistralai/Mistral-Large-4-1T-A52B"
    # No default: set PREFILL_TTNN_CACHE (serving; run_multirank_pcc.sh sets the prepared Weka cache) or
    # TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE (tests).
    ttnn_cache_default = ""
    # Start-up is cache-only: an incomplete cache is an error, never a build. The start-up builder
    # (weight_categories) reads the DeepSeek-V3 HF layout (model.safetensors, TtMoe gate and shared-expert
    # categories), not this checkpoint's consolidated-*.safetensors; the cache is built host-only by
    # scripts/prepare_mistral_large_4_cache.py (tt/runners/mistral_large_4_weights.py), which the start-up check
    # (TtPrefillBlock.check_cache_complete) agrees with.
    builds_missing_weight_cache = False
    # The serving golden (the producer's prompt pool + the KV PCC gate's reference): the trace below with token_ids =
    # its 60 prompt ids + the first 8132 completion ids, the 8192 tokens its KV rows hold (the trace's own token_ids are
    # the prompt only). Streams are links into the trace; its derive.py and metadata `derived_from` hold the
    # provenance. KV-sharing consumers are scored against their source's KV (prefill_kv_validation.golden_kvpe_layer).
    prefill_trace_default = (
        "/mnt/weka/model-cache/scratch/mistralai/Mistral-Large-4-Cache/golden_traces/vllm-97854ebb-8192tok-serving"
    )
    # The tests' golden: the vLLM debug trace (bit_sculpt, 8xH200 TP8, bf16 streams, 8193 rows, the coherent prompt of
    # the two), read with its own ChunkedTraceReader (tests/test_mistral_large_4_trace.py); PREFILL_TRACE_DIR overrides.
    test_prefill_trace_default = (
        "/mnt/weka/model-weights/llm/ref-data/debug_traces/mistral_large_4/vllm-97854ebb-8193tok"
    )
    prefill_trace_layout = "chunked_group_a_v1"

    # The model's MoE is the MoE block, as GLM-5.3's. The TtMoe fallback gate mode is the softmax
    # family (softmax over the top-k logits equals softmax, top-k, renormalise); the sigmoid default
    # would route to the wrong experts without an error.
    moe_impl = "block"
    default_gate_mode = "GPT_DEVICE"
    l1_small_size = MistralLarge4Config.L1_SMALL_SIZE
    # Single expert group with a device gate: the routing all-gather's semaphores go to L1_SMALL.
    routing_use_l1_small_for_semaphores = True

    # Sparse (DSA) MLA always TP-dedups its KVPE and index caches.
    supports_tp_shard_kv = True
    tp_shard_kv_default = True

    # Image rows spliced into the first rank's token embeddings (tt/media_splice.py, TtMediaPrefillRuntime), eager or
    # traced. KV sharing keeps this model at one chunk a forward, so under trace (the manifest's PREFILL_USE_TRACE=1)
    # prefill_chunk stages each chunk's rows into fixed buffers before the replay (supports_traced_one_chunk_media);
    # Kimi-K3.1's packed traced media (supports_traced_media) does not apply. The reader is the media embedding store
    # (Mooncake), or the stub reader with PREFILL_MEDIA_STUB_EMBEDDINGS=1 (_open_media_reader). The Pixtral encoder is
    # not started here: it is a separate service writing the rows. An image comes as one ref per line, the run of
    # [IMG] tokens before each [IMG_BREAK] / [IMG_END], each line's rows stored under its own key; the break and end
    # tokens are in no ref and keep their token embeddings, as in the model's [IMG]-only scatter.
    supports_media = True
    supports_traced_one_chunk_media = True

    def load_hf_config(self):
        """Return the hand-built HF-attribute config. The runner overwrites ``max_seq_len`` after; seed
        the builder with it so the rope tables are consistent."""
        max_seq = int(os.environ.get("PREFILL_MAX_SEQ_LEN", 8192))
        return mistral_large_4_hf_config(max_seq=max_seq)

    @property
    def config_builder(self) -> Callable:
        """Tests resolve the config through this; serving goes through ``load_hf_config``. Both hand
        off to ``mistral_large_4_hf_config``."""
        return mistral_large_4_hf_config

    @property
    def default_sparse_kv_cache_format(self):
        """Scaled-FP8 KVPE cache unless the caller asks for another format, as GLM-5.3."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        return MlaKvCacheFormat.SCALED_FP8

    # ------------------------------------------------------------------
    # Binding a stage
    # ------------------------------------------------------------------
    def check_binding(self, params: PrefillRunParams, hf_config=None) -> None:
        """Reject a stage this model does not run: any mesh but the 4x4 tray-half stage with SP on axis 0 and TP on the
        ring (``STAGE_MESH_SHAPE``, ``STAGE_SP_AXIS``: the layout its weight cache is built for and measured on); any
        layers but one of the two stages of one Galaxy (``is_galaxy_stage``); a chunk or KV window the cache layout
        cannot stripe; and more KV tokens or larger chunks than were measured (``MAX_KV_TOKENS``, ``MAX_CHUNK_SIZE``).
        """
        from models.demos.deepseek_v3_d_p.tt.moe_impl import BLOCK, moe_impl_of

        what = f"{self.name}: mesh {tuple(params.mesh_shape)} sp_axis={params.sp_axis} tp_axis={params.tp_axis}"

        if tuple(params.mesh_shape) != STAGE_MESH_SHAPE or (params.sp_axis, params.tp_axis) != (
            STAGE_SP_AXIS,
            1 - STAGE_SP_AXIS,
        ):
            raise ValueError(
                f"{what}: this model runs on {STAGE_MESH_SHAPE[0]}x{STAGE_MESH_SHAPE[1]} tray-half stages "
                f"([LINE, RING]) with SP on mesh axis {STAGE_SP_AXIS} and TP on the ring (axis {1 - STAGE_SP_AXIS}) "
                "only: the layout its weight cache is built for and measured on"
            )
        if not params.tp_shard_kv:
            raise ValueError(f"{what}: sparse MLA always TP-dedups its KV cache; tp_shard_kv=False is not available")
        if moe_impl_of(self) != BLOCK:
            raise ValueError(f"{what}: this model runs on the MoE block only (MOE_IMPL={moe_impl_of(self)!r})")

        hf_config = hf_config if hf_config is not None else mistral_large_4_hf_config()
        model_layers = hf_config.num_hidden_layers
        last_layer = params.first_layer_idx + params.num_layers
        if not is_galaxy_stage(params.first_layer_idx, params.num_layers, model_layers):
            raise ValueError(
                f"{what}: layers [{params.first_layer_idx}, {last_layer}) are not a stage this model runs: it runs as "
                f"two {STAGE_MESH_SHAPE[0]}x{STAGE_MESH_SHAPE[1]} stages on one Galaxy, one a tray half, layers "
                f"[0, {STAGE_CUT}) and [{STAGE_CUT}, {model_layers}) (the manifest's PREFILL_PP_LAYER_COUNTS), so "
                f"that layer {STAGE_CUT}'s KV record stays on the stage of its consumers"
            )

        # A chip's KV rows of one chunk are whole DRAM-bank runs: chunk / sp / tp tokens, in 32-token blocks.
        stripes = params.sp_factor * params.tp_factor
        if params.chunk_size % (stripes * NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK):
            raise ValueError(
                f"{what}: chunk_size {params.chunk_size} is not a multiple of sp * tp * "
                f"{NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK} = {stripes * NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK}"
            )
        if params.max_seq_len % params.chunk_size:
            raise ValueError(
                f"{what}: max_seq_len {params.max_seq_len} is not a multiple of chunk_size {params.chunk_size}"
            )

        # Measured on the 4x4 stages of the manifest's layout (1M window, one user, 2560-token chunks): larger KV or
        # chunks than that were not run.
        if self.kv_cache_slots(params) * params.max_seq_len > MAX_KV_TOKENS or params.chunk_size > MAX_CHUNK_SIZE:
            raise ValueError(
                f"{what}: {self.kv_cache_slots(params)} user slot(s) x {params.max_seq_len} tokens at "
                f"{params.chunk_size}-token chunks: this model is measured up to {MAX_KV_TOKENS} KV tokens a stage at "
                f"chunks up to {MAX_CHUNK_SIZE} tokens"
            )

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        """The layer's router and shared expert for the MoE block, from the checkpoint at ``hf_model_path``
        (fp8 dequantized), as float32. The router has no score correction bias, so ``router_bias`` is left out."""
        from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint

        moe = ML4Checkpoint(self.hf_model_path).moe(layer_idx)
        shared = moe["shared_expert_weights"]
        return {
            "router_weight": moe["gate_weights"]["weight"].float(),
            "gate": shared["gate_proj"].float(),
            "up": shared["up_proj"].float(),
            "down": shared["down_proj"].float(),
        }

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams):
        """The DSA caches (MLAPrefillAdapter.allocate_dsa_kv_caches), not the base class's dense one: one KVPE slot
        per layer (a layer reading layer 35's KV writes that record into its own slot) and the indexer-key cache
        sized to the stage's full-indexer layers."""
        return self.allocate_dsa_kv_caches(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        self.check_binding(params, hf_config)
        self.set_lerope_alpha(hf_config)
        return super().build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def _new_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams, runtime_config):
        """TtMediaPrefillRuntime with the first rank's media reader (None without media: it then runs as
        TtPrefillRuntime). The reader opens before the weights load, so a bad store config fails in seconds, and is
        closed if the build fails."""
        from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime

        media_embedding_reader = self._open_media_reader(hf_config, params)
        try:
            return TtMediaPrefillRuntime(
                mesh_device=mesh_device,
                hf_config=hf_config,
                state_dict={},
                config=runtime_config,
                media_embedding_reader=media_embedding_reader,
            )
        except BaseException:
            if media_embedding_reader is not None:
                try:
                    media_embedding_reader.close()
                except Exception:
                    logger.exception(f"[{self.name}] closing the media embedding reader after a failed build")
            raise

    @staticmethod
    def _open_media_reader(hf_config, params):
        """The first rank's image-embedding reader (rows of hidden_size), or None when this run takes no media: the
        Mooncake store (PREFILL_MEDIA_STORE_MASTER), else the stub reader (PREFILL_MEDIA_STUB_EMBEDDINGS=1), else refuse
        (tt/media_reader.py's open_media_reader, Kimi-K3's and MiniMax-M3's contract). The stored values are in the
        format of kimi_k3_moonvit_v2/service/format.py, which the splice decodes (tt/media_splice.py)."""
        from models.demos.deepseek_v3_d_p.tt.media_reader import open_media_reader
        from models.experimental.kimi_k3_moonvit_v2.service import format as media_format

        return open_media_reader(params, hf_config.hidden_size, media_format)

    def set_lerope_alpha(self, hf_config) -> None:
        """Give ``hf_config`` the checkpoint's LeRoPE alpha (``lerope.alpha``, a model-level weight the rope tables
        are built from) when it has none; a value the caller already set is kept."""
        if not getattr(hf_config, "lerope", False) or getattr(hf_config, "lerope_alpha", None) is not None:
            return
        from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint

        hf_config.lerope_alpha = ML4Checkpoint(self.hf_model_path).lerope_alpha().float().tolist()

    # --- test metadata ---
    hf_repo_id = "mistralai/Mistral-Large-4-1T-A52B"
    env_var = "MISTRAL_LARGE_4_HF_MODEL"
    ref_cache_env = "TT_MISTRAL_LARGE_4_PREFILL_HOST_REF_CACHE"
    mla_ref_cache_env = "MISTRAL_LARGE_4_MLA_REF_CACHE"
    ttnn_cache_env = "TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE"
    # Real-weight tests are not wired: the shared loaders do not read this checkpoint's key layout, and
    # conftest's pretrained fixtures would otherwise try to download the whole checkpoint.
    supports_pretrained = False
    pretrained_mla_layer = None
    # Stock tokenizer files and a hand-built config: neither trust_remote_code nor the flat-config copy.
    tokenizer_trust_remote_code = False
    needs_flat_config_dir = False
    # AutoConfig in the pinned transformers cannot load this checkpoint's model type.
    config_builder_overrides_checkpoint = True
