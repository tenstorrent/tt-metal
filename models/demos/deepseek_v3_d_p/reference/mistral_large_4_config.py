# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
Mistral Large 4 Model Configuration (text tower only).

Single source of truth for model dimension constants and per-layer schedules.
Values from the checkpoint's ``config.json`` (``text_config``) and ``params.json`` for
mistralai/Mistral-Large-4-1T-A52B; semantics from HuggingFace transformers' ``mistral_large4``
(``MistralLarge4TextConfig`` / ``modeling_mistral_large4.py``). The vision tower (Pixtral), the
multimodal projector and the checkpoint's MTP module are ignored for text-only prefill.

Mistral Large 4 is a sparse-attention (DSA) MLA + MoE model on the GLM-5.3 path, with these
differences, each of which the per-layer schedules or the HF-attribute config below state:

1. Direct Q: ``q_lora_rank`` is None (``q_proj`` maps hidden straight to heads x qk_head_dim).
2. Per-layer NoPE (``no_rope_layers``, 1 = the layer uses RoPE): every 4th layer has no rotary part.
   Its nope width is ``qk_nope_head_dim + qk_rope_head_dim`` and its KV latent has no rope columns;
   its indexer uses no RoPE either.
3. KV sharing (``kv_source_layers``): every NoPE layer after layer 35 attends to layer 35's latent
   KV and owns none (no ``kv_a_proj_with_mqa`` weights).
4. Indexer reuse (``indexer_types``) follows an explicit pattern, not GLM's freq/offset formula.
   Indexer queries come from the hidden state (LayerNorm then ``wq_b``), not from a q latent.
5. SSMax: attention and indexer queries are multiplied by a learned per-head
   ``scale * ln(pos + 1) + bias``. This is not Mistral Small 4's ``llama_4_scaling_beta``.
6. LeRoPE: RoPE inverse frequencies are multiplied by a learned ``exp(alpha)``.
7. YaRN (factor 2048 over a 512-token window) shapes the frequencies only. The softmax scale is
   a plain ``qk_head_dim ** -0.5`` (``rope_parameters.attention_factor`` 1.0, ``yarn.apply_scale``
   false), so ``mla_disable_yarn_mscale`` is True. It is not safe to drop: the device and the
   in-tree reference would both multiply the logits by (0.1 * ln(2048) + 1) ** 2 = 3.1, and a
   comparison between them would still agree.
8. Router: softmax over all 128 logits, top-4, renormalised, no correction bias.
9. Logits are soft-capped: ``tanh(logits / 30) * 30``.
"""

import types


class MistralLarge4Config:
    """Mistral Large 4 model dimensions (text_config)."""

    # Core dimensions
    EMB_SIZE = 6144  # hidden_size
    USE_FUSED_PREFILL_RMSNORM = True
    # The dense FFN (layer 0) fuses its TP gather and reduce-scatter into its matmuls, as GLM-5.3's.
    FUSE_DENSE_FFN_TP_COLLECTIVES = True
    FABRIC_PAYLOAD_SIZE = EMB_SIZE  # max fabric packet payload; must stay in sync with migration code
    # The MoE block sends a combine row as 2 packets, so meshes open at 6208 B (half a row + trailer).
    # Same hidden size as GLM-5.3, hence the same packet geometry (moe_impl.moe_block_split_rows).
    MOE_BLOCK_SPLIT_ROWS = 1
    # GLM-5.3's l1_small pool: the op set is the same (sparse MLA gathers, the dense FFN's fused TP
    # collectives, routing, the MoE block's persistent words' 2304 B slab). Not measured for this
    # model: re-derive it when its stage first runs on a device.
    L1_SMALL_SIZE = 5696
    INTERMEDIATE_SIZE = 24576  # Dense FFN hidden dimension (layer 0)
    MOE_INTERMEDIATE_SIZE = 6144  # MoE FFN hidden dimension (also the shared expert's)

    # MoE configuration
    NUM_ROUTED_EXPERTS = 128  # n_routed_experts
    NUM_EXPERTS_PER_TOKEN = 4  # num_experts_per_tok
    NUM_SHARED_EXPERTS = 1  # n_shared_experts
    NUM_EXPERT_GROUPS = 1  # n_group
    NUM_LIMITED_GROUPS = 1  # topk_group
    ROUTE_SCALE = 1.0  # routed_scaling_factor
    # MistralLarge4TextTopkRouter: softmax over every expert's logit, top-k, renormalise.
    SCORE_FUNC = "softmax"
    # The router carries only `weight`; there is no auxiliary-loss-free correction bias.
    ROUTER_HAS_CORRECTION_BIAS = False
    # The model's MoE is the MoE block alone (the adapter refuses MOE_IMPL=ttmoe): TtMoe's gate needs a correction
    # bias this router does not have. The block reads the router and the shared expert from the checkpoint
    # (adapter.moe_block_nonrouted_weights), so the weight cache holds a MoE layer's routed experts only, and the
    # cache-completeness check (TtPrefillBlock.check_cache_complete) asks for nothing else.
    MOE_BLOCK_ONLY = True

    # Model architecture
    NUM_LAYERS = 72  # num_hidden_layers
    NUM_DENSE_LAYERS = 1  # first_k_dense_replace
    VOCAB_SIZE = 204800
    MAX_POSITION_EMBEDDINGS = 1048576
    FINAL_LOGIT_SOFTCAPPING = 30.0

    # MLA dimensions
    NUM_ATTENTION_HEADS = 64
    NUM_KEY_VALUE_HEADS = 64
    Q_LORA_RANK = None  # direct Q
    KV_LORA_RANK = 512
    QK_NOPE_HEAD_DIM = 64
    QK_ROPE_HEAD_DIM = 64
    QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM  # the softmax scale's width on every layer
    V_HEAD_DIM = 128

    # Indexer / sparse attention (params.json `dsa`)
    INDEX_TOPK = 2048
    INDEX_HEAD_DIM = 128
    INDEX_N_HEADS = 32
    INDEX_ROPE_DIM = 64  # on RoPE layers; a NoPE layer's indexer has none
    INDEX_K_NORM_EPS = 1e-6  # also the indexer's q_input_norm eps

    # Indexer reuse: a "F" (full) layer runs the indexer, the "S" (shared) layers after it reuse its
    # top-k. The checkpoint states the map as an explicit list: 17 full layers, then pairs of shared
    # and full layers, ending on a full layer. The checkpoint carries indexer weights only for full layers.
    INDEX_TOPK_PATTERN = "F" * 17 + "SSFF" * 13 + "SSF"

    # NoPE: layer i has no rotary part when (i + 1) is a multiple of this (params.json
    # `nope: rope,rope,rope,nope`; HF `no_rope_layer_interval`).
    NO_ROPE_LAYER_INTERVAL = 4

    # KV sharing: every NoPE layer after this (NoPE) layer attends to its latent KV instead of
    # computing its own (params.json `kv_sharing.source_layers_str`).
    KV_SHARE_SOURCE_LAYER = 35

    # Norm / RoPE
    RMS_NORM_EPS = 1e-5
    ROPE_THETA = 10000.0  # nested under rope_parameters in config.json
    # YaRN, as stated in config.json rope_parameters and params.json `yarn`.
    ROPE_SCALING_FACTOR = 2048.0
    ROPE_SCALING_ORIGINAL_MAX_POSITION_EMBEDDINGS = 512
    ROPE_SCALING_BETA_FAST = 32.0
    ROPE_SCALING_BETA_SLOW = 1.0
    # Learned query scaling and learned RoPE frequency scaling; both always on (params.json).
    SSMAX_SCALING = True
    LEROPE = True

    # kv_a_proj_with_mqa is cached and run in bfloat16 (the checkpoint's own dtype), not the bfloat8_b of every other
    # MLA projection. kv_a_layernorm's weight is near zero except on a few channels (445: 0.71; median |w| 4e-4), so
    # the latent is effectively those channels, and bfloat8_b's shared block exponent loses up to 6.6% of such a
    # channel's small weight column (layer 9; latent PCC vs the vLLM trace 0.991, 0.999996 unquantized).
    KV_A_PROJ_BF16 = True

    # Indexer score op precision (indexer.score_compute_kernel_config), stated at the op's default: LoFi, bf16 DEST.
    # HiFi2 with fp32 DEST recovers top-k ranks that the bf16 head sum and LoFi lose (L8's 32 heads sum to a common
    # offset, L10's largest heads cancel): trace overlap L8 / L10 / L71 0.9534 / 0.9388 / 0.9575 at LoFi, 0.9576 /
    # 0.9571 / 0.9735 at HiFi2, 0.9632 / 0.9644 / 0.9777 with fp32 DEST, against the stored-format oracle's 0.9676 /
    # 0.9657 / 0.9793. It is not the default because of its cost: at a 1,044,480-position chunk the score takes 3.41 ms
    # per full-indexer layer at LoFi, 5.82 ms at HiFi2 and 6.28 ms at HiFi2 + fp32 DEST (device profiler, 4x4 stage):
    # over a stage's 9 full layers that adds about 15% / 18% to a 146 ms 8x9 chunk (.3.1 model). fp32 DEST also takes
    # the smaller fp32 score key chunk (DSA_INDEXER_CONFIG).
    INDEX_SCORE_MATH_FIDELITY = "LoFi"
    INDEX_SCORE_FP32_DEST_ACC = False

    @classmethod
    def indexer_types(cls) -> list[str]:
        """Per-layer indexer mode (``"full"`` / ``"shared"``), one entry per layer."""
        modes = {"F": "full", "S": "shared"}
        return [modes[c] for c in cls.INDEX_TOPK_PATTERN]

    @classmethod
    def no_rope_layers(cls) -> list[int]:
        """Per-layer RoPE flag, one entry per layer: 1 = the layer uses RoPE, 0 = NoPE (HF convention)."""
        return [int((i + 1) % cls.NO_ROPE_LAYER_INTERVAL != 0) for i in range(cls.NUM_LAYERS)]

    @classmethod
    def kv_source_layers(cls) -> list[int]:
        """Per-layer index of the layer whose latent KV the layer attends to: its own index when it
        computes and caches its own KV, ``KV_SHARE_SOURCE_LAYER`` when it reuses that layer's."""
        uses_rope = cls.no_rope_layers()
        source = cls.KV_SHARE_SOURCE_LAYER
        return [source if (not uses_rope[i] and i > source) else i for i in range(cls.NUM_LAYERS)]


def mistral_large_4_hf_config(max_seq: int = 8192):
    """HF-attribute-style config the unified ttMLA reads (Mistral Large 4 dims, DeepSeek field names).

    Hand-built rather than read via ``AutoConfig``: the pinned transformers has no ``mistral_large4``,
    the checkpoint nests ``rope_theta`` and the YaRN block under ``rope_parameters`` where ttMLA reads
    a top-level ``rope_theta`` and a DeepSeek-shaped ``rope_scaling`` dict, and its
    ``quantization_config`` sits on the outer (multimodal) config.

    The three per-layer schedules (``indexer_types``, ``no_rope_layers``, ``kv_source_layers``) have
    one entry per layer and are read by layer index.
    """
    C = MistralLarge4Config
    return types.SimpleNamespace(
        vocab_size=C.VOCAB_SIZE,
        hidden_size=C.EMB_SIZE,
        intermediate_size=C.INTERMEDIATE_SIZE,  # dense FFN (layer 0)
        moe_intermediate_size=C.MOE_INTERMEDIATE_SIZE,
        num_hidden_layers=C.NUM_LAYERS,
        num_attention_heads=C.NUM_ATTENTION_HEADS,
        num_key_value_heads=C.NUM_KEY_VALUE_HEADS,
        kv_lora_rank=C.KV_LORA_RANK,
        q_lora_rank=C.Q_LORA_RANK,
        qk_nope_head_dim=C.QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=C.QK_ROPE_HEAD_DIM,
        qk_head_dim=C.QK_HEAD_DIM,
        v_head_dim=C.V_HEAD_DIM,
        rms_norm_eps=C.RMS_NORM_EPS,
        max_position_embeddings=C.MAX_POSITION_EMBEDDINGS,
        # The runner / tests overwrite this per run; seed it so the rope tables are built consistently.
        max_seq_len=max_seq,
        # Lifted out of rope_parameters: rope.py reads hf_config.rope_theta at the top level.
        rope_theta=float(C.ROPE_THETA),
        rope_interleave=True,
        attention_bias=False,
        hidden_act="silu",
        # The softmax scale is a plain qk_head_dim ** -0.5 - see the module docstring.
        mla_disable_yarn_mscale=True,
        # rope_parameters renamed to rope_scaling. The checkpoint states no mscale (its
        # attention_factor is 1.0); the 1.0 entries are the keys the reference attention
        # subscripts, and mla_disable_yarn_mscale keeps them out of the softmax scale.
        rope_scaling={
            "type": "yarn",
            "factor": C.ROPE_SCALING_FACTOR,
            "original_max_position_embeddings": C.ROPE_SCALING_ORIGINAL_MAX_POSITION_EMBEDDINGS,
            "beta_fast": C.ROPE_SCALING_BETA_FAST,
            "beta_slow": C.ROPE_SCALING_BETA_SLOW,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        ssmax_scaling=C.SSMAX_SCALING,
        # kv_a_proj_with_mqa cached and run in bfloat16, not bfloat8_b (ttMLA.kv_a_proj_dtype): see KV_A_PROJ_BF16.
        mla_kv_a_proj_bf16=C.KV_A_PROJ_BF16,
        lerope=C.LEROPE,
        # LeRoPE's learned tensor (checkpoint `lerope.alpha`, [qk_rope_head_dim / 2]): a weight, but one for the
        # whole model and read where the rope tables are built, so it rides the config. Whoever loads the
        # checkpoint sets it; the table builder refuses to run without it.
        lerope_alpha=None,
        # DSA indexer; its RoPE, where a layer has one, rotates interleaved pairs.
        index_n_heads=C.INDEX_N_HEADS,
        index_head_dim=C.INDEX_HEAD_DIM,
        index_topk=C.INDEX_TOPK,
        index_rope_interleave=True,
        index_rope_dim=C.INDEX_ROPE_DIM,
        index_k_norm_eps=C.INDEX_K_NORM_EPS,
        # Indexer score precision (MistralLarge4Config.INDEX_SCORE_*); other models omit both and keep the op default.
        index_score_math_fidelity=C.INDEX_SCORE_MATH_FIDELITY,
        index_score_fp32_dest_acc=C.INDEX_SCORE_FP32_DEST_ACC,
        # Per-layer schedules.
        indexer_types=C.indexer_types(),
        no_rope_layers=C.no_rope_layers(),
        kv_source_layers=C.kv_source_layers(),
        # MoE structure.
        first_k_dense_replace=C.NUM_DENSE_LAYERS,
        n_routed_experts=C.NUM_ROUTED_EXPERTS,
        n_shared_experts=C.NUM_SHARED_EXPERTS,
        num_experts_per_tok=C.NUM_EXPERTS_PER_TOKEN,
        n_group=C.NUM_EXPERT_GROUPS,
        topk_group=C.NUM_LIMITED_GROUPS,
        routed_scaling_factor=C.ROUTE_SCALE,
        final_logit_softcapping=C.FINAL_LOGIT_SOFTCAPPING,
        # fp8 (e4m3) in 128x128 blocks; the listed modules stay unquantized (config.json).
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "model.vision_tower",
                "model.multi_modal_projector",
                "lm_head",
                "kv_b_proj",
                "indexer.wk",
                "indexer.weights_proj",
                "kv_a_proj_with_mqa",
            ],
        },
    )
