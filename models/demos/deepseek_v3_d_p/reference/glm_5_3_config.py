# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
GLM 5.3 Model Configuration.

Single source of truth for model dimension constants.
Values from HuggingFace config.json for GLM-5.3 (model_type ``glm_moe_dsa``).

GLM-5.3 has a long context (rope_theta 8e6, 1M positions) and cross-layer DSA indexer reuse,
where only ``full`` layers run the lightning indexer and ``shared`` layers reuse the most
recent full layer's top-k selection. The full/shared map is ``indexer_types``.
"""

import types


class GLM53Config:
    """GLM 5.3 model dimensions."""

    # Core dimensions
    EMB_SIZE = 6144  # embedding dimension
    # Callers can override this default with use_fused_rmsnorm at model initialization.
    USE_FUSED_PREFILL_RMSNORM = True
    # The dense FFN (layers 0-2) fuses its TP gather and reduce-scatter into its matmuls (TtFfn fuse_tp_collectives).
    FUSE_DENSE_FFN_TP_COLLECTIVES = True
    FABRIC_PAYLOAD_SIZE = EMB_SIZE  # max fabric packet payload; must stay in sync with migration code
    # The MoE block sends a combine row as 2 packets: meshes open at 6208 B (half a row + trailer), not a whole row's
    # 12352 B (moe_impl.moe_block_split_rows). Smaller packets leave the fabric routers more buffer slots (the SC4
    # [RING, RING] VC1 case) for ~125 us a forward in the MoE layers.
    MOE_BLOCK_SPLIT_ROWS = 1
    # The one definition of GLM's l1_small pool, read by the runner adapter and the tests. 5696 = the model's own ops'
    # 3328 B (routing, the sparse-MLA high-bandwidth-gather and all-gather semaphores, matmul_reduce_scatter_prefill's
    # semaphores and mailbox; the GLM chunked-accuracy CI job, Nov 6) + the MoE block's persistent words' slab (2304 B,
    # MoEBlockConfig.words_slab_bytes) + 64 B allocator alignment. Was 1536 on TtMoe.
    L1_SMALL_SIZE = 5696
    MOE_INTERMEDIATE_SIZE = 2048  # MoE FFN hidden dimension
    # Routed-expert hybrid split: experts with <= this many active tokens go to
    # moe_fused_swiglu, the rest to unified_routed_expert_moe. The crossover is a function of the
    # routed-expert matmul shape, expert count and activation (6144x2048, 256 experts, top-8, no
    # pre-projection, SiLU). Re-measure if any of those change.
    ROUTED_EXPERT_HYBRID_TOKEN_THRESHOLD = 320
    # Opts this model into TtMoe's routed expert / combine_fabric2d overlap (Blackhole, traced and untraced). Every
    # config that does not name it runs the routed expert then combine as separate ops.
    ROUTED_EXPERT_COMBINE_OVERLAP = True
    # Whether to use the fabric2d-optimized dispatch and combine ops in MoE
    # True = use them if the mesh allows, False = use older ops
    MOE_FABRIC2D_TRANSPORT = True
    # Open the fabric at 8 KB instead of a whole 12352 B token: dispatch_fabric2d then sends each routed token as
    # two packets (see moe_fabric2d_split_tokens and moe_fabric_payload_size).
    MOE_FABRIC2D_SPLIT_TOKENS = True
    MOE_FABRIC_PAYLOAD_FLOOR = 8 * 1024
    INTERMEDIATE_SIZE = 12288  # Dense FFN hidden dimension

    # MoE configuration
    NUM_ROUTED_EXPERTS = 256
    NUM_EXPERTS_PER_TOKEN = 8
    # Depth of the MoE forwarding buffers, in pages per channel. Before #63483 combine_fabric2d's depth scaled with
    # the tokens a chip holds: about 66 pages at one 5,120-token chunk on 8x4, about 267 for a packed forward of four
    # (2,560 rows a chip). At 64, packed 8x4 forwards hang in combine_fabric2d (one TP column never finishes the
    # routed expert / combine op), so this keeps the depth packed forwards had.
    MOE_FWD_VC_PAGES = 256
    NUM_SHARED_EXPERTS = 1
    NUM_EXPERT_GROUPS = 1
    NUM_LIMITED_GROUPS = 1
    # Cache the noaux_tc correction bias mean-centred (see centre_gate_bias). The checkpoint biases sit on
    # per-layer offsets of ~8-34 with a spread of only ~0.06-0.15, so bf16 keeps just 3-9 distinct values a
    # layer; centred it keeps 78-173. Every config that does not name it keeps the uncentred cache file.
    MOE_GATE_BIAS_CENTERED = True

    # Gate-test device-mode scores bar. pcc_scores sorts both sides, so this measures the
    # selected-weight distribution rather than slot alignment; 160 experts, top-8 floors at
    # 0.9941 on a 2x4 Blackhole mesh, the tightest reachable shape.
    GATE_SCORES_PCC_DEVICE = 0.984

    # Model architecture
    NUM_LAYERS = 78
    NUM_DENSE_LAYERS = 3  # first_k_dense_replace
    VOCAB_SIZE = 154880
    MAX_POSITION_EMBEDDINGS = 1048576  # 5.2: 1M context

    # MLA dimensions
    NUM_ATTENTION_HEADS = 64
    Q_LORA_RANK = 2048
    KV_LORA_RANK = 512
    QK_NOPE_HEAD_DIM = 192
    QK_ROPE_HEAD_DIM = 64
    V_HEAD_DIM = 256

    # Indexer / sparse attention
    INDEX_TOPK = 2048
    INDEX_HEAD_DIM = 128
    INDEX_N_HEADS = 32

    # Indexer reuse (5.2): a ``full`` layer runs the indexer; the following ``shared`` layers reuse
    # its top-k indices. The per-layer map is derived from freq/offset (HF __post_init__ formula):
    # full if (max(i - offset + 1, 0) % freq) == 0 else shared -> full at {0,1,2,6,10,...,74}.
    # A checkpoint only carries indexer weights for ``full`` layers, so reuse is required, not optional.
    INDEX_TOPK_FREQ = 4
    INDEX_SKIP_TOPK_OFFSET = 3
    INDEX_TOPK_PATTERN = None  # optional explicit "F"/"S" string override; None -> derive from freq/offset

    # Other
    RMS_NORM_EPS = 1e-5
    ROUTE_SCALE = 2.5
    ROPE_THETA = 8000000  # 5.2: supports 1M context

    @classmethod
    def indexer_types(cls, num_layers: int | None = None):
        """Per-layer indexer mode list (``"full"`` / ``"shared"``), length ``num_layers``."""
        n = cls.NUM_LAYERS if num_layers is None else num_layers
        if cls.INDEX_TOPK_PATTERN is not None:
            m = {"F": "full", "S": "shared"}
            return [m[c] if isinstance(c, str) else c for c in cls.INDEX_TOPK_PATTERN][:n]
        freq = max(cls.INDEX_TOPK_FREQ, 1)
        off = cls.INDEX_SKIP_TOPK_OFFSET
        return ["full" if (max(i - off + 1, 0) % freq) == 0 else "shared" for i in range(n)]


def glm_5_3_hf_config(max_seq: int = 8192):
    """HF-attribute-style config the unified ttMLA reads (GLM-5.3 dims, no YaRN).

    Carries the curated field set the device and CPU reference read, including ``rope_theta=8e6`` and the
    indexer-reuse fields (``indexer_types`` map plus the freq/offset it derives from).
    ``rope_scaling.factor=1.0`` disables YaRN -> plain RoPE at θ=8e6.
    The four ``index_*`` attrs size the DSA indexer (GLM's indexer RoPE is interleaved).
    """
    return types.SimpleNamespace(
        vocab_size=GLM53Config.VOCAB_SIZE,
        hidden_size=GLM53Config.EMB_SIZE,
        intermediate_size=GLM53Config.INTERMEDIATE_SIZE,  # dense-FFN (layers 0-2) hidden dim = 12288
        num_attention_heads=GLM53Config.NUM_ATTENTION_HEADS,
        num_key_value_heads=GLM53Config.NUM_ATTENTION_HEADS,
        kv_lora_rank=GLM53Config.KV_LORA_RANK,
        q_lora_rank=GLM53Config.Q_LORA_RANK,
        qk_nope_head_dim=GLM53Config.QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=GLM53Config.QK_ROPE_HEAD_DIM,
        v_head_dim=GLM53Config.V_HEAD_DIM,
        rms_norm_eps=GLM53Config.RMS_NORM_EPS,
        max_seq_len=max_seq,
        rope_theta=float(GLM53Config.ROPE_THETA),
        attention_bias=False,
        rope_scaling={
            "factor": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 0.0,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": max_seq,
        },
        index_n_heads=GLM53Config.INDEX_N_HEADS,
        index_head_dim=GLM53Config.INDEX_HEAD_DIM,
        index_topk=GLM53Config.INDEX_TOPK,
        index_rope_interleave=True,
        # Full indexer layers overlap their local TopK with the sparse-KV SP gather, which runs on the
        # worker row below the Ethernet row (11 cores on QB2, 12 on LoudBox/Galaxy); TopK gets the other
        # nine rows. Shared layers reuse those indices.
        sparse_mla_overlap_profile="auto",
        # Full layers dispatch their rows (two-level top-k, then sparse_kv_dispatch) instead of top-k || gather for
        # chunks starting at 165K on: on a 4x4 [RING,RING] stage (2560-token chunks), real-prompt L58 (median) gains
        # from below 128K and L42 (most rows) from ~165K (8x4: ~128K, ~155K).
        sparse_kv_full_layers_from=165 * 1024,
        # Indexer reuse: the per-layer full/shared map (length NUM_LAYERS) plus the params it derives
        # from. Consumers read `indexer_types` by layer index; absent -> all layers full.
        indexer_types=GLM53Config.indexer_types(),
        index_topk_freq=GLM53Config.INDEX_TOPK_FREQ,
        index_skip_topk_offset=GLM53Config.INDEX_SKIP_TOPK_OFFSET,
        first_k_dense_replace=GLM53Config.NUM_DENSE_LAYERS,
        n_routed_experts=GLM53Config.NUM_ROUTED_EXPERTS,
        num_hidden_layers=GLM53Config.NUM_LAYERS,
        # Counts MTP weight *modules*, not prediction levels: one module replayed at K levels.
        num_nextn_predict_layers=1,
        index_share_for_mtp_iteration=True,
        quantization_config={
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    )
