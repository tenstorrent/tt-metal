# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 (``moonshotai/Kimi-K3.1-Pro``): K3 with its 24 full-attention MLA layers turned into DSA layers.

``text_config.dsa_config``: top-2048, 32 index heads x 128, ``index_rope_dim`` 0 (NoPE indexer), LayerNorm
k_norm with bias. The indexer weights match DeepSeek-V3.2 / GLM's, so the indexer is DS-V3.2's without RoPE and
without its q/k Hadamard rotation.
No ``indexer_types``: every DSA layer owns its index slot, in the same 24-slot space as the KVPE cache.
"""

from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config, kimi_k3_hf_config


class KimiK31Config(KimiK3Config):
    """Kimi K3.1 dimensions: K3 plus the DSA indexer."""

    # Packed prefill can skip the MoE head and tail for trailing empty chunks.
    CHUNK_ALIGNED_MOE = True

    # Indexer / sparse attention (text_config.dsa_config)
    INDEX_TOPK = 2048
    INDEX_HEAD_DIM = 128
    INDEX_N_HEADS = 32
    INDEX_ROPE_DIM = 0  # NoPE indexer
    # Documentation only (not emitted): freq 1, so every DSA layer runs its own indexer.
    INDEX_TOPK_FREQ = 1
    INDEX_SKIP_TOPK_OFFSET = 1

    # K3's (which includes the MoE block's persistent words' slab), + 1552 B for the DSA layers: 6720 B a bank
    # (6656 B before the KDA convolution's old-tail semaphore added 64 B to K3's).
    # A DSA layer's early-Q all-to-all needs more than K3's layers (OOM at K3's then-1536 B with KDA layers 1-2
    # and DSA layer 3 in one forward, test_kimi_k3_1_dsa_trace.py hybrid_L0_3 window). Measured on the block:
    # K3's + 512 B ran out of L1_SMALL in that all-to-all during the traced warmup, 6656 B passes (sc1 runner,
    # 2x[4,4], 96 users, traced, bh-glx-110-c10u20, 2026-11-19; not bisected below).
    L1_SMALL_SIZE = KimiK3Config.L1_SMALL_SIZE + 1552

    # 1-indexed as in the HF config; identical to the full-attention layers.
    DSA_LAYERS_1BASED = list(KimiK3Config.FULL_ATTN_LAYERS_1BASED)


assert KimiK31Config.DSA_LAYERS_1BASED == KimiK31Config.FULL_ATTN_LAYERS_1BASED


def kimi_k3_1_hf_config(max_seq: int = 8192):
    """``kimi_k3_hf_config`` plus the indexer fields (``index_rope_interleave`` is inert but required)."""
    cfg = kimi_k3_hf_config(max_seq)
    cfg.index_n_heads = KimiK31Config.INDEX_N_HEADS
    cfg.index_head_dim = KimiK31Config.INDEX_HEAD_DIM
    cfg.index_topk = KimiK31Config.INDEX_TOPK
    cfg.index_rope_dim = KimiK31Config.INDEX_ROPE_DIM
    cfg.index_rope_interleave = True
    # vLLM's KimiK3DSAIndexerKNorm (LayerNorm) takes config.rms_norm_eps, not DS-V3.2's 1e-6.
    cfg.index_k_norm_eps = cfg.rms_norm_eps
    # No Hadamard on the indexer q/k (vLLM PR 65685 and K3.1 decode): the index cache holds natural-basis keys
    # (DS-V3.2 / GLM keep the default, rotated).
    cfg.index_hadamard = False
    # Overlap the indexer TopK with the sparse-KV gather, as GLM-5.3 (serial on SP=1).
    cfg.sparse_mla_overlap_profile = "auto"
    # DSA layers dispatch their rows (two-level top-k, then sparse_kv_dispatch) instead of top-k || gather for chunks
    # starting at 256,000 on. Real-prompt L31 (median) and L11 (max) cross over at ~150K and ~190K on a 4x4 [RING,RING]
    # stage (2560-token chunks; ~155K and ~230K on 8x4), but SC1 2x[4,4] chunks in [190K, 256,000) are no faster.
    cfg.sparse_kv_full_layers_from = 256000
    return cfg
