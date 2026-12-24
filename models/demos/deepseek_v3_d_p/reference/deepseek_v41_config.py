# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 Flash dimensions from the 1017 checkpoint's text_config."""


class FlashConfig:
    HF_ID = "deepseek-ai/DeepSeek-V4.1-Flash"
    NUM_LAYERS = 40
    EMB_SIZE = 5120
    HEAD_DIM = 512
    INDEX_HEAD_DIM = 128
    HC_MULT = 4

    sparse_mla_overlap_profile = "auto"
    # Switch on actual chunk start. The first qualified compact chunk ends at 522,240.
    sparse_kv_full_layers_from = 517120
    VOCAB_SIZE = 129280

    NUM_ROUTED_EXPERTS = 384
    NUM_EXPERTS_PER_TOKEN = 6
    NUM_SHARED_EXPERTS = 1
    MOE_INTERMEDIATE_SIZE = 2304
    SHARED_EXPERT_INTERMEDIATE_SIZE = MOE_INTERMEDIATE_SIZE * NUM_SHARED_EXPERTS
    SWIGLU_LIMIT = 10.0
    SCORE_FUNC = "sqrtsoftplus"
    ROUTE_SCALE = 1.5
    ROUTED_EXPERT_ACTIVATION = "clamped_silu"

    # Five packed BFP8 tiles cannot split evenly. Use the GLM-5.3 payload.
    MOE_BLOCK_SPLIT_ROWS = 1
    FABRIC_PAYLOAD_SIZE = 6208
