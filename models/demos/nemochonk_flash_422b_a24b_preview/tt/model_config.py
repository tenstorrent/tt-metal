# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


class FlashConfig:
    NUM_LAYERS = 52
    MAX_USERS = 64  # F4 has one additional token-cache scratch slot.
    DSA_LAYERS = (3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48)
    NUM_ROUTED_EXPERTS = 512
    NUM_EXPERTS_PER_TOKEN = 10
    EMB_SIZE = 5632
    INTERMEDIATE_SIZE = 22528
    # The combine needs 3,104 bytes and router logits need one 4,096-byte tile.
    # K3.1's 7,232-byte profile gave the shortest 512K DSA trace on both trays.
    FABRIC_PAYLOAD_SIZE = 7232
    # With 576-byte scratch pages both 4x4 stages favor dispatch from
    # 174,080 prior tokens on code_debug. The score kernel uses the populated length.
    TWO_LEVEL_FROM = 176_640
    MOE_IMPL = "block"
    # Two MoE word slabs plus DSA and GDP collectives. A mixed 0–3
    # warm-up needed 8,320 B per bank before sharing DSA gather counters.
    L1_SMALL_SIZE = 12288
    MOE_INTERMEDIATE_SIZE = 7168
    ROUTED_EXPERT_HIDDEN_SIZE = 1536
    ROUTED_EXPERT_SPLIT_DOWN_K = True
    LATENT_MOE_USE_NORM = True
    SCORE_FUNC = "sigmoid_logit_bias"
    ROUTE_SCALE = 3.16
    FFN_ACTIVATION = ROUTED_EXPERT_ACTIVATION = "relu2_softcap"
    ACTIVATION_TANH_CLAMP_SCALE = 16.0
