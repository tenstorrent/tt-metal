# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


class FlashConfig:
    NUM_LAYERS = 52
    MAX_TOKEN_SLOTS = 78  # F4 reserves one of these for inactive lanes.
    DSA_LAYERS = (3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48)
    NUM_ROUTED_EXPERTS = 512
    NUM_EXPERTS_PER_TOKEN = 10
    EMB_SIZE = 5632
    INTERMEDIATE_SIZE = 22528
    # The payload must fit a 3,104-byte combine token and a 4,096-byte router tile.
    FABRIC_PAYLOAD_SIZE = 7232
    # Both stages dispatch from 174,080 prior tokens. The score kernel
    # uses the populated length, including the current 2,560-token chunk.
    TWO_LEVEL_FROM = 176_640
    MOE_IMPL = "block"
    # Reserve space for the two MoE word slabs and the DSA and GDP collectives.
    L1_SMALL_SIZE = 12288
    MOE_INTERMEDIATE_SIZE = 7168
    ROUTED_EXPERT_HIDDEN_SIZE = 1536
    ROUTED_EXPERT_SPLIT_DOWN_K = True
    LATENT_MOE_USE_NORM = True
    SCORE_FUNC = "sigmoid_logit_bias"
    ROUTE_SCALE = 3.16
    FFN_ACTIVATION = ROUTED_EXPERT_ACTIVATION = "relu2_softcap"
    ACTIVATION_TANH_CLAMP_SCALE = 16.0
