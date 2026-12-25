# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


class FlashConfig:
    NUM_LAYERS = 52
    MAX_USERS = 16  # F4 has one additional token-cache scratch slot.
    DSA_LAYERS = (3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48)
    NUM_ROUTED_EXPERTS = 512
    NUM_EXPERTS_PER_TOKEN = 10
    EMB_SIZE = 5632
    # The combine needs 3,104 bytes and router logits need one 4,096-byte tile.
    # K3.1's 7,232-byte profile gave the shortest 512K DSA trace on both trays.
    FABRIC_PAYLOAD_SIZE = 7232
    # Filled KV length where F1 switches both top-k score layout and KV transport.
    TWO_LEVEL_FROM = 160 * 1024
    MOE_IMPL = "block"
    MOE_BLOCK_SPLIT_ROWS = 0
    # Two MoE word slabs plus DSA and GDP collectives. A mixed 0–3
    # warm-up needed 8,320 B per bank before sharing DSA gather counters.
    L1_SMALL_SIZE = 12288
    MOE_INTERMEDIATE_SIZE = 7168
    ROUTED_EXPERT_HIDDEN_SIZE = 1536
    # Match the shared K3.1, GLM 5.3 and Mistral Large 4 block packer.
    ROUTED_BF8 = False
    ROUTED_EXPERT_SPLIT_DOWN_K = True
    # Physical slots only. The router and reference always use checkpoint IDs.
    BALANCE_F1_EXPERTS = True
    LATENT_MOE_USE_NORM = True
    SCORE_FUNC = "sigmoid_logit_bias"
    ROUTE_SCALE = 3.16
    ROUTED_EXPERT_ACTIVATION = "relu2_softcap"
    ACTIVATION_TANH_CLAMP_SCALE = 16.0
