// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared by the kernels of attention.py. A core computes QUERY_ROWS tile rows of one head's output. The cores of a head
// form a rectangle; each reads the same tile rows of q, k and v, rotates q and k, and shares its k and v (share.hpp).
#pragma once

#include <cstdint>

namespace attention {

constexpr uint32_t QUERY_ROWS = 2;
constexpr uint32_t HEAD_TILES = 4;               // width of a head
constexpr uint32_t PAIRS = HEAD_TILES / 2;       // RoPE rotates tile t of a head with tile t + PAIRS
constexpr uint32_t OWN = QUERY_ROWS * HEAD_TILES;  // tiles of q, k or v that a core reads
constexpr uint32_t KEY_CHUNK = 3;                // tile columns of scores in DST at a time

// CB_K is [keys / KEY_CHUNK][HEAD_TILES][KEY_CHUNK], CB_V [keys][HEAD_TILES], scores and weights [QUERY_ROWS][keys].
// CB_K_OWN is the memory of CB_K, seen by the packer that writes this core's share. CB_WEIGHTS is that of CB_SCORES:
// the weights of a chunk are packed over its scores, after the unpacker has read them.
constexpr uint32_t CB_QK_IN = 0, CB_ROPE = 1, CB_MASK = 2, CB_K = 3, CB_K_OWN = 4, CB_V = 5, CB_Q = 6, CB_SCORES = 7,
                   CB_WEIGHTS = 8, CB_STATS = 9, CB_OUT = 10;

constexpr uint32_t BF16_TILE = 2048, FP32_TILE = 4096;

constexpr uint32_t K_CHUNK_TILES = HEAD_TILES * KEY_CHUNK;
constexpr uint32_t k_tile(uint32_t key, uint32_t t) {
    return key / KEY_CHUNK * K_CHUNK_TILES + t * KEY_CHUNK + key % KEY_CHUNK;
}

constexpr uint32_t K_ARRIVED = 0, K_READY = 1, V_ARRIVED = 2, V_READY = 3;  // semaphores

}  // namespace attention
