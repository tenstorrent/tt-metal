// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared layout of the Hy4 decode projection programs (fused/projections/program.py).
//
// The programs reuse the hub and the weight streamer of the decode MoE program (fused/moe/kernels/hub.cpp,
// stream_reader.cpp) and its meta page: one CB page at the same L1 address on every worker core, filled and
// multicast by the hub before it releases the cores (program semaphore hy4moe::SEM_GO). Of the page's routing words
// only [0] = 1 (one stream item per core) is used here; the projections put their own parameters where the MoE
// has its routing weights, and use its activation counters as the hand-over counters between stages:
//   256   fp32 scale[ROWS]        the per-row multiplier of a unit's finishing (the deferred input norm's 1 / RMS)
//   288   fp32 lanes[ROWS][8]     lane sums of the squares of q_a (summed over the chips): the query units take
//                                 rsqrt(sum / n + eps) of them
//   ctr   uint32 [MAX_SLOTS]      hy4moe::META_CTR_ACT: counter i = stage-1 units of group i that have delivered

#pragma once

#include <stdint.h>

#include "models/experimental/hy4_preview/fused/moe/kernels/moe_common.hpp"

namespace hy4proj {

constexpr uint32_t PARAM_SCALE = 256;
constexpr uint32_t PARAM_LANES = 288;
constexpr uint32_t LANES = 8;

// finishing modes of a unit (layout.py FIN_*)
constexpr uint32_t FIN_NONE = 0;       // the matmul's FP32 sums, packed as they are
constexpr uint32_t FIN_SCALE = 1;      // * scale[row]
constexpr uint32_t FIN_SIGMOID = 2;    // sigmoid(* scale[row])
constexpr uint32_t FIN_STAT = 3;       // * scale[row]; one more FP32 tile: the lane sums of the squares
constexpr uint32_t FIN_NORM = 4;       // * scale[row] * rsqrt(sum(lanes[row]) / n + eps)
constexpr uint32_t FIN_NORM_ROPE = 5;  // RoPE on interleaved pairs (2 tiles = 64 dims), then as FIN_NORM
constexpr uint32_t FIN_GATE = 6;       // * the gate tiles (elementwise)
constexpr uint32_t FIN_ROUND = 7;      // rounding only

// rounding of a finished value before the packer cuts it to BF16
constexpr uint32_t RND_NONE = 0;  // the packer truncates
constexpr uint32_t RND_BF16 = 1;  // to nearest BF16
constexpr uint32_t RND_7 = 2;     // to 7 significant bits: what the next LoFi matmul keeps of its left operand

constexpr uint32_t NO_WAIT = 0xFFFF;

}  // namespace hy4proj
