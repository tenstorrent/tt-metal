// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Exact fp32 router logits on the matrix unit (moe_router). The matrix unit sums each lane of 8 consecutive k after
// aligning every product to the lane's largest exponent and keeps only 10 fractional bits of that sum; only the adds of
// the lane sums into the fp32 dest round at 24 bits. So x and the gate are split into bf16 pieces in block fixed
// point: x on a per-row grid of kXBits bits, the gate on a per-(group of kGroup k, expert) grid of kGateBits bits, with
// kXBits + kGateBits <= 12. Every product of two pieces is then a multiple of the lane's grid and no product loses a
// bit in its lane: the logits are the sum over the piece pairs (i, j) with kXBits i + kGateBits j <= kDepth (smaller
// pairs fall below fp32's resolution), and only the order of the fp32 dest adds differs from an fp32 reference.
namespace moe_router {

constexpr uint32_t kXBits = 7;     // LoFi: 7 bits of SrcB (x pieces)
constexpr uint32_t kGateBits = 5;  // and 5 bits of SrcA (gate pieces)
constexpr uint32_t kDepth = 30;
constexpr uint32_t kGroup = 8;  // k per matrix unit lane
constexpr uint32_t kXPieces = kDepth / kXBits + 1;
constexpr uint32_t kGatePieces = kDepth / kGateBits + 1;

constexpr uint32_t count_pairs() {
    uint32_t n = 0;
    for (uint32_t i = 0; i < kXPieces; ++i) {
        for (uint32_t j = 0; j < kGatePieces; ++j) {
            n += kXBits * i + kGateBits * j <= kDepth ? 1 : 0;
        }
    }
    return n;
}
constexpr uint32_t kNumPairs = count_pairs();

// (i << 8) | j, the smallest pairs first: each sum then rounds at its own magnitude.
struct Pairs {
    uint32_t v[kNumPairs];
};
constexpr Pairs make_pairs() {
    Pairs p{};
    uint32_t n = 0;
    for (uint32_t w = kDepth + 1; w-- > 0;) {
        for (uint32_t i = 0; i < kXPieces; ++i) {
            for (uint32_t j = 0; j < kGatePieces; ++j) {
                if (kXBits * i + kGateBits * j == w) {
                    p.v[n++] = (i << 8) | j;
                }
            }
        }
    }
    return p;
}
constexpr Pairs kPairs = make_pairs();

}  // namespace moe_router
