// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Row / tile-index mapping shared by the Quasar layer_norm reader, compute and writer kernels, so the three
// sides of the STRIDED rings agree by construction (see the compute kernel header for the pass structure).
namespace qsr_layernorm {

// Row of NEO t in round k on a node that owns tile-rows [row_start, row_start + NCHt). The host gives a node a
// whole number of rounds (NCHt is a multiple of C), so every NEO has a row of its own in every round.
inline uint32_t row_of(uint32_t row_start, uint32_t C, uint32_t t, uint32_t k) { return row_start + k * C + t; }

// Source tile of pass-2 processing position q (0..Wt-1): the resident tail [Wt - tail, Wt) is processed
// first, then the reloaded head, i.e. src(q) = (Wt - tail + q) mod Wt.
template <uint32_t Wt, uint32_t tail>
constexpr uint32_t src_of(uint32_t q) {
    return q < tail ? (Wt - tail) + q : q - tail;
}

}  // namespace qsr_layernorm
