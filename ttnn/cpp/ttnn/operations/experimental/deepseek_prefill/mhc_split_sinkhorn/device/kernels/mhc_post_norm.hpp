// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace mhcn {
constexpr uint32_t block_width = 8;  // column tiles per worker
constexpr uint32_t n = 4;
constexpr uint32_t cf = 3;  // 4 x (post + 4 comb) coefficient vectors for each of four row groups per half
enum Buffer : uint8_t {
    streams,
    sublayer,
    raw,
    coefficients,
    pre,
    weight,
    gamma_raw,
    norm_scale,
    squares,
    collapsed,
    partial,
    gathered,
    broadcast,
    inverse,
    updated,
    normalized,
    mixes,
};
enum Signal : uint32_t { partials_ready, inverse_ready, weights_ready };
}  // namespace mhcn
