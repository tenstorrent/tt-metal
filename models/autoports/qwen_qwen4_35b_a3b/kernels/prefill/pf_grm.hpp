// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR middle: from the W_down | W_inj output d (fp32 TILE [Sl, 288]) -> h16 = bf16(silu(d[:, :256] / 4)) (bf16
// TILE [Sl, 256], the W_up input) and c = 2 sigmoid(d[:, 256:288] / 4) (fp32 TILE [Sl, 32], columns 0..3 used).
// Replaces 2 slices, 2 scales, silu, typecast, sigmoid and a scale (tt/prefill.py Prefill.gr, Opts.gr_mid).
// Work unit = one row tile; a core takes a contiguous range. runtime args: d, h16, c addresses, u0, nu
#pragma once

#include <cstdint>

namespace pfgm {
constexpr uint32_t CB_D = 0, CB_H = 1, CB_C = 2;
constexpr uint32_t ND = 9, NH = 8, TB = 4096, TB16 = 2048;
}  // namespace pfgm
