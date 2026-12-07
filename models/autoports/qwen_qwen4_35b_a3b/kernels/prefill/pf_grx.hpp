// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR tail: x = 1/4 sum_b sigmoid(u_b) * n_b, one pass (replaces sigmoid, 4 slices, 4 multiplies, 3 adds and a
// scale over [Sl, 8192] / [Sl, 2048] fp32 tensors).
// u: fp32 TILE [Sl, 8192] (W_up output, branch b = columns 2048 b ..), n_b: fp32 TILE [Sl, 2048] (normalized branch b
// x (1 + w_b)), x: fp32 TILE [Sl, 2048]. Work unit = one output tile (row tile i, column tile n); a core takes a
// contiguous range.
// runtime args: u, n0, n1, n2, n3, x addresses, u0, nu
#pragma once

#include <cstdint>

namespace pfgx {
constexpr uint32_t CB_U = 0, CB_N = 1, CB_O = 2;
constexpr uint32_t NT = 64, TB = 4096;
}  // namespace pfgx
