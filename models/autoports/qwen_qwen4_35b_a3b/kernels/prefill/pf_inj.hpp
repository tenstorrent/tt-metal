// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill inject: r_b += y * c[:, b] for the 4 branches, in place, one pass (replaces 4 slices, 4 multiplies, 4 adds).
// y: fp32 TILE [Sl, 2048]; c: fp32 TILE [Sl, 32] (columns 0..3 = the 4 branch gates); r_b: fp32 TILE [Sl, 2048].
// Work unit = (row tile i, group of CG column tiles). The reader expands c[:, b] of row tile i into 4 broadcast tiles
// (each row's gate in all 32 columns) once per unit.
// runtime args: y, c, r0, r1, r2, r3 addresses, u0, nu
#pragma once

#include <cstdint>

namespace pfin {
constexpr uint32_t CB_Y = 0, CB_C = 1, CB_R = 2, CB_O = 3, CB_CT = 4;
constexpr uint32_t NT = 64, CG = 16, TB = 4096;
}  // namespace pfin
