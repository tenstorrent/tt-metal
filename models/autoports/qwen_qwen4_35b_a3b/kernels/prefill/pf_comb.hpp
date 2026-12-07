// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE combine (tt/prefill_xp.py): out[t] = ysh[t] + sum_k w[t, k] * ys[k * Sp + t], fp32 exact (SFPU, DST fp32,
// inputs unpacked to DST as fp32). ys: the experts kernel's token-major slabs [8 Sp + 32, 2048] fp32 TILE; w: [8 Sp,
// 32] fp32 TILE (row t of slab k: the weight in every column); ysh, out: [Sp, 2048] fp32 TILE. Units: (token row tile
// i, column group of 16 tiles); runtime args: ys, w, ysh, out addresses, Spt (= Sp / 32), first unit, unit count.
#pragma once

#include <cstdint>

namespace pfcomb {
constexpr uint32_t CB_W = 0, CB_Y = 1, CB_O = 2;
constexpr uint32_t NT = 64, CG = PFC_CG, TB = 4096, K = 8;
}  // namespace pfcomb
