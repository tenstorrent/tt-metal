// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE combine, row-major slabs (tt/prefill_xp.py PfCombine(rm=True)): out[t] = ysh[t] + sum_k ys[k Sp + t].
// ys: the experts kernel's weighted token-major rows, ROW_MAJOR bf16 [8 Sp + 32, 2048] (pf_xp with PFXP_RMOUT); ysh,
// out: fp32 TILE [Sp, 2048]. Units (token row tile i, column group of CG tiles): per k the 32 rows' CG-tile segment
// is read row-major and tilized (bf16), then per output tile the 8 terms + ysh are summed in fp32 DST (SFPU).
// Runtime args: ys, ysh, out addresses, Spt (= Sp / 32), first unit, unit count.
#pragma once

#include <cstdint>

namespace pfcr {
constexpr uint32_t CB_RM = 0, CB_T = 1, CB_SH = 2, CB_O = 3;
constexpr uint32_t NT = 64, CG = PFC_CG, K = 8, TB = 4096, TB16 = 2048, ROWB = 4096;
}  // namespace pfcr
