// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE combine, row-major slabs (tt/prefill_xp.py PfCombine(rm=True)): out[t] = ysh[t] + sum_k ys[k Sp + t].
// ys: the experts kernel's weighted token-major rows, ROW_MAJOR bf16 [8 Sp + 32, 2048] (pf_xp with PFXP_RMOUT); ysh,
// out: fp32 TILE [Sp, 2048]. Units (token row tile i, column group of CG tiles): per k the 32 rows' CG-tile segment
// is read row-major and tilized (bf16), then per output tile the 8 terms + ysh are summed in fp32 DST (SFPU).
// -DPFC_SHG: no ysh; ys has a 9th slab (rows 8 Sp + t: the shared expert, unweighted) and the second address is the
// shared gate sigmoid(x w_sg), fp32 TILE [Sp, 32] (column 0): out[t] = sum_k<8 ys[k Sp + t] + g[t] ys[8 Sp + t].
// Runtime args: ys, ysh (or gate), out addresses, Spt (= Sp / 32), first unit, unit count.
#pragma once

#include <cstdint>

namespace pfcr {
constexpr uint32_t CB_RM = 0, CB_T = 1, CB_SH = 2, CB_O = 3;
#if defined(PFC_SHG)
constexpr uint32_t K = 9;  // 8 routed slabs + the shared expert's (slot 256) slab, scaled by the gate in the combine
#else
constexpr uint32_t K = 8;
#endif
constexpr uint32_t NT = 64, CG = PFC_CG, TB = 4096, TB16 = 2048, ROWB = 4096;
}  // namespace pfcr
