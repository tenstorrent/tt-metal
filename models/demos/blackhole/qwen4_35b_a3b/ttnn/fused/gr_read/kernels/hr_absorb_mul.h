// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read ABSORB: the column-broadcast multiply reduced * coef at HiFi4 whatever the program fidelity. The program runs
// HiFi2 for bf8 weights (the GEMV); gr_write's "bc" multiply runs HiFi4, and the HiFi2 product differs from it by one
// bf16 ulp on ~1/3 of the elements. These are the bcast.h mul_bcast_cols_init / mul_tiles_bcast_cols with the fidelity
// template argument fixed (the stock calls read the MATH_FIDELITY macro). The next init of the kernel (the norm's
// mul_bcast_cols_init) restores the program fidelity.
#pragma once

#include "api/compute/bcast.h"

// HR_ABSORB_HIFI2 (env QWEN4_ABSORB_HIFI2=1, measurement only): the program fidelity, i.e. the pre-fix multiply that
// differs from gr_write by 1 ulp
#ifdef HR_ABSORB_HIFI2
#define HR_ABSORB_FIDELITY MATH_FIDELITY
#else
#define HR_ABSORB_FIDELITY MathFidelity::HiFi4
#endif

ALWI void absorb_mul_init(uint32_t icb0, uint32_t icb1, uint32_t call_line = __builtin_LINE()) {
    state_configure(icb0, icb1, call_line);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, HR_ABSORB_FIDELITY>(
        icb0, icb1, false)));
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(icb0, icb1)));
}

ALWI void absorb_mul_tile(uint32_t icb0, uint32_t icb1, uint32_t itile0, uint32_t itile1, uint32_t idst) {
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::COL,
          DST_ACCUM_MODE,
          HR_ABSORB_FIDELITY,
          EltwiseBinaryReuseDestType::NONE>(icb0, icb1, idst, true /* clear_fp32_dst_acc */)));
    UNPACK((llk_unpack_AB<BroadcastType::COL>(icb0, icb1, itile0, itile1)));
}
