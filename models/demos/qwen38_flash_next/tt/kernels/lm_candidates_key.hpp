// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The order key of the LM-head candidate programs (lm_candidates_scan.cpp, lm_candidates_merge.cpp; host twin:
// tt/lm_head_topk.py _u32_key): an fp32 bit pattern -> an unsigned key that sorts as the value does (-0 == +0).
// NaN (any sign, any payload) has one key, NAN_KEY: below every other value's (-inf included) and above EMPTY_KEY, so
// a NaN logit is a candidate only after every non-NaN logit of its range, ties by the lower column as for any key.

#pragma once

#include <stdint.h>

#include "internal/risc_attribs.h"  // FORCE_INLINE

namespace lm_candidates {

constexpr uint32_t SIGN_BIT = 0x80000000u;
constexpr uint32_t ABS_MASK = 0x7FFFFFFFu;
constexpr uint32_t POS_INF_BITS = 0x7F800000u;  // a magnitude above it is a NaN
constexpr uint32_t NO_ID = 0x80000000u;         // the column of an empty list entry
constexpr uint32_t EMPTY_KEY = 0;               // an empty list entry's key: every entry with a value is above it
// Above EMPTY_KEY, below -inf's key (~0xFF800000 = 0x007FFFFF): the lowest key of a value.
constexpr uint32_t NAN_KEY = EMPTY_KEY + 1;

FORCE_INLINE uint32_t order_key(uint32_t bits) {
    const bool is_nan = (bits & ABS_MASK) > POS_INF_BITS;
    if (is_nan) {
        return NAN_KEY;
    }
    if (bits == SIGN_BIT) {
        bits = 0;  // -0 == +0
    }
    return (bits & SIGN_BIT) ? ~bits : (bits | SIGN_BIT);
}

}  // namespace lm_candidates
