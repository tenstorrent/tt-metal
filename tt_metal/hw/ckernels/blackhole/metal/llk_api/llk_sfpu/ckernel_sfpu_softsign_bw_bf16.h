// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel_sfpu_softsign_bw_bf16_tti_replay.h"
#pragma push_macro("TT_SPECIAL_NEG_INF")
#undef TT_SPECIAL_NEG_INF
#pragma push_macro("TT_SPECIAL_POS_INF")
#undef TT_SPECIAL_POS_INF
#pragma push_macro("TT_TARGET_BH_BF16_SPECIAL_COMPARE_COUNT")
#undef TT_TARGET_BH_BF16_SPECIAL_COMPARE_COUNT
#pragma push_macro("TT_TARGET_BH_BF16_SQUARED_ABS_DENOMINATOR_TTI_BODY_SLOTS")
#undef TT_TARGET_BH_BF16_SQUARED_ABS_DENOMINATOR_TTI_BODY_SLOTS
#pragma push_macro("USE_BF16")
#undef USE_BF16
#define USE_BF16 1

namespace ckernel::sfpu::SoftsignBwBf16Config_detail {
using ::sfpi::DataLayout;
using ::sfpi::SFPLOADI_MOD0_LOWER;
using ::sfpi::SFPLOADI_MOD0_UPPER;
using ::sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B;
using ::sfpi::SFPSTOCHRND_RND_EVEN;

// Rational n1/d1, 2 segments, range [-10.0, 10.0]

// rational template: squared_abs_denominator_rational. y = 1 / (1 + abs(x))^2.
#define TT_TARGET_BH_BF16_SQUARED_ABS_DENOMINATOR_TTI_BODY_SLOTS 18u

#define TT_TARGET_BH_BF16_SPECIAL_COMPARE_COUNT 2
#define TT_SPECIAL_POS_INF 3
#define TT_SPECIAL_NEG_INF 3

#include "ckernel_sfpu_softsign_bw_bf16_rational_squared_replay.inc"
static_assert(kSquaredAbsDenominatorTtiReplay);
inline void tile() { squared_abs_denominator_tti_replay_tile(); }

}  // namespace ckernel::sfpu::SoftsignBwBf16Config_detail
namespace ckernel::sfpu::SoftsignBwBf16Config_initialization {
// Reached only through the op's tile init, whose SFPU_UNARY_INIT has already run the SFPU's one-time init.
inline void init() {
    ckernel::sfpu::sfpu_reciprocal_init<false>();
    if constexpr (::ckernel::sfpu::SoftsignBwBf16Config_detail::kSquaredAbsDenominatorTtiReplay) {
        ::ckernel::sfpu::SoftsignBwBf16Config_detail::squared_abs_denominator_tti_lm_init();
    }
}
}  // namespace ckernel::sfpu::SoftsignBwBf16Config_initialization
namespace ckernel::sfpu {
struct SoftsignBwBf16Config {
    static inline void init() { SoftsignBwBf16Config_initialization::init(); }
    static inline void tile() { SoftsignBwBf16Config_detail::tile(); }
};
}  // namespace ckernel::sfpu
#pragma pop_macro("USE_BF16")
#pragma pop_macro("TT_TARGET_BH_BF16_SQUARED_ABS_DENOMINATOR_TTI_BODY_SLOTS")
#pragma pop_macro("TT_TARGET_BH_BF16_SPECIAL_COMPARE_COUNT")
#pragma pop_macro("TT_SPECIAL_POS_INF")
#pragma pop_macro("TT_SPECIAL_NEG_INF")
#include "ckernel_sfpu_softsign_bw_bf16_config_tile.h"

namespace ckernel::sfpu {

template <int ITERATIONS = 32>
__attribute__((noinline)) inline void calculate_softsign_bw_bf16() {
    ckernel::sfpu::bf16::softsign_bw::calculate_config_tile<ckernel::sfpu::SoftsignBwBf16Config, ITERATIONS>();
}
inline void init_softsign_bw_bf16() {
    ckernel::sfpu::bf16::softsign_bw::init_config_tile<ckernel::sfpu::SoftsignBwBf16Config>();
}

}  // namespace ckernel::sfpu
