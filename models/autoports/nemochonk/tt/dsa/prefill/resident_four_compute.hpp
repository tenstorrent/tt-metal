// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "resident_four.hpp"

namespace pf::resident_four {
// Keep the ordinary four HiFi4 products per page, including their K
// traversal and full 32x32 operands. Each output still has two FP32
// faces. Only page ownership and the delivery order change.
template <bool Transition>
inline void round(const Plan& p, uint32_t phase, uint32_t g) {
    cb_wait_front(KEY, BANK);
    for (uint32_t j = 0; j < LANES; ++j) {
        const auto q = target(p.id, j);
        cb_reserve_back(PACKETS, 2);
        tile_regs_acquire();
        matmul_init(RING_INPUT, KEY, 1);
        for (uint32_t tile = 0; tile < 2; ++tile) {
            for (uint32_t d = 0; d < 4; ++d) {
                matmul_tiles(RING_INPUT, KEY, 4 * q + d, KEY_BASE + 4 * tile + d, tile);
            }
        }
        copy_init(RING_INPUT);
        if constexpr (Transition) {
            // A lagged threshold update can fall between the two
            // pages. Load each page's original metadata, independently.
            const auto first = p.first(g) + 64 * lane(p.id);
            copy_tile(RING_INPUT, p.metadata(phase, first, q), 2);
            copy_tile(RING_INPUT, p.metadata(phase, first + 32, q), 3);
            binop_with_scalar_tile_init();
            MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64, true>, 0, VectorMode::RC_custom)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64, true>, 1, VectorMode::RC_custom)));
            pack_result<PACKETS, 2>();
        } else {
            copy_tile(RING_INPUT, masks(phase) + q, 2);
#ifdef NEMO_TWIN_PACK
            twin_pack(PACKETS);
#else
            binop_with_scalar_tile_init();
            MATH((_llk_math_eltwise_unary_sfpu_params_(twin::scores, 0, VectorMode::RC_custom)));
            pack_result<PACKETS, 2>();
#endif
        }
        cb_push_back(PACKETS, 2);
    }
    cb_pop_front(KEY, BANK);
}

inline void compute(const Plan& p) {
    reconfig_data_format(KEY, RING_INPUT);
    pack_reconfig_data_format<true>(PACKETS);
    uint32_t g = 0;
    for (uint32_t phase = 0; phase < p.phases(); ++phase) {
        if (phase) {
            cb_pop_front(key_filter::FIRST, 1);
            cb_pop_front(key_filter::SECOND, 1);
            cb_wait_front(key_filter::FIRST, 1);
            cb_wait_front(key_filter::SECOND, 1);
        }
        cb_wait_front(RING_INPUT, 2 * BANK);
        const auto stop = p.limit(phase);
        if (phase) {
            // Exact refresh is within these first two rounds.
            round<true>(p, phase, g++);
            round<true>(p, phase, g++);
        }
#ifdef NEMO_TWIN_PACK
        score_owner_fence();
#endif
        for (; g < stop; ++g) {
            round<false>(p, phase, g);
        }
#ifdef NEMO_TWIN_PACK
        score_owner_fence();
#endif
        cb_pop_front(RING_INPUT, 2 * BANK);
    }
}
}  // namespace pf::resident_four
