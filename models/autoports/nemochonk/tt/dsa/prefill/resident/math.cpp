// SPDX-License-Identifier: Apache-2.0
#define kernel_main full_prefill_attention
#include "../compute.cpp"
#undef kernel_main
#include "layout.hpp"
#ifdef RETAINED_PAIRS
#include "../retained.hpp"
#endif

#ifdef TRISC_MATH
namespace pf::resident {

// Both column faces have the same four mix coefficients. Keep just
// one copy in the left faces of the tile. The other two faces carry
// the conservative threshold and both mask basis vectors.
template <uint32_t Face>
ALWI sfpi::vFloat weighted() {
    using sfpi::vFloat;
    auto v = sfpi::max(vFloat(sfpi::dst_reg[Face]), 0.0f) * vFloat(sfpi::dst_reg[64]);
    v = sfpi::max(vFloat(sfpi::dst_reg[Face + 4]), 0.0f) * vFloat(sfpi::dst_reg[68]) + v;
    v = sfpi::max(vFloat(sfpi::dst_reg[Face + 16]), 0.0f) * vFloat(sfpi::dst_reg[80]) + v;
    return sfpi::max(vFloat(sfpi::dst_reg[Face + 20]), 0.0f) * vFloat(sfpi::dst_reg[84]) + v;
}

inline void mask_resident() {
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
        auto a = weighted<0>();
        auto b = weighted<8>();
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg[8] = b;
        const sfpi::vFloat lower = sfpi::dst_reg[72];
        sfpi::vFloat x = sfpi::dst_reg[76];
        sfpi::vFloat y = sfpi::dst_reg[88];
        v_if(a < lower) { x = 0.0f; }
        v_endif;
        v_if(b < lower) { y = 0.0f; }
        v_endif;
        auto m = add_shift<1>(x + y);
        m = add_shift<2>(m);
        sfpi::dst_reg[4] = add_shift<4>(m) + 8388608.0f;
        sfpi::dst_reg++;
    }
}
}  // namespace pf::resident
#endif

void kernel_main() {
    using namespace pf;
    using namespace pf::resident;
    const auto lane = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(IQ, LOGITS);
    cb_wait_front(IQ, LANES * 4);
    cb_wait_front(WEIGHTS, LANES);
    if constexpr (!INVERT) {
        cb_wait_front(BOUNDS, LANES);
    }
    if constexpr (!RAW) {
        cb_wait_front(IK, LANES * 4);
    }
    for (uint32_t round = 0; round < ROUNDS; ++round) {
        if constexpr (RAW) {
            tilize_rows<IK_RM, IK, 4>();
        }
        for (uint32_t j = 0; j < LANES; j += 2) {
#ifdef RETAINED_PAIRS
            static_assert(!INVERT);
            // Exercise a metadata refresh with each half leading.
            if ((round * (LANES / 2) + j / 2) % 251 == 0) {
                retained::start(IK, BOUNDS, lane);
            }
            cb_reserve_back(LOGITS, 2);
            retained::acquire();
#else
            configure(IK, IQ, LOGITS);
            cb_reserve_back(LOGITS, 2);
            tile_regs_acquire();
            matmul_init(IQ, IK, 1);
#endif
            for (uint32_t tile = 0; tile < 2; ++tile) {
                const auto q = INVERT ? target(lane, j + tile) : lane;
                const auto k = RAW ? 0 : key(INVERT ? lane : j + tile, round);
                for (uint32_t d = 0; d < 4; ++d) {
                    matmul_tiles(IQ, IK, q * 4 + d, k * 4 + d, tile);
                }
            }
#ifdef RETAINED_PAIRS
            retained::finish_pair();
#else
            copy_init(WEIGHTS);
            if constexpr (INVERT) {
                copy_tile(WEIGHTS, target(lane, j), 2);
                copy_tile(WEIGHTS, target(lane, j + 1), 3);
                binop_with_scalar_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(mask_resident, 0, VectorMode::RC_custom)));
                MATH((_llk_math_eltwise_unary_sfpu_params_(mask_resident, 1, VectorMode::RC_custom)));
            } else {
                copy_tile(WEIGHTS, lane, 2);
                copy_tile(BOUNDS, lane, 3);
                binop_with_scalar_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64>, 0, VectorMode::RC_custom)));
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32>, 1, VectorMode::RC_custom)));
            }
            pack_result<LOGITS, 2>();
#endif
            cb_push_back(LOGITS, 2);
        }
        if constexpr (RAW) {
            cb_pop_front(IK, 4);
        }
    }
    if constexpr (!RAW) {
        cb_pop_front(IK, LANES * 4);
    }
    if constexpr (!INVERT) {
        cb_pop_front(BOUNDS, LANES);
    }
    cb_pop_front(WEIGHTS, LANES);
    cb_pop_front(IQ, LANES * 4);
}
