// SPDX-License-Identifier: Apache-2.0
#define kernel_main full_prefill_attention
#include "../compute.cpp"
#undef kernel_main
#if defined(NEMO_TWIN_SCORE) && (defined(TRISC_MATH) || (defined(TRISC_PACK) && defined(NEMO_PROBE_PACK_BLEND)))
#include "../twin.hpp"
#endif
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

#ifdef NEMO_PROBE_PACK_BLEND
namespace pf::resident {

static_assert(!INVERT && LANES == 16 && DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf);
#ifdef RETAINED_PAIRS
#error "PACK probe requires normal destination clears"
#endif

// The transition test runs a serial pair at slot 0 or 1. Over four
// rounds the PACK runs have 7, 8, 7 and 6 pairs, covering both halves.
constexpr bool on_pack(uint32_t round, uint32_t j) {
#ifdef NEMO_PROBE_PACK_SWITCH
    return j != ((round >> 1) & 1) * 2;
#else
    (void)round;
    (void)j;
    return true;
#endif
}

#ifdef NEMO_PROBE_PACK_SWITCH
// With two credits, the second dummy acquisition requires the last
// old packet to have retired. Empty sections neither publish nor
// consume payload. Both clears and the original half parity survive.
ALWI void change_owner() {
    for (uint32_t i = 0; i < 2; ++i) {
        tile_regs_acquire();
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}
#endif

ALWI void finish_on_pack() {
    tile_regs_commit();
#ifdef TRISC_PACK
    // Like bmm_fused_activation.hpp, wait for the MATH packet before
    // addressing the packer's half. Include SFPU and SYNC in the gate
    // so no init, data access or pack mutex can advance independently.
    TTI_SEMWAIT(p_stall::STALL_THREAD, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
    SFPU_UNARY_INIT(unused);
#ifdef NEMO_TWIN_SCORE
    _llk_math_eltwise_unary_sfpu_params_(twin::scores, 0, VectorMode::RC_custom);
#elif defined(NEMO_PROBE_META)
    _llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64, true>, 0, VectorMode::RC_custom);
    _llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32, true>, 1, VectorMode::RC_custom);
#else
    _llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64>, 0, VectorMode::RC_custom);
    _llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32>, 1, VectorMode::RC_custom);
#endif
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
    pack_tile(0, LOGITS);
    pack_tile(1, LOGITS);
    tile_regs_release();
}

}  // namespace pf::resident
#endif

#ifdef NEMO_PROBE_ROW
namespace pf::resident {

// Both operands remain 32x32 BF16. IK pages are four tiles wide,
// but in1_k_stride is one tile within either page. A wrapped pair
// must use two separate starts. Never advance the IK CB for a peek.
ALWI void score_row(uint32_t lane, uint32_t first) {
    static_assert(NEMO_PROBE_ROW == 1 || NEMO_PROBE_ROW == 2);
    static_assert(!INVERT && LANES == 16 && DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf);
    const auto q = 4 * lane;
    if (NEMO_PROBE_ROW == 2 && first + 1 < LANES) {
        matmul_block_init<true>(IQ, IK, 1, 2, 1, 4);
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(IK, 4)));
        matmul_block_k<true>(IQ, IK, q, 4 * first, 0, 1, 2, 1, 4, 4, 1);
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(IK, 1)));
    } else {
        matmul_block_init<true>(IQ, IK, 1, 1, 1, 4);
        for (uint32_t tile = 0; tile < 2; ++tile) {
            const auto k = (first + tile) % LANES;
            matmul_block_k<true>(IQ, IK, q, 4 * k, tile, 1, 1, 1, 4, 4, 1);
        }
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
#ifdef NEMO_PROBE_PACK_SWITCH
    bool pack_owner = false;
#endif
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
#ifdef NEMO_PROBE_PACK_SWITCH
            if (pack_owner != on_pack(round, j)) {
                change_owner();
                pack_owner = on_pack(round, j);
            }
#endif
#ifndef NEMO_PROBE_PACKET
            configure(IK, IQ, LOGITS);
#else
            // Startup already installed the two-face output shape.
            // All inputs retain full BF16 tiles through this interval.
            static_assert(!INVERT && LANES == 16 && DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf);
#endif
            cb_reserve_back(LOGITS, 2);
            tile_regs_acquire();
#ifdef NEMO_PROBE_ROW
            score_row(lane, key(j, round));
#else
            matmul_init(IQ, IK, 1);
#endif
#endif
#ifndef NEMO_PROBE_ROW
            for (uint32_t tile = 0; tile < 2; ++tile) {
                const auto q = INVERT ? target(lane, j + tile) : lane;
                const auto k = RAW ? 0 : key(INVERT ? lane : j + tile, round);
                for (uint32_t d = 0; d < 4; ++d) {
                    matmul_tiles(IQ, IK, q * 4 + d, k * 4 + d, tile);
                }
            }
#endif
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
#ifndef NEMO_PROBE_META
                copy_tile(BOUNDS, lane, 3);
#endif
#ifdef NEMO_PROBE_PACK_BLEND
                if (on_pack(round, j)) {
                    finish_on_pack();
                    cb_push_back(LOGITS, 2);
                    continue;
                }
#endif
                binop_with_scalar_tile_init();
#ifdef NEMO_TWIN_SCORE
                MATH((_llk_math_eltwise_unary_sfpu_params_(twin::scores, 0, VectorMode::RC_custom)));
#elif defined(NEMO_PROBE_META)
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64, true>, 0, VectorMode::RC_custom)));
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32, true>, 1, VectorMode::RC_custom)));
#else
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<64>, 0, VectorMode::RC_custom)));
                MATH((_llk_math_eltwise_unary_sfpu_params_(blend_and_mask<32>, 1, VectorMode::RC_custom)));
#endif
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
