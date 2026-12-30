// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel::sfpu {

/** @brief Integer reverse-subtract math policy, out = b - a in two's complement; SIGN_MAGNITUDE_FORMAT: Int32 only. */
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct RsubIntMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;
    sfpi_inline static VALUE apply(VALUE a, VALUE b) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            b = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b));
        }
        VALUE result = b - a;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

/** @brief Math of op::RsubInt: I32 and U16 two's complement, SM32 sign-magnitude (Dest after the FPU). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::RsubInt, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        RsubIntMath<sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::I32,
            RsubIntMath<sfpi::vInt>,
            std::conditional_t<LAYOUT == sfpi::DataLayout::U16, RsubIntMath<sfpi::vUInt>, NoMath>>>;
};

template <bool APPROXIMATION_MODE, InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void calculate_rsub_int(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    // Reverse subtract in 2's complement: out = in1 - in0 (B - A). `b - a` lowers to the same single
    // SFPIADD (2's-complement of A) the raw path used, but leaves the loads/store and dst walk to the
    // compiler. Pick the DataLayout whose load/store format byte matches the original
    // InstrModLoadStore (UINT16->U16, INT32/2S_COMP->I32; on Blackhole INT32_2S_COMP is raw int32).
    constexpr sfpi::DataLayout layout =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;

    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vType a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi].mode<layout>();
        vType b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi].mode<layout>();
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>() = b - a;
        sfpi::dst_reg++;
    }
}

/** @brief Int32 reverse subtract from a scalar, out = scalar - x; the scalar is always two's complement. */
template <bool SIGN_MAGNITUDE_FORMAT = false>
struct RsubScalarIntMath {
    using value_type = sfpi::vInt;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vInt s;
    };

    // scalar: int32 scalar encoded as uint32.
    sfpi_inline static Setup setup(const std::uint32_t scalar) { return {static_cast<int>(scalar)}; }

    sfpi_inline static sfpi::vInt apply(const Setup& setup, sfpi::vInt a) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
        }
        sfpi::vInt result = setup.s - a;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

/** @brief Math of op::RsubScalarInt: I32 two's complement, SM32 sign-magnitude (FPU Dest); value: the scalar. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::RsubScalarInt, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        RsubScalarIntMath<true /*SIGN_MAGNITUDE_FORMAT*/>,
        std::conditional_t<LAYOUT == sfpi::DataLayout::I32, RsubScalarIntMath<>, NoMath>>;
};

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_rsub_scalar_int32(std::uint32_t scalar) {
    // out = scalar - dst. The scalar is materialized into a vInt once before the loop (as the raw
    // _sfpu_load_imm32_ path also did), and `s - a` lowers to the same single SFPIADD (2's-complement
    // of dst) per iteration, leaving the load/store and dst walk to the compiler.
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = s - a;
        sfpi::dst_reg++;
    }
}


/// Replay slots 0..15 hold the recorded rsub_int tile body; the HiFi phase-major eltwise binary schedule starts at slot 16.
constexpr std::uint32_t RSUB_INT_TILE_REPLAY_SLOT = 0;
constexpr std::uint32_t RSUB_INT_TILE_REPLAY_LEN = 16;
static_assert(RSUB_INT_TILE_REPLAY_SLOT + RSUB_INT_TILE_REPLAY_LEN <= 16, "must stay below the HiFi phase-major replay slots");

/**
 * @brief Once-per-tile 4-row replay for integer reverse subtract, out = in1 - in0 (two's complement).
 *
 * Records 16 instructions into replay slots 0..15 on every call (8 SFPLOAD, 4 SFPIADD, 4 SFPSTORE), so an op that
 * records into those slots at init time must be re-initialised after this one. A single INCRWC(dst += 4 * SFP_ROWS)
 * follows each replay. Only ITERATIONS == 8 is supported.
 *
 * VectorMode: RC runs all 4 faces, R faces 0 and 1, C faces 0 and 2, any other mode face 0 only.
 *
 * @tparam INSTRUCTION_MODE: UINT16 or INT32 load/store format
 * @tparam ITERATIONS: SFPU passes per face; must be 8
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 */
template <
    InstrModLoadStore INSTRUCTION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_rsub_int_tile_replay(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::RC) {
    static_assert(ITERATIONS == 8, "calculate_rsub_int_tile_replay expects 8 SFP row pairs per face");
    constexpr std::uint32_t SFPMEM_MODE =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? p_sfpu::sfpmem::UINT16 : p_sfpu::sfpmem::INT32;
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t in0 = dst_index_in0 * tile_stride;
    const std::uint32_t in1 = dst_index_in1 * tile_stride;
    const std::uint32_t out = dst_index_out * tile_stride;
    constexpr std::uint32_t S = ckernel::math::SFP_ROWS;
    constexpr std::uint32_t MOD1 = sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE;

    _llk_math_eltwise_sfpu_start_<TILE_SHAPE>(0);
    TTI_REPLAY(RSUB_INT_TILE_REPLAY_SLOT, RSUB_INT_TILE_REPLAY_LEN, 0, 0, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in0);
    TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in1);
    TT_SFPLOAD(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in0 + S);
    TT_SFPLOAD(p_sfpu::LREG3, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in1 + S);
    TT_SFPLOAD(p_sfpu::LREG4, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in0 + 2 * S);
    TT_SFPLOAD(p_sfpu::LREG5, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in1 + 2 * S);
    TT_SFPLOAD(p_sfpu::LREG6, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in0 + 3 * S);
    TT_SFPLOAD(p_sfpu::LREG7, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in1 + 3 * S);
    // SFPIADD(imm=0, lreg_c=B, lreg_dest=A, mod1=2SCOMP_DST|CC_NONE): lreg_dest = B - A
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, MOD1);
    TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, MOD1);
    TTI_SFPIADD(0, p_sfpu::LREG5, p_sfpu::LREG4, MOD1);
    TTI_SFPIADD(0, p_sfpu::LREG7, p_sfpu::LREG6, MOD1);
    TT_SFPSTORE(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, out);
    TT_SFPSTORE(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, out + S);
    TT_SFPSTORE(p_sfpu::LREG4, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, out + 2 * S);
    TT_SFPSTORE(p_sfpu::LREG6, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, out + 3 * S);
    _llk_math_eltwise_sfpu_replay_incr_faces_<
        ITERATIONS / 4,
        RSUB_INT_TILE_REPLAY_SLOT,
        RSUB_INT_TILE_REPLAY_LEN,
        4 * S>(vector_mode);
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace ckernel::sfpu
