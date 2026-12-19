// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

/**
 * @brief Float ADD math policy, shared by Dest and SrcS.
 *
 * @tparam ROUND_TO_BF16: Round the sum to bf16 (nearest even) with SFPSTOCHRND; SFPSTORE to a 16-bit register
 * truncates.
 */
template <bool ROUND_TO_BF16 = false>
struct AddFloatMath {
    using value_type = sfpi::vFloat;
    static constexpr bool single_instruction = !ROUND_TO_BF16;  // one SFPADD
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat a, sfpi::vFloat b) {
        if constexpr (ROUND_TO_BF16) {
            return sfpi::convert<sfpi::vFloat16b>(a + b, sfpi::RoundMode::Nearest);
        } else {
            return a + b;
        }
    }
};

/**
 * @brief Int32 ADD math policy.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: Operands and result are sign-magnitude; cast to 2's complement around the add.
 */
template <bool SIGN_MAGNITUDE_FORMAT>
struct AddIntMath {
    using value_type = sfpi::vInt;
    sfpi_inline static sfpi::vInt apply(sfpi::vInt a, sfpi::vInt b) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            b = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b));
        }
        sfpi::vInt sum = a + b;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            sum = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(sum));
        }
        return sum;
    }
};

/**
 * @brief Int32 ADD over Dest: out = in0 + in1.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: Dest holds sign-magnitude Int32.
 * @param dst_index_in0: Dest tile index of the first operand.
 * @param dst_index_in1: Dest tile index of the second operand.
 * @param dst_index_out: Dest tile index of the result.
 */
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    DataFormat FMT = DataFormat::Int32,
    [[maybe_unused]] int INSTRUCTION_MODE = 0,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_add_int(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(FMT == DataFormat::Int32, "Only Int32 currently supported for SFPU integer add on Quasar");

    // SFPI costs ~8-10 cycles/tile over a raw TT_SFPLOAD/TT_SFPSTORE loop (emulator, perf_eltwise_binary_sfpu_quasar
    // int ADD: L1_TO_L1 97.6 vs 89.8, MATH_ISOLATE 97.0 vs 86.7). SFPI emits 5 RISC instructions per runtime-indexed
    // Dest access vs 3 hand-written: a per-instruction opcode placeholder GCC cannot CSE, plus a 10-bit address mask.
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_operands<AddIntMath<SIGN_MAGNITUDE_FORMAT>, ITERATIONS>(
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)});
}

/** @brief Dest Int32 ADD op type: index-walked rows, see @ref calculate_add_int. */
template <bool SIGN_MAGNITUDE_FORMAT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AddIntMath<SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<AddIntMath<SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>,
          2 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        calculate_add_int<
            false /*APPROXIMATION_MODE*/,
            ITERATIONS,
            DataFormat::Int32,
            0 /*INSTRUCTION_MODE*/,
            SIGN_MAGNITUDE_FORMAT,
            TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
    }
};

/**
 * @brief SrcS float ADD with raw TTI instructions: all SFPLOADs, then SFPADDs, then SFPSTOREs per slice.
 *
 * Declared here, not in ckernel_sfpu_srcs.h, because AddFloatMath is defined in this header (same placement as the
 * SrcS LoadMacro EXP in ckernel_sfpu_exp.h). Int32 add (AddIntMath) has only the generic Sfpi path, which also stays
 * selectable for float as the reference. AddFloatMath<true> (bf16 rounding on a 16-bit layout) has no raw TTI version
 * and keeps the Sfpi path.
 *
 * Per slice, with N = Layout::ops (<= 4): in0[k] -> LREG k, in1[k] -> LREG 4+k (SFPLOAD), LREG k = LREG k * 1.0 +
 * LREG 4+k (SFPADD = SFPMAD alias with LCONST_1 as src_b), then out[k] <- LREG k (SFPSTORE). The SrcS banks are
 * released as described at split_release below.
 */
template <sfpi::DataLayout LAYOUT>
struct SfpuSrcsOp<AddFloatMath<false>, LAYOUT, SfpuImpl::Tti>
    : SfpuSrcsOpBase<SfpuSrcsOp<AddFloatMath<false>, LAYOUT, SfpuImpl::Tti>, 2 /*L1_INPUTS*/> {
    using Layout = SrcsLayout<LAYOUT>;
    static_assert(std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>, "the raw TTI add is the float add");
    static constexpr int IN1_LREG_BASE = 4;
    static_assert(Layout::ops <= IN1_LREG_BASE, "in0 uses LREG0-3 and in1 LREG4-7");

    // The SFPLOAD `done` bit and the srcs_wr_done SFPNOP after the stores (see split_release) hand both SrcS banks
    // back, so no clear-valids SFPNOP.
    static constexpr bool hw_clears_valids = true;

    static constexpr std::uint32_t srcs_addr(const int slot) {
        return ckernel::math::SFPU_SRCS_BASE_ADDR + static_cast<std::uint32_t>(slot) * ckernel::math::SFP_ROWS;
    }

    // SFPLOAD done on the last load hands the SrcS read bank back to the unpack that run() has issued ahead: on a
    // 16-bit layout the SrcS write of the in0 unpack of slice g+2, issued before the loads, waits for it; on a 32-bit
    // layout the whole pair of slice g+3 is issued after the loads. The write bank goes to the packer with the
    // srcs_wr_done SFPNOP after the stores, not with a done bit on the last SFPSTORE: that bit toggles the bank when
    // the SFPSTORE issues, before the earlier stores of the slice have left the SFPU pipe, and the packer would read
    // stale rows. An earlier load done would free in1 slots still to be read.
    static constexpr bool split_release = true;

    // Phase 1: in0[k] -> LREG k, in1[k] -> LREG 4+k; done=1 on the last SFPLOAD.
    sfpi_inline static void load() {
        constexpr int N = Layout::ops;
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            ((TTI_SFPLOAD(
                 K,
                 Layout::sfpmem,
                 sfpi::SFPLOAD_ADDR_MODE_NOINC,
                 0 /*done*/,
                 srcs_addr(Layout::input(0) + static_cast<int>(K)))),
             ...);
            ((TTI_SFPLOAD(
                 IN1_LREG_BASE + K,
                 Layout::sfpmem,
                 sfpi::SFPLOAD_ADDR_MODE_NOINC,
                 (K == N - 1) ? 1 : 0 /*done*/,
                 srcs_addr(Layout::input(1) + static_cast<int>(K)))),
             ...);
        }(std::make_index_sequence<N>{});
    }

    // Phase 2: LREG k = LREG k * 1.0 + LREG 4+k, then out[k] <- LREG k; the srcs_wr_done SFPNOP after the last SFPSTORE
    // hands the write bank to the packer.
    sfpi_inline static void op_store() {
        constexpr int N = Layout::ops;
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            ((TTI_SFPADD(K, p_sfpu::LCONST_1, IN1_LREG_BASE + K, K, 0 /*instr_mod1*/)), ...);
            ((TTI_SFPSTORE(
                 K,
                 Layout::sfpmem,
                 sfpi::SFPSTORE_ADDR_MODE_NOINC,
                 0 /*done*/,
                 srcs_addr(Layout::out + static_cast<int>(K)))),
             ...);
        }(std::make_index_sequence<N>{});
        TTI_SFPNOP(1 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);  // hands the SrcS write bank to the packer
    }
};

/** @brief op::Add on a float layout without bf16 rounding runs the raw TTI add by default; Sfpi stays selectable. */
template <>
inline constexpr SfpuImpl srcs_default_impl<AddFloatMath<false>> = SfpuImpl::Tti;

/**
 * @brief Math of op::Add on Dest and SrcS: float layouts add floats, I32 adds two's-complement Int32, SM32
 *        sign-magnitude Int32. NearestEven rounds a float sum to bf16 on a 16-bit layout.
 */
template <DstRoundingMode ROUNDING, sfpi::DataLayout LAYOUT>
struct math_for<op::Add<ROUNDING>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        AddIntMath<LAYOUT == sfpi::DataLayout::SM32>,
        AddFloatMath<
            ROUNDING == DstRoundingMode::NearestEven &&
            (LAYOUT == sfpi::DataLayout::F16a || LAYOUT == sfpi::DataLayout::F16b)>>;
};

}  // namespace sfpu
}  // namespace ckernel
