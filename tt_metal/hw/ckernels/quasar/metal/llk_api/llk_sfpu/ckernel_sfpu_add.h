// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_load_macro.h"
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
        math_setup<AddIntMath<SIGN_MAGNITUDE_FORMAT>>(),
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
    using OutLayout = Layout;
    static_assert(std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>, "the raw TTI add is the float add");
    static constexpr int IN1_LREG_BASE = 4;
    static_assert(Layout::ops <= IN1_LREG_BASE, "in0 uses LREG0-3 and in1 LREG4-7");

    // The SFPLOAD `done` bit and the srcs_wr_done SFPNOP after the stores (see split_release) hand both SrcS banks
    // back, so no clear-valids SFPNOP.
    static constexpr bool hw_clears_valids = true;

    // SFPLOAD done on the last load hands the SrcS read bank back to the unpack that run() has issued ahead: with
    // unpack_pair_ahead (below) the whole pair of slice g+3 is issued after the loads; without it the SrcS write of the
    // in0 unpack of slice g+2, issued before the loads, waits for it. The write bank goes to the packer with the
    // srcs_wr_done SFPNOP after the stores, not with a done bit on the last SFPSTORE: that bit toggles the bank when
    // the SFPSTORE issues, before the earlier stores of the slice have left the SFPU pipe, and the packer would read
    // stale rows. An earlier load done would free in1 slots still to be read.
    static constexpr bool split_release = true;
    // Two pairs on 16-bit, unlike the macro add: with three pairs this add is slower. Quasar emulator, LLK asserts off,
    // perf_sfpu_add_parallel_matmul_quasar (add [32, 256], 8 tiles, loop factor 32), Float16, Float16_b and
    // MxFp8P -> Float16_b, code shifts 0, 4 and 20: 158.7 to 159.0 cycles per tile in L1_TO_L1 with two pairs against
    // 171.7 to 171.8 with three (+8.0 to +8.2 %); SFPU_ISOLATE 158.4 to 158.8 against 171.5 to 171.6 (+8.0 to +8.3 %).
    // A repeat of the two-pair build gave the same cycles. Three pairs are functionally safe here (the
    // tti_three_pairs ids pass), so this is a cost, not a race.
    static constexpr bool unpack_pair_ahead = Layout::is_32bit;

    // Phase 1: in0[k] -> LREG k, in1[k] -> LREG 4+k; done=1 on the last SFPLOAD.
    sfpi_inline static void load() {
        constexpr int N = Layout::ops;
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            ((TTI_SFPLOAD(
                 K,
                 Layout::sfpmem,
                 sfpi::SFPLOAD_ADDR_MODE_NOINC,
                 0 /*done*/,
                 Layout::srcs_addr(Layout::input(0) + static_cast<int>(K)))),
             ...);
            ((TTI_SFPLOAD(
                 IN1_LREG_BASE + K,
                 Layout::sfpmem,
                 sfpi::SFPLOAD_ADDR_MODE_NOINC,
                 (K == N - 1) ? 1 : 0 /*done*/,
                 Layout::srcs_addr(Layout::input(1) + static_cast<int>(K)))),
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
                 Layout::srcs_addr(Layout::out + static_cast<int>(K)))),
             ...);
        }(std::make_index_sequence<N>{});
        TTI_SFPNOP(1 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);  // hands the SrcS write bank to the packer
    }
};

#ifndef DISABLE_SFPLOADMACRO

/**
 * @brief SrcS float ADD via SFPLOADMACRO: the in1 load schedules the SFPADD (MAD unit) and the SFPSTORE (store unit).
 *
 * A row pair costs two issue slots (SFPLOAD in0, SFPLOADMACRO in1) instead of four. in0 alternates between LREG0 and
 * LREG1, one macro sequence and one captured SFPADD per LREG. The last row pair of a slice runs as plain instructions
 * (SFPLOAD, SFPLOAD done, SFPADD, SFPSTORE) followed by an SFPNOP with srcs_wr_done, so no macro carries a SrcS bank
 * event: the read bank is released by the plain in1 load and the write bank by the SFPNOP, after the plain store and
 * after the scheduled stores of the earlier row pairs. A done bit on the plain SFPSTORE would toggle the write bank
 * when it issues, while those stores may still be in the SFPU pipe, and the packer would read stale rows.
 *
 * @note Owns macro sequences 0-1 and captured instruction registers 4-6. Call init() again after any other SFPU init
 * that programs them (SrcS exp, Dest-side signbit) before the next tile.
 */
template <sfpi::DataLayout LAYOUT>
struct SfpuSrcsOp<AddFloatMath<false>, LAYOUT, SfpuImpl::LoadMacro>
    : SfpuSrcsOpBase<SfpuSrcsOp<AddFloatMath<false>, LAYOUT, SfpuImpl::LoadMacro>, 2 /*L1_INPUTS*/> {
    using Layout = SrcsLayout<LAYOUT>;
    using OutLayout = Layout;
    static_assert(std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>, "the macro add is the float add");
    static constexpr int IN1_LREG_BASE = 4;
    static_assert(Layout::ops <= IN1_LREG_BASE, "in1 loads rotate over LREG4-7");

    static constexpr bool hw_clears_valids = true;
    static constexpr bool split_release = true;
    static constexpr bool unpack_pair_ahead = true;

    static constexpr std::uint32_t MAD_TEMPLATE_BASE = 4;  // instr regs 4/5: the SFPADD of sequence 0/1
    static constexpr std::uint32_t STORE_TEMPLATE = 6;     // instr reg 6: the SFPSTORE
    static constexpr std::uint32_t MAD_DELAY = 0;
    static constexpr std::uint32_t STORE_DELAY = 2;
    static constexpr std::uint32_t STORE_SLOT =
        loadmacro_slot(LOADMACRO_SLOT_VB_IS_VD | LOADMACRO_SLOT_STG, STORE_DELAY, STORE_TEMPLATE);
    static constexpr std::uint32_t mad_slot(const std::uint32_t seq) {
        return loadmacro_slot(LOADMACRO_SLOT_STG, MAD_DELAY, MAD_TEMPLATE_BASE + seq);
    }
    // SIMPLE and ROUND are unused (0).
    static constexpr std::uint32_t MAD_SIMPLE_WORD0 = mad_slot(0) << 8;
    static constexpr std::uint32_t MAD_SIMPLE_WORD1 = mad_slot(1) << 8;
    static constexpr std::uint32_t STORE_ROUND_WORD = STORE_SLOT << 8;
    static_assert(MAD_SIMPLE_WORD0 == 0x4400 && MAD_SIMPLE_WORD1 == 0x4500 && STORE_ROUND_WORD == 0xD600);

    static void init_op() {
        // The store format comes from MACRO_CTRL, not from the captured SFPSTORE.
        TTI_SFPCONFIG(Layout::sfpmem, p_sfpconfig::MACRO_CTRL, 0x1);
        TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: no instr may issue the cycle after SFPCONFIG

        // Instr reg 4/5: STG <- LREG0/LREG1 * 1.0 + loaded in1 (VC and VD come from the SFPLOADMACRO)
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::MACRO_CAPTURE_INSTR4, 0);
        TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::MACRO_CAPTURE_INSTR5, 0);

        // Instr reg 6: ST[in1 address + STORE_OFFSET] <- STG
        constexpr std::uint32_t store_offset =
            static_cast<std::uint32_t>((Layout::out - Layout::input(1)) * ckernel::math::SFP_ROWS);
        TTI_SFPSTORE(p_sfpu::MACRO_CAPTURE_INSTR6, Layout::sfpmem, sfpi::SFPSTORE_ADDR_MODE_NOINC, 0, store_offset);

        // Sequence s: MAD d=0 runs instr 4+s into STG, STORE d=2 runs instr 6 from STG
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, MAD_SIMPLE_WORD0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, STORE_ROUND_WORD);
        TTI_SFPCONFIG(0x0000, p_sfpconfig::MACRO_SEQ0, 0x0);
        TTI_SFPNOP(0, 0, 0);
        if constexpr (LAST > 1) {  // a 32-bit slice has two row pairs and issues no sequence 1 macro
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, MAD_SIMPLE_WORD1);
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, STORE_ROUND_WORD);
            TTI_SFPCONFIG(0x0000, p_sfpconfig::MACRO_SEQ1, 0x0);
            // hazard only; measured: run() issues at least 7 instructions before the first SEQ1 macro
            TTI_SFPNOP(0, 0, 0);
        }
    }

    static constexpr int LAST = Layout::ops - 1;
    static constexpr int PLAIN_IN0_LREG = 2;

    // Row pairs 0..N-2: in0[k] -> LREG k&1, then the in1[k] macro (done=0). Row pair N-1: plain loads, done on in1.
    sfpi_inline static void load() {
        [&]<std::size_t... K>(std::index_sequence<K...>) {
            (([&] {
                 constexpr int k = static_cast<int>(K);
                 TTI_SFPLOAD(
                     k & 1,
                     Layout::sfpmem,
                     sfpi::SFPLOAD_ADDR_MODE_NOINC,
                     0 /*done*/,
                     Layout::srcs_addr(Layout::input(0) + k));
                 TTI_SFPLOADMACRO(
                     k & 1 /*seq_id*/,
                     k & 3 /*lreg_ind_lo*/,
                     Layout::sfpmem,
                     sfpi::SFPLOAD_ADDR_MODE_NOINC,
                     0 /*done*/,
                     Layout::srcs_addr(Layout::input(1) + k) >> 1,
                     1 /*lreg_ind_hi: loaded in1 in LREG4-7*/);
             }()),
             ...);
        }(std::make_index_sequence<LAST>{});
        TTI_SFPLOAD(
            PLAIN_IN0_LREG,
            Layout::sfpmem,
            sfpi::SFPLOAD_ADDR_MODE_NOINC,
            0 /*done*/,
            Layout::srcs_addr(Layout::input(0) + LAST));
        TTI_SFPLOAD(
            IN1_LREG_BASE + (LAST & 3),
            Layout::sfpmem,
            sfpi::SFPLOAD_ADDR_MODE_NOINC,
            1 /*done: read bank*/,
            Layout::srcs_addr(Layout::input(1) + LAST));
    }

    // The scheduled stores land by themselves; the last row pair is added and stored here, then the SFPNOP hands the
    // write bank to the packer (no done bit on the store, see the class comment).
    sfpi_inline static void op_store() {
        TTI_SFPADD(PLAIN_IN0_LREG, p_sfpu::LCONST_1, IN1_LREG_BASE + (LAST & 3), PLAIN_IN0_LREG, 0 /*instr_mod1*/);
        TTI_SFPSTORE(
            PLAIN_IN0_LREG,
            Layout::sfpmem,
            sfpi::SFPSTORE_ADDR_MODE_NOINC,
            0 /*done*/,
            Layout::srcs_addr(Layout::out + LAST));
        TTI_SFPNOP(1 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);  // hands the SrcS write bank to the packer
    }
};

#endif

// Requesting LoadMacro needs a float layout without bf16 rounding. Declared outside the guard so a request still
// compiles to Sfpi under DISABLE_SFPLOADMACRO.
template <>
inline constexpr bool srcs_has_loadmacro<AddFloatMath<false>> = true;

/** @brief op::Add on a float layout without bf16 rounding runs the SFPLOADMACRO add by default (the raw TTI add under
 *         DISABLE_SFPLOADMACRO); Sfpi stays selectable. */
#ifdef DISABLE_SFPLOADMACRO
template <>
inline constexpr SfpuImpl srcs_default_impl<AddFloatMath<false>> = SfpuImpl::Tti;
#else
template <>
inline constexpr SfpuImpl srcs_default_impl<AddFloatMath<false>> = SfpuImpl::LoadMacro;
#endif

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
