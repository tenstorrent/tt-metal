// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel_instr_params.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "sfpu_impl.h"

// SrcS op type, the SrcS twin of ckernel_sfpu_dest.h: SfpuSrcsOp<MATH, LAYOUT> runs any math policy on SrcS slices.
// An op with a LoadMacro version specializes SfpuSrcsOp next to its math.

namespace ckernel::sfpu {

static_assert(sfpi::SFP_SRCSREG_STRIDE == ckernel::math::SFP_ROWS, "one sfpi index step must be one SFPU op");

/**
 * @brief Slot offsets (SFPI steps) and formats of one SrcS slice.
 *
 * @note Slot order must match the SrcS slice convention in llk_sfpu_srcs_api.h: in0 slice 0, in1 slice 1, out slice 2.
 */
template <sfpi::DataLayout LAYOUT>
struct SrcsLayout {
    static_assert(
        LAYOUT == sfpi::DataLayout::F16a || LAYOUT == sfpi::DataLayout::F16b || LAYOUT == sfpi::DataLayout::F32 ||
            LAYOUT == sfpi::DataLayout::I32,
        "SrcS SFPI adapters support F16a, F16b, F32 and I32 layouts");

    static constexpr bool is_32bit = LAYOUT == sfpi::DataLayout::F32 || LAYOUT == sfpi::DataLayout::I32;
    static constexpr int rows = static_cast<int>(trisc::srcs_dims::ydim(is_32bit));
    static_assert(
        rows > 0 && rows % static_cast<int>(ckernel::math::SFP_ROWS) == 0, "SrcS slice must contain whole SFPU passes");

    static constexpr int ops = rows / static_cast<int>(ckernel::math::SFP_ROWS);
    static constexpr int slices = static_cast<int>(trisc::srcs_dims::slice_count(is_32bit));  // of one 32x32 tile
    static constexpr int inputs = 2;  // input slices ahead of the output slice
    static constexpr int out = inputs * ops;

    /** @brief Slot of input @p index: inputs fill the slices in order. */
    static constexpr int input(const int index) { return index * ops; }

    /** @brief SFPLOAD/SFPSTORE address of SrcS slot @p slot. */
    static constexpr std::uint32_t srcs_addr(const int slot) {
        return ckernel::math::SFPU_SRCS_BASE_ADDR + static_cast<std::uint32_t>(slot) * ckernel::math::SFP_ROWS;
    }

    // SrcS register format (unpack destination = pack source) implied by the layout.
    static constexpr DataFormat format = LAYOUT == sfpi::DataLayout::F32    ? DataFormat::Float32
                                         : LAYOUT == sfpi::DataLayout::I32  ? DataFormat::Int32
                                         : LAYOUT == sfpi::DataLayout::F16a ? DataFormat::Float16
                                                                            : DataFormat::Float16_b;

    // SFPLOAD/SFPSTORE format code, for the SFPLOADMACRO path.
    static constexpr std::uint32_t sfpmem = LAYOUT == sfpi::DataLayout::F32    ? p_sfpu::sfpmem::FP32
                                            : LAYOUT == sfpi::DataLayout::I32  ? p_sfpu::sfpmem::INT32
                                            : LAYOUT == sfpi::DataLayout::F16a ? p_sfpu::sfpmem::FP16A
                                                                               : p_sfpu::sfpmem::FP16B;
};

/**
 * @brief CRTP base of a SrcS op: the SFPU-thread pipeline that unpacks L1_INPUTS inputs from L1 into SrcS, runs the
 *        op and packs the result to L1. Op supplies Layout and either calculate() or, with split_release = true,
 *        load() and op_store(); it may supply init_op() and hw_clears_valids.
 *
 * A split op (see SfpuSrcsOpCommon) must set hw_clears_valids and declare unpack_pair_ahead; run() calls load() and
 * op_store() per slice with the next unpacks issued around load(): with unpack_pair_ahead false the in0 unpack of slice
 * g+2 before load() and the in1 unpack between load() and op_store(), with it true the whole pair of slice g+3 after
 * load(). The bank-release rule it relies on is stated once, at split_release in ckernel_sfpu_add.h.
 *
 * @tparam Op: The op type deriving from this base.
 * @tparam L1_INPUTS: Number of inputs unpacked from L1, values = <1/2>
 * @note The functions are defined in llk_sfpu_srcs_api.h; include it to use them. Call init() once, then unpack()
 *       and pack() to set the L1 buffers and run() for the tiles in them.
 */
template <typename Op, int L1_INPUTS>
struct SfpuSrcsOpBase {
    static_assert(L1_INPUTS == 1 || L1_INPUTS == 2, "SrcS has no pipeline for an SFPU op with this many L1 inputs");
};

/** @brief What every SrcS pipeline shares. */
template <typename Op>
struct SfpuSrcsOpCommon {
    // True when the op's own instructions release the SrcS banks (SFPLOADMACRO, or the SFPLOAD done bit and the
    // srcs_wr_done SFPNOP).
    static constexpr bool hw_clears_valids = false;
    // True when the op has load() / op_store() phases instead of calculate() and releases the SrcS read bank on its
    // last load (done=1). run() then issues the unpack ahead of the loads. The bank-release rule is in
    // ckernel_sfpu_add.h (split_release).
    //
    // A split_release op must also declare `static constexpr bool unpack_pair_ahead` (no default, so a missing member
    // is a compile error in run()), which picks how far ahead the unpack runs:
    //  - false: two slices ahead. The in0 unpack of slice g+2 goes before load() of slice g (its SrcS write stalls
    //    until the bank is released), the in1 unpack between load() and op_store().
    //  - true: three slices ahead. The whole pair of slice g+3 follows load(), so the L1 read overlaps the SFPU work.
    static constexpr bool split_release = false;

    static void init_op() {}

    // Set the L1 buffer packer 1 packs the result to.
    static void pack(const std::uint32_t l1_addr_16B, const DataFormat l1_format);
};

template <typename Op>
struct SfpuSrcsOpBase<Op, 1> : SfpuSrcsOpCommon<Op> {
    // Set up unpacker 2, packer 1, the SFPU and the op. Once.
    static void init();

    // init(), unpack() and pack() in one call.
    static void init(
        const std::uint32_t l1_in_addr_16B,
        const DataFormat l1_in_format,
        const std::uint32_t l1_out_addr_16B,
        const DataFormat l1_out_format);

    // Set the L1 buffer unpacker 2 unpacks the input from.
    static void unpack(const std::uint32_t l1_addr_16B, const DataFormat l1_format);

    // Unpack, run the op and pack num_tiles consecutive tiles; params are the op's run-time values.
    template <typename... Params>
    static void run(const std::uint32_t num_tiles = 1, const Params... params);
};

// Both inputs share the L1 format.
template <typename Op>
struct SfpuSrcsOpBase<Op, 2> : SfpuSrcsOpCommon<Op> {
    static void init();

    static void init(
        const std::uint32_t l1_in0_addr_16B,
        const std::uint32_t l1_in1_addr_16B,
        const DataFormat l1_in_format,
        const std::uint32_t l1_out_addr_16B,
        const DataFormat l1_out_format);

    static void unpack(
        const std::uint32_t l1_in0_addr_16B, const std::uint32_t l1_in1_addr_16B, const DataFormat l1_format);

    template <typename... Params>
    static void run(const std::uint32_t num_tiles = 1, const Params... params);
};

/**
 * @brief SrcS op type: out = MATH(inputs...) over one slice, for any math policy. An op specializes this type next
 *        to its math for a LoadMacro version and declares it with @ref srcs_has_loadmacro (or for a Tti version,
 *        declared with @ref srcs_default_impl).
 *
 * @tparam MATH: Math policy; MATH::value_type is the vector type its inputs load into.
 * @tparam LAYOUT: SFPLOAD format of the input slices.
 * @tparam IMPL: Sfpi, LoadMacro or Tti, see @ref resolve_sfpu_impl.
 * @tparam OUT_LAYOUT: SFPSTORE format of the result slice.
 * @note Call init() once before the first tile.
 */
template <typename MATH, sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi, sfpi::DataLayout OUT_LAYOUT = LAYOUT>
struct SfpuSrcsOp {
    static_assert(sizeof(MATH) == 0, "This SFPU op has no SrcS implementation for the requested SfpuImpl");
};

template <typename MATH, sfpi::DataLayout LAYOUT, sfpi::DataLayout OUT_LAYOUT>
struct SfpuSrcsOp<MATH, LAYOUT, SfpuImpl::Sfpi, OUT_LAYOUT>
    : SfpuSrcsOpBase<SfpuSrcsOp<MATH, LAYOUT, SfpuImpl::Sfpi, OUT_LAYOUT>, math_arity<MATH>> {
    using Layout = SrcsLayout<LAYOUT>;
    using OutLayout = SrcsLayout<OUT_LAYOUT>;
    static_assert(Layout::is_32bit == OutLayout::is_32bit, "SrcS has one width per kernel");
    static_assert(
        std::is_same_v<typename MATH::value_type, layout_value_t<LAYOUT>>,
        "this SFPU op does not take tiles of this SrcS layout");

    static void init_op() {
        if constexpr (detail::has_init_op<MATH>) {
            MATH::init_op();
        }
    }

    template <typename... Params>
    sfpi_inline static void calculate(const Params... params) {
        calculate(std::make_index_sequence<math_arity<MATH>>{}, params...);
    }

private:
    template <std::size_t... INPUT, typename... Params>
    sfpi_inline static void calculate(std::index_sequence<INPUT...>, const Params... params) {
        using Input = SfpuOperand<SfpuReg::SrcS, SfpiFormat<LAYOUT, layout_value_t<LAYOUT>>>;
        using Output = SfpuOperand<SfpuReg::SrcS, SfpiFormat<OUT_LAYOUT, layout_value_t<OUT_LAYOUT>>>;
        calculate_operands<MATH, Layout::ops>(
            math_setup<MATH>(params...), Output{OutLayout::out}, Input{Layout::input(static_cast<int>(INPUT))}...);
    }
};

/** @brief True for a MATH that has a LoadMacro SfpuSrcsOp specialization; set next to that specialization. */
template <typename MATH>
inline constexpr bool srcs_has_loadmacro = false;

/** @brief SrcS implementation an op gets by default: Sfpi, or the one set next to its math (LoadMacro, or Tti for a raw
 *         TTI version). */
template <typename MATH>
inline constexpr SfpuImpl srcs_default_impl = SfpuImpl::Sfpi;

/** @brief Layout the math of a SrcS op is picked on: Int32 slices hold sign-magnitude values (SM32 math). */
template <sfpi::DataLayout LAYOUT>
inline constexpr sfpi::DataLayout srcs_math_layout = LAYOUT == sfpi::DataLayout::I32 ? sfpi::DataLayout::SM32 : LAYOUT;

/**
 * @brief SrcS layout the result of @p OP on @p MATH_LAYOUT is stored with. An Int32 result is sign-magnitude in SrcS:
 *        the op must state it as SM32 (an I32 math would store two's-complement words the packer misreads).
 */
template <typename OP, sfpi::DataLayout MATH_LAYOUT>
struct srcs_out_layout_of {
    static constexpr sfpi::DataLayout stated = op_out_layout<OP, MATH_LAYOUT>;
    static_assert(
        stated != sfpi::DataLayout::I32 || detail::out_is_word_of<math_for<OP, MATH_LAYOUT>>,
        "an Int32 result in SrcS is sign-magnitude: state it as SM32");
    static constexpr sfpi::DataLayout value = register_layout<stated>;
};
template <typename OP, sfpi::DataLayout MATH_LAYOUT>
inline constexpr sfpi::DataLayout srcs_out_layout = srcs_out_layout_of<OP, MATH_LAYOUT>::value;

/**
 * @brief The SrcS op type of an op tag on a layout. I32 slices are sign-magnitude, see @ref srcs_math_layout.
 *
 * @tparam OP: Op tag (ckernel::op).
 * @tparam LAYOUT: SFPLOAD format of the input slices, see @ref srcs_layout.
 * @tparam IMPL: Sfpi, LoadMacro or Tti, see @ref resolve_sfpu_impl; defaults to @ref srcs_default_impl.
 * @tparam OUT_LAYOUT: SFPSTORE format of the result slice; defaults to @ref srcs_out_layout.
 */
template <
    typename OP,
    sfpi::DataLayout LAYOUT,
    SfpuImpl IMPL = srcs_default_impl<math_for_t<OP, srcs_math_layout<LAYOUT>>>,
    sfpi::DataLayout OUT_LAYOUT = srcs_out_layout<OP, srcs_math_layout<LAYOUT>>>
using srcs_op_t = SfpuSrcsOp<
    math_for_t<OP, srcs_math_layout<LAYOUT>>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, srcs_has_loadmacro<math_for_t<OP, srcs_math_layout<LAYOUT>>>>(),
    OUT_LAYOUT>;

/**
 * @brief SrcS op type whose first input is a Dest tile: out = MATH(dest, in), in from L1, out to L1.
 *
 * @note The SFPU thread must hold the Dest loan (_llk_tile_regs_borrow_) around run().
 */
template <typename MATH, sfpi::DataLayout LAYOUT, sfpi::DataLayout DEST_LAYOUT, sfpi::DataLayout OUT_LAYOUT>
struct SfpuSrcsDestOp : SfpuSrcsOpBase<SfpuSrcsDestOp<MATH, LAYOUT, DEST_LAYOUT, OUT_LAYOUT>, 1 /*L1_INPUTS*/> {
    using Layout = SrcsLayout<LAYOUT>;
    using OutLayout = SrcsLayout<OUT_LAYOUT>;
    static_assert(Layout::is_32bit == OutLayout::is_32bit, "SrcS has one width per kernel");
    static_assert(
        std::is_same_v<typename MATH::value_type, sfpi::vFloat> &&
            std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat> &&
            std::is_same_v<layout_value_t<DEST_LAYOUT>, sfpi::vFloat>,
        "a Dest input is supported for float ops: Int32 is encoded differently in Dest and SrcS");

    static void init_op() {
        if constexpr (detail::has_init_op<MATH>) {
            MATH::init_op();
        }
    }

    // One slice; dest_step is the SFPI step of its first row in the lent Dest section.
    template <typename... Params>
    sfpi_inline static void calculate(const int dest_step, const Params... params) {
        using Srcs = SfpuOperand<SfpuReg::SrcS, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        using Dest = SfpuOperand<SfpuReg::Dest, SfpiFormat<DEST_LAYOUT, sfpi::vFloat>>;
        using Output = SfpuOperand<SfpuReg::SrcS, SfpiFormat<OUT_LAYOUT, layout_value_t<OUT_LAYOUT>>>;
        calculate_operands<MATH, Layout::ops>(
            math_setup<MATH>(params...), Output{OutLayout::out}, Dest{dest_step}, Srcs{Layout::input(0)});
    }

    // Run the op on Dest tile dst_index and one tile of the L1 buffers; DST_ACCUM is true for a 32-bit Dest.
    template <DstSync DST_SYNC, bool DST_ACCUM, typename... Params>
    static void run(const std::uint32_t dst_index, const Params... params);
};

/** @brief The @ref SfpuSrcsDestOp of an op tag; the result is stored with @ref srcs_out_layout of the op. */
template <typename OP, sfpi::DataLayout LAYOUT, sfpi::DataLayout DEST_LAYOUT>
using srcs_dest_op_t = SfpuSrcsDestOp<math_for_t<OP, LAYOUT>, LAYOUT, DEST_LAYOUT, srcs_out_layout<OP, LAYOUT>>;

}  // namespace ckernel::sfpu
