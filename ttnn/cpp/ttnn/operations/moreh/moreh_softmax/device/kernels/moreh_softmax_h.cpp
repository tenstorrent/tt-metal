// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"  // Exp
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"  // Mask, Negative
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "ttnn/kernel/compute/moreh_common.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#ifdef FP32_SFPU_PRE_EXP
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"
#endif

namespace ckl = compute_kernel_lib;

#if defined(FP32_DEST_ACC_EN)
constexpr auto kDataFormatReconfig = ckl::DataFormatReconfig::Enabled;
#else
constexpr auto kDataFormatReconfig = ckl::DataFormatReconfig::Disabled;
#endif

// MIN is SFPU-only: a Fast fp32 MIN does not exist, so an fp32 reduce input needs
// ReduceFp32Mode::Accurate; bf16 ignores fp32_mode entirely. Deduce it from the compile-time
// formats of the buffers THIS reduce can read (unpack_src_format[] is a constexpr descriptor
// array, so it is usable as a template argument):
//   * dfb::in0 -- the leading tiles (the large kernels' phase 1 reduces them straight out of it);
//   * dfb::tmp -- the masked last tile; the factories declare TMP with intermed_data_format,
//                 which is Float32 whenever fp32_dest_acc_en is enabled, even for a bf16 tensor.
// Deriving the mode from dfb::in0 alone picks Fast for bf16 + fp32 accumulation and trips the
// MIN static_assert in reduce_helpers_compute.inl.
//   * dfb::x_minus_max -- the staged copy the reduce below actually reads when Wt/Ht > 1.
constexpr DataFormat kSoftminStagedFormat = static_cast<DataFormat>(unpack_src_format[dfb::x_minus_max]);
constexpr DataFormat kSoftminInFormat = static_cast<DataFormat>(unpack_src_format[dfb::in0]);
constexpr DataFormat kSoftminScratchFormat = static_cast<DataFormat>(unpack_src_format[dfb::tmp]);
constexpr ReduceFp32Mode kFp32Mode =
    (kSoftminInFormat == DataFormat::Float32 || kSoftminScratchFormat == DataFormat::Float32 ||
     kSoftminStagedFormat == DataFormat::Float32)
        ? ReduceFp32Mode::Accurate
        : ReduceFp32Mode::Fast;
// The MIN reduce has an SFPU fold only for Int32, Float16_b and Accurate Float32 on WH/BH
// (is_sfpu_reduce_path in reduce_helpers_common.hpp; the FPU has no min pool), and the
// reduce helpers static_assert on any other MIN. Every buffer the min-shift path reduces out of
// (dfb::tmp and the staging copy in dfb::x_minus_max) has to qualify. A Bfp8_b tensor without fp32
// accumulation does not (both are declared with intermed_data_format, which is Bfp8_b there), so SOFTMIN keeps the
// max-shifted path it used before for that configuration. Bfp8_b cannot carry an inf through its
// shared exponent anyway, so the +-inf rows the min shift exists for do not reach this kernel in it.
#if defined(FP32_SFPU_PRE_EXP) && (!defined(SOFTMAX) || defined(LOG))
#error "FP32_SFPU_PRE_EXP covers softmax only"
#endif

#ifdef FP32_SFPU_PRE_EXP
constexpr bool kAccurateFp32 = true;
#ifdef FP32_SFPU_POST_EXP
constexpr ReduceFp32Mode kSoftmaxFp32Mode = ReduceFp32Mode::Accurate;
#else
constexpr ReduceFp32Mode kSoftmaxFp32Mode = ReduceFp32Mode::Fast;
#endif

// dfb_out[h] = dfb_in[h] - row 0 of dfb_row (or * with Mul) for h < Ht, on the SFPU. Pops the Ht inputs and the row.
template <bool Mul, typename DFBIn, typename DFBRow, typename DFBOut>
ALWI void sfpu_bcast_row_tiles(
    std::uint32_t dfb_in,
    std::uint32_t dfb_row,
    std::uint32_t dfb_out,
    DFBIn& dfb_in_obj,
    DFBRow& dfb_row_obj,
    DFBOut& dfb_out_obj,
    std::uint32_t Ht) {
    constexpr std::uint32_t row_dst = ckl::DEST_AUTO_LIMIT - 1;
    dfb_in_obj.wait_front(Ht);
    dfb_row_obj.wait_front(1);
    for (std::uint32_t h = 0; h < Ht; h += row_dst) {
        const std::uint32_t n = std::min(row_dst, Ht - h);
        tile_regs_acquire();
        copy_init(dfb_in);
        for (std::uint32_t i = 0; i < n; ++i) {
            copy_tile(dfb_in, h + i, i);
        }
        copy_init(dfb_row);
        copy_tile(dfb_row, 0, row_dst);
        sfpu_bcast_row_init();
        for (std::uint32_t i = 0; i < n; ++i) {
            if constexpr (Mul) {
                sfpu_mul_bcast_row(i, row_dst);
            } else {
                sfpu_sub_bcast_row(i, row_dst);
            }
        }
        tile_regs_commit();
        dfb_out_obj.reserve_back(n);
        tile_regs_wait();
        for (std::uint32_t i = 0; i < n; ++i) {
            pack_tile(i, dfb_out);
        }
        tile_regs_release();
        dfb_out_obj.push_back(n);
    }
    dfb_in_obj.pop_front(Ht);
    dfb_row_obj.pop_front(1);
}

// Packs in0 tile itile with its padding lanes at -inf, for the max: adds log(mask), which is 0 on data and -inf on
// padding. A 0-padded tile would make the max 0 for a column of logits below about -88, where exp then underflows.
template <typename DFBIn0, typename DFBOut>
ALWI void mask_neginf_tile_to_dfb(
    DFBIn0& dfb_in0_obj, DFBOut& dfb_out_obj, std::uint32_t dfb_out, std::uint32_t itile, std::uint32_t pop) {
    dfb_in0_obj.wait_front(itile + 1);
    tile_regs_acquire();
    copy_init(dfb::in0);
    copy_tile(dfb::in0, itile, 0);
    copy_init(dfb::mask);
    copy_tile(dfb::mask, 0, 1);
    log_tile_init();
    log_tile(1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    tile_regs_commit();
    dfb_out_obj.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, dfb_out);
    tile_regs_release();
    dfb_out_obj.push_back(1);
    if (pop) {
        dfb_in0_obj.pop_front(pop);
    }
}
#else
constexpr bool kAccurateFp32 = false;
constexpr ReduceFp32Mode kSoftmaxFp32Mode = ReduceFp32Mode::Fast;
#endif

constexpr bool kSoftminMinShiftSupported =
    is_sfpu_reduce_path<PoolType::MIN, ReduceDim::REDUCE_COL, kSoftminStagedFormat, kFp32Mode>() &&
    is_sfpu_reduce_path<PoolType::MIN, ReduceDim::REDUCE_COL, kSoftminScratchFormat, kFp32Mode>();

// Finds the per-column shift into dfb::max: max(x) for SOFTMAX (and for SOFTMIN when the
// buffers above have no MIN fold), min(x) for SOFTMIN otherwise; FP32_SFPU_PRE_EXP takes the staged MAX path.
// kShiftPool is spelled through UseMinShift so the branch that is not taken is never instantiated: kernel_main is not a
// template, so a plain if constexpr there would still instantiate the MIN reduce and trip its static_assert.
template <
    bool UseMinShift,
    typename DFBIn0,
    typename DFBMask,
    typename DFBTmp,
    typename DFBXmMax,
    typename DFBMaxScaler,
    typename DFBMax>
ALWI void find_shift(
    std::uint32_t Ht,
    DFBIn0& dfb_in0_obj,
    DFBMask& dfb_mask_obj,
    DFBTmp& dfb_tmp_obj,
    DFBXmMax& dfb_x_m_max_obj,
    DFBMaxScaler& dfb_max_scaler_obj,
    DFBMax& dfb_max_obj) {
    constexpr PoolType kShiftPool = UseMinShift ? PoolType::MIN : PoolType::MAX;
    if constexpr (!UseMinShift && !kAccurateFp32) {
        // find max value
        if (Ht == 1) {
            mask_tile_to_dfb<dfb::in0, dfb::mask, dfb::tmp>(
                dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, 0, 0, /*pop=*/0, /*popm=*/0);

            ckl::reduce<PoolType::MAX, ReduceDim::REDUCE_COL, dfb::tmp, dfb::max_scaler, dfb::max>(
                dfb_tmp_obj, dfb_max_scaler_obj, dfb_max_obj, ckl::ReduceInputBlockShape::single());
        } else {
            ckl::reduce<
                PoolType::MAX,
                ReduceDim::REDUCE_COL,
                dfb::in0,
                dfb::max_scaler,
                dfb::max,
                compute_kernel_lib::ReduceInputPolicy::WaitUpfrontNoPop>(
                dfb_in0_obj, dfb_max_scaler_obj, dfb_max_obj, compute_kernel_lib::ReduceInputBlockShape::col(Ht - 1));

            mask_tile_to_dfb<dfb::in0, dfb::mask, dfb::tmp>(
                dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, Ht - 1, 0, /*pop=*/0, /*popm=*/0);
            compute_kernel_lib::reduce<PoolType::MAX, ReduceDim::REDUCE_COL, dfb::tmp, dfb::max_scaler, dfb::max>(
                dfb_tmp_obj,
                dfb_max_scaler_obj,
                dfb_max_obj,
                compute_kernel_lib::ReduceInputBlockShape::single(),
                compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
                compute_kernel_lib::Accumulate(dfb_max_obj, 1));  // iteration=1, reload from dfb::max
        }
    } else {
        // find min value (max for FP32_SFPU_PRE_EXP softmax); MIN pads with +inf, MAX with -inf
        if (Ht == 1) {
            if constexpr (UseMinShift) {
                mask_posinf_tile_to_dfb<dfb::in0, dfb::mask, dfb::tmp>(
                    dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, 0, 0, /*pop=*/0, /*popm=*/0);
            } else {
                mask_neginf_tile_to_dfb(dfb_in0_obj, dfb_tmp_obj, dfb::tmp, 0, /*pop=*/0);
            }

            ckl::reduce<
                kShiftPool,
                ReduceDim::REDUCE_COL,
                dfb::tmp,
                dfb::max_scaler,
                dfb::max,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                kFp32Mode>(dfb_tmp_obj, dfb_max_scaler_obj, dfb_max_obj, ckl::ReduceInputBlockShape::single());
        } else {
            // Stage a masked copy of the whole reduce axis in dfb::x_minus_max (Ht entries: Ht - 1 plain copies
            // plus the masked last tile, so the staging buffer has to be Ht deep; still free here)
            // and reduce it in ONE call, instead of running a second reduce() over the masked tile and
            // reloading the first one as an accumulator. The reload copies back a tile that the packer
            // wrote with the reduce mask applied, so only the reduce lane is valid there and every
            // other lane comes back as 0; an element-wise MIN fold would take those 0s as real input
            // and clamp every row minimum to 0 whenever the row is all-positive. (The same reload is
            // only accidentally right for MAX on non-negative data and for SUM, whose identity is 0.)
            for (uint32_t i = 0; i < Ht - 1; ++i) {
                copy_tile_to_dfb<dfb::in0, dfb::x_minus_max>(dfb_in0_obj, dfb_x_m_max_obj, i, /*pop=*/0);
            }
            if constexpr (UseMinShift) {
                mask_posinf_tile_to_dfb<dfb::in0, dfb::mask, dfb::x_minus_max>(
                    dfb_in0_obj, dfb_mask_obj, dfb_x_m_max_obj, Ht - 1, 0, /*pop=*/0, /*popm=*/0);
            } else {
                mask_neginf_tile_to_dfb(dfb_in0_obj, dfb_x_m_max_obj, dfb::x_minus_max, Ht - 1, /*pop=*/0);
            }
            ckl::reduce<
                kShiftPool,
                ReduceDim::REDUCE_COL,
                dfb::x_minus_max,
                dfb::max_scaler,
                dfb::max,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                kFp32Mode>(dfb_x_m_max_obj, dfb_max_scaler_obj, dfb_max_obj, ckl::ReduceInputBlockShape::col(Ht));
        }
    }
}

void kernel_main() {
    DataflowBuffer dfb_mask_obj(dfb::mask);
    DataflowBuffer dfb_max_scaler_obj(dfb::max_scaler);
    DataflowBuffer dfb_sum_scaler_obj(dfb::sum_scaler);
    DataflowBuffer dfb_x_m_max_obj(dfb::x_minus_max);
    DataflowBuffer dfb_in0_obj(dfb::in0);
    DataflowBuffer dfb_tmp_obj(dfb::tmp);
    DataflowBuffer dfb_max_obj(dfb::max);
    DataflowBuffer dfb_exps_obj(dfb::exps);
    DataflowBuffer dfb_recipsumexps_obj(dfb::recip_sum_exps);
    DataflowBuffer dfb_out0_obj(dfb::out0);

    constexpr uint32_t onetile = 1;

    compute_kernel_hw_startup(dfb::in0, dfb::max_scaler, dfb::out0);

    // Plain uint32_t (not constexpr) to match legacy get_compile_time_arg_val typing and avoid
    // force-unrolling the per-Ht loops (see moreh_softmax_w_large.cpp for the LTO/addrmod rationale).
    const std::uint32_t N = get_arg(args::N);
    const std::uint32_t Ht = get_arg(args::Ht);

    dfb_mask_obj.wait_front(onetile);
    dfb_max_scaler_obj.wait_front(onetile);
    dfb_sum_scaler_obj.wait_front(onetile);

    for (std::uint32_t n = 0; n < N; ++n) {
        // SOFTMIN shift: use min(x) instead of max(x). A max-based shift is +inf for a row
        // holding +inf, and exp(max(x) - x) then saturates the whole row (inf / inf = NaN, and the
        // +inf lane itself is inf - inf = NaN) -- see #56371. Shifted by min(x) instead, a row that
        // holds +inf still has a finite minimum, so the +inf lanes exponentiate to 0 and the finite
        // lanes keep their relative weights -- that is torch's distribution. (A row whose minimum is
        // itself -inf is the documented divergent case: the whole mass lands on that lane.)
        // The padding lanes of the last tile are masked to +inf: a 0-masked pad (what the MAX path
        // wants) would win the MIN on an all-positive row.
#ifdef SOFTMAX
        find_shift</*UseMinShift=*/false>(
            Ht, dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, dfb_x_m_max_obj, dfb_max_scaler_obj, dfb_max_obj);
#else
        find_shift<kSoftminMinShiftSupported>(
            Ht, dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, dfb_x_m_max_obj, dfb_max_scaler_obj, dfb_max_obj);
#endif

        // compute x - max(x)
#ifdef FP32_SFPU_PRE_EXP
        sfpu_bcast_row_tiles</*Mul=*/false>(
            dfb::in0, dfb::max, dfb::x_minus_max, dfb_in0_obj, dfb_max_obj, dfb_x_m_max_obj, Ht);
#else
        moreh_retarget_packer(dfb::x_minus_max);
        ckl::sub<
            ckl::input(
                dfb::in0,
                ckl::WaitPolicy::Upfront,
                ckl::PopPolicy::AtEnd,
                ckl::InputTileMapping::Block,
                kDataFormatReconfig),
            ckl::input(
                dfb::max, ckl::BroadcastDim::Row, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, kDataFormatReconfig),
            ckl::output(dfb::x_minus_max, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd, kDataFormatReconfig)>(
            ckl::IterationShape::tiles(Ht), dfb_in0_obj, dfb_max_obj, dfb_x_m_max_obj);
#endif

        // compute exp(x - max(x))
        dfb_x_m_max_obj.wait_front(Ht);
#ifdef SOFTMAX
        constexpr bool is_softmax = true;
#else
        constexpr bool is_softmax = false;
#endif
        moreh_retarget_packer(dfb::exps);
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(Ht - 1),
            ckl::CopyTile<
                ckl::input(
                    dfb::x_minus_max,
                    ckl::WaitPolicy::None,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Block,
                    kDataFormatReconfig),
                ckl::Dst::D0>{dfb_x_m_max_obj},
            ckl::Optional<!is_softmax, ckl::Negative<ckl::Dst::D0>>{},
            ckl::Exp<ckl::Approx::Exact, ckl::Dst::D0>{},
            ckl::PackTile<ckl::output(
                dfb::exps, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, kDataFormatReconfig)>{dfb_exps_obj});

        moreh_retarget_packer(dfb::exps);
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::CopyTile<
                ckl::input(
                    dfb::x_minus_max,
                    ckl::WaitPolicy::None,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Block,
                    kDataFormatReconfig,
                    ckl::TileAddressing::Offset),
                ckl::Dst::D0>{dfb_x_m_max_obj, Ht - 1},
            ckl::Optional<!is_softmax, ckl::Negative<ckl::Dst::D0>>{},
            ckl::Exp<ckl::Approx::Exact, ckl::Dst::D0>{},
            ckl::CopyTile<
                ckl::input(dfb::mask, ckl::WaitPolicy::None, ckl::PopPolicy::None, kDataFormatReconfig),
                ckl::Dst::D1>{dfb_mask_obj},
            ckl::Mask<DataFormat::Float16_b, ckl::Dst::D0>{},
            ckl::PackTile<ckl::output(
                dfb::exps, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, kDataFormatReconfig)>{dfb_exps_obj});

#ifdef LOG
        // log(sum) - pop tiles after reduce
        ckl::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_COL,
            dfb::exps,
            dfb::sum_scaler,
            dfb::recip_sum_exps,
            ckl::ReduceInputPolicy::BulkWaitBulkPop>(
            dfb_exps_obj,
            dfb_sum_scaler_obj,
            dfb_recipsumexps_obj,
            ckl::ReduceInputBlockShape::col(Ht),
            ckl::ReduceInputMemoryLayout::contiguous(),
            ckl::NoAccumulation{},
            [](uint32_t dst_idx) {
                log_tile_init();
                log_tile<
                    false /*fast_and_approx*/,
                    DST_ACCUM_MODE,
                    ckl::reduce_output_iterations<ReduceDim::REDUCE_COL>>(
                    dst_idx, ckl::reduce_output_vector_mode<ReduceDim::REDUCE_COL>);
            });
#else
        // 1/sum - keep tiles for subsequent multiplication
        ckl::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_COL,
            dfb::exps,
            dfb::sum_scaler,
            dfb::recip_sum_exps,
            ckl::ReduceInputPolicy::WaitUpfrontNoPop,
            ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            kSoftmaxFp32Mode>(
            dfb_exps_obj,
            dfb_sum_scaler_obj,
            dfb_recipsumexps_obj,
            ckl::ReduceInputBlockShape::col(Ht),
            ckl::ReduceInputMemoryLayout::contiguous(),
            ckl::NoAccumulation{},
            [](uint32_t dst_idx) {
                recip_tile_init();
                recip_tile<
                    DST_ACCUM_MODE ? ReciprocalDestAcc::FP32 : ReciprocalDestAcc::BF16,
                    ReciprocalApproxMode::Default,
                    ckl::reduce_output_iterations<ReduceDim::REDUCE_COL>>(
                    dst_idx, ckl::reduce_output_vector_mode<ReduceDim::REDUCE_COL>);
            });
#endif

        // compute final result
        dfb_x_m_max_obj.wait_front(Ht);
#ifdef LOG
        moreh_retarget_packer(dfb::out0);
        ckl::sub<
            ckl::input(
                dfb::x_minus_max,
                ckl::WaitPolicy::None,
                ckl::PopPolicy::None,
                ckl::InputTileMapping::Block,
                kDataFormatReconfig),
            ckl::input(
                dfb::recip_sum_exps,
                ckl::BroadcastDim::Row,
                ckl::WaitPolicy::Upfront,
                ckl::PopPolicy::AtEnd,
                kDataFormatReconfig),
            ckl::output(dfb::out0, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd, kDataFormatReconfig)>(
            ckl::IterationShape::tiles(Ht), dfb_x_m_max_obj, dfb_recipsumexps_obj, dfb_out0_obj);
#elif defined(FP32_SFPU_POST_EXP)
        sfpu_bcast_row_tiles</*Mul=*/true>(
            dfb::exps, dfb::recip_sum_exps, dfb::out0, dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj, Ht);
#else
        moreh_retarget_packer(dfb::out0);
        ckl::mul<
            ckl::input(
                dfb::exps,
                ckl::WaitPolicy::Upfront,
                ckl::PopPolicy::AtEnd,
                ckl::InputTileMapping::Block,
                kDataFormatReconfig),
            ckl::input(
                dfb::recip_sum_exps,
                ckl::BroadcastDim::Row,
                ckl::WaitPolicy::Upfront,
                ckl::PopPolicy::AtEnd,
                kDataFormatReconfig),
            ckl::output(dfb::out0, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd, kDataFormatReconfig)>(
            ckl::IterationShape::tiles(Ht), dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj);
#endif
#if defined(ARCH_QUASAR) && !defined(LOG)
        // TEN-4746: the wait_front above re-armed dfb::x_minus_max, but only the LOG path's final sub
        // unpacks it again (the softmax path multiplies dfb::exps); Quasar's TDMA guard rejects the
        // wait -> pop pair with no UNPACR in between, so issue the no-op unpack before the pop.
        dummy_unpack(dfb::x_minus_max);
#endif
        dfb_x_m_max_obj.pop_front(Ht);
    }
    // The mask and the two reduce scalers are each a single tile pushed once by the reader and
    // re-read on every iteration, so they are waited once up front. Pop them here to leave the
    // buffers balanced.
    dfb_mask_obj.pop_front(onetile);
    dfb_max_scaler_obj.pop_front(onetile);
    dfb_sum_scaler_obj.pop_front(onetile);
}
