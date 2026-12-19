// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/minmax.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"  // Exp, Log, Recip
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"  // Mask, Negative
#include "ttnn/kernel/compute/moreh_common.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#ifdef FP32_SFPU_PRE_EXP
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/mask.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/binary_max_min.h"
#endif

namespace ckl = compute_kernel_lib;

// MIN is SFPU-only: a Fast fp32 MIN does not exist, so an fp32 reduce input needs
// ReduceFp32Mode::Accurate; bf16 ignores fp32_mode entirely. Deduce it from the compile-time
// formats of the buffers THIS reduce can read (unpack_src_format[] is a constexpr descriptor
// array, so it is usable as a template argument):
//   * dfb::in0 -- the leading tiles (the large kernels' phase 1 reduces them straight out of it);
//   * dfb::tmp -- the masked last tile; the factories declare TMP with intermed_data_format,
//                 which is Float32 whenever fp32_dest_acc_en is enabled, even for a bf16 tensor.
// Deriving the mode from dfb::in0 alone picks Fast for bf16 + fp32 accumulation and trips the
// MIN static_assert in reduce_helpers_compute.inl.
constexpr DataFormat kSoftminInFormat = static_cast<DataFormat>(unpack_src_format[dfb::in0]);
constexpr DataFormat kSoftminScratchFormat = static_cast<DataFormat>(unpack_src_format[dfb::tmp]);
constexpr ReduceFp32Mode kFp32Mode =
    (kSoftminInFormat == DataFormat::Float32 || kSoftminScratchFormat == DataFormat::Float32) ? ReduceFp32Mode::Accurate
                                                                                              : ReduceFp32Mode::Fast;
// The MIN reduce has an SFPU fold only for Int32, Float16_b and Accurate Float32 on WH/BH
// (is_sfpu_reduce_path in reduce_helpers_common.hpp; the FPU has no min pool), and the
// reduce helpers static_assert on any other MIN. Every buffer the min-shift path reduces out of
// has to qualify. A Bfp8_b tensor without fp32 accumulation does not (dfb::in0, and the TMP/staging
// buffers declared with intermed_data_format, are all Bfp8_b there), so SOFTMIN keeps the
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

// Pops one in0 tile and leaves exp(in0 - row 0 of max) in Dest slot 0; slot 1 is scratch.
// Reconfigures SrcA because the FPU sum and multiply of the fast mode leave it set for a TF32 buffer.
template <typename DFBIn0>
ALWI void exp_x_minus_max_to_dst0(DFBIn0& dfb_in0_obj) {
    dfb_in0_obj.wait_front(1);
    reconfig_data_format_srca(dfb::in0);
    copy_init(dfb::in0);
    copy_tile(dfb::in0, 0, 0);
    copy_init(dfb::max);
    copy_tile(dfb::max, 0, 1);
    sfpu_bcast_row_init();
    sfpu_sub_bcast_row(0, 1);
    exp_tile_init();
    exp_tile(0);
    dfb_in0_obj.pop_front(1);
}

// Packs Dest slot 0 into one tile of dfb_out.
template <typename DFB>
ALWI void pack_dst0(DFB& dfb_out_obj, std::uint32_t dfb_out) {
    tile_regs_commit();
    dfb_out_obj.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, dfb_out);
    tile_regs_release();
    dfb_out_obj.push_back(1);
}

// Replaces the two partial maxima queued in dfb::max with their element-wise max. Each is read at index 0 and popped,
// because the second can sit past the end of the two-entry ring and an indexed read does not wrap.
template <typename DFBMax>
ALWI void combine_partial_max(DFBMax& dfb_max_obj) {
    tile_regs_acquire();
    copy_init(dfb::max);
    for (std::uint32_t i = 0; i < 2; ++i) {
        dfb_max_obj.wait_front(1);
        copy_tile(dfb::max, 0, i);
        dfb_max_obj.pop_front(1);
    }
    binary_max_tile_init();
    binary_max_tile(0, 1, 0);
    pack_dst0(dfb_max_obj, dfb::max);
}

// Packs in0 tile itile with its padding lanes at -inf, for the max: zeroes the padding, then adds log(mask), which is
// 0 on data and -inf on padding. Zeroing first keeps inf or NaN in the padding from turning the sum into NaN.
// A 0-padded tile would make the max 0 for a column of logits below about -88, where exp then underflows.
template <typename DFBIn0, typename DFBOut>
ALWI void mask_neginf_tile_to_dfb(
    DFBIn0& dfb_in0_obj, DFBOut& dfb_out_obj, std::uint32_t dfb_out, std::uint32_t itile, std::uint32_t pop) {
    dfb_in0_obj.wait_front(itile + 1);
    tile_regs_acquire();
    copy_init(dfb::in0);
    copy_tile(dfb::in0, itile, 0);
    copy_init(dfb::mask);
    copy_tile(dfb::mask, 0, 1);
    mask_tile_init();
    mask_tile(0, 1);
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
    is_sfpu_reduce_path<PoolType::MIN, ReduceDim::REDUCE_COL, kSoftminInFormat, kFp32Mode>() &&
    is_sfpu_reduce_path<PoolType::MIN, ReduceDim::REDUCE_COL, kSoftminScratchFormat, kFp32Mode>();

// Finds the per-column shift into dfb::max: max(x) for SOFTMAX (and for SOFTMIN when the
// buffers above have no MIN fold), min(x) for SOFTMIN otherwise. kShiftPool is spelled through
// UseMinShift so the branch that is not taken is never instantiated: kernel_main is not a
// template, so a plain if constexpr there would still instantiate the MIN reduce and trip its
// static_assert.
template <
    bool UseMinShift,
    typename DFBIn0,
    typename DFBMask,
    typename DFBTmp,
    typename DFBExps,
    typename DFBAdd,
    typename DFBMax,
    typename DFBMaxScaler>
ALWI void find_shift(
    std::uint32_t Ht,
    DFBIn0& dfb_in0_obj,
    DFBMask& dfb_mask_obj,
    DFBTmp& dfb_tmp_obj,
    DFBExps& dfb_exps_obj,
    DFBAdd& dfb_add_obj,
    DFBMax& dfb_max_obj,
    DFBMaxScaler& dfb_max_scaler_obj) {
    constexpr PoolType kShiftPool = UseMinShift ? PoolType::MIN : PoolType::MAX;
    // FP32_SFPU_PRE_EXP takes the two-reduce MAX path below, which never reloads a packed partial max into a reduce.
    if constexpr (!UseMinShift && !kAccurateFp32) {
        // find max
        if (Ht == 1) {
            mask_tile_to_dfb<dfb::in0, dfb::mask, dfb::tmp>(
                dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, 0, 0, /*pop=*/1, /*popm=*/0);

            ckl::reduce<PoolType::MAX, ReduceDim::REDUCE_COL, dfb::tmp, dfb::max_scaler, dfb::max>(
                dfb_tmp_obj, dfb_max_scaler_obj, dfb_max_obj, ckl::ReduceInputBlockShape::single());
        } else {
            // Phase 1: Reduce Ht-1 tiles
            ckl::reduce<PoolType::MAX, ReduceDim::REDUCE_COL, dfb::in0, dfb::max_scaler, dfb::max>(
                dfb_in0_obj, dfb_max_scaler_obj, dfb_max_obj, ckl::ReduceInputBlockShape::col(Ht - 1));

            mask_tile_to_dfb<dfb::in0, dfb::mask, dfb::tmp>(
                dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, 0, 0, /*pop=*/1, /*popm=*/0);

            // Phase 2: Reduce final masked tile with accumulation
            ckl::reduce<PoolType::MAX, ReduceDim::REDUCE_COL, dfb::tmp, dfb::max_scaler, dfb::max>(
                dfb_tmp_obj,
                dfb_max_scaler_obj,
                dfb_max_obj,
                ckl::ReduceInputBlockShape::single(),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::Accumulate(dfb_max_obj, 1));  // iteration=1, reload from dfb::max
        }
    } else {
        // find min
        if (Ht == 1) {
            if constexpr (UseMinShift) {
                mask_posinf_tile_to_dfb<dfb::in0, dfb::mask, dfb::tmp>(
                    dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, 0, 0, /*pop=*/1, /*popm=*/0);
            } else {
                mask_neginf_tile_to_dfb(dfb_in0_obj, dfb_tmp_obj, dfb::tmp, 0, /*pop=*/1);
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
#ifdef FP32_SFPU_PRE_EXP
            // The partial maxima queue in dfb::max (two entries) rather than dfb::add and dfb::exps, which unpack to
            // Src without FP32_SFPU_POST_EXP and would truncate them to TF32.
            ckl::reduce<
                PoolType::MAX,
                ReduceDim::REDUCE_COL,
                dfb::in0,
                dfb::max_scaler,
                dfb::max,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                kFp32Mode>(dfb_in0_obj, dfb_max_scaler_obj, dfb_max_obj, ckl::ReduceInputBlockShape::col(Ht - 1));
            mask_neginf_tile_to_dfb(dfb_in0_obj, dfb_tmp_obj, dfb::tmp, 0, /*pop=*/1);
            ckl::reduce<
                PoolType::MAX,
                ReduceDim::REDUCE_COL,
                dfb::tmp,
                dfb::max_scaler,
                dfb::max,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                kFp32Mode>(dfb_tmp_obj, dfb_max_scaler_obj, dfb_max_obj, ckl::ReduceInputBlockShape::single());
            combine_partial_max(dfb_max_obj);
#else
            // Phase 1: reduce the leading tiles straight out of dfb::in0 -- a streaming reduce that needs
            // no staging buffer -- and park the partial shift in dfb::add, which is otherwise free until the
            // exp-sum accumulation below.
            ckl::reduce<
                kShiftPool,
                ReduceDim::REDUCE_COL,
                dfb::in0,
                dfb::max_scaler,
                dfb::add,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                kFp32Mode>(dfb_in0_obj, dfb_max_scaler_obj, dfb_add_obj, ckl::ReduceInputBlockShape::col(Ht - 1));

            // Phase 2: mask the last tile's padding lanes (to +inf for MIN, -inf for MAX) into dfb::tmp and reduce
            // that single tile into dfb::exps. A 0-masked pad wins the MIN on every all-positive row, so the mask
            // polarity has to flip with the pool type.
            if constexpr (UseMinShift) {
                mask_posinf_tile_to_dfb<dfb::in0, dfb::mask, dfb::tmp>(
                    dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, 0, 0, /*pop=*/1, /*popm=*/0);
            } else {
                mask_neginf_tile_to_dfb(dfb_in0_obj, dfb_tmp_obj, dfb::tmp, 0, /*pop=*/1);
            }
            ckl::reduce<
                kShiftPool,
                ReduceDim::REDUCE_COL,
                dfb::tmp,
                dfb::max_scaler,
                dfb::exps,
                ckl::ReduceInputPolicy::WaitAndPopPerTile,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                kFp32Mode>(dfb_tmp_obj, dfb_max_scaler_obj, dfb_exps_obj, ckl::ReduceInputBlockShape::single());

            // Combine the two partial shifts into dfb::max, where the rest of the kernel reads the row
            // statistic. Both operands are reduced tiles, and the reduce lane is the same lane in both,
            // so the element-wise MIN is exact there. Neither operand is the destination, so the combine
            // never has to free a slot in a DFB it is still reading.
            moreh_retarget_packer(dfb::max);
            using ShiftFold = std::conditional_t<UseMinShift, ckl::BinaryMin<>, ckl::BinaryMax<>>;
            ckl::binary_sfpu<
                ShiftFold,
                ckl::input(dfb::add, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, moreh_data_format_reconfig),
                ckl::input(dfb::exps, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, moreh_data_format_reconfig),
                ckl::output(
                    dfb::max, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, moreh_data_format_reconfig)>(
                ckl::IterationShape::one_tile(), dfb_add_obj, dfb_exps_obj, dfb_max_obj);
#endif
        }
    }
}

void kernel_main() {
    DataflowBuffer dfb_recipsumexps_obj(dfb::recip_sum_exps);
    DataflowBuffer dfb_max_obj(dfb::max);
    DataflowBuffer dfb_in0_obj(dfb::in0);
    DataflowBuffer dfb_mask_obj(dfb::mask);
    DataflowBuffer dfb_max_scaler_obj(dfb::max_scaler);
    DataflowBuffer dfb_sum_scaler_obj(dfb::sum_scaler);
    DataflowBuffer dfb_tmp_obj(dfb::tmp);
    DataflowBuffer dfb_exps_obj(dfb::exps);
    DataflowBuffer dfb_add_obj(dfb::add);
    DataflowBuffer dfb_out0_obj(dfb::out0);

    compute_kernel_hw_startup(dfb::in0, dfb::max_scaler, dfb::out0);

    constexpr uint32_t onetile = 1;

    // Plain uint32_t (not constexpr) to match legacy get_compile_time_arg_val typing and avoid
    // force-unrolling the per-Ht loops (see moreh_softmax_w_large.cpp for the LTO/addrmod rationale).
    uint32_t N = get_arg(args::N);
    uint32_t Ht = get_arg(args::Ht);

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
            Ht, dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, dfb_exps_obj, dfb_add_obj, dfb_max_obj, dfb_max_scaler_obj);
#else
        find_shift<kSoftminMinShiftSupported>(
            Ht, dfb_in0_obj, dfb_mask_obj, dfb_tmp_obj, dfb_exps_obj, dfb_add_obj, dfb_max_obj, dfb_max_scaler_obj);
#endif

#ifdef FP32_SFPU_PRE_EXP
        dfb_max_obj.wait_front(onetile);
        for (std::uint32_t h = 0; h < Ht; h += onetile) {
            tile_regs_acquire();
            exp_x_minus_max_to_dst0(dfb_in0_obj);
            if (h == Ht - 1) {
                copy_init(dfb::mask);
                copy_tile(dfb::mask, 0, 1);
                mask_tile_init();
                mask_tile(0, 1);
            }
#ifdef FP32_SFPU_POST_EXP
            if (h > 0) {
                dfb_add_obj.wait_front(onetile);
                copy_init(dfb::add);
                copy_tile(dfb::add, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                dfb_add_obj.pop_front(onetile);
            }
            pack_dst0(dfb_add_obj, dfb::add);
#else
            pack_dst0(dfb_exps_obj, dfb::exps);
            if (h == 0) {
                copy_tile_to_dfb<dfb::exps, dfb::add>(dfb_exps_obj, dfb_add_obj);
            } else {
                add_tiles_to_dfb<dfb::add, dfb::exps, dfb::add>(dfb_add_obj, dfb_exps_obj, dfb_add_obj);
            }
#endif
        }
#else
        for (std::uint32_t h = 0; h < Ht; h += onetile) {
            // compute exp(x - max(x))
            sub_tiles_bcast_rows_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
            if (h == Ht - 1) {
#ifdef SOFTMAX
                exp_tile_and_mask_tile_to_dfb<dfb::tmp, dfb::mask, dfb::exps>(
                    dfb_tmp_obj,
                    dfb_mask_obj,
                    dfb_exps_obj,
                    /*itile=*/0,
                    /*mtile=*/0,
                    /*pop=*/1,
                    /*popm=*/0);
#else
                rexp_tile_and_mask_tile_to_dfb<dfb::tmp, dfb::mask, dfb::exps>(
                    dfb_tmp_obj,
                    dfb_mask_obj,
                    dfb_exps_obj,
                    /*itile=*/0,
                    /*mtile=*/0,
                    /*pop=*/1,
                    /*popm=*/0);
#endif
            } else {
#ifdef SOFTMAX
                exp_tile_to_dfb<dfb::tmp, dfb::exps>(dfb_tmp_obj, dfb_exps_obj);
#else
                rexp_tile_to_dfb<dfb::tmp, dfb::exps>(dfb_tmp_obj, dfb_exps_obj);
#endif
            }

            if (h == 0) {
                copy_tile_to_dfb<dfb::exps, dfb::add>(dfb_exps_obj, dfb_add_obj);
            } else {
                add_tiles_to_dfb<dfb::add, dfb::exps, dfb::add>(dfb_add_obj, dfb_exps_obj, dfb_add_obj);
            }
        }
#endif

#ifdef LOG
        // compute log(sum) - pop tile after reduce
        ckl::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_COL,
            dfb::add,
            dfb::sum_scaler,
            dfb::recip_sum_exps,
            ckl::ReduceInputPolicy::BulkWaitBulkPop>(
            dfb_add_obj,
            dfb_sum_scaler_obj,
            dfb_recipsumexps_obj,
            ckl::ReduceInputBlockShape::single(),
            ckl::ReduceInputMemoryLayout::contiguous(),
            ckl::NoAccumulation{},
            [](uint32_t dst_idx) {
                log_tile_init();
                log_tile(dst_idx);
            });
#else
        // compute 1/sum(exp(x)) - pop tile after reduce
        ckl::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_COL,
            dfb::add,
            dfb::sum_scaler,
            dfb::recip_sum_exps,
            ckl::ReduceInputPolicy::BulkWaitBulkPop,
            ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            kSoftmaxFp32Mode>(
            dfb_add_obj,
            dfb_sum_scaler_obj,
            dfb_recipsumexps_obj,
            ckl::ReduceInputBlockShape::single(),
            ckl::ReduceInputMemoryLayout::contiguous(),
            ckl::NoAccumulation{},
            [](uint32_t dst_idx) {
                recip_tile_init();
                recip_tile(dst_idx);
            });
#endif

        // step 3, compute final result
#ifdef FP32_SFPU_PRE_EXP
        dfb_recipsumexps_obj.wait_front(onetile);
        for (std::uint32_t h = 0; h < Ht; h += onetile) {
            tile_regs_acquire();
            exp_x_minus_max_to_dst0(dfb_in0_obj);
#ifdef FP32_SFPU_POST_EXP
            copy_init(dfb::recip_sum_exps);
            copy_tile(dfb::recip_sum_exps, 0, 1);
            sfpu_bcast_row_init();
            sfpu_mul_bcast_row(0, 1);
            pack_dst0(dfb_out0_obj, dfb::out0);
#else
            pack_dst0(dfb_exps_obj, dfb::exps);
            mul_tiles_bcast_rows_to_dfb<dfb::exps, dfb::recip_sum_exps, dfb::out0>(
                dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#endif
        }
#else
        for (std::uint32_t h = 0; h < Ht; h += onetile) {
#ifdef LOG
#ifdef SOFTMAX
            // x - max - log(sum)
            sub_tiles_bcast_rows_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);

            sub_tiles_bcast_rows_to_dfb<dfb::tmp, dfb::recip_sum_exps, dfb::out0>(
                dfb_tmp_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#else
            // logsoftmin not implemented
#endif
#else
#ifdef SOFTMAX
            // exp(x - max) / sum
            sub_tiles_bcast_rows_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);

            exp_tile_to_dfb<dfb::tmp, dfb::exps>(dfb_tmp_obj, dfb_exps_obj);

            mul_tiles_bcast_rows_to_dfb<dfb::exps, dfb::recip_sum_exps, dfb::out0>(
                dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#else
            // rexp(x - max) / sum
            sub_tiles_bcast_rows_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);

            rexp_tile_to_dfb<dfb::tmp, dfb::exps>(dfb_tmp_obj, dfb_exps_obj);

            mul_tiles_bcast_rows_to_dfb<dfb::exps, dfb::recip_sum_exps, dfb::out0>(
                dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#endif
#endif
        }
#endif

        dfb_recipsumexps_obj.pop_front(onetile);
        dfb_max_obj.pop_front(onetile);
    }
    // The mask and the reduce scalers are each a single tile pushed once by the reader and re-read on
    // every iteration, so they are waited once up front. Pop them here to leave the buffers balanced:
    // on Quasar the reader's DataflowBuffers wait for these pops when they go out of scope.
    dfb_mask_obj.pop_front(onetile);
    dfb_max_scaler_obj.pop_front(onetile);
    dfb_sum_scaler_obj.pop_front(onetile);
}
