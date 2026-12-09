// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"  // Exp, Log, Recip
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"  // Negative
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/minmax.hpp"
#include "ttnn/kernel/compute/moreh_common.hpp"
#ifdef ACCURATE_FP32
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#endif
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

namespace ckl = compute_kernel_lib;

#if defined(ACCURATE_FP32) && (!defined(SOFTMAX) || defined(LOG))
#error "ACCURATE_FP32 covers softmax only"
#endif

#ifdef ACCURATE_FP32
// ACCURATE_FP32: in0 and max unpack straight to Dest, and the max and the subtract run on the SFPU, since the FPU reads
// FP32 through TF32 source registers. ACCURATE_FP32_SUM also moves the running sum and the multiply there; without it
// exps, the running sum and 1/sum unpack to Src for the FPU. Leaves exp(x - max) in Dest slot 0.
ALWI void exp_x_minus_max_to_dst0() {
    copy_init(dfb::in0);
    copy_tile(dfb::in0, 0, 0);
    copy_init(dfb::max);
    copy_tile(dfb::max, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    exp_tile_init();
    exp_tile(0);
}

// Packs Dest slot 0 into one tile of dfb_out.
template <typename DFB>
ALWI void pack_dst0(DFB& dfb_out_obj, uint32_t dfb_out) {
    tile_regs_commit();
    dfb_out_obj.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, dfb_out);
    tile_regs_release();
    dfb_out_obj.push_back(1);
}
#endif

#if defined(FP32_DEST_ACC_EN)
constexpr auto kDataFormatReconfig = ckl::DataFormatReconfig::Enabled;
#else
constexpr auto kDataFormatReconfig = ckl::DataFormatReconfig::Disabled;
#endif

void kernel_main() {
    DataflowBuffer dfb_recipsumexps_obj(dfb::recip_sum_exps);
    DataflowBuffer dfb_max_obj(dfb::max);
    DataflowBuffer dfb_in0_obj(dfb::in0);
    DataflowBuffer dfb_tmp_obj(dfb::tmp);
    DataflowBuffer dfb_exps_obj(dfb::exps);
    DataflowBuffer dfb_add_obj(dfb::add);
    DataflowBuffer dfb_out0_obj(dfb::out0);

    constexpr uint32_t onetile = 1;

    // Plain uint32_t (not constexpr) to match legacy get_compile_time_arg_val typing and avoid
    // force-unrolling the per-dim_size loops (see moreh_softmax_w_large.cpp for the LTO/addrmod rationale).
    const std::uint32_t N = get_arg(args::N);
    const std::uint32_t dim_size = get_arg(args::dim_size);

    compute_kernel_hw_startup(dfb::in0, dfb::exps, dfb::out0);

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t i = 0; i < dim_size; ++i) {
            if (i == 0) {
                copy_tile_to_dfb<dfb::in0, dfb::max>(dfb_in0_obj, dfb_max_obj);
            } else {
                // SOFTMIN runs the same running reduce with the other extreme: min(x) keeps
                // the shift finite for rows holding +inf, where a max-based shift is +inf and
                // exp(max(x) - x) saturates the row (see #56371).
                moreh_retarget_packer(dfb::max);
                ckl::binary_sfpu<
#ifdef SOFTMAX
                    ckl::BinaryMax<>,
#else
                    ckl::BinaryMin<>,
#endif
                    ckl::input(dfb::in0, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, kDataFormatReconfig),
                    ckl::input(dfb::max, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, kDataFormatReconfig),
                    ckl::output(dfb::max, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, kDataFormatReconfig)>(
                    ckl::IterationShape::tiles(onetile), dfb_in0_obj, dfb_max_obj, dfb_max_obj);
            }
        }

        // compute exp(x - max(x))
#ifdef ACCURATE_FP32
        dfb_max_obj.wait_front(onetile);
        for (uint32_t i = 0; i < dim_size; ++i) {
            dfb_in0_obj.wait_front(onetile);
            tile_regs_acquire();
            exp_x_minus_max_to_dst0();
#ifdef ACCURATE_FP32_SUM
            if (i > 0) {
                dfb_add_obj.wait_front(onetile);
                copy_init(dfb::add);
                copy_tile(dfb::add, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                dfb_add_obj.pop_front(onetile);
            }
            dfb_in0_obj.pop_front(onetile);
            pack_dst0(dfb_add_obj, dfb::add);
#else
            dfb_in0_obj.pop_front(onetile);
            pack_dst0(dfb_exps_obj, dfb::exps);
            if (i == 0) {
                copy_tile_to_dfb<dfb::exps, dfb::add>(dfb_exps_obj, dfb_add_obj);
            } else {
                add_tiles_to_dfb<dfb::add, dfb::exps, dfb::add>(dfb_add_obj, dfb_exps_obj, dfb_add_obj);
            }
#endif
        }
#else
        for (uint32_t i = 0; i < dim_size; ++i) {
#ifdef SOFTMAX
            sub_tiles_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);

            exp_tile_to_dfb<dfb::tmp, dfb::exps>(dfb_tmp_obj, dfb_exps_obj);
#else
            sub_tiles_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);

            rexp_tile_to_dfb<dfb::tmp, dfb::exps>(dfb_tmp_obj, dfb_exps_obj);
#endif

            if (i == 0) {
                copy_tile_to_dfb<dfb::exps, dfb::add>(dfb_exps_obj, dfb_add_obj);
            } else {
                add_tiles_to_dfb<dfb::add, dfb::exps, dfb::add>(dfb_add_obj, dfb_exps_obj, dfb_add_obj);
            }
        }
#endif

#ifdef LOG
        // compute log(sum)
        log_tile_to_dfb<dfb::add, dfb::recip_sum_exps>(dfb_add_obj, dfb_recipsumexps_obj);
#else
        // compute 1/sum(exp(x))
        recip_tile_to_dfb<dfb::add, dfb::recip_sum_exps>(dfb_add_obj, dfb_recipsumexps_obj);
#endif

        // step 3, compute final result
        dfb_recipsumexps_obj.wait_front(onetile);
#ifdef ACCURATE_FP32
        // exp(x - max) * (1/sum)
        for (uint32_t i = 0; i < dim_size; ++i) {
            dfb_in0_obj.wait_front(onetile);
            tile_regs_acquire();
            exp_x_minus_max_to_dst0();
#ifdef ACCURATE_FP32_SUM
            copy_init(dfb::recip_sum_exps);
            copy_tile(dfb::recip_sum_exps, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            dfb_in0_obj.pop_front(onetile);
            pack_dst0(dfb_out0_obj, dfb::out0);
#else
            dfb_in0_obj.pop_front(onetile);
            pack_dst0(dfb_exps_obj, dfb::exps);
            mul_tiles_to_dfb<dfb::exps, dfb::recip_sum_exps, dfb::out0>(
                dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#endif
        }
#else
        for (uint32_t i = 0; i < dim_size; ++i) {
#ifdef LOG
#ifdef SOFTMAX
            // x - max - log(sum)
            sub_tiles_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);

            sub_tiles_to_dfb<dfb::tmp, dfb::recip_sum_exps, dfb::out0>(
                dfb_tmp_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#else
            // -x + max - log(sum)
            sub_tiles_to_dfb<dfb::max, dfb::in0, dfb::tmp>(
                dfb_max_obj, dfb_in0_obj, dfb_tmp_obj, 0, 0, /*pop0=*/0, /*pop1=*/1);

            sub_tiles_to_dfb<dfb::tmp, dfb::recip_sum_exps, dfb::out0>(
                dfb_tmp_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#endif
#else
#ifdef SOFTMAX
            // exp(x - max) / sum
            sub_tiles_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);

            exp_tile_to_dfb<dfb::tmp, dfb::exps>(dfb_tmp_obj, dfb_exps_obj);

            mul_tiles_to_dfb<dfb::exps, dfb::recip_sum_exps, dfb::out0>(
                dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#else
            // rexp(x - max) / sum
            sub_tiles_to_dfb<dfb::in0, dfb::max, dfb::tmp>(
                dfb_in0_obj, dfb_max_obj, dfb_tmp_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);

            rexp_tile_to_dfb<dfb::tmp, dfb::exps>(dfb_tmp_obj, dfb_exps_obj);

            mul_tiles_to_dfb<dfb::exps, dfb::recip_sum_exps, dfb::out0>(
                dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj, 0, 0, /*pop0=*/1, /*pop1=*/0);
#endif
#endif
        }
#endif

        dfb_recipsumexps_obj.pop_front(onetile);
        dfb_max_obj.pop_front(onetile);
    }
}
