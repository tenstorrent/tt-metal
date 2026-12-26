// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail, compute: the routing weights of the reader's top_k logits, softmax(top) per row, which equals the
// chain's softmax over all experts renormalized over the top k. One tile:
//   cb_top - cb_shift (fp32 in DST), precise exp                         -> cb_exps (padding columns exp to 0)
//   SUM REDUCE_ROW with the reciprocal on the result                     -> cb_recip
//   cb_exps * recip (column broadcast), typecast fp32 -> bf16           -> cb_scores ([token, k])

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "../../kernels/source_reciprocal.h"

void kernel_main() {
    constexpr uint32_t cb_sum_scaler = get_named_compile_time_arg_val("cb_sum_scaler");
    constexpr uint32_t cb_top = get_named_compile_time_arg_val("cb_top");
    constexpr uint32_t cb_shift = get_named_compile_time_arg_val("cb_shift");
    constexpr uint32_t cb_exps = get_named_compile_time_arg_val("cb_exps");
    constexpr uint32_t cb_recip = get_named_compile_time_arg_val("cb_recip");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");

    DataflowBuffer top(cb_top);
    DataflowBuffer shift(cb_shift);
    DataflowBuffer exps(cb_exps);
    DataflowBuffer recips(cb_recip);
    DataflowBuffer sum_scaler(cb_sum_scaler);
    DataflowBuffer scores(cb_scores);

    compute_kernel_hw_startup(cb_top, cb_shift, cb_exps);
    top.wait_front(1);
    shift.wait_front(1);
    exps.reserve_back(1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_top);
    copy_init(cb_top);
    copy_tile(cb_top, 0, 0);
    reconfig_data_format_srca(cb_top, cb_shift);
    copy_init(cb_shift);
    copy_tile(cb_shift, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    exp_tile_init<false>();
    exp_tile<false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_exps);
    pack_tile(0, cb_exps);
    tile_regs_release();
    exps.push_back(1);
    top.pop_front(1);
    shift.pop_front(1);

    sum_scaler.wait_front(1);
    compute_kernel_lib::reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_ROW,
        cb_exps,
        cb_sum_scaler,
        cb_recip,
        compute_kernel_lib::ReduceInputPolicy::WaitUpfrontNoPop,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT>(
        compute_kernel_lib::ReduceInputBlockShape::row(1),
        compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
        compute_kernel_lib::NoAccumulation{},
        [](uint32_t) {
            qwen38_recip_tile_init();
            qwen38_recip_tile(0);
        });
    sum_scaler.pop_front(1);

    recips.wait_front(1);
    scores.reserve_back(1);
    reconfig_data_format(cb_exps, cb_recip);
    mul_bcast_cols_init(cb_exps, cb_recip);
    tile_regs_acquire();
    mul_tiles_bcast<BroadcastType::COL>(cb_exps, cb_recip, 0, 0, 0);
    typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>();
    typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_scores);
    pack_tile(0, cb_scores);
    tile_regs_release();
    scores.push_back(1);
    recips.pop_front(1);
    exps.pop_front(1);
}
