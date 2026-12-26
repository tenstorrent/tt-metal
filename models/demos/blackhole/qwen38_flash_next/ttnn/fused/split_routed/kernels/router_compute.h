// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Router phase, compute side (see router_phase.h for the roles):
//   mm         helper: one row tile of the hidden (k_tiles bf16 tiles, row 0 valid) times one column of W (k_tiles
//              bf16 tiles), fp32 accumulation in dest -> one fp32 partial tile.
//   scan_sums  scan core: its 2 columns' tiles (K quarter q's partials in row 4q, unpacked straight into the 32-bit
//              dest) summed in K order (((q0 + q1) + q2) + q3) by one SFPU pass each (router_k_sum.h) -> fp32 logits;
//              its set-up runs before the partials land.
//   softmax    leader: weights = softmax over the 10 selected logits, one tile: cb_top - cb_shift in fp32 dest,
//              precise exp, row sum with the reciprocal on the result, times the reciprocal -> fp32 cb_wts.
// The compute kernel's config must unpack cb_part, cb_top and cb_shift to the 32-bit dest (fp32 dest accumulation on).

#pragma once

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "models/demos/blackhole/qwen38_flash_next/ttnn/fused/kernels/source_reciprocal.h"
#include "router_k_sum.h"

namespace router_compute {

template <uint32_t c_x, uint32_t c_w, uint32_t c_p, uint32_t k_tiles>
inline void mm() {
    DataflowBuffer x(c_x);
    DataflowBuffer w(c_w);
    DataflowBuffer p(c_p);
    compute_kernel_hw_startup<SrcOrder::Reverse>(c_x, c_w, c_p);
    matmul_block_init(c_x, c_w, 0, 1, 1, 1);
    x.wait_front(k_tiles);
    w.wait_front(k_tiles);
    tile_regs_acquire();
    for (uint32_t k = 0; k < k_tiles; ++k) {
        matmul_block(c_x, c_w, k, k, 0, 0, 1, 1, 1);
    }
    tile_regs_commit();
    p.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(c_p);
    pack_tile(0, c_p);
    tile_regs_release();
    p.push_back(1);
    x.pop_front(k_tiles);
    w.pop_front(k_tiles);
}

template <uint32_t c_part, uint32_t c_log, uint32_t columns>
inline void scan_sums() {
    static_assert(columns <= 4, "the columns' tiles fit the 32-bit dest at once");
    DataflowBuffer part(c_part);
    DataflowBuffer logits(c_log);
    // set-up before the partials land
    compute_kernel_hw_startup(c_part, c_part, c_log);
    reconfig_data_format_srca(c_part);
    pack_reconfig_data_format(c_log);
    router_k_sum_init();
    copy_init(c_part);
    part.wait_front(columns);
    logits.reserve_back(columns);
    tile_regs_acquire();
    for (uint32_t col = 0; col < columns; ++col) {
        copy_tile(c_part, col, col);
    }
    for (uint32_t col = 0; col < columns; ++col) {
        router_k_sum_tile(col);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t col = 0; col < columns; ++col) {
        pack_tile(col, c_log);
    }
    tile_regs_release();
    logits.push_back(columns);
    part.pop_front(columns);
}

// scan core, `rows` rows: each row's 2 column tiles summed as scan_sums does, 2 tiles per dest pass
template <uint32_t c_part, uint32_t c_log, uint32_t columns>
inline void scan_sums_rows(uint32_t rows) {
    static_assert(columns <= 4, "one row's column tiles fit the 32-bit dest at once");
    DataflowBuffer part(c_part);
    DataflowBuffer logits(c_log);
    compute_kernel_hw_startup(c_part, c_part, c_log);
    reconfig_data_format_srca(c_part);
    pack_reconfig_data_format(c_log);
    router_k_sum_init();
    copy_init(c_part);
    part.wait_front(columns * rows);
    logits.reserve_back(columns * rows);
    for (uint32_t r = 0; r < rows; ++r) {
        tile_regs_acquire();
        for (uint32_t col = 0; col < columns; ++col) {
            copy_tile(c_part, columns * r + col, col);
        }
        for (uint32_t col = 0; col < columns; ++col) {
            router_k_sum_tile(col);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t col = 0; col < columns; ++col) {
            pack_tile(col, c_log);  // sequential: row r's tiles follow row r - 1's
        }
        tile_regs_release();
    }
    logits.push_back(columns * rows);
    part.pop_front(columns * rows);
}

template <uint32_t c_top, uint32_t c_shift, uint32_t c_exps, uint32_t c_scaler, uint32_t c_recip, uint32_t c_wts>
inline void softmax() {
    DataflowBuffer top(c_top);
    DataflowBuffer shift(c_shift);
    DataflowBuffer exps(c_exps);
    DataflowBuffer recips(c_recip);
    DataflowBuffer scaler(c_scaler);
    DataflowBuffer wts(c_wts);

    compute_kernel_hw_startup(c_top, c_shift, c_exps);
    top.wait_front(1);
    shift.wait_front(1);
    exps.reserve_back(1);
    tile_regs_acquire();
    reconfig_data_format_srca(c_top);
    copy_init(c_top);
    copy_tile(c_top, 0, 0);
    reconfig_data_format_srca(c_top, c_shift);
    copy_init(c_shift);
    copy_tile(c_shift, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    exp_tile_init<false>();
    exp_tile<false>(0, VectorMode::R);  // faces 0 and 1: row 0 is all that is read
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(c_exps);
    pack_tile(0, c_exps);
    tile_regs_release();
    exps.push_back(1);
    top.pop_front(1);
    shift.pop_front(1);

    scaler.wait_front(1);
    compute_kernel_lib::reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_ROW,
        c_exps,
        c_scaler,
        c_recip,
        compute_kernel_lib::ReduceInputPolicy::WaitUpfrontNoPop,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT>(
        compute_kernel_lib::ReduceInputBlockShape::row(1),
        compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
        compute_kernel_lib::NoAccumulation{},
        [](uint32_t) {
            qwen38_recip_tile_init();
            qwen38_recip_tile(0);
        });
    scaler.pop_front(1);

    recips.wait_front(1);
    wts.reserve_back(1);
    reconfig_data_format(c_exps, c_recip);
    mul_bcast_cols_init(c_exps, c_recip);
    tile_regs_acquire();
    mul_tiles_bcast<BroadcastType::COL>(c_exps, c_recip, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(c_wts);
    pack_tile(0, c_wts);
    tile_regs_release();
    wts.push_back(1);
    recips.pop_front(1);
    exps.pop_front(1);
}

}  // namespace router_compute
