// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mamba_lanes.hpp"
#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

namespace cascade_ssm {

inline void copy_from(uint32_t cb, uint32_t index, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, index, dst);
}

inline void output(uint32_t cb, uint32_t count = 1) {
    tile_regs_commit();
    cb_reserve_back(cb, count);
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(i, cb);
    }
    tile_regs_release();
    cb_push_back(cb, count);
}

inline void conv(uint32_t core) {
    cb_wait_front(12, 3);
    cb_wait_front(13, 7);
    tile_regs_acquire();
    reconfig_data_format_srca(13);
    unary_bcast_init<BroadcastType::ROW>(13);
    unary_bcast<BroadcastType::ROW>(13, 4, 0);
    unary_bcast_uninit<BroadcastType::ROW>(13);
    copy_init(12);
    for (uint32_t t = 0; t < 4; ++t) {
        if (t < 3) {
            copy_tile(12, t, 1);
        } else {
            copy_tile(4, 32 + core, 1);
        }
        copy_tile(13, t, 2);
        sfpu_bcast_row_init();
        sfpu_mul_bcast_row(1, 2);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    silu_tile_init();
    silu_tile(0);
    output(14);
    cb_pop_front(12, 3);
}

// One fp32 tile each for dt and exp(-exp(A_log)*dt). Timestep min/max
// initialize weights and are not clamps in Cascade's inference recurrence.
inline void timestep() {
    cb_wait_front(25, 2);
    tile_regs_acquire();
    copy_from(4, 80, 0);
    copy_from(25, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    softplus_tile(0, 0x3f800000, 0x3f800000, 0x41a00000);
    copy_tile(25, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 1);
    exp_tile_init<false>();
    exp_tile<false>(1);
    output(16, 2);
    cb_pop_front(25, 2);
}

inline void reduce_row() {
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
}

inline void step(uint32_t core, uint32_t user) {
    // Each worker owns [32 channels,128 states] from a single head.
    // Tile 0 = x column, tile 1 = gate column, tiles 2..5 = B rows, 6..9 = C rows.
    cb_wait_front(18, 10);
    cb_wait_front(10, 4);
    const uint32_t offset = user * 16 + core / 2;
    const uint32_t dt = read_tile_value(17, 0, offset);
    const uint32_t decay = read_tile_value(17, 1, offset);
    const uint32_t skip = read_tile_value(13, 6, 0) << 16;
    cb_reserve_back(11, 4);
    cb_reserve_back(19, 4);
    pack_reconfig_data_format(11);
    for (uint32_t i = 0; i < 4; ++i) {
        tile_regs_acquire();
        copy_from(10, i, 0);
        copy_from(18, 0, 1);
        unary_bcast_init<BroadcastType::ROW>(18);
        unary_bcast<BroadcastType::ROW>(18, 2 + i, 2);
        unary_bcast<BroadcastType::ROW>(18, 6 + i, 3);
        unary_bcast_uninit<BroadcastType::ROW>(18);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, decay);
        mul_unary_tile(1, dt, VectorMode::C);
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(2, 1);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 3, 3);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 11);
        pack_tile(3, 19);
        tile_regs_release();
    }
    cb_push_back(11, 4);
    cb_push_back(19, 4);
    cb_pop_front(10, 4);
    cb_wait_front(19, 4);
    tile_regs_acquire();
    copy_from(19, 0, 0);
    add_binary_tile_init();
    for (uint32_t i = 1; i < 4; ++i) {
        copy_tile(19, i, 1);
        add_binary_tile(0, 1, 0);
    }
    reduce_row();
    copy_from(18, 0, 1);
    copy_tile(18, 1, 2);
    binop_with_scalar_tile_init();
    mul_unary_tile(1, skip, VectorMode::C);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0, VectorMode::C);
    silu_tile_init();
    silu_tile(2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0, VectorMode::C);
    output(20);
    cb_pop_front(19, 4);
    cb_pop_front(18, 10);
}

inline void group_norm(uint32_t core) {
    const uint32_t base = (core / 16) * 16;
    tile_regs_acquire();
    copy_from(21, base, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    for (uint32_t i = 1; i < 16; ++i) {
        copy_tile(21, base + i, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 1, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    reduce_row();
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3b000000, VectorMode::C);  // 1/512
    add_unary_tile(0, 0x3727c5ac, VectorMode::C);  // 1e-5
    rsqrt_tile_init();
    rsqrt_tile(0, VectorMode::C);
    copy_tile(21, core, 1);
    copy_tile(13, 5, 2);
    sfpu_bcast_col_init();
    sfpu_mul_bcast_col(1, 0);
    sfpu_bcast_row_init();
    sfpu_mul_bcast_row(1, 2);
    tile_regs_commit();
    cb_reserve_back(27, 1);
    tile_regs_wait();
    pack_reconfig_data_format(27);
    pack_tile(1, 27);
    tile_regs_release();
    cb_push_back(27, 1);
}
}  // namespace cascade_ssm

inline void mixer(uint32_t core) {
    cb_wait_front(4, 81);
    if (core < 48) {
        cascade_ssm::conv(core);
    }
    if (core == 48) {
        cascade_ssm::timestep();
    }
    cb_wait_front(17, 2);
    if (core < ssm_workers) {
        cb_wait_front(13, 7);
        for (uint32_t j = core / 32; j < BATCH_SIZE; j += ssm_slices) {
            cascade_ssm::step(core % 32, j);
        }
    }
    cb_pop_front(17, 2);
    cb_pop_front(4, 81);
    cb_wait_front(21, 32);
    if (core < 32) {
        cascade_ssm::group_norm(core);
    }
    cb_pop_front(21, 32);
    if (core < 48 || core < ssm_workers) {
        cb_pop_front(13, 7);
    }
}
