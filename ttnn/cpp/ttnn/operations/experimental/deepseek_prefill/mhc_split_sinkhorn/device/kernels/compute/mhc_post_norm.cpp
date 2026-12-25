// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

#include "../mhc_post_norm.hpp"
#ifdef TRISC_MATH
#include "mhc_post_norm_sfpu.hpp"
#endif
using namespace mhcn;
using namespace ckernel;

ALWI void sfpu_init() { MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>())); }

// One custom SFPU pass over DEST from tile 0 (the function addresses DEST tiles absolutely).
#define STATS_SFPU(fn)                                                         \
    do {                                                                       \
        sfpu_init();                                                           \
        MATH((_llk_math_eltwise_unary_sfpu_params_(fn, 0, VectorMode::None))); \
    } while (0)
template <int C>
ALWI void norm_apply_col() {
    STATS_SFPU(stats_sfpu::norm_apply<C>);
}
constexpr bool engram = get_named_compile_time_arg_val("engram");
constexpr uint32_t raw_tiles = engram ? 2 : 3;
constexpr uint32_t coef_tiles = engram ? 1 : 2 * cf;

ALWI void build_coefficient_tiles() {
    cb_wait_front(raw, raw_tiles);
    cb_reserve_back(coefficients, coef_tiles);
    tile_regs_acquire();
    reconfig_data_format_srca(raw);
    copy_init(raw);
    copy_tile(raw, 0, 0);
    if constexpr (engram) {
        // Gates have the same four columns as pre, so reuse its row broadcast.
        STATS_SFPU(stats_sfpu::build_pb);
    } else {
        copy_tile(raw, 1, 1);
        STATS_SFPU(stats_sfpu::build_cf);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(coefficients);
    for (uint32_t j = 0; j < coef_tiles; ++j) {
        pack_tile((engram ? 1 : 2) + j, coefficients);
    }
    tile_regs_release();
    cb_push_back(coefficients, coef_tiles);
    cb_reserve_back(pre, 1);
    tile_regs_acquire();
    copy_tile(raw, raw_tiles - 1, 0);
    STATS_SFPU(stats_sfpu::build_pb);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, pre);
    tile_regs_release();
    cb_push_back(pre, 1);
    cb_pop_front(raw, raw_tiles);
}

void mix_and_collapse(uint32_t count) {
    cb_wait_front(coefficients, coef_tiles);
    cb_wait_front(pre, 1);
    cb_reserve_back(squares, count);
    cb_reserve_back(collapsed, count);
    for (uint32_t c = 0; c < count; ++c) {
        cb_wait_front(streams, n * (c + 1));
        cb_wait_front(sublayer, c + 1);
        tile_regs_acquire();
        reconfig_data_format_srca(coefficients);
        copy_init(coefficients);
        for (uint32_t t = 0; t < (engram ? 1 : cf); ++t) {
            copy_tile(coefficients, t, t);
        }
        reconfig_data_format_srca(coefficients, sublayer);
        copy_init(sublayer);
        copy_tile(sublayer, c, cf);  // F (bf16 -> fp32 DEST, exact)
        reconfig_data_format_srca(sublayer, streams);
        copy_init(streams);
        for (uint32_t t = 1; t <= n; ++t) {
            copy_tile(streams, n * c + t - 1, cf + t);
        }
        if constexpr (engram) {
            STATS_SFPU(stats_sfpu::gated_update);
        } else {
            STATS_SFPU(stats_sfpu::mix_half<0>);
            reconfig_data_format_srca(coefficients);
            copy_init(coefficients);
            for (uint32_t t = 0; t < cf; ++t) {
                copy_tile(coefficients, cf + t, t);
            }
            STATS_SFPU(stats_sfpu::mix_half<1>);
        }
        if constexpr (get_named_compile_time_arg_val("bf16_streams")) {
            reconfig_data_format_srca(pre);
        }
        copy_init(pre);
        copy_tile(pre, 0, 0);
        STATS_SFPU(stats_sfpu::collapse);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(updated);
        cb_reserve_back(updated, n);
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile<true>(cf + k, updated, k);
        }
        cb_push_back(updated, n);

        if constexpr (get_named_compile_time_arg_val("bf16_streams")) {
            pack_reconfig_data_format(squares);
        }
        pack_tile<true>(cf + n, squares, c);
        pack_reconfig_data_format(collapsed);
        pack_tile<true>(1, collapsed, c);
        tile_regs_release();
    }
    cb_push_back(squares, count);
    cb_push_back(collapsed, count);
}

// X' never makes a round trip through DRAM for its projection. Accumulate
// the local K slice into tile 0 and both sums of squares into tiles 1 and 2.
void project(uint32_t count) {
    cb_wait_front(updated, n * count);
    cb_wait_front(weight, n * count);
    cb_wait_front(squares, count);
    cb_wait_front(collapsed, count);
    cb_reserve_back(partial, 1);
    pack_reconfig_data_format(partial);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(updated, weight);
    matmul_init(updated, weight);
    for (uint32_t i = 0; i < n * count; ++i) {
        matmul_tiles(updated, weight, i, i, 0);
    }
    reconfig_data_format_srca(squares);
    copy_init(squares);
    copy_tile(squares, 0, 1);
    for (uint32_t c = 1; c < count; ++c) {
        copy_tile(squares, c, 3);
        STATS_SFPU((stats_sfpu::add_tiles<1, 3>));
    }
    reconfig_data_format_srca(collapsed);
    copy_init(collapsed);
    copy_tile(collapsed, 0, 2);
    STATS_SFPU(stats_sfpu::sq_first);
    for (uint32_t c = 1; c < count; ++c) {
        copy_tile(collapsed, c, 3);
        STATS_SFPU(stats_sfpu::sq_acc);
    }
    STATS_SFPU(stats_sfpu::store_partials);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, partial);
    tile_regs_release();
    cb_push_back(partial, 1);
}

void reduce_blocks() {
    constexpr uint32_t blocks = get_compile_time_arg_val(1);
    cb_wait_front(gathered, blocks);
    cb_reserve_back(broadcast, 1);
    cb_reserve_back(mixes, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(gathered);
    copy_init(gathered);
    copy_tile(gathered, 0, 0);
    for (uint32_t b = 1; b < blocks; ++b) {
        copy_tile(gathered, b, 1);
        STATS_SFPU((stats_sfpu::add_tiles<0, 1>));
    }
    STATS_SFPU(stats_sfpu::finalize);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, broadcast);
    pack_tile(0, mixes);
    tile_regs_release();
    cb_push_back(broadcast, 1);
    cb_push_back(mixes, 1);
}

void normalize_block(uint32_t count) {
    pack_reconfig_data_format(normalized);
    cb_wait_front(inverse, 1);
    cb_wait_front(norm_scale, 1);
    cb_wait_front(collapsed, count);
    cb_reserve_back(normalized, count);
    for (uint32_t c0 = 0; c0 < count; c0 += 6) {
        const uint32_t c1 = count < c0 + 6 ? count : c0 + 6;
        tile_regs_acquire();
        reconfig_data_format_srca(inverse);
        copy_init(inverse);
        copy_tile(inverse, 0, 0);
        copy_init(norm_scale);
        copy_tile(norm_scale, 0, 1);
        reconfig_data_format_srca(norm_scale, collapsed);
        copy_init(collapsed);
        for (uint32_t c = c0; c < c1; ++c) {
            copy_tile(collapsed, c, 2 + c - c0);
        }
        for (uint32_t c = c0; c < c1; ++c) {
            switch (c) {
                case 0: norm_apply_col<0>(); break;
                case 1: norm_apply_col<1>(); break;
                case 2: norm_apply_col<2>(); break;
                case 3: norm_apply_col<3>(); break;
                case 4: norm_apply_col<4>(); break;
                case 5: norm_apply_col<5>(); break;
                case 6: norm_apply_col<6>(); break;
                default: norm_apply_col<7>(); break;
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = c0; c < c1; ++c) {
            pack_tile<true>(2 + c - c0, normalized, c);
        }
        tile_regs_release();
    }
    cb_push_back(normalized, count);
    cb_pop_front(collapsed, count);
    cb_pop_front(norm_scale, 1);
    cb_pop_front(inverse, 1);
}

void kernel_main() {
    const uint32_t block = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(raw, coefficients);
    build_coefficient_tiles();
    mix_and_collapse(count);
    project(count);
    if (!block) {
        reduce_blocks();
    }
    normalize_block(count);
}
