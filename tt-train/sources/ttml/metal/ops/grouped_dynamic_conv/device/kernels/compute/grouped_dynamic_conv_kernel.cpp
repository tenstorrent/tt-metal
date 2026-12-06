// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DFlash 2's grouped dynamic causal convolution in tile layout. With x[t] the row t of a 32-row tile, blocks of
// `block_size` rows inside the tile, and K offsets:
//   out[t, c] = sum_o k_o[t, c] * x[t - o, c]   (x[t - o] = 0 before t's block)
//   k_o[t, c] = base[o, c] + dynamic[t, o * Gp + c / G]
// Every 32-row tile is computed on its own (blocks never cross a tile), with constant 32x32 tiles
// (grouped_dynamic_conv_layout.hpp): the shift is S_o @ x, the dynamic kernel's spread over channels is
// dynamic_tile @ E_j, and base row o over all rows is A_o @ base.
//
// Modes (compile-time arg 0) and their work units:
//   0 forward       (row tile, channel tile): out tile
//   1 d input       (row tile, channel tile): dx = sum_o S_o^T @ (k_o * g)
//   2 d dynamic     (row tile, group tile):   ddyn_o = sum over the group tile's channel tiles j of (g * S_o x) @ E_j^T
//   3 d base        (channel tile):           dbase = sum over row tiles and o of R_o @ (g * S_o x)
// ELWMUL here accumulates into DST, and DST starts each tile_regs_acquire zeroed by the previous release.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "tt-train/sources/ttml/metal/ops/grouped_dynamic_conv/device/grouped_dynamic_conv_layout.hpp"

constexpr uint32_t cb_const = tt::CBIndex::c_0;
constexpr uint32_t cb_input = tt::CBIndex::c_1;
constexpr uint32_t cb_dynamic = tt::CBIndex::c_2;
constexpr uint32_t cb_base = tt::CBIndex::c_3;
constexpr uint32_t cb_grad = tt::CBIndex::c_4;
constexpr uint32_t cb_kernel = tt::CBIndex::c_5;   // k_o, K tiles
constexpr uint32_t cb_shifted = tt::CBIndex::c_6;  // S_o x, K - 1 tiles
constexpr uint32_t cb_term = tt::CBIndex::c_7;     // k_o * g, K tiles (d input)
constexpr uint32_t cb_product = tt::CBIndex::c_8;  // g * S_o x
constexpr uint32_t cb_acc = tt::CBIndex::c_9;      // fp32 running d base
constexpr uint32_t cb_out = tt::CBIndex::c_16;

constexpr uint32_t mode = get_compile_time_arg_val(0);
constexpr uint32_t row_tiles = get_compile_time_arg_val(1);
constexpr uint32_t channel_tiles = get_compile_time_arg_val(2);
constexpr uint32_t group_tiles = get_compile_time_arg_val(3);
constexpr uint32_t K = get_compile_time_arg_val(4);
constexpr uint32_t group = get_compile_time_arg_val(5);
constexpr uint32_t const_tiles = get_compile_time_arg_val(7);
constexpr ttml::metal::ops::grouped_dynamic_conv::ConstantsLayout L{K, group};

namespace {

// DST tile 0 -> one new tile at the back of `cb`.
FORCE_INLINE void pack_to(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, 1U);
#ifdef ARCH_QUASAR
    pack_init(cb);
#else
    pack_reconfig_data_format(cb);
#endif
    pack_tile(0U, cb);
    cb_push_back(cb, 1U);
    tile_regs_release();
}

// out += a @ b (tile indices ia, ib), transposing b when `transpose_b`.
FORCE_INLINE void matmul_into_dst(uint32_t a, uint32_t ia, uint32_t b, uint32_t ib, uint32_t transpose_b = 0U) {
    reconfig_data_format(a, b);
    matmul_init(a, b, transpose_b);
    matmul_tiles(a, b, ia, ib, 0U);
}

// k_o for channel tile c, o = 0 .. K-1, pushed to cb_kernel. Needs the unit's dynamic (K tiles) and base tiles.
FORCE_INLINE void push_kernels(uint32_t c) {
    for (uint32_t o = 0; o < K; ++o) {
        tile_regs_acquire();
        matmul_into_dst(cb_dynamic, o, cb_const, L.expand(c % group));
        matmul_into_dst(cb_const, L.select_row(o), cb_base, 0U);
        pack_to(cb_kernel);
    }
}

// S_o x for o = 1 .. K-1 from tile `idx` of `src`, pushed to cb_shifted.
FORCE_INLINE void push_shifted(uint32_t src, uint32_t idx) {
    for (uint32_t o = 1; o < K; ++o) {
        tile_regs_acquire();
        matmul_into_dst(cb_const, L.shift_down(o), src, idx);
        pack_to(cb_shifted);
    }
}

// g * S_o x for o = 0 .. K-1 (S_0 x = x), pushed to cb_product. Consumes the unit's input and grad tiles.
FORCE_INLINE void push_products() {
    cb_wait_front(cb_input, 1U);
    cb_wait_front(cb_grad, 1U);
    push_shifted(cb_input, 0U);
    cb_wait_front(cb_shifted, K - 1U);
    for (uint32_t o = 0; o < K; ++o) {
        tile_regs_acquire();
        const uint32_t src = o == 0U ? cb_input : cb_shifted;
        reconfig_data_format(cb_grad, src);
        mul_init(cb_grad, src);
        mul_tiles(cb_grad, src, 0U, o == 0U ? 0U : o - 1U, 0U);
        pack_to(cb_product);
    }
    cb_pop_front(cb_shifted, K - 1U);
    cb_pop_front(cb_input, 1U);
    cb_pop_front(cb_grad, 1U);
}

FORCE_INLINE void forward_unit(uint32_t c) {
    cb_wait_front(cb_input, 1U);
    cb_wait_front(cb_dynamic, K);
    cb_wait_front(cb_base, 1U);
    push_kernels(c);
    push_shifted(cb_input, 0U);
    cb_wait_front(cb_kernel, K);
    cb_wait_front(cb_shifted, K - 1U);
    tile_regs_acquire();
    for (uint32_t o = 0; o < K; ++o) {  // DST += k_o * S_o x
        const uint32_t src = o == 0U ? cb_input : cb_shifted;
        reconfig_data_format(cb_kernel, src);
        mul_init(cb_kernel, src);
        mul_tiles(cb_kernel, src, o, o == 0U ? 0U : o - 1U, 0U);
    }
    pack_to(cb_out);
    cb_pop_front(cb_kernel, K);
    cb_pop_front(cb_shifted, K - 1U);
    cb_pop_front(cb_input, 1U);
    cb_pop_front(cb_dynamic, K);
    cb_pop_front(cb_base, 1U);
}

FORCE_INLINE void grad_input_unit(uint32_t c) {
    cb_wait_front(cb_grad, 1U);
    cb_wait_front(cb_dynamic, K);
    cb_wait_front(cb_base, 1U);
    push_kernels(c);
    cb_wait_front(cb_kernel, K);
    for (uint32_t o = 0; o < K; ++o) {  // k_o * g
        tile_regs_acquire();
        reconfig_data_format(cb_kernel, cb_grad);
        mul_init(cb_kernel, cb_grad);
        mul_tiles(cb_kernel, cb_grad, o, 0U, 0U);
        pack_to(cb_term);
    }
    cb_wait_front(cb_term, K);
    tile_regs_acquire();  // dx = (k_0 * g) + sum_{o >= 1} S_o^T @ (k_o * g)
    reconfig_data_format_srca(cb_term);
    copy_init(cb_term);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    copy_tile(cb_term, 0U, 0U);
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
    for (uint32_t o = 1; o < K; ++o) {
        matmul_into_dst(cb_const, L.shift_up(o), cb_term, o);
    }
    pack_to(cb_out);
    cb_pop_front(cb_term, K);
    cb_pop_front(cb_kernel, K);
    cb_pop_front(cb_grad, 1U);
    cb_pop_front(cb_dynamic, K);
    cb_pop_front(cb_base, 1U);
}

FORCE_INLINE void grad_dynamic_unit(uint32_t gt) {
    const uint32_t c0 = gt * group;
    const uint32_t n = (c0 + group < channel_tiles ? c0 + group : channel_tiles) - c0;
    for (uint32_t j = 0; j < n; ++j) {
        push_products();  // tiles j * K + o
    }
    // Tile-indexed reads (matmul_tiles at j * K + o) do not wrap at the CB's end, so every unit's window must start at
    // the CB's base: fill a partial group tile's window (n < group, the last group tile when the channel tiles are not
    // a multiple of group) up to the CB's group * K tiles. The filler tiles are never read.
    if (n < group) {
        cb_reserve_back(cb_product, (group - n) * K);
        cb_push_back(cb_product, (group - n) * K);
    }
    cb_wait_front(cb_product, group * K);
    for (uint32_t o = 0; o < K; ++o) {  // ddyn_o = sum_j p_{j,o} @ E_j^T
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j) {
            matmul_into_dst(cb_product, j * K + o, cb_const, L.expand(j), /*transpose_b=*/1U);
        }
        pack_to(cb_out);
    }
    cb_pop_front(cb_product, group * K);
}

FORCE_INLINE void grad_base_unit() {
    for (uint32_t r = 0; r < row_tiles; ++r) {
        push_products();
        cb_wait_front(cb_product, K);
        tile_regs_acquire();
        if (r > 0U) {  // the fp32 running sum
            cb_wait_front(cb_acc, 1U);
            reconfig_data_format_srca(cb_acc);
            copy_init(cb_acc);
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(cb_acc, 0U, 0U);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            cb_pop_front(cb_acc, 1U);
        }
        for (uint32_t o = 0; o < K; ++o) {  // row o of the sum += column sums of g * S_o x
            matmul_into_dst(cb_const, L.sum_into_row(o), cb_product, o);
        }
        pack_to(r + 1U < row_tiles ? cb_acc : cb_out);
        cb_pop_front(cb_product, K);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_dynamic, cb_const, cb_out);
    cb_wait_front(cb_const, const_tiles);
    for (uint32_t u = start; u < start + num_units; ++u) {
        if constexpr (mode == 0U) {
            forward_unit(u % channel_tiles);
        } else if constexpr (mode == 1U) {
            grad_input_unit(u % channel_tiles);
        } else if constexpr (mode == 2U) {
            grad_dynamic_unit(u % group_tiles);
        } else {
            grad_base_unit();
        }
    }
}
