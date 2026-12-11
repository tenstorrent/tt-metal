// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN FrameKDAAlpha for this device's 256 channels, from the per-frame means (`alpha_from_mean`):
//
//     delta1 = mean @ down                      [Fm, 128]   mean fp32 (split hi + lo), down bf16
//     delta  = delta1 @ up + dt_bias            [Fm, 256]   delta1 split, up bf16 (this device's columns)
//     la     = max(-softplus(delta) scale, log 1e-12),   alpha = exp(la)
//
// as the composite does it (split operands, sums in fp32 DST; softplus = relu(x) + log1p(exp(-|x|)) on the SFPU).
// The 1e-12 clamp is the one the state gather applies before its log.
//
// Two roles. Senders (core g) take k tiles k0 .. k0 + kg of mean @ down for all 8 tiles of delta1 (rows 0-63, 4
// column tiles) and send them to the column cores (tile o to column core o). Column core j (j = 0..7) first adds the
// senders' partial sums of delta1's tile j and sends the sum to every column core; with all 8 tiles of delta1 it
// computes column tile j of delta, la and alpha (rows = mean rows), and la's split into three bf16 parts (the state
// gather's bridge sums are matmuls on them).
//
// Compile-time args: kg (sender k tiles), senders, grid width (the role from the grid index, see the reader).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/log1p.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

namespace {
// bf16
constexpr uint32_t cb_down = 1;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_up = 4;
constexpr uint32_t cb_hi = 8;
constexpr uint32_t cb_lo = 9;
constexpr uint32_t cb_p1 = 10;
constexpr uint32_t cb_p2 = 11;
constexpr uint32_t cb_p3 = 12;
// fp32 (unpacked to DST)
constexpr uint32_t cb_mean = 0;
constexpr uint32_t cb_bias = 5;
constexpr uint32_t cb_scale = 6;
constexpr uint32_t cb_part = 16;
constexpr uint32_t cb_sum = 17;
constexpr uint32_t cb_la = 18;
constexpr uint32_t cb_alpha = 19;
constexpr uint32_t cb_in_a = 24;
constexpr uint32_t cb_in_b = 25;
constexpr uint32_t COLUMNS = 8;
constexpr float LOG_MIN = -27.631021115928547f;  // log(1e-12)

ALWI void copy_to(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

ALWI void pack_one(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

// DST[dst] += 0 - cb[tile] (exact: the bf16 tile reaches the adder at full precision).
ALWI void subtract(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format(cb_zero, cb);
    sub_init(cb_zero, cb, true);
    sub_tiles(cb_zero, cb, 0, tile, dst);
}

// fp32 tiles 0 .. n of `in` (waited for) -> bf16 hi = bf16(x) into `hi`, lo = bf16(x - hi) into `lo`.
ALWI void split2(uint32_t in, uint32_t n, uint32_t hi, uint32_t lo, uint32_t t0 = 0) {
    for (uint32_t t = t0; t < n; ++t) {
        tile_regs_acquire();
        copy_to(in, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, hi);
        tile_regs_release();
        cb_wait_front(hi, t + 1);
        tile_regs_acquire();
        copy_to(in, t, 0);
        subtract(hi, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, lo);
        tile_regs_release();
    }
    cb_wait_front(lo, n);
}

// DST[d .. d + ct) = sum over k of in0[i0 + k] x in1[i1 + k stride ..] (both split parts), a block matmul.
ALWI void mm(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t ct, uint32_t kt, uint32_t stride, uint32_t d) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_block_init(in0, in1, 0, ct, 1, kt);
    matmul_block_k(in0, in1, i0, 0, d, 0, ct, 1, kt, kt, stride);
}

ALWI void sender(uint32_t kg) {
    {
        DeviceZoneScopedN("ALPHA-S-WAIT");
        cb_wait_front(cb_mean, kg);
    }
    {
        DeviceZoneScopedN("ALPHA-S-SPLIT");
        split2(cb_mean, kg, cb_hi, cb_lo);  // row tile 0 while row tile 1 lands
        cb_wait_front(cb_mean, 2 * kg);
        split2(cb_mean, 2 * kg, cb_hi, cb_lo, kg);
    }
    cb_pop_front(cb_mean, 2 * kg);
    cb_wait_front(cb_down, 4 * kg);
    DeviceZoneScopedN("ALPHA-S-MM");
    for (uint32_t r = 0; r < 2; ++r) {
        tile_regs_acquire();
        mm(cb_hi, cb_down, r * kg, 4, kg, 4, 0);
        mm(cb_lo, cb_down, r * kg, 4, kg, 4, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_part, 4);
        pack_reconfig_data_format(cb_part);
        for (uint32_t c = 0; c < 4; ++c) {
            pack_tile(c, cb_part);
        }
        cb_push_back(cb_part, 4);
        tile_regs_release();
    }
}

ALWI void column(uint32_t senders) {
    // delta1's tile j: the sum of the senders' parts.
    {
        DeviceZoneScopedN("ALPHA-C-WAIT-A");
        cb_wait_front(cb_in_a, senders);
    }
    {
        DeviceZoneScopedN("ALPHA-C-SUM");
        tile_regs_acquire();
        copy_to(cb_in_a, 0, 0);
        for (uint32_t g = 1; g < senders; ++g) {
            copy_to(cb_in_a, g, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, cb_sum);
        tile_regs_release();
        cb_pop_front(cb_in_a, senders);
    }

    // delta1 (8 tiles, [r][k]) split, then delta's column tile j, rows 0-31 and 32-63.
    {
        DeviceZoneScopedN("ALPHA-C-WAIT-B");
        cb_wait_front(cb_in_b, COLUMNS);
    }
    DeviceZoneScopedN("ALPHA-C-FINISH");
    split2(cb_in_b, COLUMNS, cb_hi, cb_lo);
    cb_pop_front(cb_in_b, COLUMNS);
    cb_wait_front(cb_up, 4);
    cb_wait_front(cb_bias, 1);
    cb_wait_front(cb_scale, 1);
    for (uint32_t r = 0; r < 2; ++r) {
        tile_regs_acquire();
        mm(cb_hi, cb_up, r * 4, 1, 4, 1, 0);
        mm(cb_lo, cb_up, r * 4, 1, 4, 1, 0);
        copy_to(cb_bias, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);  // 0: delta
        // softplus(x) = relu(x) + log1p(exp(-|x|))
        copy_dest_values_init();
        copy_dest_values(0, 2);
        abs_tile_init();
        abs_tile(2);
        negative_tile_init();
        negative_tile(2);
        exp_tile_init();
        exp_tile(2);
        log1p_tile_init();
        log1p_tile(2);
        relu_tile_init();
        relu_tile(0);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        copy_to(cb_scale, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        negative_tile_init();
        negative_tile(0);
        fill_tile_init();
        fill_tile(1, LOG_MIN);
        binary_max_tile_init();
        binary_max_tile(0, 1, 0);  // 0: la
        copy_dest_values_init();
        copy_dest_values(0, 1);
        exp_tile_init();
        exp_tile(1);  // 1: alpha
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, cb_la);
        pack_one(1, cb_alpha);
        tile_regs_release();
    }

    // la = p1 + p2 + p3, each bf16 (fp32-exact).
    cb_wait_front(cb_la, 2);
    for (uint32_t r = 0; r < 2; ++r) {
        tile_regs_acquire();
        copy_to(cb_la, r, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, cb_p1);
        tile_regs_release();
        cb_wait_front(cb_p1, r + 1);
        tile_regs_acquire();
        copy_to(cb_la, r, 0);
        subtract(cb_p1, r, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, cb_p2);
        tile_regs_release();
        cb_wait_front(cb_p2, r + 1);
        tile_regs_acquire();
        copy_to(cb_la, r, 0);
        subtract(cb_p1, r, 0);
        subtract(cb_p2, r, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, cb_p3);
        tile_regs_release();
    }
    cb_pop_front(cb_la, 2);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kg = get_compile_time_arg_val(0);
    constexpr uint32_t senders = get_compile_time_arg_val(1);
    constexpr uint32_t grid_x = get_compile_time_arg_val(2);
    // Core i of the grid (row-major) is a sender for i < senders, else a column core.
    const uint32_t role = get_absolute_logical_y() * grid_x + get_absolute_logical_x() < senders ? 0 : 1;

    compute_kernel_hw_startup(cb_zero, cb_zero, cb_hi);
    cb_wait_front(cb_zero, 1);
    if (role == 0) {
        sender(kg);
    } else {
        column(senders);
    }
}
