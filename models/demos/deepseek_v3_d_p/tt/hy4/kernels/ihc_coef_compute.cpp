// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An iHC site's coefficients behind the hidden-axis all-gather as ONE program (tt/hy4/ihc_fused.py coefficients),
// compute: per tile row of the site, from the tp gathered tiles (each chip's partial mixes in columns [0, 2n), its
// partial sum of squares in column 2n) to the tile of g = [pre | post]:
//     S    = ((p_0 + p_1) + p_2) + ..            the hidden-axis sum (tt/hy4/ihc.py all_reduce: ttnn.add, in order)
//     ms   = ss * c1;  ms = ms + norm_eps;  r = rsqrt(ms)     (ihc.py project: ttnn.multiply / add by a scalar, rsqrt)
//     m    = S (*) r                              ttnn.multiply with r a broadcast column
//     g    = sigmoid(m * scale + base) * gain + eps           (ihc.py parametrize: three row constants, one scalar)
// in the tile operations of the op chain it replaces and in its order, so that columns [0, 2n) of the result are the
// chain's in every bit: add_binary_tile<NearestEven>(lhs, rhs), mul_binary_tile(lhs, rhs), rsqrt_tile<Default>,
// sigmoid_tile<RC, accurate>. A scalar or a row constant is a full tile here as it is there (binary_ng fills a tile
// with the scalar, or with the operand's first row): the host wrote them (cb_const: c1, norm_eps, scale, base, gain,
// eps). The broadcast of r over the columns is the software one of the stock multiply's reader on Blackhole: this
// kernel packs r (cb_rsq), the WRITER fills a tile from its column 0 (cb_bc), this kernel multiplies with that.
// The sum of squares is summed in a tile of its own, where the reader put it in column 0 (the chain sums column 2n
// of the same tiles in the same order). Columns past 2n of the result are not the chain's (nobody reads them).
//
// A Float32 DEST holds FOUR tiles: slots 0 .. 2 only. Every buffer is fp32 with unpack to DEST.
// Buffers: cb_parts, cb_ss, cb_const: reader -> unpack; cb_mid: pack -> unpack; cb_rsq: pack -> writer; cb_bc:
// writer -> unpack; cb_out: pack -> writer.
//
// compile-time args: [cb_parts, cb_ss, cb_const, cb_mid, cb_rsq, cb_bc, cb_out, tp]
// runtime args (per core): [first tile row, end tile row]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t K_C1 = 0, K_NORM_EPS = 1, K_SCALE = 2, K_BASE = 3, K_GAIN = 4, K_EPS = 5, K_COUNT = 6;

ALWI void add_into(uint32_t acc, uint32_t rhs) {
    add_binary_tile_init();
    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(acc, rhs, acc);  // (binary_ng's call; fp32: no narrowing)
}
ALWI void mul_into(uint32_t acc, uint32_t rhs) {
    mul_binary_tile_init();
    mul_binary_tile(acc, rhs, acc);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_parts = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ss = get_compile_time_arg_val(1);
    constexpr uint32_t cb_const = get_compile_time_arg_val(2);
    constexpr uint32_t cb_mid = get_compile_time_arg_val(3);
    constexpr uint32_t cb_rsq = get_compile_time_arg_val(4);
    constexpr uint32_t cb_bc = get_compile_time_arg_val(5);
    constexpr uint32_t cb_out = get_compile_time_arg_val(6);
    constexpr uint32_t tp = get_compile_time_arg_val(7);
    static_assert(tp >= 2);

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t r1 = get_arg_val<uint32_t>(1);
    if (r0 >= r1) {
        return;
    }

    compute_kernel_hw_startup(cb_parts, cb_out);
    cb_wait_front(cb_const, K_COUNT);  // pushed once by the reader before its first tile row; popped at the end

    for (uint32_t r = r0; r < r1; ++r) {
        // 1: the hidden-axis sums (the mixes in slot 0, the sum of squares in slot 2), then r = rsqrt(ss c1 + eps)
        cb_wait_front(cb_parts, tp);
        cb_wait_front(cb_ss, tp);
        cb_reserve_back(cb_mid, 1);
        cb_reserve_back(cb_rsq, 1);
        tile_regs_acquire();
        copy_init(cb_parts);
        copy_tile(cb_parts, 0, 0);
        for (uint32_t i = 1; i < tp; ++i) {
            copy_init(cb_parts);
            copy_tile(cb_parts, i, 1);
            add_into(0, 1);
        }
        copy_init(cb_ss);
        copy_tile(cb_ss, 0, 2);
        for (uint32_t i = 1; i < tp; ++i) {
            copy_init(cb_ss);
            copy_tile(cb_ss, i, 1);
            add_into(2, 1);
        }
        copy_init(cb_const);
        copy_tile(cb_const, K_C1, 1);
        mul_into(2, 1);
        copy_init(cb_const);
        copy_tile(cb_const, K_NORM_EPS, 1);
        add_into(2, 1);
        rsqrt_tile_init();
        rsqrt_tile<RsqrtMode::Default>(2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mid);
        pack_tile(2, cb_rsq);
        tile_regs_release();
        cb_push_back(cb_mid, 1);
        cb_push_back(cb_rsq, 1);
        cb_pop_front(cb_parts, tp);
        cb_pop_front(cb_ss, tp);

        // 2 (the writer): r's column 0 over the columns, into cb_bc

        // 3: the normalised mixes and their parametrization
        cb_wait_front(cb_mid, 1);
        cb_wait_front(cb_bc, 1);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        copy_init(cb_mid);
        copy_tile(cb_mid, 0, 0);
        copy_init(cb_bc);
        copy_tile(cb_bc, 0, 1);
        mul_into(0, 1);
        copy_init(cb_const);
        copy_tile(cb_const, K_SCALE, 1);
        mul_into(0, 1);
        copy_init(cb_const);
        copy_tile(cb_const, K_BASE, 1);
        add_into(0, 1);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(0);
        copy_init(cb_const);
        copy_tile(cb_const, K_GAIN, 1);
        mul_into(0, 1);
        copy_init(cb_const);
        copy_tile(cb_const, K_EPS, 1);
        add_into(0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_mid, 1);
        cb_pop_front(cb_bc, 1);
    }
    cb_pop_front(cb_const, K_COUNT);
}
