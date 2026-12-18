// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/experimental/2_0/bcast.h"
#include "api/compute/experimental/2_0/reconfig_data_format.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int N>
inline void controller_dot() {
    // DST0 and DST1 contain the six 16x16 faces of one state. Each pair
    // of slots in DST2 supplies a query segment for all 16 rows.
#pragma GCC unroll 8
    for (int i = 0; i < N; ++i) {
        sfpi::vFloat xx = 0.0f;
        sfpi::vFloat xy = 0.0f;
#pragma GCC unroll 6
        for (int j = 0; j < 6; ++j) {
            sfpi::vFloat x = sfpi::dst_reg[8 * j];
            sfpi::vFloat q = sfpi::dst_reg[64 + 2 * j - (i & ~1)];
            xx = x * x + xx;
            xy = x * q + xy;
        }
        sfpi::dst_reg[0] = xx;
        sfpi::dst_reg[8] = xy;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
namespace ckernel {
inline void controller_dot_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, controller_dot, (8), 0, VectorMode::RC_custom));
}
}  // namespace ckernel

namespace ink::stripe {
#if defined(TRISC_PACK) && defined(__riscv_vector)
// Match the vector path's horizontal reductions, including their order.
static __attribute__((noinline)) void dot_sums(uint32_t addr, uint32_t output, unsigned count, unsigned first) {
    unsigned z = 0;
    asm volatile("" : "+r"(z));
    const auto zero = __riscv_vreinterpret_v_u32m1_f32m1(__riscv_vmv_v_x_u32m1(z, 1));
    for (unsigned b = 0; b < count; ++b) {
        const auto src = reinterpret_cast<const float*>(addr) + b * 1024;
        auto dst = reinterpret_cast<float*>(output) + first + b;
#pragma GCC unroll 1
        for (unsigned r = 0; r < 16; r += 2) {
            auto xx = __riscv_vfredusum_vs_f32m4_f32m1(rv::read(src + r * 16), zero, 16);
            auto xy = __riscv_vfredusum_vs_f32m4_f32m1(rv::read(src + r * 16 + 256), zero, 16);
            auto aa = __riscv_vfredusum_vs_f32m4_f32m1(rv::read(src + r * 16 + 16), zero, 16);
            auto aq = __riscv_vfredusum_vs_f32m4_f32m1(rv::read(src + r * 16 + 272), zero, 16);
            asm volatile("" : "+vr"(xx), "+vr"(xy), "+vr"(aa), "+vr"(aq));
            __riscv_vse32_v_f32m1(dst + r * 16, xx, 1);
            __riscv_vse32_v_f32m1(dst + r * 16 + 8, xy, 1);
            __riscv_vse32_v_f32m1(dst + r * 16 + 16, aa, 1);
            __riscv_vse32_v_f32m1(dst + r * 16 + 24, aq, 1);
        }
    }
}
#endif

static __attribute__((noinline)) void tiled_products(unsigned blocks, bool controlled) {
    using namespace ckernel;
    using Operand = ckernel::experimental::LLKOperand<DataFormat::Float32, DEFAULT_TENSOR_SHAPE>;
    DataflowBuffer up(11);
    const auto base = get_local_cb_interface(6).fifo_rd_ptr - 1;
    pack_reconfig_data_format(11);
    ckernel::experimental::reconfig_data_format_srca(Operand(base));
    ckernel::experimental::unary_bcast_init<BroadcastType::NONE>(Operand(base));
    binop_with_scalar_tile_init();
    for (unsigned z = 0; z < (controlled ? 2u : 1u); ++z) {
        unsigned count = z ? 2 : blocks;
        unsigned first = z ? 5 : 0;
        up.reserve_back(6);
        for (unsigned b = 0; b < count; ++b) {
            tile_regs_acquire();
            auto state = base + (first + b) * (plane::page / 16);
            ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(Operand(state), 0);
            // Only the first two faces of the second tile are live. Any
            // following bytes remain in the same reserved CB6 bank.
            ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(Operand(state + 256), 1);
            const Operand q(base + plane::query(z, 0, 0) / 16);
            ckernel::experimental::unary_bcast_tile<BroadcastType::NONE>(q, 2);
            controller_dot_tile();
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 11);
            tile_regs_release();
        }
        // Retire the entire up-projection bank, reading just count tiles.
        up.push_back(6);
        up.wait_front(6);
        auto result = up.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        dot_sums(result, DataflowBuffer(8).get_write_ptr() << 4, count, first);
#endif
        up.pop_front(6);
    }
    reconfig_data_format_srca(6);
}
}  // namespace ink::stripe
