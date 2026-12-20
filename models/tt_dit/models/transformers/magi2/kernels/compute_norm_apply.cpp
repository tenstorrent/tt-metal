// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 RMSNorm apply (eltwise_kernel.norm_apply), the arithmetic of MultiModalityRMSNorm.exact's ttnn ops:
//     out = round((x * rs) * w)
// x bf16 (widened exactly to fp32 in dest), rs (made here from the row sums of squares) and w (the row's modality
// weight) fp32 unpacked to dest exactly, two fp32 SFPU multiplies (mul_binary_tile, as ttnn.multiply on fp32), then
// with OUT_BF16 the fp32 -> bf16 typecast in dest (as ttnn.multiply(..., dtype=bfloat16)'s post-op typecast).
// For row-tiles of one modality the reader sends only the weight row (row 0 of the tile), broadcast over the rows
// here by the exact fp32 unpack-to-dest row broadcast; a per-row-tile flag (CB_FLAG, 1 = mixed rows) selects the
// full-tile copy instead.
// Dest slots (fp32, half sync: 4 tiles): 0 = acc, 1 = operand.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "work_split.hpp"

namespace {
constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_RB = get_compile_time_arg_val(1);
constexpr uint32_t CB_W = get_compile_time_arg_val(2);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);
constexpr bool OUT_BF16 = get_compile_time_arg_val(5) != 0;
constexpr uint32_t CB_FLAG = get_compile_time_arg_val(6);
constexpr uint32_t D_ACC = 0, D_OP = 1;
// CB_RB carries ss (the row sums of squares, broadcast); rs = rsqrt(ss * INV + EPS) is made here once per row-tile
// (MultiModalityRMSNorm.exact's scalar multiply with the +eps activation and precise rsqrt, the SFPU calls of
// compute_qk_norm_rope.cpp) into CB_RS.
constexpr uint32_t INV_BITS = get_compile_time_arg_val(7);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(8);
constexpr uint32_t CB_RS = get_compile_time_arg_val(9);
// SS_PARTS > 1: CB_RB carries that many partial sums per row-tile, summed first in their order
// (((p0 + p1) + p2) + ..., SFPU fp32 adds as compute_rf_parts.cpp).
constexpr uint32_t SS_PARTS = get_compile_time_arg_val(10);

FORCE_INLINE void round_to_bf16() {
    constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    typecast_tile_init<f32, bf16>();
    typecast_tile<f32, bf16>(D_ACC);
}

// The reader's flag word of the current row-tile, read by the unpack thread and passed to math / pack (as
// deepseek_moe_post_combine_reduce_compute.cpp's read_tile_value_uint16).
FORCE_INLINE uint32_t read_flag() {
    uint32_t value = 0;
    UNPACK({
        uint32_t operand_id = get_operand_id(CB_FLAG);
        uint32_t byte_address = get_local_cb_interface(operand_id).fifo_rd_ptr << 4;
        value = reinterpret_cast<volatile uint32_t*>(byte_address)[0];
        mailbox_write(ckernel::ThreadId::MathThreadId, value);
        mailbox_write(ckernel::ThreadId::PackThreadId, value);
    })
    MATH(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return value;
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
    const auto [start_pos, num_pos] = core_work();

    CircularBuffer cbx(CB_X), cbrb(CB_RB), cbw(CB_W), cbo(CB_OUT);
    CircularBuffer cbrs(CB_RS);
    CircularBuffer cbf(CB_FLAG);
    uint32_t mixed = 1;
    uint32_t cur_r = 0xFFFFFFFFu;
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / CT;
        if (r != cur_r) {
            if (cur_r != 0xFFFFFFFFu) {
                cbrs.pop_front(1);
                cbf.pop_front(1);
            }
            cbrb.wait_front(SS_PARTS);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_RB);
            copy_init(CB_RB);
            copy_tile(CB_RB, 0, D_ACC);
            for (uint32_t t = 1; t < SS_PARTS; ++t) {
                copy_init(CB_RB);
                copy_tile(CB_RB, t, D_OP);
                add_binary_tile_init();
                add_binary_tile(D_ACC, D_OP, D_ACC);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(D_ACC, INV_BITS);
            add_unary_tile(D_ACC, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile<RsqrtMode::Default>(D_ACC);
            tile_regs_commit();
            cbrb.pop_front(SS_PARTS);
            tile_regs_wait();
            cbrs.reserve_back(1);
            pack_reconfig_data_format(CB_RS);
            pack_tile(D_ACC, CB_RS);
            pack_reconfig_data_format(CB_OUT);
            cbrs.push_back(1);
            tile_regs_release();
            cbrs.wait_front(1);
            cbf.wait_front(1);
            mixed = read_flag();
            cur_r = r;
        }
        cbx.wait_front(1);
        cbw.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_X);
        copy_init(CB_X);
        copy_tile(CB_X, 0, D_ACC);
        reconfig_data_format_srca(CB_RS);
        copy_init(CB_RS);
        copy_tile(CB_RS, 0, D_OP);
        mul_binary_tile_init();
        mul_binary_tile(D_ACC, D_OP, D_ACC);
        if (mixed) {
            copy_init(CB_W);
            copy_tile(CB_W, 0, D_OP);
        } else {
            unary_bcast_init<BroadcastType::ROW>(CB_W);
            unary_bcast<BroadcastType::ROW>(CB_W, 0, D_OP);
            unary_bcast_uninit<BroadcastType::ROW>(CB_W);
        }
        mul_binary_tile_init();
        mul_binary_tile(D_ACC, D_OP, D_ACC);
        if constexpr (OUT_BF16) {
            round_to_bf16();
        }
        tile_regs_commit();
        cbx.pop_front(1);
        cbw.pop_front(1);
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(D_ACC, CB_OUT);
        cbo.push_back(1);
        tile_regs_release();
    }
    if (cur_r != 0xFFFFFFFFu) {
        cbrs.pop_front(1);
        cbf.pop_front(1);
    }
}
