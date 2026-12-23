// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Reduces (l1, s1, m1) and (l2, s2, m2) to
//   m = max(m1, m2), p1 = exp((m1 - m) * scale), p2 = exp((m2 - m) * scale), s = s1 * p1 + s2 * p2,
//   l = l1 * p1 + l2 * p2
// The root (HAS_ROUND2) reduces the result with a second (l1, s1, m1) and divides the final l by s.

#include <cstdint>

#define EXP_APPROX_MODE false

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "experimental/llk_sfpu/ckernel_sfpu_sdpa.h"
#endif

constexpr uint32_t num_l_tiles = get_arg(args::num_l_tiles);
constexpr uint32_t scale_fp32 = get_arg(args::scale_fp32);

// out = in
template <bool pop_in>
void move_block(DataflowBuffer& in, DataflowBuffer& out, uint32_t num_tiles) {
    copy_init(in.get_id());
    in.wait_front(num_tiles);
    out.reserve_back(num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        copy_tile(in.get_id(), i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out.get_id());
        tile_regs_release();
        out.push_back(1);
    }
    if constexpr (pop_in) {
        in.pop_front(num_tiles);
    }
}

// out = max(in0, in1), one tile
void max_tile(DataflowBuffer& in0, DataflowBuffer& in1, DataflowBuffer& out) {
    copy_init(in0.get_id());
    binary_max_tile_init();
    in0.wait_front(1);
    in1.wait_front(1);
    out.reserve_back(1);
    tile_regs_acquire();
    copy_tile(in0.get_id(), 0, 0);
    copy_tile(in1.get_id(), 0, 1);
    binary_max_tile(0, 1, 0, VectorMode::R);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out.get_id());
    tile_regs_release();
    out.push_back(1);
}

// out = exp((in0 - in1) * scale) in the first column, one tile
void sub_exp_tile(DataflowBuffer& in0, DataflowBuffer& in1, DataflowBuffer& out) {
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;
    sub_init(in0.get_id(), in1.get_id());
    exp_tile_init<EXP_APPROX_MODE>();
    in0.wait_front(1);
    in1.wait_front(1);
    out.reserve_back(1);
    tile_regs_acquire();
    sub_tiles(in0.get_id(), in1.get_id(), 0, 0, 0);
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_exponential_first_column,
        (EXP_APPROX_MODE, scale_bf16, DST_ACCUM_MODE),
        0,
        VectorMode::C));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out.get_id());
    tile_regs_release();
    out.push_back(1);
}

// in0 *= in1, one tile
void mul_tile_inplace(DataflowBuffer& in0, DataflowBuffer& in1) {
    mul_init(in0.get_id(), in1.get_id());
    in0.wait_front(1);
    in1.wait_front(1);
    tile_regs_acquire();
    mul_tiles(in0.get_id(), in1.get_id(), 0, 0, 0);
    tile_regs_commit();
    in0.pop_front(1);
    in0.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, in0.get_id());
    tile_regs_release();
    in0.push_back(1);
}

// in0 += in1, in1 is consumed
void add_block_inplace(DataflowBuffer& in0, DataflowBuffer& in1, uint32_t num_tiles) {
    reconfig_data_format(in0.get_id(), in1.get_id());
    pack_reconfig_data_format(in0.get_id());
    add_init(in0.get_id(), in1.get_id());
    in0.wait_front(num_tiles);
    in1.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        add_tiles(in0.get_id(), in1.get_id(), i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, in0.get_id());
        tile_regs_release();
    }
    in0.pop_front(num_tiles);
    in1.pop_front(num_tiles);
    in0.reserve_back(num_tiles);
    in0.push_back(num_tiles);
}

// out = in * (first column of the tile in col), both inputs are consumed. out may be in.
void mul_block_bcast_col(DataflowBuffer& in, DataflowBuffer& col, DataflowBuffer& out, uint32_t num_tiles) {
    reconfig_data_format(in.get_id(), col.get_id());
    pack_reconfig_data_format(out.get_id());
    mul_bcast_cols_init(in.get_id(), col.get_id());
    in.wait_front(num_tiles);
    col.wait_front(1);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(in.get_id(), col.get_id(), 0, 0, 0);
        tile_regs_commit();
        in.pop_front(1);
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, out.get_id());
        tile_regs_release();
        out.push_back(1);
    }
    col.pop_front(1);
}

// inout = 1 / inout in the first column, one tile
void recip_tile_inplace(DataflowBuffer& inout) {
    reconfig_data_format_srca(inout.get_id());
    copy_init(inout.get_id());
    // The first-column helper uses SFPI, not full-tile LOADMACRO/replay state.
    MATH(SFPU_UNARY_INIT_FN(reciprocal, sfpu::sfpu_reciprocal_init, (APPROX)));
    pack_reconfig_data_format(inout.get_id());
    inout.wait_front(1);
    tile_regs_acquire();
    copy_tile(inout.get_id(), 0, 0);
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_recip_first_column, (DST_ACCUM_MODE), 0, VectorMode::C));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, inout.get_id());
    tile_regs_release();
    inout.pop_front(1);
    inout.reserve_back(1);
    inout.push_back(1);
}

void kernel_main() {
    DataflowBuffer l1_dfb(dfb::l1);
    DataflowBuffer s1_dfb(dfb::s1);
    DataflowBuffer m1_dfb(dfb::m1);
    DataflowBuffer l2_dfb(dfb::l2);
    DataflowBuffer s2_dfb(dfb::s2);
    DataflowBuffer m2_dfb(dfb::m2);
    DataflowBuffer p1_dfb(dfb::p1);
    DataflowBuffer p2_dfb(dfb::p2);
    DataflowBuffer m_temp_dfb(dfb::m_temp);
    DataflowBuffer s1_temp_dfb(dfb::s1_temp);
    DataflowBuffer s2_temp_dfb(dfb::s2_temp);
    DataflowBuffer l1_temp_dfb(dfb::l1_temp);
    DataflowBuffer l2_temp_dfb(dfb::l2_temp);
    DataflowBuffer out_l_dfb(dfb::out_l);
    DataflowBuffer out_s_dfb(dfb::out_s);
    DataflowBuffer out_m_dfb(dfb::out_m);

    compute_kernel_hw_startup<SrcOrder::Reverse>(l1_dfb.get_id(), l1_dfb.get_id(), l1_dfb.get_id());

    // Leaves l in l1_temp, s in s1_temp and m in m_temp.
    auto reduce = [&](DataflowBuffer& l2, DataflowBuffer& s2, DataflowBuffer& m2) {
        m1_dfb.wait_front(1);
        m2.wait_front(1);
        s1_dfb.wait_front(1);
        s2.wait_front(1);
        l1_dfb.wait_front(num_l_tiles);
        l2.wait_front(num_l_tiles);

        move_block<false>(s1_dfb, s1_temp_dfb, 1);
        move_block<false>(s2, s2_temp_dfb, 1);
        max_tile(m1_dfb, m2, m_temp_dfb);
        sub_exp_tile(m1_dfb, m_temp_dfb, p1_dfb);
        sub_exp_tile(m2, m_temp_dfb, p2_dfb);
        mul_tile_inplace(s1_temp_dfb, p1_dfb);
        mul_tile_inplace(s2_temp_dfb, p2_dfb);
        add_block_inplace(s1_temp_dfb, s2_temp_dfb, 1);
        mul_block_bcast_col(l1_dfb, p1_dfb, l1_temp_dfb, num_l_tiles);
        mul_block_bcast_col(l2, p2_dfb, l2_temp_dfb, num_l_tiles);
        add_block_inplace(l1_temp_dfb, l2_temp_dfb, num_l_tiles);
    };
    auto pop_inputs = [&](DataflowBuffer& s2, DataflowBuffer& m2) {
        m1_dfb.pop_front(1);
        m2.pop_front(1);
        s1_dfb.pop_front(1);
        s2.pop_front(1);
    };

    reduce(l2_dfb, s2_dfb, m2_dfb);
#ifdef HAS_ROUND2
    DataflowBuffer round1_l_dfb(dfb::round1_l);
    DataflowBuffer round1_s_dfb(dfb::round1_s);
    DataflowBuffer round1_m_dfb(dfb::round1_m);
    DataflowBuffer s_recip_dfb(dfb::s_recip);
    move_block<true>(l1_temp_dfb, round1_l_dfb, num_l_tiles);
    move_block<true>(m_temp_dfb, round1_m_dfb, 1);
    move_block<true>(s1_temp_dfb, round1_s_dfb, 1);
    pop_inputs(s2_dfb, m2_dfb);

    reduce(round1_l_dfb, round1_s_dfb, round1_m_dfb);
    move_block<false>(s1_temp_dfb, s_recip_dfb, 1);
    recip_tile_inplace(s_recip_dfb);
    mul_block_bcast_col(l1_temp_dfb, s_recip_dfb, l1_temp_dfb, num_l_tiles);
#endif
    move_block<true>(l1_temp_dfb, out_l_dfb, num_l_tiles);
    move_block<true>(m_temp_dfb, out_m_dfb, 1);
    move_block<true>(s1_temp_dfb, out_s_dfb, 1);
#ifdef HAS_ROUND2
    pop_inputs(round1_s_dfb, round1_m_dfb);
#else
    pop_inputs(s2_dfb, m2_dfb);
#endif
}
