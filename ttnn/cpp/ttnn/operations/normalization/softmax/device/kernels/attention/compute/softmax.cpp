// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/softmax.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/eltwise_unary/fill.h"

// Column 0 of Dest tile `col_dst` spread across all 32 columns of Dest tile `out_dst` (out = 0 + bcast_col(col)).
ALWI void broadcast_col_to_full(std::uint32_t out_dst, std::uint32_t col_dst) {
    fill_tile_init();
    fill_tile(out_dst, 0.0f);
    sfpu_bcast_col_init();
    sfpu_add_bcast_col(out_dst, col_dst);
}

// Replace the 1-tile column vector at the front of `dfb` (column 0 valid) with the full tile: every column = column 0.
template <std::uint32_t dfb_id, typename DFB>
ALWI void broadcast_col_in_place(DFB& dfb_obj) {
    dfb_obj.wait_front(1);
    tile_regs_acquire();
    copy_init(dfb_id);
    copy_tile(dfb_id, 0, 1);
    broadcast_col_to_full(0, 1);
    tile_regs_commit();
    dfb_obj.pop_front(1);
    dfb_obj.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, dfb_id);
    tile_regs_release();
    dfb_obj.push_back(1);
}
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"

namespace ckl = compute_kernel_lib;

#ifdef FP32_SFPU_PRE_EXP
constexpr auto max_fp32_mode = ReduceFp32Mode::Accurate;
#else
constexpr auto max_fp32_mode = ReduceFp32Mode::Fast;
#endif
// exp of x - max(x), which is <= 0 or NaN: exp_nonpositive_tile gives exp_tile<false>'s result there, faster.
ALWI void exp_sub_max_tile(std::uint32_t idst) {
#ifdef ARCH_QUASAR
    exp_tile<EXP_APPROX>(idst);
#else
    if constexpr (EXP_APPROX) {
        exp_tile<true>(idst);
    } else {
        exp_nonpositive_tile(idst);
    }
#endif
}
// exp_sub_max_tile as an eltwise_chain op.
struct ExpSubMax : ckl::UnaryOp<ExpSubMax, ckl::Dst::D0> {
    static ALWI void init() { exp_tile_init<EXP_APPROX>(); }
    static ALWI void exec_impl(uint32_t slot_offset) { exp_sub_max_tile(slot_offset); }
};
#ifdef FP32_SFPU_POST_EXP
constexpr auto sum_fp32_mode = ReduceFp32Mode::Accurate;
#else
constexpr auto sum_fp32_mode = ReduceFp32Mode::Fast;
#endif

// for scale+mask+softmax:
// bcast HW (mul by 1 tile)  example: (  [2,1,1024,64] * [1,1,32,32]  )
// bcast add H               example: ( [2,1,1024,64] + [2,1,32,64] ) (bcast W -> H)
// Note that the attention mask will not fit in L1 for the entire tensor
// The buffer for the att mask is currently sized as (1t,Wt) so we only reuse it for one HtWt-sized batch of x
// then read another Wt tiles of mask for the next batch

template <
    const auto& dfb_in,
    const auto& dfb_max_scaler,
    const auto& dfb_max,
    const auto& dfb_out,
    typename DFB0,
    typename DFB1,
    typename DFB2,
    typename DFB3,
    typename DFB4>
void calc_numeric_stable(
    DFB0& dfb_in_obj,
    DFB1& dfb_max_scaler_obj,
    DFB2& dfb_max_obj,
    DFB3& dfb_out_obj,
    [[maybe_unused]] DFB4& dfb_acc_obj,
    std::uint32_t Wt,
    std::uint32_t ndst) {
    // calculate max val per row
#ifdef ARCH_QUASAR
    // Quasar: the packer's L1 destination (BFD) is baked by pack_init; pack_reconfig_data_format only
    // reprograms the format gasket, and the chain / reduce helpers never re-run pack_init. Retarget the
    // packer at every output switch, else pack_tile trips the LLK re-init guard (or, with asserts off,
    // keeps writing into the previous output ring and this DFB is never written).
    pack_init(dfb_max);
#endif
    compute_kernel_lib::reduce<
        PoolType::MAX,
        ReduceDim::REDUCE_ROW,
        dfb_in,
        dfb_max_scaler,
        dfb_max,
        compute_kernel_lib::ReduceInputPolicy::WaitCumulativeNoPop,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT,
        max_fp32_mode>(dfb_in_obj, dfb_max_scaler_obj, dfb_max_obj, compute_kernel_lib::ReduceInputBlockShape::row(Wt));

    // calculate x-max(x)
#ifdef ARCH_QUASAR
    pack_init(dfb_out);  // Quasar: retarget the packer from dfb_max back to the exps ring (see above)
#endif
#ifdef FP32_SFPU_PRE_EXP
    // x and max unpack straight to Dest and are subtracted on the SFPU, so neither is truncated to TF32.
    constexpr std::uint32_t max_dst = compute_kernel_lib::DEST_AUTO_LIMIT - 1;
    dfb_in_obj.wait_front(static_cast<uint16_t>(Wt));  // the cumulative max fold leaves the row waited, not popped
    broadcast_col_in_place<dfb_max>(dfb_max_obj);
    dfb_max_obj.wait_front(1);
    for (std::uint32_t wt = 0; wt < Wt; wt += max_dst) {
        const std::uint32_t n = std::min(max_dst, Wt - wt);
        tile_regs_acquire();
        copy_init(dfb_in);
        for (std::uint32_t i = 0; i < n; ++i) {
            copy_tile(dfb_in, wt + i, i);
        }
        copy_init(dfb_max);
        copy_tile(dfb_max, 0, max_dst);
        sub_binary_tile_init();
        for (std::uint32_t i = 0; i < n; ++i) {
            sub_binary_tile(i, max_dst, i);
        }
        exp_tile_init<EXP_APPROX>();
        for (std::uint32_t i = 0; i < n; ++i) {
            exp_sub_max_tile(i);
        }
#ifdef FP32_SFPU_POST_EXP
        // Running row sum in the max slot (free after the subtract): 0 + e0 + e1 + ... in tile order, the order
        // of the reduce fold it replaces. It is carried between groups through recip_sum_exps.
        constexpr auto dfb_acc = dfb::recip_sum_exps;
        if (wt == 0) {
            fill_tile_init();
            fill_tile(max_dst, 0.0f);
        } else {
            dfb_acc_obj.wait_front(1);
            copy_init(dfb_acc);
            copy_tile(dfb_acc, 0, max_dst);
            dfb_acc_obj.pop_front(1);
        }
        add_binary_tile_init();
        for (std::uint32_t i = 0; i < n; ++i) {
            add_binary_tile(max_dst, i, max_dst);
        }
#endif
        tile_regs_commit();
#ifdef FP32_SFPU_POST_EXP
        dfb_acc_obj.reserve_back(1);
#endif
        dfb_out_obj.reserve_back(static_cast<uint16_t>(n));
        tile_regs_wait();
#ifdef FP32_SFPU_POST_EXP
        pack_tile(max_dst, dfb::recip_sum_exps);
#endif
        for (std::uint32_t i = 0; i < n; ++i) {
            pack_tile(i, dfb_out);
        }
        tile_regs_release();
#ifdef FP32_SFPU_POST_EXP
        dfb_acc_obj.push_back(1);
#endif
        dfb_out_obj.push_back(static_cast<uint16_t>(n));
    }
    dfb_in_obj.pop_front(static_cast<uint16_t>(Wt));
    dfb_max_obj.pop_front(1);
#else
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(Wt).block_size(ndst),
        ckl::BinaryFpu<
            ckl::BinaryFpuOp::Sub,
            ckl::input(
                dfb_in,
                ckl::WaitPolicy::Upfront,
                ckl::PopPolicy::AtEnd,
                ckl::InputTileMapping::Block,
                ckl::DataFormatReconfig::Disabled),
            ckl::input(dfb_max, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd)>{
            dfb_in_obj, dfb_max_obj},
        ExpSubMax{},
        // reuse the exps buffer again, this time in a circular manner
        ckl::PackTile<ckl::output(
            dfb_out,
            ckl::ReservePolicy::PerBlockSize,
            ckl::PushPolicy::PerBlockSize,
            ckl::DataFormatReconfig::Disabled)>{dfb_out_obj});
#endif
    dfb_out_obj.wait_front(static_cast<uint16_t>(Wt));
}

// CB consumers cannot wrap mid-fifo: pops in one cycle must land exactly on fifo_limit.
// After a partial row (Wt not a multiple of the CB capacity), rd/wr sit at that offset.
// Push/pop `pad` tiles to complete the cycle and return pointers to the CB base.
// Same cycle as the copy in softmax_large_tensor.cpp, run through the kernel's DataflowBuffer object.
template <typename DFB0>
ALWI void cycle_dfb_pad(DFB0& dfb, std::uint32_t pad) {
    if (pad == 0) {
        return;
    }
    dfb.reserve_back(static_cast<uint16_t>(pad));
#ifdef ARCH_QUASAR
    dummy_pack(dfb.get_id());  // TEN-4746: a real PACR must sit between reserve_back and push_back on Quasar
#endif
    dfb.push_back(static_cast<uint16_t>(pad));
    dfb.wait_front(static_cast<uint16_t>(pad));
#ifdef ARCH_QUASAR
    dummy_unpack(dfb.get_id());  // TEN-4746: a real UNPACR must sit between wait_front and pop_front on Quasar
#endif
    dfb.pop_front(static_cast<uint16_t>(pad));
}

// Same, for CBs whose padding tiles the reader already pushed: only consume them.
template <typename DFB0>
ALWI void drain_dfb_pad(DFB0& dfb, std::uint32_t pad) {
    if (pad == 0) {
        return;
    }
    dfb.wait_front(static_cast<uint16_t>(pad));
#ifdef ARCH_QUASAR
    dummy_unpack(dfb.get_id());  // TEN-4746: a real UNPACR must sit between wait_front and pop_front on Quasar
#endif
    dfb.pop_front(static_cast<uint16_t>(pad));
}

void kernel_main() {
    const std::uint32_t NCHt = get_arg(args::num_rows);
    const std::uint32_t Ht = get_arg(args::Ht);
    const std::uint32_t Wt = get_arg(args::Wt);
    const std::uint32_t ndst = get_arg(args::blk);
    const std::uint32_t start_ht = get_arg(args::start_ht);
    // The pad-mask data (W > W_unpadded) is host-known; it is carried as the MASK_PADDED_DATA compile-time
    // define (not a runtime arg), which lets the c_5 pad-mask DFB and the c_10 intermediate be bound only
    // on the paths that use them.
    constexpr std::uint32_t in0_t = get_arg(args::in0_t);          // in0 DFB tile capacity
    const std::uint32_t out0_t = ndst * 2;                         // matches factory out0_t = block_size * 2
    const std::uint32_t exps_t = ((Wt + ndst - 1) / ndst) * ndst;  // dfb_exps/dfb_x capacity, rounded to ndst
    // Every CB capacity is a multiple of ndst, so when ndst divides Wt the blocks tile each fifo
    // exactly: a row already ends on the base and no pad is needed. Zero guards keep the modulo safe.
    const bool pad_to_fifo_base = Wt > 0 && ndst > 0 && (Wt % ndst) != 0;
    // Tiles needed after Wt to finish each CB's cycle, named for the capacity they align.
    const std::uint32_t in0_pad = pad_to_fifo_base ? ((in0_t - (Wt % in0_t)) % in0_t) : 0;
    const std::uint32_t out0_pad = pad_to_fifo_base ? ((out0_t - (Wt % out0_t)) % out0_t) : 0;
    const std::uint32_t exps_pad = pad_to_fifo_base ? (exps_t - Wt) : 0;
    const std::uint32_t attn_pad = exps_pad;  // in4_t is also round_up(Wt, ndst); reader pushes the pad
    const std::uint32_t scale_mask_pad = pad_to_fifo_base ? (exps_pad + ndst) : 0;  // im3_t = exps_t + ndst

    constexpr std::uint32_t onetile = 1;
    // reserve one tile for zeros on dfb_in2
    // We only do the reserve for the intermediates once and use pack_tile
    // So effectively these are used as pre-allocated arrays
    // Note that the entire W dimension must fit in the intermed0 CB for this kernel to be correct
    static constexpr auto dfb_max_scaler = dfb::max_scaler;
    constexpr auto dfb_sum_scaler = dfb::sum_scaler;
    static constexpr auto dfb_exps = dfb::exps;
    constexpr auto dfb_recipsumexps = dfb::recip_sum_exps;
    static constexpr auto dfb_in0 = dfb::in0;
    constexpr auto dfb_out0 = dfb::out0;
#ifdef FUSED_SCALE_MASK
    constexpr auto dfb_fused_scale = dfb::fused_scale;
#endif
#ifdef FUSED_SCALE_MASK
    constexpr auto dfb_fused_attn = dfb::fused_attn;
#endif
#ifdef FUSED_SCALE_MASK
    constexpr auto dfb_scale_mask = dfb::scale_mask;
#endif
#ifdef MASK_PADDED_DATA
    constexpr auto dfb_mask_padded = dfb::mask_padded;
#endif
#ifdef NUMERIC_STABLE
    static constexpr auto dfb_max = dfb::max;
#endif
    DataflowBuffer dfb_max_scaler_obj(dfb_max_scaler);
    DataflowBuffer dfb_sum_scaler_obj(dfb_sum_scaler);
    DataflowBuffer dfb_out0_obj(dfb_out0);
    DataflowBuffer dfb_in0_obj(dfb_in0);
    DataflowBuffer dfb_exps_obj(dfb_exps);
    DataflowBuffer dfb_recipsumexps_obj(dfb_recipsumexps);
#ifdef FUSED_SCALE_MASK
    // fused_scale/fused_attn/scale_mask are bound only on the fused scale-mask path.
    DataflowBuffer dfb_fused_scale_obj(dfb_fused_scale);
    DataflowBuffer dfb_fused_attn_obj(dfb_fused_attn);
    DataflowBuffer dfb_scale_mask_obj(dfb_scale_mask);
#endif
#ifdef MASK_PADDED_DATA
    DataflowBuffer dfb_mask_padded_obj(dfb_mask_padded);
#endif
#ifdef NUMERIC_STABLE
    DataflowBuffer dfb_max_obj(dfb_max);
#endif
    compute_kernel_hw_startup(dfb_in0, dfb_max_scaler, dfb_exps);
#ifdef NUMERIC_STABLE
#if defined(FUSED_SCALE_MASK) || defined(MASK_PADDED_DATA)
    // dfb_x is a distinct intermediate (c_10) only on the numeric-stable paths that post-process a masked
    // buffer; otherwise the reads go straight from dfb_in0 (see the calc_numeric_stable<dfb_in0,...> call).
    static constexpr auto dfb_x = dfb::x;
    DataflowBuffer dfb_x_obj(dfb_x);
#endif
#else
    // Without numeric_stable, dfb_x aliases dfb_exps (Same-FIFO reuse) so exp results circulate in one buffer.
    static constexpr auto dfb_x = dfb_exps;
    auto& dfb_x_obj = dfb_exps_obj;
#endif

    dfb_max_scaler_obj.wait_front(1);  // comes from the reader
    dfb_sum_scaler_obj.wait_front(1);  // comes from the reader

#ifdef FUSED_SCALE_MASK
    dfb_fused_scale_obj.wait_front(1);
#endif

    constexpr int dst0 = 0;
    std::uint32_t ht = start_ht;
    bool wait_mask = true;
#ifdef CAUSAL_MASK
    [[maybe_unused]] constexpr bool causal_mask = true;
#else
    [[maybe_unused]] constexpr bool causal_mask = false;
#endif
#ifdef NUMERIC_STABLE
    [[maybe_unused]] constexpr bool numeric_stable = true;
#else
    [[maybe_unused]] constexpr bool numeric_stable = false;
#endif
    for (std::uint32_t ncht = 0; ncht < NCHt; ncht++) {
#ifdef FUSED_SCALE_MASK
#ifdef MASK_PADDED_DATA
        const std::uint32_t Wt_unpadded_tiles = Wt - 1;
#else
        const std::uint32_t Wt_unpadded_tiles = Wt;
#endif
#ifdef FP32_SFPU_PRE_EXP
        // x * scale, then + mask, on the SFPU from operands unpacked to Dest. Two passes, since the reader pushes
        // the whole in0 row before the mask; reads stay inside one block, so none crosses the end of a ring.
        constexpr std::uint32_t aux_dst = compute_kernel_lib::DEST_AUTO_LIMIT - 1;
        // The scale stays parked in an SFPU register until exp_tile_init clobbers it, so load it once per row.
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_fused_scale);
        copy_init(dfb_fused_scale);
        copy_tile(dfb_fused_scale, 0, 0);
        sfpu_bcast_scalar_init();
        sfpu_bcast_scalar_load(0);
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
        reconfig_data_format_srca(dfb_fused_scale, dfb_in0);
        pack_reconfig_data_format(dfb_scale_mask);
        for (std::uint32_t blk = 0; blk < Wt; blk += ndst) {
            const std::uint32_t bs = std::min(ndst, Wt - blk);
            dfb_in0_obj.wait_front(static_cast<uint16_t>(bs));
            for (std::uint32_t sub = 0; sub < bs; sub += aux_dst) {
                const std::uint32_t n = std::min(aux_dst, bs - sub);
                tile_regs_acquire();
                copy_init(dfb_in0);
                for (std::uint32_t i = 0; i < n; ++i) {
                    copy_tile(dfb_in0, sub + i, i);
                    sfpu_mul_bcast_scalar(i);
                }
#ifdef MASK_PADDED_DATA
                // The user mask does not cover the tile padding, so the last tile also gets the -inf padding mask.
                if (blk + sub + n == Wt) {
                    dfb_mask_padded_obj.wait_front(1);
                    reconfig_data_format_srca(dfb_in0, dfb_mask_padded);
                    copy_init(dfb_mask_padded);
                    copy_tile(dfb_mask_padded, 0, aux_dst);
                    sfpu_bcast_row_init();
                    sfpu_add_bcast_row(n - 1, aux_dst);
                    reconfig_data_format_srca(dfb_mask_padded, dfb_in0);
                }
#endif
                tile_regs_commit();
                dfb_scale_mask_obj.reserve_back(static_cast<uint16_t>(n));
                tile_regs_wait();
                for (std::uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, dfb_scale_mask);
                }
                tile_regs_release();
                dfb_scale_mask_obj.push_back(static_cast<uint16_t>(n));
            }
            dfb_in0_obj.pop_front(static_cast<uint16_t>(bs));
        }
        reconfig_data_format_srca(dfb_in0, dfb_scale_mask);
        pack_reconfig_data_format(dfb_x);
        for (std::uint32_t blk = 0; blk < Wt; blk += ndst) {
            const std::uint32_t bs = std::min(ndst, Wt - blk);
            dfb_scale_mask_obj.wait_front(static_cast<uint16_t>(bs));
            // A causal mask streams per row; a row mask was waited whole on the first row of its group and stays.
            dfb_fused_attn_obj.wait_front(static_cast<uint16_t>(blk + bs));
            for (std::uint32_t sub = 0; sub < bs; sub += aux_dst) {
                const std::uint32_t n = std::min(aux_dst, bs - sub);
                tile_regs_acquire();
                copy_init(dfb_scale_mask);
                for (std::uint32_t i = 0; i < n; ++i) {
                    copy_tile(dfb_scale_mask, sub + i, i);
                }
                reconfig_data_format_srca(dfb_scale_mask, dfb_fused_attn);
                for (std::uint32_t i = 0; i < n; ++i) {
                    copy_init(dfb_fused_attn);
                    copy_tile(dfb_fused_attn, blk + sub + i, aux_dst);
                    if constexpr (causal_mask) {
                        add_binary_tile_init();
                        add_binary_tile(i, aux_dst, i);
                    } else {
                        sfpu_bcast_row_init();
                        sfpu_add_bcast_row(i, aux_dst);
                    }
                }
                reconfig_data_format_srca(dfb_fused_attn, dfb_scale_mask);
                // Without NUMERIC_STABLE dfb_x is dfb_exps: exp here, with no max to subtract.
                if constexpr (!numeric_stable) {
                    exp_tile_init<EXP_APPROX>();
                    for (std::uint32_t i = 0; i < n; ++i) {
                        exp_tile<EXP_APPROX>(i);
                    }
                }
                tile_regs_commit();
                dfb_x_obj.reserve_back(static_cast<uint16_t>(n));
                tile_regs_wait();
                for (std::uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, dfb_x);
                }
                tile_regs_release();
                dfb_x_obj.push_back(static_cast<uint16_t>(n));
            }
            dfb_scale_mask_obj.pop_front(static_cast<uint16_t>(bs));
        }
#else
        // apply fused scale [*= 1/sqrt(...)]
#ifdef ARCH_QUASAR
        pack_init(dfb_scale_mask);  // Quasar: retarget the packer to the scale-mask ring (see calc_numeric_stable)
#endif
        if (Wt_unpadded_tiles > 0) {
            ckl::mul<
                ckl::input(
                    dfb_in0, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block),
                ckl::input(dfb_fused_scale, ckl::BroadcastDim::Scalar, ckl::WaitPolicy::None, ckl::PopPolicy::None),
                // reuse exps buffer
                ckl::output(dfb_scale_mask, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>(
                ckl::IterationShape::tiles(Wt_unpadded_tiles).block_size(ndst),
                dfb_in0_obj,
                dfb_fused_scale_obj,
                dfb_scale_mask_obj);
        }
#ifdef MASK_PADDED_DATA
        // The user mask does not cover the tile padding, so the last tile also gets the -inf padding mask.
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::BinaryFpu<
                ckl::BinaryFpuOp::Mul,
                ckl::input(dfb_in0),
                ckl::input(dfb_fused_scale, ckl::BroadcastDim::Scalar, ckl::WaitPolicy::None, ckl::PopPolicy::None)>{
                dfb_in0_obj, dfb_fused_scale_obj},
            ckl::DestReuseBinary<
                ckl::BinaryFpuOp::Add,
                ckl::input(dfb_mask_padded, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None),
                ckl::DestReuseType::DEST_TO_SRCA>{dfb_mask_padded_obj},
            ckl::PackTile<ckl::output(dfb_scale_mask, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile)>{
                dfb_scale_mask_obj});
#endif
#ifndef CAUSAL_MASK
        if (wait_mask) {
            dfb_fused_attn_obj.wait_front(Wt);
        }
#endif
        constexpr auto mask_bcast = causal_mask ? ckl::BroadcastDim::None : ckl::BroadcastDim::Row;
        constexpr auto attn_wait = causal_mask ? ckl::WaitPolicy::Cumulative : ckl::WaitPolicy::None;
#ifdef ARCH_QUASAR
        pack_init(dfb_x);  // Quasar: retarget the packer from dfb_scale_mask to dfb_x (see calc_numeric_stable)
#endif
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(Wt).block_size(ndst),
            ckl::BinaryFpu<
                ckl::BinaryFpuOp::Add,
                ckl::input(
                    dfb_scale_mask,
                    ckl::WaitPolicy::PerBlockSize,
                    ckl::PopPolicy::PerBlockSize,
                    ckl::InputTileMapping::Block),
                ckl::input(dfb_fused_attn, mask_bcast, attn_wait, ckl::PopPolicy::None, ckl::InputTileMapping::Block)>{
                dfb_scale_mask_obj, dfb_fused_attn_obj},
            ckl::Optional<!numeric_stable, ckl::Exp<static_cast<ckl::Approx>(EXP_APPROX), ckl::Dst::D0>>{},
            // reuse the exps buffer again, this time in a circular manner
            ckl::PackTile<ckl::output(
                dfb_x,
                ckl::ReservePolicy::PerBlockSize,
                ckl::PushPolicy::PerBlockSize,
                ckl::DataFormatReconfig::Disabled)>{dfb_x_obj});
#endif  // FP32_SFPU_PRE_EXP

// add numeric_stable
// fuse exp with sub tiles
#ifdef NUMERIC_STABLE
        calc_numeric_stable<dfb_x, dfb_max_scaler, dfb_max, dfb_exps>(
            dfb_x_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_exps_obj, dfb_recipsumexps_obj, Wt, ndst);
#endif

#ifdef CAUSAL_MASK
        dfb_fused_attn_obj.pop_front(Wt);
        drain_dfb_pad(dfb_fused_attn_obj, attn_pad);
#else
        if (wait_mask) {
            wait_mask = false;
        }
        ht++;
        if (ht == Ht) {
            dfb_fused_attn_obj.pop_front(Wt);
            drain_dfb_pad(dfb_fused_attn_obj, attn_pad);
            ht = 0;
            wait_mask = true;
        }
#endif  // CAUSAL_MASK

        reconfig_data_format(dfb_exps, dfb_sum_scaler);
#else  // !FUSED_SCALE_MASK
        reconfig_data_format(dfb_in0, dfb_in0);
        pack_reconfig_data_format(dfb_exps);
#ifdef ARCH_QUASAR
        // Quasar: retarget the packer (the previous row ended on dfb_out0). dfb_x is a distinct ring only on
        // the numeric-stable padded path, where the first pack of the row goes there (see calc_numeric_stable).
#if defined(NUMERIC_STABLE) && defined(MASK_PADDED_DATA)
        pack_init(dfb_x);
#else
        pack_init(dfb_exps);
#endif
#endif
        copy_init(dfb_in0);  // need to copy from CB to DST to be able to run sfpu math
#ifndef NUMERIC_STABLE
        exp_tile_init<EXP_APPROX>();
#endif
#ifdef MASK_PADDED_DATA
        {
            if (Wt > 1) {
                ckl::eltwise_chain(
                    ckl::IterationShape::tiles(Wt - 1).block_size(ndst),
                    ckl::CopyTile<ckl::input(
                        dfb_in0,
                        ckl::WaitPolicy::PerBlockSize,
                        ckl::PopPolicy::PerBlockSize,
                        ckl::InputTileMapping::Block)>{dfb_in0_obj},
                    ckl::Optional<!numeric_stable, ckl::Exp<static_cast<ckl::Approx>(EXP_APPROX), ckl::Dst::D0>>{},
                    ckl::PackTile<ckl::output(
                        dfb_x,
                        ckl::ReservePolicy::PerBlockSize,
                        ckl::PushPolicy::PerBlockSize,
                        ckl::DataFormatReconfig::Disabled)>{dfb_x_obj});
            }

            // last tile of the row gets the -inf padding mask
#ifdef FP32_SFPU_PRE_EXP
            // in0 unpacks to Dest, so the FPU cannot read it: add the mask's row 0 on the SFPU.
            dfb_in0_obj.wait_front(1);
            dfb_mask_padded_obj.wait_front(1);
            tile_regs_acquire();
            copy_init(dfb_in0);
            copy_tile(dfb_in0, 0, 0);
            reconfig_data_format_srca(dfb_in0, dfb_mask_padded);
            copy_init(dfb_mask_padded);
            copy_tile(dfb_mask_padded, 0, 1);
            reconfig_data_format_srca(dfb_mask_padded, dfb_in0);
            sfpu_bcast_row_init();
            sfpu_add_bcast_row(0, 1);
            if constexpr (!numeric_stable) {
                exp_tile_init<EXP_APPROX>();
                exp_tile<EXP_APPROX>(0);
            }
            tile_regs_commit();
            dfb_x_obj.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, dfb_x);
            tile_regs_release();
            dfb_x_obj.push_back(1);
            dfb_in0_obj.pop_front(1);
#else
            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Add,
                    ckl::input(dfb_in0),
                    ckl::input(
                        dfb_mask_padded, ckl::BroadcastDim::Row, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None)>{
                    dfb_in0_obj, dfb_mask_padded_obj},  // dfb_mask_padded: held scalar, chain waits(1), no
                                                        // pop
                ckl::Optional<!numeric_stable, ckl::Exp<static_cast<ckl::Approx>(EXP_APPROX), ckl::Dst::D0>>{},
                ckl::PackTile<ckl::output(
                    dfb_x, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, ckl::DataFormatReconfig::Disabled)>{
                    dfb_x_obj});
#endif

// add numeric_stable
// fuse exp with sub tiles
#ifdef NUMERIC_STABLE
            calc_numeric_stable<dfb_x, dfb_max_scaler, dfb_max, dfb_exps>(
                dfb_x_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_exps_obj, dfb_recipsumexps_obj, Wt, ndst);
#endif
        }
#else  // !MASK_PADDED_DATA
        {
// add numeric_stable
// fuse exp with sub tiles
#ifdef NUMERIC_STABLE
            calc_numeric_stable<dfb_in0, dfb_max_scaler, dfb_max, dfb_exps>(
                dfb_in0_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_exps_obj, dfb_recipsumexps_obj, Wt, ndst);
#else
            ckl::unary<
                ckl::Exp<static_cast<ckl::Approx>(EXP_APPROX), ckl::Dst::D0>,
                ckl::input(
                    dfb_in0, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block),
                ckl::output(
                    dfb_exps,
                    ckl::ReservePolicy::PerBlockSize,
                    ckl::PushPolicy::PerBlockSize,
                    ckl::DataFormatReconfig::Disabled)>(
                ckl::IterationShape::tiles(Wt).block_size(ndst), dfb_in0_obj, dfb_exps_obj);
#endif
        }
#endif  // MASK_PADDED_DATA
#endif  // FUSED_SCALE_MASK

        // SUM reduce with reciprocal post-processing (1/sum)
#ifdef ARCH_QUASAR
        pack_init(dfb_recipsumexps);  // Quasar: retarget the packer to the reduce output (see calc_numeric_stable)
#endif
#if defined(FP32_SFPU_POST_EXP) && defined(NUMERIC_STABLE)
        // The exp pass left sum_k exps[k] (elementwise) in recip_sum_exps: reduce it along the row, take 1/sum,
        // and spread it across the tile for the plain SFPU multiply below.
        {
            dfb_recipsumexps_obj.wait_front(1);
            reconfig_data_format_srca(dfb_recipsumexps);
            pack_reconfig_data_format(dfb_recipsumexps);
            tile_regs_acquire();
            copy_init(dfb_recipsumexps);
            copy_tile(dfb_recipsumexps, 0, 0);
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, 1, 1);
            recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
            recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(0);
            broadcast_col_to_full(1, 0);
            tile_regs_commit();
            dfb_recipsumexps_obj.pop_front(1);
            dfb_recipsumexps_obj.reserve_back(1);
            tile_regs_wait();
            pack_tile(1, dfb_recipsumexps);
            tile_regs_release();
            dfb_recipsumexps_obj.push_back(1);
        }
#else
        compute_kernel_lib::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            dfb_exps,
            dfb_sum_scaler,
            dfb_recipsumexps,
            compute_kernel_lib::ReduceInputPolicy::WaitUpfrontNoPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            sum_fp32_mode>(
            dfb_exps_obj,
            dfb_sum_scaler_obj,
            dfb_recipsumexps_obj,
            compute_kernel_lib::ReduceInputBlockShape::row(Wt),
            compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
            compute_kernel_lib::NoAccumulation{},
            [](std::uint32_t) {
                // Preserve the FP32 row sum's precision in its reciprocal, independently of exp approximation.
                if constexpr (DST_ACCUM_MODE) {
                    recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
                    recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(0);
                } else {
                    recip_tile_init();
                    recip_tile(0);
                }
            });
#endif

        // tile *= 1/(sum(exp(x)))
#ifdef ARCH_QUASAR
        pack_init(dfb_out0);  // Quasar: retarget the packer to the output (see calc_numeric_stable)
#endif
#ifdef FP32_SFPU_POST_EXP
        // exps * (1/sum) on the SFPU from operands unpacked to Dest; output groups stay inside the writer's blocks.
        {
            constexpr std::uint32_t recip_dst = compute_kernel_lib::DEST_AUTO_LIMIT - 1;
#ifndef NUMERIC_STABLE
            // Without NUMERIC_STABLE the sum came from the reduce helper (column 0 only): spread it across the tile.
            reconfig_data_format_srca(dfb_recipsumexps);
            broadcast_col_in_place<dfb_recipsumexps>(dfb_recipsumexps_obj);
#endif
            dfb_exps_obj.wait_front(static_cast<uint16_t>(Wt));
            dfb_recipsumexps_obj.wait_front(1);
            reconfig_data_format_srca(dfb_exps);
            pack_reconfig_data_format(dfb_out0);
            for (std::uint32_t blk = 0; blk < Wt; blk += ndst) {
                const std::uint32_t bs = std::min(ndst, Wt - blk);
                for (std::uint32_t sub = 0; sub < bs; sub += recip_dst) {
                    const std::uint32_t n = std::min(recip_dst, bs - sub);
                    tile_regs_acquire();
                    copy_init(dfb_exps);
                    for (std::uint32_t i = 0; i < n; ++i) {
                        copy_tile(dfb_exps, blk + sub + i, i);
                    }
                    copy_init(dfb_recipsumexps);
                    copy_tile(dfb_recipsumexps, 0, recip_dst);
                    mul_binary_tile_init();
                    for (std::uint32_t i = 0; i < n; ++i) {
                        mul_binary_tile(i, recip_dst, i);
                    }
                    tile_regs_commit();
                    dfb_out0_obj.reserve_back(static_cast<uint16_t>(n));
                    tile_regs_wait();
                    for (std::uint32_t i = 0; i < n; ++i) {
                        pack_tile(i, dfb_out0);
                    }
                    tile_regs_release();
                    dfb_out0_obj.push_back(static_cast<uint16_t>(n));
                }
            }
            dfb_exps_obj.pop_front(static_cast<uint16_t>(Wt));
            dfb_recipsumexps_obj.pop_front(1);
        }
#else
        ckl::mul<
            ckl::input(dfb_exps, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
            ckl::input(dfb_recipsumexps, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd),
            ckl::output(dfb_out0, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>(
            ckl::IterationShape::tiles(Wt).block_size(ndst), dfb_exps_obj, dfb_recipsumexps_obj, dfb_out0_obj);
#endif

        // Realign CBs before the next row when Wt does not fill them exactly.
        drain_dfb_pad(dfb_in0_obj, in0_pad);
        cycle_dfb_pad(dfb_exps_obj, exps_pad);
#ifdef FUSED_SCALE_MASK
        cycle_dfb_pad(dfb_scale_mask_obj, scale_mask_pad);
#ifdef NUMERIC_STABLE
        // Without NUMERIC_STABLE, dfb_x aliases dfb_exps; cycling it again would drift it per row.
        cycle_dfb_pad(dfb_x_obj, exps_pad);
#endif
#elif defined(NUMERIC_STABLE) && defined(MASK_PADDED_DATA)
        // dfb_x is a distinct buffer only here; without NUMERIC_STABLE it aliases dfb_exps (already cycled).
        cycle_dfb_pad(dfb_x_obj, exps_pad);
#endif
        if (out0_pad > 0) {
            dfb_out0_obj.reserve_back(static_cast<uint16_t>(out0_pad));
#ifdef ARCH_QUASAR
            dummy_pack(dfb_out0);  // TEN-4746: a real PACR must sit between reserve_back and push_back on Quasar
#endif
            dfb_out0_obj.push_back(static_cast<uint16_t>(out0_pad));  // writer drains, does not write to DRAM
        }
    }  // NCHt loop
    // The scaler tiles are each waited once and reused across the whole NCHt loop; pop them at
    // the end so the CBs are left balanced.
#if defined(ARCH_QUASAR) && !defined(NUMERIC_STABLE)
    // TEN-4746: only the numeric-stable max reduce unpacks dfb_max_scaler; without it the wait_front ->
    // pop_front pair has no UNPACR in between, which the Quasar TDMA guard rejects.
    dummy_unpack(dfb_max_scaler);
#endif
    dfb_max_scaler_obj.pop_front(1);
    dfb_sum_scaler_obj.pop_front(1);
#ifdef FUSED_SCALE_MASK
    dfb_fused_scale_obj.pop_front(1);
#ifndef CAUSAL_MASK
    // A non-causal mask row is waited on the first row of each Ht group and popped when that group
    // completes. A core can start part-way through a group (start_ht) and can stop before the group
    // ends, which leaves the last mask waited but not popped; wait_mask is false exactly in that
    // case, so pop it here to leave the buffer balanced.
    if (!wait_mask) {
        dfb_fused_attn_obj.pop_front(Wt);
        drain_dfb_pad(dfb_fused_attn_obj, attn_pad);
    }
#endif  // !CAUSAL_MASK
#endif  // FUSED_SCALE_MASK
#ifdef MASK_PADDED_DATA
    // The padding mask is a single tile pushed once by the writer and re-waited on the last column
    // tile of every row (by both the fused and the non-fused path); pop it once here so the buffer is
    // left balanced. Wait first: a zero-work core never waited for it.
    dfb_mask_padded_obj.wait_front(1);
    dummy_unpack(dfb_mask_padded);
    dfb_mask_padded_obj.pop_front(1);
#endif
}
