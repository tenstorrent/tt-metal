// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>

#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/softmax.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/sfpu_binary_bcast.h"
#ifndef ARCH_QUASAR
// Unused by this kernel; their SFPU LLKs (int_sum, fill) have no Quasar port, so the headers do not
// compile there. WH/BH keep the includes untouched.
#include "api/compute/eltwise_unary/sfpu_int_sum.h"
#include "api/compute/eltwise_unary/fill.h"
#endif
#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

#include "api/debug/assert.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#ifdef FP32_SFPU_PRE_EXP
constexpr auto max_fp32_mode = ReduceFp32Mode::Accurate;
#else
constexpr auto max_fp32_mode = ReduceFp32Mode::Fast;
#endif
#ifdef FP32_SFPU_POST_EXP
constexpr auto sum_fp32_mode = ReduceFp32Mode::Accurate;
#else
constexpr auto sum_fp32_mode = ReduceFp32Mode::Fast;
#endif

// clang-format off
// 3 Loops in code
// 1: Optional Max value for numerical stability
//      1: (func: apply_fused_scale_mask) Apply optional fused scale mask followed by (func: apply_fused_attn_mask)
//      apply attention mask
//
//      2: (func: pad_input)Pad tile if step 1 is not done, otherwise -inf padding is done by apply
//      attention mask
// 1: Loop till we have parsed all of WT
// 2: Calculate ∑e^x
//      1: (func: apply_fused_scale_mask) Apply optional fused scale mask followed by (func: apply_fused_attn_mask)
//      apply attention mask
//
//      2: (func: pad_input)Pad tile if step 1 is not done, otherwise -inf padding is done by apply
//      attention mask
//
//      3: (func: exp_cb) calculate cb e^x
//
//      4: (func: reduce_cb) Sums across the width dimension to
//      calculate ∑e^x
// 2: Loop till we have parsed all of WT
// 3: Calculate Final value
//      1: (func: apply_fused_scale_mask) Apply optional fused scale mask followed by apply (func:
//      apply_fused_attn_mask)  attention mask
//
//      2: (func: pad_input) Pad tile if step 1 is not done, otherwise -inf
//      padding is done by apply attention mask
//
//      3: (func: exp_cb) calculate cb e^x
//
//      4: (func: apply_recip) Apply_recip
//      e^x * 1/∑e^x
// 2: Loop till we have parsed all of WT
//clang-format on
template <typename InDFB, typename OutDFB>
void apply_fused_scale_mask(
    InDFB& dfb_in_obj, std::uint32_t dfb_fused_scale_mask, OutDFB& dfb_out_obj, std::uint32_t dfb_length_t, std::uint32_t blk);
template <typename InDFB, typename FusedAttnMaskDFB, typename OutDFB, typename MaskPaddedDFB>
void apply_fused_attn_mask(
    InDFB& dfb_in_obj,
    FusedAttnMaskDFB& dfb_fused_attn_mask_obj,
    OutDFB& dfb_out_obj,
    MaskPaddedDFB& dfb_mask_padded_obj,
    std::uint32_t dfb_length_t,
    std::uint32_t blk,
    bool do_mask);
template <typename InDFB, typename OutDFB, typename MaskPaddedDFB>
void pad_input(
    InDFB& dfb_in_obj, OutDFB& dfb_out_obj, MaskPaddedDFB& dfb_mask_padded_obj, std::uint32_t dfb_length_t, std::uint32_t blk);
template <typename InDFB, typename OutDFB>
void exp_cb(InDFB& dfb_in_obj, OutDFB& dfb_out_obj, std::uint32_t dfb_max, std::uint32_t dfb_length_t, std::uint32_t blk);

template <PoolType reduce_type, std::uint32_t dfb_in_id, std::uint32_t dfb_scaler_id, std::uint32_t dfb_prev_out_id, std::uint32_t dfb_out_id, typename InDFB, typename ScalerDFB, typename PrevOutDFB, typename OutDFB>
void reduce_cb(
    InDFB& dfb_in_obj,
    ScalerDFB& dfb_scaler_obj,
    PrevOutDFB& dfb_prev_out_obj,
    OutDFB& dfb_out_obj,
    bool use_prev_reduce,
    std::uint32_t dfb_length_t);
template <typename InDFB, typename RecipDFB, typename OutDFB>
void apply_recip(
    InDFB& dfb_in_obj, RecipDFB& dfb_recip_obj, OutDFB& dfb_out_obj, std::uint32_t dfb_length_t, std::uint32_t blk);

// CB consumers cannot wrap mid-fifo: pops in one cycle must land exactly on fifo_limit.
// After a partial last pass (Wt % dfb_length_t != 0), rd/wr sit at that offset. Push/pop
// `pad` tiles to complete the cycle and return pointers to the CB base before the next stage.
// Kept identical to the copy in softmax.cpp.
template <typename DFB>
ALWI void cycle_dfb_pad(DFB& dfb, std::uint32_t pad) {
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
template <typename DFB>
ALWI void drain_dfb_pad(DFB& dfb, std::uint32_t pad) {
    if (pad == 0) {
        return;
    }
    dfb.wait_front(static_cast<uint16_t>(pad));
#ifdef ARCH_QUASAR
    dummy_unpack(dfb.get_id());  // TEN-4746: a real UNPACR must sit between wait_front and pop_front on Quasar
#endif
    dfb.pop_front(static_cast<uint16_t>(pad));
}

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

#ifdef FP32_SFPU_PRE_EXP
// Dest tiles 0..aux_dst-1 hold data; aux_dst holds a broadcast or mask operand.
constexpr std::uint32_t aux_dst = compute_kernel_lib::DEST_AUTO_LIMIT - 1;

// Copies `len` tiles of in to Dest, applies op(n, t) to Dest tiles 0..n-1 (tiles t..t+n-1 of the pass) and packs them
// to out. Groups stay inside one blk block, so no indexed read or packed group crosses the end of a ring.
template <typename InDFB, typename OutDFB, typename Op>
void sfpu_pass(InDFB& dfb_in_obj, OutDFB& dfb_out_obj, std::uint32_t len, std::uint32_t blk, Op op) {
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    pack_reconfig_data_format(dfb_out);
    for (std::uint32_t cur_blk = 0; cur_blk < len; cur_blk += blk) {
        const std::uint32_t rem = (cur_blk + blk > len) ? (len - cur_blk) : blk;
        dfb_in_obj.wait_front(static_cast<uint16_t>(rem));
        for (std::uint32_t sub = 0; sub < rem; sub += aux_dst) {
            const std::uint32_t n = (sub + aux_dst > rem) ? (rem - sub) : aux_dst;
            tile_regs_acquire();
            reconfig_data_format_srca(dfb_in);
            copy_init(dfb_in);
            for (std::uint32_t i = 0; i < n; ++i) {
                copy_tile(dfb_in, sub + i, i);
            }
            op(n, cur_blk + sub);
            tile_regs_commit();
            dfb_out_obj.reserve_back(static_cast<uint16_t>(n));
            tile_regs_wait();
            for (std::uint32_t i = 0; i < n; ++i) {
                pack_tile(i, dfb_out);
            }
            tile_regs_release();
            dfb_out_obj.push_back(static_cast<uint16_t>(n));
        }
        dfb_in_obj.pop_front(static_cast<uint16_t>(rem));
    }
}

// Dest tile `dst` += the padding mask (-inf past the last valid column).
template <typename MaskPaddedDFB>
ALWI void sfpu_add_mask_padded(MaskPaddedDFB& dfb_mask_padded_obj, std::uint32_t dst) {
    const std::uint32_t dfb_mask_padded = dfb_mask_padded_obj.get_id();
    dfb_mask_padded_obj.wait_front(1);
    reconfig_data_format_srca(dfb_mask_padded);
    copy_init(dfb_mask_padded);
    copy_tile(dfb_mask_padded, 0, aux_dst);
    sfpu_bcast_row_init();
    sfpu_add_bcast_row(dst, aux_dst);
}

// Column 0 of Dest tile `col_dst` spread across all 32 columns of Dest tile `out_dst` (0 + bcast_col(col)), so the
// per-tile steps can use a plain elementwise SFPU op instead of rebuilding the column broadcast for every tile.
ALWI void broadcast_col_to_full(std::uint32_t out_dst, std::uint32_t col_dst) {
    fill_tile_init();
    fill_tile(out_dst, 0.0f);
    sfpu_bcast_col_init();
    sfpu_add_bcast_col(out_dst, col_dst);
}

// Replaces the 1-tile column vector at the front of `dfb` (column 0 valid) with the full broadcast tile.
template <typename DFB>
ALWI void broadcast_col_in_place(DFB& dfb_obj) {
    const std::uint32_t dfb = dfb_obj.get_id();
    dfb_obj.wait_front(1);
    reconfig_data_format_srca(dfb);
    pack_reconfig_data_format(dfb);
    tile_regs_acquire();
    copy_init(dfb);
    copy_tile(dfb, 0, 1);
    broadcast_col_to_full(0, 1);
    tile_regs_commit();
    dfb_obj.pop_front(1);
    dfb_obj.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, dfb);
    tile_regs_release();
    dfb_obj.push_back(1);
}

// Dest tiles 0..n-1 = exp(x - max), the max a full broadcast tile (see broadcast_col_in_place), loaded to aux_dst.
ALWI void sub_max_exp([[maybe_unused]] std::uint32_t dfb_max, std::uint32_t n) {
#ifdef NUMERIC_STABLE
    reconfig_data_format_srca(dfb_max);
    copy_init(dfb_max);
    copy_tile(dfb_max, 0, aux_dst);
    sub_binary_tile_init();
    for (std::uint32_t i = 0; i < n; ++i) {
        sub_binary_tile(i, aux_dst, i);
    }
#endif
    exp_tile_init<EXP_APPROX>();
    for (std::uint32_t i = 0; i < n; ++i) {
#ifdef NUMERIC_STABLE
        exp_sub_max_tile(i);
#else
        exp_tile<EXP_APPROX>(i);
#endif
    }
}

// Sum pass: exp(x - max) of one pass of the row, summed in Dest without writing the exps out. The elementwise sum
// 0 + e0 + e1 + ... (the reduce fold's order) is carried between Dest groups through dfb_acc; on the pass's last group
// it is reduced along the row and added to the earlier passes' sum, which dfb_pass_sum carries, as reduce_cb does.
template <typename InDFB, typename AccDFB, typename PassSumDFB>
void exp_sum_pass(
    InDFB& dfb_in_obj,
    AccDFB& dfb_acc_obj,
    PassSumDFB& dfb_pass_sum_obj,
    std::uint32_t dfb_max,
    std::uint32_t len,
    std::uint32_t blk,
    bool use_prev) {
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_acc = dfb_acc_obj.get_id();
    const std::uint32_t dfb_pass_sum = dfb_pass_sum_obj.get_id();
    pack_reconfig_data_format(dfb_acc);
    for (std::uint32_t cur_blk = 0; cur_blk < len; cur_blk += blk) {
        const std::uint32_t rem = (cur_blk + blk > len) ? (len - cur_blk) : blk;
        dfb_in_obj.wait_front(static_cast<uint16_t>(rem));
        for (std::uint32_t sub = 0; sub < rem; sub += aux_dst) {
            const std::uint32_t n = (sub + aux_dst > rem) ? (rem - sub) : aux_dst;
            const bool first = cur_blk + sub == 0;
            const bool last = cur_blk + sub + n == len;
            tile_regs_acquire();
            reconfig_data_format_srca(dfb_in);
            copy_init(dfb_in);
            for (std::uint32_t i = 0; i < n; ++i) {
                copy_tile(dfb_in, sub + i, i);
            }
            sub_max_exp(dfb_max, n);
            // aux_dst is free once the max is subtracted: it holds the running sum.
            if (first) {
                fill_tile_init();
                fill_tile(aux_dst, 0.0f);
            } else {
                dfb_acc_obj.wait_front(1);
                reconfig_data_format_srca(dfb_acc);
                copy_init(dfb_acc);
                copy_tile(dfb_acc, 0, aux_dst);
                dfb_acc_obj.pop_front(1);
            }
            add_binary_tile_init();
            for (std::uint32_t i = 0; i < n; ++i) {
                add_binary_tile(aux_dst, i, aux_dst);
            }
            if (last) {
                sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
                sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(aux_dst, 1, 1);
                if (use_prev) {
                    dfb_pass_sum_obj.wait_front(1);
                    reconfig_data_format_srca(dfb_pass_sum);
                    copy_init(dfb_pass_sum);
                    copy_tile(dfb_pass_sum, 0, 0);
                    dfb_pass_sum_obj.pop_front(1);
                    add_binary_tile_init();
                    add_binary_tile(aux_dst, 0, aux_dst);  // this pass + earlier passes, as reduce_cb
                }
            }
            tile_regs_commit();
            if (last) {
                dfb_pass_sum_obj.reserve_back(1);
            } else {
                dfb_acc_obj.reserve_back(1);
            }
            tile_regs_wait();
            pack_tile(aux_dst, last ? dfb_pass_sum : dfb_acc);
            tile_regs_release();
            if (last) {
                dfb_pass_sum_obj.push_back(1);
            } else {
                dfb_acc_obj.push_back(1);
            }
        }
        dfb_in_obj.pop_front(static_cast<uint16_t>(rem));
    }
}

// Output pass: exp(x - max) * (1/sum) in one Dest pass, 1/sum a full broadcast tile, packed straight to the output.
template <typename InDFB, typename RecipDFB, typename OutDFB>
void exp_recip_pass(
    InDFB& dfb_in_obj, RecipDFB& dfb_recip_obj, OutDFB& dfb_out_obj, std::uint32_t dfb_max, std::uint32_t len, std::uint32_t blk) {
    const std::uint32_t dfb_recip = dfb_recip_obj.get_id();
    dfb_recip_obj.wait_front(1);
    sfpu_pass(dfb_in_obj, dfb_out_obj, len, blk, [dfb_max, dfb_recip](std::uint32_t n, std::uint32_t) {
        sub_max_exp(dfb_max, n);
        reconfig_data_format_srca(dfb_recip);
        copy_init(dfb_recip);
        copy_tile(dfb_recip, 0, aux_dst);
        mul_binary_tile_init();
        for (std::uint32_t i = 0; i < n; ++i) {
            mul_binary_tile(i, aux_dst, i);
        }
    });
}
#endif

// for scale+mask+softmax:
// bcast HW (mul by 1 tile)  example: (  [2,1,1024,64] * [1,1,32,32]  )
// bcast add H               example: ( [2,1,1024,64] + [2,1,32,64] ) (bcast W -> H)
// Note that the attention mask will not fit in L1 for the entire tensor
// The buffer for the att mask is currently sized as (1t,Wt) so we only reuse it for one HtWt-sized batch of x
// then read another Wt tiles of mask for the next batch
template <typename InDFB, typename OutDFB>
void apply_fused_scale_mask(
    InDFB& dfb_in_obj, std::uint32_t dfb_fused_scale_mask, OutDFB& dfb_out_obj, std::uint32_t dfb_length_t, std::uint32_t blk) {
    // Requirements:
    //   dfb_length_t of dfb_in and dfb_out are the same.
    //   A partial final block (dfb_length_t not a multiple of blk) is handled by clamping rem below.
#ifdef FP32_SFPU_PRE_EXP
    // The scale stays parked in an SFPU register until exp_tile_init clobbers it, so load it on every pass.
    tile_regs_acquire();
    reconfig_data_format_srca(dfb_fused_scale_mask);
    copy_init(dfb_fused_scale_mask);
    copy_tile(dfb_fused_scale_mask, 0, 0);
    sfpu_bcast_scalar_init();
    sfpu_bcast_scalar_load(0);
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
    sfpu_pass(dfb_in_obj, dfb_out_obj, dfb_length_t, blk, [](std::uint32_t n, std::uint32_t) {
        for (std::uint32_t i = 0; i < n; ++i) {
            sfpu_mul_bcast_scalar(i);
        }
    });
#else
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    reconfig_data_format(dfb_in, dfb_fused_scale_mask);
    pack_reconfig_data_format(dfb_out);
#ifdef ARCH_QUASAR
    // Quasar: the packer's L1 destination (BFD) is baked by pack_init; pack_reconfig_data_format only
    // reprograms the format gasket. Retarget it, else pack_tile keeps writing into the previous output
    // ring and this DFB is never written (all-zero output).
    pack_init(dfb_out);
#endif
    mul_bcast_scalar_init(dfb_in, dfb_fused_scale_mask);
    for (std::uint32_t cur_blk = 0; cur_blk < dfb_length_t; cur_blk += blk) {
        const std::uint32_t rem = (cur_blk + blk > dfb_length_t) ? (dfb_length_t - cur_blk) : blk;
        tile_regs_acquire();
        dfb_in_obj.wait_front(static_cast<uint16_t>(rem));
        dfb_out_obj.reserve_back(static_cast<uint16_t>(rem));
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            mul_tiles_bcast_scalar(dfb_in, dfb_fused_scale_mask, cur_dst, 0, cur_dst);
        }
        tile_regs_wait();
        tile_regs_commit();
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            pack_tile(cur_dst, dfb_out);
        }
        dfb_out_obj.push_back(static_cast<uint16_t>(rem));
        dfb_in_obj.pop_front(static_cast<uint16_t>(rem));
        tile_regs_release();
    }
#endif
}
template <typename InDFB, typename FusedAttnMaskDFB, typename OutDFB, typename MaskPaddedDFB>
void apply_fused_attn_mask(
    InDFB& dfb_in_obj,
    FusedAttnMaskDFB& dfb_fused_attn_mask_obj,
    OutDFB& dfb_out_obj,
    MaskPaddedDFB& dfb_mask_padded_obj,
    std::uint32_t dfb_length_t,
    std::uint32_t blk,
    bool do_mask) {
#ifdef FP32_SFPU_PRE_EXP
    // The reader pushes the pass's mask tiles with its input tiles, so the whole pass of mask is in the ring by now.
    const std::uint32_t dfb_fused_attn_mask = dfb_fused_attn_mask_obj.get_id();
    dfb_fused_attn_mask_obj.wait_front(static_cast<uint16_t>(dfb_length_t));
    sfpu_pass(dfb_in_obj, dfb_out_obj, dfb_length_t, blk, [&](std::uint32_t n, std::uint32_t t) {
        reconfig_data_format_srca(dfb_fused_attn_mask);
        for (std::uint32_t i = 0; i < n; ++i) {
            copy_init(dfb_fused_attn_mask);
            copy_tile(dfb_fused_attn_mask, t + i, aux_dst);
#ifdef CAUSAL_MASK
            add_binary_tile_init();
            add_binary_tile(i, aux_dst, i);
#else
            sfpu_bcast_row_init();
            sfpu_add_bcast_row(i, aux_dst);
#endif
        }
        if (do_mask && t + n == dfb_length_t) {
            sfpu_add_mask_padded(dfb_mask_padded_obj, n - 1);
        }
    });
    dfb_fused_attn_mask_obj.pop_front(static_cast<uint16_t>(dfb_length_t));
#else
    constexpr auto dfb_mask_padded = dfb::mask_padded;
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_fused_attn_mask = dfb_fused_attn_mask_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    reconfig_data_format(dfb_in, dfb_fused_attn_mask);
    pack_reconfig_data_format(dfb_out);
#ifdef ARCH_QUASAR
    // Quasar: the packer's L1 destination (BFD) is baked by pack_init; pack_reconfig_data_format only
    // reprograms the format gasket. Retarget it, else pack_tile keeps writing into the previous output
    // ring and this DFB is never written (all-zero output).
    pack_init(dfb_out);
#endif
#ifdef CAUSAL_MASK
    add_init(dfb_in, dfb_fused_attn_mask);
#else
    add_bcast_rows_init(dfb_in, dfb_fused_attn_mask);
#endif
    for (std::uint32_t cur_blk = 0; cur_blk < dfb_length_t; cur_blk += blk) {
        const std::uint32_t rem = (cur_blk + blk > dfb_length_t) ? (dfb_length_t - cur_blk) : blk;
        tile_regs_acquire();
        tile_regs_wait();
        dfb_in_obj.wait_front(static_cast<uint16_t>(rem));
        dfb_fused_attn_mask_obj.wait_front(static_cast<uint16_t>(rem));  // cumulative wait for up to wt tiles
        dfb_out_obj.reserve_back(static_cast<uint16_t>(rem));
#ifdef CAUSAL_MASK
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            add_tiles(dfb_in, dfb_fused_attn_mask, cur_dst, cur_dst, cur_dst);  // tile *= 1/(sum(exp(x)))
        }
#else
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            add_tiles_bcast_rows(dfb_in, dfb_fused_attn_mask, cur_dst, cur_dst, cur_dst);
        }
#endif
        if (do_mask && cur_blk + rem == dfb_length_t) {
            // add mask to the last register to pad with -inf
            reconfig_data_format_srca(dfb_mask_padded);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                dfb_mask_padded);
            dfb_mask_padded_obj.wait_front(1);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                dfb_mask_padded, 0 /*in_tile_index*/, rem - 1);
        }
        tile_regs_commit();
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            pack_tile(cur_dst, dfb_out);
        }
        dfb_out_obj.push_back(static_cast<uint16_t>(rem));
        dfb_in_obj.pop_front(static_cast<uint16_t>(rem));
        dfb_fused_attn_mask_obj.pop_front(static_cast<uint16_t>(rem));
        tile_regs_release();
    }
#endif
}

// applies pad to the last pass cb if needed
template <typename InDFB, typename OutDFB, typename MaskPaddedDFB>
void pad_input(
    InDFB& dfb_in_obj, OutDFB& dfb_out_obj, MaskPaddedDFB& dfb_mask_padded_obj, std::uint32_t dfb_length_t, std::uint32_t blk) {
#ifdef FP32_SFPU_PRE_EXP
    sfpu_pass(dfb_in_obj, dfb_out_obj, dfb_length_t, blk, [&](std::uint32_t n, std::uint32_t t) {
        if (t + n == dfb_length_t) {
            sfpu_add_mask_padded(dfb_mask_padded_obj, n - 1);
        }
    });
#else
    constexpr auto dfb_mask_padded = dfb::mask_padded;
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    reconfig_data_format(dfb_in, dfb_mask_padded);
    pack_reconfig_data_format(dfb_out);
#ifdef ARCH_QUASAR
    // Quasar: the packer's L1 destination (BFD) is baked by pack_init; pack_reconfig_data_format only
    // reprograms the format gasket. Retarget it, else pack_tile keeps writing into the previous output
    // ring and this DFB is never written (all-zero output).
    pack_init(dfb_out);
#endif
    copy_init(dfb_in);  // need to copy from CB to DST to be able to run sfpu math
    for (std::uint32_t cur_blk = 0; cur_blk < dfb_length_t; cur_blk += blk) {
        const std::uint32_t rem = (cur_blk + blk > dfb_length_t) ? (dfb_length_t - cur_blk) : blk;
        tile_regs_acquire();
        dfb_in_obj.wait_front(static_cast<uint16_t>(rem));
        dfb_out_obj.reserve_back(static_cast<uint16_t>(rem));
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            if (cur_dst == rem - 1 && cur_blk + rem == dfb_length_t) {
                add_init(dfb_in, dfb_mask_padded);
                dfb_mask_padded_obj.wait_front(1);
                add_tiles(dfb_in, dfb_mask_padded, cur_dst, 0, cur_dst);
            } else {
                copy_tile(dfb_in, cur_dst, cur_dst);
            }
        }
        tile_regs_wait();
        tile_regs_commit();
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            pack_tile(cur_dst, dfb_out);
        }
        dfb_out_obj.push_back(static_cast<uint16_t>(rem));
        dfb_in_obj.pop_front(static_cast<uint16_t>(rem));
        tile_regs_release();
    }
#endif
}

template <typename InDFB, typename OutDFB>
void exp_cb(InDFB& dfb_in_obj, OutDFB& dfb_out_obj, std::uint32_t dfb_max, const std::uint32_t dfb_length_t, std::uint32_t blk) {
    // requirements:
    //   dfb_length_t of dfb_in and dfb_out are the same.
    //   Calculates e^dfb_in for dfb_length_t num of tiles
    //      Also if numeric stable calcs e^(dfb_in- BCASTCOL(dfb_max))
    //   A partial final block (dfb_length_t not a multiple of blk) is handled by clamping rem below.
#ifdef FP32_SFPU_PRE_EXP
    // With FP32_SFPU_POST_EXP the passes run exp_sum_pass / exp_recip_pass instead.
    sfpu_pass(dfb_in_obj, dfb_out_obj, dfb_length_t, blk, [dfb_max](std::uint32_t n, std::uint32_t) {
        sub_max_exp(dfb_max, n);
    });
#else
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    reconfig_data_format_srca(dfb_in);
    pack_reconfig_data_format(dfb_out);
#ifdef ARCH_QUASAR
    // Quasar: the packer's L1 destination (BFD) is baked by pack_init; pack_reconfig_data_format only
    // reprograms the format gasket. Retarget it, else pack_tile keeps writing into the previous output
    // ring and this DFB is never written (all-zero output).
    pack_init(dfb_out);
#endif
#ifdef NUMERIC_STABLE
    reconfig_data_format_srcb(dfb_max);
    sub_bcast_cols_init(dfb_in, dfb_max);
#else
    copy_init(dfb_in);  // need to copy from CB to DST to be able to run sfpu math
#endif
    exp_tile_init<EXP_APPROX>();
    for (std::uint32_t cur_blk = 0; cur_blk < dfb_length_t; cur_blk += blk) {
        const std::uint32_t rem = (cur_blk + blk > dfb_length_t) ? (dfb_length_t - cur_blk) : blk;
        dfb_in_obj.wait_front(static_cast<uint16_t>(rem));
        dfb_out_obj.reserve_back(static_cast<uint16_t>(rem));
        tile_regs_acquire();
#ifdef NUMERIC_STABLE
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            sub_tiles_bcast_cols(dfb_in, dfb_max, cur_dst, 0, cur_dst);
        }
#else
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            copy_tile(dfb_in, cur_dst, cur_dst);
        }
#endif
        dfb_in_obj.pop_front(static_cast<uint16_t>(rem));
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
#ifdef NUMERIC_STABLE
            exp_sub_max_tile(cur_dst);
#else
            exp_tile<EXP_APPROX>(cur_dst);  // exp on DST[0]
#endif
        }
        tile_regs_wait();
        tile_regs_commit();
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            pack_tile(cur_dst, dfb_out);
        }
        dfb_out_obj.push_back(static_cast<uint16_t>(rem));
        tile_regs_release();
    }
#endif
}

template <PoolType reduce_type, std::uint32_t dfb_in_id, std::uint32_t dfb_scaler_id, std::uint32_t dfb_prev_out_id, std::uint32_t dfb_out_id, typename InDFB, typename ScalerDFB, typename PrevOutDFB, typename OutDFB>
void reduce_cb(
    InDFB& dfb_in_obj,
    ScalerDFB& dfb_scaler_obj,
    PrevOutDFB& dfb_prev_out_obj,
    OutDFB& dfb_out_obj,
    bool use_prev_reduce,
    std::uint32_t dfb_length_t) {
    ASSERT(dfb_prev_out_obj.get_id() == dfb_prev_out_id);
    // Single reduce call with lambda that conditionally accumulates
#ifdef ARCH_QUASAR
    // Quasar: reduce_init programs only the reduce edge mask (llk_pack_reduce_mask_config ignores ocb), so
    // the helper's pack_tile would land in the previous output ring. Retarget the packer to the reduce output.
    pack_init(dfb_out_id);
#endif
    compute_kernel_lib::reduce<
        reduce_type,
        ReduceDim::REDUCE_ROW,
        dfb_in_id,
        dfb_scaler_id,
        dfb_out_id,
        compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        reduce_type == PoolType::MAX ? max_fp32_mode : sum_fp32_mode>(
        dfb_in_obj,
        dfb_scaler_obj,
        dfb_out_obj,
        compute_kernel_lib::ReduceInputBlockShape::row(dfb_length_t),
        compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
        compute_kernel_lib::NoAccumulation{},
        // PostReduceOp: conditionally accumulate with previous result
        [use_prev_reduce, &dfb_prev_out_obj](std::uint32_t) {
            if (use_prev_reduce) {
                // At this point, DST[0] contains the current reduce result
                // Load previous result into DST[1] and accumulate
                dfb_prev_out_obj.wait_front(1);
                reconfig_data_format_srca(dfb_prev_out_id);
                copy_init(dfb_prev_out_id);
                copy_tile(dfb_prev_out_id, 0, 1);

                // Accumulate based on reduce type
                if constexpr (reduce_type == PoolType::MAX) {
                    binary_max_tile_init();
                    binary_max_tile(0, 1, 0);  // max(DST[0], DST[1]) -> DST[0]
                } else {
                    // SUM reduction
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);  // add(DST[0], DST[1]) -> DST[0]
                }

                dfb_prev_out_obj.pop_front(1);
            }
            // If !use_prev_reduce, lambda is no-op (compiles away)
        });
}

template <PoolType reduce_type, std::uint32_t dfb_in_id, std::uint32_t dfb_scaler_id, std::uint32_t dfb_ping_a, std::uint32_t dfb_ping_b, typename InDFB, typename ScalerDFB, typename PingADFB, typename PingBDFB>
ALWI void reduce_dfb_pass(
    InDFB& dfb_in_obj,
    ScalerDFB& dfb_scaler_obj,
    PingADFB& dfb_ping_a_obj,
    PingBDFB& dfb_ping_b_obj,
    std::uint32_t cur_pass,
    bool use_prev_reduce,
    std::uint32_t dfb_length_t) {
    ASSERT(dfb_in_obj.get_id() == dfb_in_id);
    ASSERT(dfb_scaler_obj.get_id() == dfb_scaler_id);
    ASSERT(dfb_ping_a_obj.get_id() == dfb_ping_a);
    ASSERT(dfb_ping_b_obj.get_id() == dfb_ping_b);
    if ((cur_pass & 1) == 0) {
        reduce_cb<reduce_type, dfb_in_id, dfb_scaler_id, dfb_ping_b, dfb_ping_a>(
            dfb_in_obj, dfb_scaler_obj, dfb_ping_b_obj, dfb_ping_a_obj, use_prev_reduce, dfb_length_t);
    } else {
        reduce_cb<reduce_type, dfb_in_id, dfb_scaler_id, dfb_ping_a, dfb_ping_b>(
            dfb_in_obj, dfb_scaler_obj, dfb_ping_a_obj, dfb_ping_b_obj, use_prev_reduce, dfb_length_t);
    }
}

template <typename InDFB, typename RecipDFB, typename OutDFB>
void apply_recip(
    InDFB& dfb_in_obj, RecipDFB& dfb_recip_obj, OutDFB& dfb_out_obj, std::uint32_t dfb_length_t, std::uint32_t blk) {
    // FP32_SFPU_POST_EXP runs exp_recip_pass instead.
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_recip = dfb_recip_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    reconfig_data_format(dfb_in, dfb_recip);
    pack_reconfig_data_format(dfb_out);
#ifdef ARCH_QUASAR
    // Quasar: the packer's L1 destination (BFD) is baked by pack_init; pack_reconfig_data_format only
    // reprograms the format gasket. Retarget it, else pack_tile keeps writing into the previous output
    // ring and this DFB is never written (all-zero output).
    pack_init(dfb_out);
#endif
    dfb_recip_obj.wait_front(1);
    mul_bcast_cols_init(dfb_in, dfb_recip);
    for (std::uint32_t cur_blk = 0; cur_blk < dfb_length_t; cur_blk += blk) {
        const std::uint32_t rem = (cur_blk + blk > dfb_length_t) ? (dfb_length_t - cur_blk) : blk;
        dfb_in_obj.wait_front(static_cast<uint16_t>(rem));
        tile_regs_acquire();
        tile_regs_wait();
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            mul_tiles_bcast_cols(dfb_in, dfb_recip, cur_dst, 0, cur_dst);
        }
        tile_regs_commit();
        dfb_out_obj.reserve_back(static_cast<uint16_t>(rem));
        for (std::uint32_t cur_dst = 0; cur_dst < rem; cur_dst++) {
            pack_tile(cur_dst, dfb_out);
        }
        dfb_in_obj.pop_front(static_cast<uint16_t>(rem));
        dfb_out_obj.push_back(static_cast<uint16_t>(rem));
        tile_regs_release();
    }
}

void kernel_main() {
    const std::uint32_t NCHt = get_arg(args::num_rows);
    const std::uint32_t Wt = get_arg(args::Wt);
    const std::uint32_t blk = get_arg(args::blk);
    const bool mask_padded_data = get_arg(args::mask_padded_data) == 1;
    const std::uint32_t dfb_length_t = get_arg(args::dfb_length);

    // reserve one tile for zeros on dfb_in2
    // We only do the reserve for the intermediates once and use pack_tile
    // So effectively these are used as pre-allocated arrays
    // Note that the entire W dimension must fit in the intermed0 CB for this kernel to be correct
    constexpr auto dfb_max_scaler = dfb::max_scaler;
    constexpr auto dfb_sum_scaler = dfb::sum_scaler;
    constexpr auto dfb_exps = dfb::exps;
    constexpr auto dfb_sumexps = dfb::recip_sum_exps;
    constexpr auto dfb_prev_reduce = dfb::prev_reduce;
    constexpr auto dfb_in0 = dfb::in0;
    constexpr auto dfb_out0 = dfb::out0;
    constexpr auto dfb_x = dfb::x;
    constexpr auto dfb_recip = dfb::recip;
    constexpr auto dfb_mask_padded = dfb::mask_padded;
#ifdef FUSED_SCALE_MASK
    // fused_scale/fused_attn/scale_mask are bound only on the fused scale-mask path.
    constexpr auto dfb_fused_scale = dfb::fused_scale;
    constexpr auto dfb_fused_attn = dfb::fused_attn;
    constexpr auto dfb_scale_mask = dfb::scale_mask;
#endif
    DataflowBuffer dfb_max_scaler_obj(dfb_max_scaler);
    DataflowBuffer dfb_sum_scaler_obj(dfb_sum_scaler);
    DataflowBuffer dfb_exps_obj(dfb_exps);
    DataflowBuffer dfb_sumexps_obj(dfb_sumexps);
    DataflowBuffer dfb_prev_reduce_obj(dfb_prev_reduce);
    DataflowBuffer dfb_in0_obj(dfb_in0);
    DataflowBuffer dfb_out0_obj(dfb_out0);
    DataflowBuffer dfb_x_obj(dfb_x);
    DataflowBuffer dfb_recip_obj(dfb_recip);
    DataflowBuffer dfb_mask_padded_obj(dfb_mask_padded);
#ifdef FUSED_SCALE_MASK
    DataflowBuffer dfb_fused_scale_obj(dfb_fused_scale);
    DataflowBuffer dfb_fused_attn_obj(dfb_fused_attn);
    DataflowBuffer dfb_scale_mask_obj(dfb_scale_mask);
#endif
    compute_kernel_hw_startup(dfb_in0, dfb_max_scaler, dfb_exps);
    reconfig_data_format_srca(dfb_mask_padded);
    copy_init(dfb_mask_padded);

    dfb_max_scaler_obj.wait_front(1);  // comes from the reader
    dfb_sum_scaler_obj.wait_front(1);  // comes from the reader

#ifdef FUSED_SCALE_MASK
    dfb_fused_scale_obj.wait_front(1);
#endif

    const std::uint32_t num_dfb_passes = 1 + ((Wt - 1) / dfb_length_t);  // ceiling divide
    // Ping-pong reduce outputs: odd num_dfb_passes -> dfb_max/dfb_sumexps, even -> dfb_prev_max/dfb_prev_reduce
#ifdef NUMERIC_STABLE
    constexpr auto dfb_max = dfb::max;
    // dfb_prev_max is only ever referenced on this numeric-stable path (both here and in the
    // reduce_dfb_pass<> calls below), so it is scoped to this #ifdef along with dfb_max.
    constexpr auto dfb_prev_max = dfb::prev_max;
    const std::uint32_t dfb_max_final = ((num_dfb_passes & 1) != 0) ? static_cast<std::uint32_t>(dfb_max) : static_cast<std::uint32_t>(dfb_prev_max);
    DataflowBuffer dfb_max_obj(dfb_max);
    DataflowBuffer dfb_prev_max_obj(dfb_prev_max);
    auto& dfb_max_final_obj = ((num_dfb_passes & 1) != 0) ? dfb_max_obj : dfb_prev_max_obj;
#else
    // dfb_max is only consumed on the numeric-stable path; exp_cb ignores its dfb_max argument otherwise. Bind
    // the unused slot to a valid DFB (dfb_exps) so the handle resolves without dfb_max (c_8) being allocated.
    const std::uint32_t dfb_max_final = dfb_exps;
#endif
#ifdef FP32_SFPU_POST_EXP
    // exp_sum_pass carries the running sum through dfb_sumexps and each pass's row sum through dfb_prev_reduce.
    const std::uint32_t dfb_sum_final = dfb_prev_reduce;
    auto& dfb_sum_final_obj = dfb_prev_reduce_obj;
#else
    const std::uint32_t dfb_sum_final = ((num_dfb_passes & 1) != 0) ? static_cast<std::uint32_t>(dfb_sumexps) : static_cast<std::uint32_t>(dfb_prev_reduce);
    auto& dfb_sum_final_obj = ((num_dfb_passes & 1) != 0) ? dfb_sumexps_obj : dfb_prev_reduce_obj;
#endif
    // Tiles needed after Wt to finish each CB's cycle, named for the capacity they align.
    // The streamed CBs all share dfb_length_t; the reader pushes dfb_in0/dfb_fused_attn's pad.
    const std::uint32_t stream_pad = (dfb_length_t - (Wt % dfb_length_t)) % dfb_length_t;
    // out0 is sized 2*blk; pad so multi-row cores realign (writer drains the same count).
    // Uniform blk blocks tile 2*blk exactly, so a Wt that blk divides needs no realignment.
    const std::uint32_t out0_pad = (blk > 0 && (Wt % blk) != 0) ? (((blk * 2) - (Wt % (blk * 2))) % (blk * 2)) : 0;

    // First loop is to parse and find the sum
    const std::uint32_t dst0 = 0;

    for (std::uint32_t ncht = 0; ncht < NCHt; ncht++) {
        // This and all inner loops are for parsing the length of Wt in terms of chunks of the width that can fit in the
        // cb This specific loop is for generaating the sum
        // reads through and finds the max value
        bool use_prev_reduce = false;
        std::uint32_t length_left_t = Wt;
        std::uint32_t cur_dfb_length_t = dfb_length_t;
#ifdef NUMERIC_STABLE
        /*
         * --------------------------------------------------------
         * --------------------------------------------------------
         * ------------------Calcualte max of input values---------
         * --------------------------------------------------------
         * --------------------------------------------------------
         */
        for (std::uint32_t cur_pass = 0; cur_pass < num_dfb_passes; cur_pass++) {
            const bool do_mask = mask_padded_data && (cur_pass == num_dfb_passes - 1);
#ifdef FUSED_SCALE_MASK
            apply_fused_scale_mask(dfb_in0_obj, dfb_fused_scale, dfb_scale_mask_obj, cur_dfb_length_t, blk);
            apply_fused_attn_mask(
                dfb_scale_mask_obj, dfb_fused_attn_obj, dfb_x_obj, dfb_mask_padded_obj, cur_dfb_length_t, blk, do_mask);
            reduce_dfb_pass<PoolType::MAX, dfb_x, dfb_max_scaler, dfb_max, dfb_prev_max>(
                dfb_x_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_prev_max_obj, cur_pass, use_prev_reduce, cur_dfb_length_t);
#else
            if (do_mask && cur_pass == num_dfb_passes - 1) {
                pad_input(dfb_in0_obj, dfb_x_obj, dfb_mask_padded_obj, cur_dfb_length_t, blk);
                reduce_dfb_pass<PoolType::MAX, dfb_x, dfb_max_scaler, dfb_max, dfb_prev_max>(
                    dfb_x_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_prev_max_obj, cur_pass, use_prev_reduce, cur_dfb_length_t);
            } else {
                reduce_dfb_pass<PoolType::MAX, dfb_in0, dfb_max_scaler, dfb_max, dfb_prev_max>(
                    dfb_in0_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_prev_max_obj, cur_pass, use_prev_reduce, cur_dfb_length_t);
            }
#endif
            use_prev_reduce = true;
            length_left_t -= cur_dfb_length_t;
            cur_dfb_length_t = std::min(cur_dfb_length_t, length_left_t);
        }
        // Finish the CB cycle so the next stage starts at fifo base (see realign helpers).
        drain_dfb_pad(dfb_in0_obj, stream_pad);
#ifdef FUSED_SCALE_MASK
        drain_dfb_pad(dfb_fused_attn_obj, stream_pad);
        cycle_dfb_pad(dfb_scale_mask_obj, stream_pad);
        cycle_dfb_pad(dfb_x_obj, stream_pad);
#else
        if (mask_padded_data) {
            cycle_dfb_pad(dfb_x_obj, stream_pad);
        }
#endif
        use_prev_reduce = false;
        length_left_t = Wt;
        cur_dfb_length_t = dfb_length_t;
#endif
#ifdef NUMERIC_STABLE
#ifdef FP32_SFPU_PRE_EXP
        broadcast_col_in_place(dfb_max_final_obj);
#endif
        dfb_max_final_obj.wait_front(1);
#endif

        /*
         * --------------------------------------------------------
         * --------------------------------------------------------
         * ------------------Calcualte sum of exp values-----------
         * --------------------------------------------------------
         * --------------------------------------------------------
         */
        for (std::uint32_t cur_pass = 0; cur_pass < num_dfb_passes; cur_pass++) {
            const bool do_mask = mask_padded_data && (cur_pass == num_dfb_passes - 1);
#ifdef FUSED_SCALE_MASK
            apply_fused_scale_mask(dfb_in0_obj, dfb_fused_scale, dfb_scale_mask_obj, cur_dfb_length_t, blk);
            apply_fused_attn_mask(
                dfb_scale_mask_obj, dfb_fused_attn_obj, dfb_x_obj, dfb_mask_padded_obj, cur_dfb_length_t, blk, do_mask);
#ifdef FP32_SFPU_POST_EXP
            exp_sum_pass(
                dfb_x_obj, dfb_sumexps_obj, dfb_prev_reduce_obj, dfb_max_final, cur_dfb_length_t, blk, use_prev_reduce);
#else
            exp_cb(dfb_x_obj, dfb_exps_obj, dfb_max_final, cur_dfb_length_t, blk);
            reduce_dfb_pass<PoolType::SUM, dfb_exps, dfb_sum_scaler, dfb_sumexps, dfb_prev_reduce>(
                dfb_exps_obj, dfb_sum_scaler_obj, dfb_sumexps_obj, dfb_prev_reduce_obj, cur_pass, use_prev_reduce, cur_dfb_length_t);
#endif
#else
            if (do_mask && cur_pass == num_dfb_passes - 1) {
                pad_input(dfb_in0_obj, dfb_x_obj, dfb_mask_padded_obj, cur_dfb_length_t, blk);
#ifdef FP32_SFPU_POST_EXP
                exp_sum_pass(
                    dfb_x_obj, dfb_sumexps_obj, dfb_prev_reduce_obj, dfb_max_final, cur_dfb_length_t, blk, use_prev_reduce);
#else
                exp_cb(dfb_x_obj, dfb_exps_obj, dfb_max_final, cur_dfb_length_t, blk);
                reduce_dfb_pass<PoolType::SUM, dfb_exps, dfb_sum_scaler, dfb_sumexps, dfb_prev_reduce>(
                    dfb_exps_obj, dfb_sum_scaler_obj, dfb_sumexps_obj, dfb_prev_reduce_obj, cur_pass, use_prev_reduce, cur_dfb_length_t);
#endif
            } else {
#ifdef FP32_SFPU_POST_EXP
                exp_sum_pass(
                    dfb_in0_obj, dfb_sumexps_obj, dfb_prev_reduce_obj, dfb_max_final, cur_dfb_length_t, blk, use_prev_reduce);
#else
                exp_cb(dfb_in0_obj, dfb_exps_obj, dfb_max_final, cur_dfb_length_t, blk);
                reduce_dfb_pass<PoolType::SUM, dfb_exps, dfb_sum_scaler, dfb_sumexps, dfb_prev_reduce>(
                    dfb_exps_obj, dfb_sum_scaler_obj, dfb_sumexps_obj, dfb_prev_reduce_obj, cur_pass, use_prev_reduce, cur_dfb_length_t);
#endif
            }
#endif
            use_prev_reduce = true;  // We want to accumulate the previous cb reductions
            length_left_t -= cur_dfb_length_t;
            cur_dfb_length_t = std::min(cur_dfb_length_t, length_left_t);
        }
        drain_dfb_pad(dfb_in0_obj, stream_pad);
#ifndef FP32_SFPU_POST_EXP
        cycle_dfb_pad(dfb_exps_obj, stream_pad);  // the FP32 passes do not use dfb_exps
#endif
#ifdef FUSED_SCALE_MASK
        drain_dfb_pad(dfb_fused_attn_obj, stream_pad);
        cycle_dfb_pad(dfb_scale_mask_obj, stream_pad);
        cycle_dfb_pad(dfb_x_obj, stream_pad);
#else
        if (mask_padded_data) {
            cycle_dfb_pad(dfb_x_obj, stream_pad);
        }
#endif
        /*
         * --------------------------------------------------------
         * --------------------------------------------------------
         * ------------Find denominator 1/∑e^x from ∑e^x-----------
         * --------------------------------------------------------
         * --------------------------------------------------------
         */
        dfb_sum_final_obj.wait_front(1);

        reconfig_data_format_srca(dfb_sum_final);
        pack_reconfig_data_format(dfb_sum_final, dfb_recip);
#ifdef ARCH_QUASAR
        // Quasar: the packer's L1 destination (BFD) is baked by pack_init; pack_reconfig_data_format only
        // reprograms the format gasket. Retarget it, else pack_tile keeps writing into the previous output
        // ring and this DFB is never written (all-zero output).
        pack_init(dfb_recip);
#endif
        tile_regs_acquire();
        copy_init(dfb_sum_final);
        copy_tile(dfb_sum_final, 0, dst0);

        dfb_sum_final_obj.pop_front(1);

        // Preserve the FP32 row sum's precision in its reciprocal, independently of exp approximation.
        if constexpr (DST_ACCUM_MODE) {
            recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
            recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(dst0);
        } else {
            recip_tile_init();
            recip_tile(dst0);
        }
#ifdef FP32_SFPU_POST_EXP
        constexpr std::uint32_t recip_dst = 1;
        broadcast_col_to_full(recip_dst, dst0);  // exp_recip_pass multiplies by the full tile
#else
        constexpr std::uint32_t recip_dst = dst0;
#endif

        tile_regs_commit();
        tile_regs_wait();

        dfb_recip_obj.reserve_back(1);
        pack_tile(recip_dst, dfb_recip);
        dfb_recip_obj.push_back(1);

        tile_regs_release();

        dfb_recip_obj.wait_front(1);
        /*
         * --------------------------------------------------------
         * --------------------------------------------------------
         * ------------------Calcualte final values----------------
         * --------------------------------------------------------
         * --------------------------------------------------------
         */
        length_left_t = Wt;
        cur_dfb_length_t = dfb_length_t;
        for (std::uint32_t cur_pass = 0; cur_pass < num_dfb_passes; cur_pass++) {
            const bool do_mask = mask_padded_data && (cur_pass == num_dfb_passes - 1);
#ifdef FUSED_SCALE_MASK
            apply_fused_scale_mask(dfb_in0_obj, dfb_fused_scale, dfb_scale_mask_obj, cur_dfb_length_t, blk);
            apply_fused_attn_mask(
                dfb_scale_mask_obj, dfb_fused_attn_obj, dfb_x_obj, dfb_mask_padded_obj, cur_dfb_length_t, blk, do_mask);
#ifdef FP32_SFPU_POST_EXP
            exp_recip_pass(dfb_x_obj, dfb_recip_obj, dfb_out0_obj, dfb_max_final, cur_dfb_length_t, blk);
#else
            exp_cb(dfb_x_obj, dfb_exps_obj, dfb_max_final, cur_dfb_length_t, blk);
#endif
#else
            if (do_mask && cur_pass == num_dfb_passes - 1) {
                pad_input(dfb_in0_obj, dfb_x_obj, dfb_mask_padded_obj, cur_dfb_length_t, blk);
#ifdef FP32_SFPU_POST_EXP
                exp_recip_pass(dfb_x_obj, dfb_recip_obj, dfb_out0_obj, dfb_max_final, cur_dfb_length_t, blk);
#else
                exp_cb(dfb_x_obj, dfb_exps_obj, dfb_max_final, cur_dfb_length_t, blk);
#endif
            } else {
#ifdef FP32_SFPU_POST_EXP
                exp_recip_pass(dfb_in0_obj, dfb_recip_obj, dfb_out0_obj, dfb_max_final, cur_dfb_length_t, blk);
#else
                exp_cb(dfb_in0_obj, dfb_exps_obj, dfb_max_final, cur_dfb_length_t, blk);
#endif
            }
#endif
#ifndef FP32_SFPU_POST_EXP
            apply_recip(dfb_exps_obj, dfb_recip_obj, dfb_out0_obj, cur_dfb_length_t, blk);
#endif
            length_left_t -= cur_dfb_length_t;
            cur_dfb_length_t = std::min(cur_dfb_length_t, length_left_t);
        }
        drain_dfb_pad(dfb_in0_obj, stream_pad);
#ifndef FP32_SFPU_POST_EXP
        cycle_dfb_pad(dfb_exps_obj, stream_pad);  // the FP32 passes do not use dfb_exps
#endif
#ifdef FUSED_SCALE_MASK
        drain_dfb_pad(dfb_fused_attn_obj, stream_pad);
        cycle_dfb_pad(dfb_scale_mask_obj, stream_pad);
        cycle_dfb_pad(dfb_x_obj, stream_pad);
#else
        if (mask_padded_data) {
            cycle_dfb_pad(dfb_x_obj, stream_pad);
        }
#endif
        if (out0_pad > 0) {
            dfb_out0_obj.reserve_back(static_cast<uint16_t>(out0_pad));
#ifdef ARCH_QUASAR
            dummy_pack(dfb_out0);  // TEN-4746: a real PACR must sit between reserve_back and push_back on Quasar
#endif
            dfb_out0_obj.push_back(static_cast<uint16_t>(out0_pad));
        }
        dfb_recip_obj.pop_front(1);
#ifdef NUMERIC_STABLE
        dfb_max_final_obj.pop_front(1);
#endif
    }
    // The writer generates and pushes the padding mask only when there is padding to mask, and
    // the masking passes above wait it under the same condition, so the pop carries it too.
    if (mask_padded_data) {
        dfb_mask_padded_obj.pop_front(1);
    }

    // The reduce scalers are pushed once by the reader and read by every pass over the row, so they
    // are waited once up front rather than per pass. Pop them here to balance the buffers.
#if defined(ARCH_QUASAR) && !defined(NUMERIC_STABLE)
    // TEN-4746: only the numeric-stable max reduce unpacks dfb_max_scaler; without it the wait_front ->
    // pop_front pair has no UNPACR in between, which the Quasar TDMA guard rejects.
    dummy_unpack(dfb_max_scaler);
#endif
    dfb_max_scaler_obj.pop_front(1);
    dfb_sum_scaler_obj.pop_front(1);
#ifdef FUSED_SCALE_MASK
    dfb_fused_scale_obj.pop_front(1);
#endif
}  // MAIN
