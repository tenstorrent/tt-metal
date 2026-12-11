// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/softmax.h"
#include "api/compute/reduce.h"
#include "api/compute/pack.h"  // dummy_pack
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"

#if defined(ROWS_PER_PASS) && !defined(FUSED_SCALE_MASK) && defined(MASK_PADDED_DATA) && defined(NUMERIC_STABLE)
#include "api/compute/eltwise_unary/exp.h"
#endif

#ifdef FP32_SFPU_PRE_EXP
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"
#endif

namespace ckl = compute_kernel_lib;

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

#ifdef FP32_SFPU_PRE_EXP
// Dest tiles 0..aux_dst-1 hold data; aux_dst holds a broadcast or mask operand.
constexpr std::uint32_t aux_dst = compute_kernel_lib::DEST_AUTO_LIMIT - 1;
#ifdef FP32_SFPU_POST_EXP
constexpr auto sum_fp32_mode = ReduceFp32Mode::Accurate;
#else
constexpr auto sum_fp32_mode = ReduceFp32Mode::Fast;
#endif

template <typename DFB>
ALWI void copy_to_aux(DFB& dfb_obj, std::uint32_t tile) {
    reconfig_data_format_srca(dfb_obj.get_id());
    copy_init(dfb_obj.get_id());
    copy_tile(dfb_obj.get_id(), tile, aux_dst);
}

// Tiles 0..len-1 of a row already in dfb_in go to Dest in groups; op(n, first tile) transforms each group before it
// is pushed to dfb_out. dfb_in is neither waited nor popped here.
template <typename InDFB, typename OutDFB, typename Op>
void sfpu_row_pass(InDFB& dfb_in_obj, OutDFB& dfb_out_obj, std::uint32_t len, Op op) {
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    pack_reconfig_data_format(dfb_out);
    for (std::uint32_t t = 0; t < len; t += aux_dst) {
        const std::uint32_t n = (t + aux_dst > len) ? (len - t) : aux_dst;
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_in);
        copy_init(dfb_in);
        for (std::uint32_t i = 0; i < n; ++i) {
            copy_tile(dfb_in, t + i, i);
        }
        op(n, t);
        tile_regs_commit();
        dfb_out_obj.reserve_back(static_cast<uint16_t>(n));
        tile_regs_wait();
        for (std::uint32_t i = 0; i < n; ++i) {
            pack_tile(i, dfb_out);
        }
        tile_regs_release();
        dfb_out_obj.push_back(static_cast<uint16_t>(n));
    }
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

// exp(x - max) of a row into dfb_out, the max a full broadcast tile. The row sum 0 + e0 + e1 + ... (elementwise, the
// reduce fold's order) is built in Dest as it goes and carried between groups through dfb_acc, which holds it after.
template <typename InDFB, typename OutDFB, typename MaxDFB, typename AccDFB>
void exp_sum_row_pass(
    InDFB& dfb_in_obj, OutDFB& dfb_out_obj, MaxDFB& dfb_max_obj, AccDFB& dfb_acc_obj, std::uint32_t len) {
    const std::uint32_t dfb_in = dfb_in_obj.get_id();
    const std::uint32_t dfb_out = dfb_out_obj.get_id();
    const std::uint32_t dfb_acc = dfb_acc_obj.get_id();
    pack_reconfig_data_format(dfb_out);
    for (std::uint32_t t = 0; t < len; t += aux_dst) {
        const std::uint32_t n = (t + aux_dst > len) ? (len - t) : aux_dst;
        tile_regs_acquire();
        reconfig_data_format_srca(dfb_in);
        copy_init(dfb_in);
        for (std::uint32_t i = 0; i < n; ++i) {
            copy_tile(dfb_in, t + i, i);
        }
        copy_to_aux(dfb_max_obj, 0);
        sub_binary_tile_init();
        for (std::uint32_t i = 0; i < n; ++i) {
            sub_binary_tile(i, aux_dst, i);
        }
        exp_tile_init<EXP_APPROX>();
        for (std::uint32_t i = 0; i < n; ++i) {
            exp_sub_max_tile(i);
        }
        // aux_dst is free once the max is subtracted: it holds the running sum.
        if (t == 0) {
            fill_tile_init();
            fill_tile(aux_dst, 0.0f);
        } else {
            dfb_acc_obj.wait_front(1);
            copy_to_aux(dfb_acc_obj, 0);
            dfb_acc_obj.pop_front(1);
        }
        add_binary_tile_init();
        for (std::uint32_t i = 0; i < n; ++i) {
            add_binary_tile(aux_dst, i, aux_dst);
        }
        tile_regs_commit();
        dfb_acc_obj.reserve_back(1);
        dfb_out_obj.reserve_back(static_cast<uint16_t>(n));
        tile_regs_wait();
        pack_tile(aux_dst, dfb_acc);
        for (std::uint32_t i = 0; i < n; ++i) {
            pack_tile(i, dfb_out);
        }
        tile_regs_release();
        dfb_acc_obj.push_back(1);
        dfb_out_obj.push_back(static_cast<uint16_t>(n));
    }
}

// The row sum left in dfb_sum by exp_sum_row_pass: reduce it along the row, take 1/sum and spread it across the tile.
template <typename SumDFB>
void finish_recip_sum(SumDFB& dfb_sum_obj) {
    const std::uint32_t dfb_sum = dfb_sum_obj.get_id();
    dfb_sum_obj.wait_front(1);
    reconfig_data_format_srca(dfb_sum);
    pack_reconfig_data_format(dfb_sum);
    tile_regs_acquire();
    copy_init(dfb_sum);
    copy_tile(dfb_sum, 0, 0);
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, 1, 1);
    recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
    recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(0);
    broadcast_col_to_full(1, 0);
    tile_regs_commit();
    dfb_sum_obj.pop_front(1);
    dfb_sum_obj.reserve_back(1);
    tile_regs_wait();
    pack_tile(1, dfb_sum);
    tile_regs_release();
    dfb_sum_obj.push_back(1);
}
#endif

template <
    std::uint32_t block_w,
    std::uint32_t subblock_w,
    const auto& dfb_in_token,
    const auto& dfb_max_scaler_token,
    const auto& dfb_max_token,
    const auto& dfb_out_token,
    typename DFB0,
    typename DFB1,
    typename DFB2,
    typename DFB3>
ALWI void calc_numeric_stable(DFB0& dfb_in_obj, DFB1& dfb_max_scaler_obj, DFB2& dfb_max_obj, DFB3& dfb_out_obj) {
    // Use reduce_helpers for MAX reduce (REDUCE_ROW, PRELOADED mode)
    // Note: The library handles waiting for scaler tile internally
#ifdef ARCH_QUASAR
    // Quasar: the packer's L1 destination (BFD) is baked by pack_init; pack_reconfig_data_format only
    // reprograms the format gasket, and the chain / reduce helpers never re-run pack_init. Retarget the
    // packer at every output switch, else pack_tile trips the LLK re-init guard (or, with asserts off,
    // keeps writing into the previous output ring and this DFB is never written).
    pack_init(dfb_max_token);
#endif
    compute_kernel_lib::reduce<
        PoolType::MAX,
        ReduceDim::REDUCE_ROW,
        dfb_in_token,
        dfb_max_scaler_token,
        dfb_max_token,
        compute_kernel_lib::ReduceInputPolicy::NoWaitNoPop>(
        dfb_in_obj, dfb_max_scaler_obj, dfb_max_obj, compute_kernel_lib::ReduceInputBlockShape::row(block_w));

    // calculate x-max(x)
#ifdef ARCH_QUASAR
    pack_init(dfb_out_token);  // Quasar: retarget the packer from dfb_max back to the exps ring (see above)
#endif
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(block_w).block_size(subblock_w),
        ckl::BinaryFpu<
            ckl::BinaryFpuOp::Sub,
            ckl::input(dfb_in_token, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
            ckl::input(dfb_max_token, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd)>{
            dfb_in_obj, dfb_max_obj},
        ExpSubMax{},
        ckl::PackTile<ckl::output(
            dfb_out_token, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd, ckl::DataFormatReconfig::Disabled)>{
            dfb_out_obj});
    dfb_out_obj.wait_front(block_w);
}

void kernel_main() {
    constexpr std::uint32_t block_h = get_arg(args::block_h);
    constexpr std::uint32_t block_w = get_arg(args::block_w);
    constexpr std::uint32_t subblock_w = get_arg(args::subblock_w);
    constexpr bool causal_mask = get_arg(args::causal_mask) != 0;
    constexpr bool sharded_causal_mask = get_arg(args::sharded_causal_mask) != 0;
#ifdef NUMERIC_STABLE
    constexpr bool numeric_stable = true;
#else
    constexpr bool numeric_stable = false;
#endif

#ifdef NUMERIC_STABLE
    static constexpr auto dfb_x_id = dfb::x;
#else
    // Without numeric_stable, dfb_x aliases dfb_exps (Same-FIFO reuse).
    static constexpr auto dfb_x_id = dfb::exps;
#endif

    compute_kernel_hw_startup(dfb::in0, dfb::max_scaler, dfb::exps);

    DataflowBuffer dfb_exps_obj(dfb::exps);
#ifdef NUMERIC_STABLE
    DataflowBuffer dfb_x_obj(dfb_x_id);
#else
    auto& dfb_x_obj = dfb_exps_obj;
#endif
    DataflowBuffer dfb_max_scaler_obj(dfb::max_scaler);
    DataflowBuffer dfb_sum_scaler_obj(dfb::sum_scaler);
    // in0 and out0 are the borrowed input / output shards and this kernel is the only producer and consumer of
    // each (self-loop). The rows below pop in0 (which also advances to the next row) and push out0, so push
    // each in0 row before it is read and pop each out0 row after it is written to leave both balanced.
    DataflowBuffer dfb_in0_obj(dfb::in0);
    DataflowBuffer dfb_recip_sum_exps_obj(dfb::recip_sum_exps);
    DataflowBuffer dfb_out0_obj(dfb::out0);
#ifdef NUMERIC_STABLE
    DataflowBuffer dfb_max_obj(dfb::max);
#endif

#ifdef MASK_PADDED_DATA
    // The last dimension is not a multiple of the tile width: the reader pushes one -inf padding tile that the
    // last tile of every row gets added before the exp.
    DataflowBuffer dfb_mask_padded_obj(dfb::mask_padded);
    constexpr std::uint32_t block_w_unpadded = block_w - 1;
#else
    [[maybe_unused]] constexpr std::uint32_t block_w_unpadded = block_w;
#endif

#ifdef ARCH_QUASAR
    // in0 borrows the resident input shard and is bound to this kernel as both producer and consumer.
    // On Quasar the per-row push below (pack thread) can be overtaken by the row's pop (unpack thread,
    // the chains wait on nothing) and underflow the tile counters, so post the whole shard once up
    // front and wait for it on the unpack thread instead; the per-row pops then consume exactly that
    // credit and the DataflowBuffer is balanced when it drains at kernel exit. dummy_pack is the
    // no-write PACR that TEN-4746 requires between reserve_back and push_back (same idiom as
    // rotary_embedding_llama_sharded.cpp). Uses the kernel-scope object: a block-local one would drain
    // in its destructor right here, before anything has popped.
    dfb_in0_obj.reserve_back(block_h * block_w);
    dummy_pack(dfb::in0);
    dfb_in0_obj.push_back(block_h * block_w);
    dfb_in0_obj.wait_front(block_h * block_w);
#endif

#ifdef FUSED_SCALE_MASK
    DataflowBuffer dfb_fused_scale_obj(dfb::fused_scale);
    DataflowBuffer dfb_fused_attn_obj(dfb::fused_attn);
    DataflowBuffer dfb_scale_mask_obj(dfb::scale_mask);
    constexpr auto mask_bcast = causal_mask ? ckl::BroadcastDim::None : ckl::BroadcastDim::Row;
    constexpr auto mask_wait = sharded_causal_mask ? ckl::WaitPolicy::None : ckl::WaitPolicy::Upfront;
    constexpr auto mask_pop = causal_mask ? ckl::PopPolicy::AtEnd : ckl::PopPolicy::None;
    if constexpr (sharded_causal_mask) {
        // The sharded-resident causal mask borrows the mask shard and, like in0, has no producer: the
        // reader never touches it and the per-row chains below wait nothing and pop block_w each row.
        // Post the whole shard once up front (same idiom as in0 above) so those pops do not underflow
        // Quasar's tile counters.
        dfb_fused_attn_obj.reserve_back(block_h * block_w);
        dummy_pack(dfb::fused_attn);
        dfb_fused_attn_obj.push_back(block_h * block_w);
        dfb_fused_attn_obj.wait_front(block_h * block_w);
    }
#endif

#if defined(ROWS_PER_PASS) && !defined(FUSED_SCALE_MASK) && defined(MASK_PADDED_DATA) && defined(NUMERIC_STABLE)
    constexpr std::uint32_t shk = (ROWS_PER_PASS <= block_h && block_h % ROWS_PER_PASS == 0) ? ROWS_PER_PASS : 1;
    constexpr std::uint32_t pass_subblock_w = 2;
    constexpr std::uint32_t sbw =
        pass_subblock_w < compute_kernel_lib::DEST_AUTO_LIMIT ? pass_subblock_w : compute_kernel_lib::DEST_AUTO_LIMIT;
    dfb_max_scaler_obj.wait_front(1);
    for (std::uint32_t i = 0; i < block_h; i += shk) {
        dfb_in0_obj.reserve_back(block_w * shk);
        dummy_pack(dfb::in0);
        dfb_in0_obj.push_back(block_w * shk);
        dfb_mask_padded_obj.wait_front(1);
        reconfig_data_format(dfb::in0, dfb::mask_padded);
        pack_reconfig_data_format(dfb::x);
        add_bcast_rows_init(dfb::in0, dfb::mask_padded);
        dfb_x_obj.reserve_back(shk);
        for (std::uint32_t j = 0; j < shk; ++j) {
            tile_regs_acquire();
            add_tiles_bcast_rows(dfb::in0, dfb::mask_padded, j * block_w + block_w_unpadded, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, dfb::x);
            tile_regs_release();
        }
        dfb_x_obj.push_back(shk);
        dfb_x_obj.wait_front(shk);
        reconfig_data_format(dfb::in0, dfb::max_scaler);
        pack_reconfig_data_format(dfb::max);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb::in0, dfb::max_scaler, dfb::max);
        dfb_max_obj.reserve_back(shk);
        for (std::uint32_t j0 = 0; j0 < shk; j0 += sbw) {
            const std::uint32_t nr = (j0 + sbw > shk) ? (shk - j0) : sbw;
            tile_regs_acquire();
            for (std::uint32_t r = 0; r < nr; ++r) {
                for (std::uint32_t t = 0; t < block_w_unpadded; ++t) {
                    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(
                        dfb::in0, dfb::max_scaler, (j0 + r) * block_w + t, 0, r);
                }
            }
            reconfig_data_format_srca(dfb::in0, dfb::x);
            for (std::uint32_t r = 0; r < nr; ++r) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(dfb::x, dfb::max_scaler, j0 + r, 0, r);
            }
            reconfig_data_format_srca(dfb::x, dfb::in0);
            tile_regs_commit();
            tile_regs_wait();
            for (std::uint32_t r = 0; r < nr; ++r) {
                pack_tile(r, dfb::max);
            }
            tile_regs_release();
        }
        dfb_max_obj.push_back(shk);
        reduce_uninit();
        dfb_max_obj.wait_front(shk);
        reconfig_data_format(dfb::in0, dfb::max);
        pack_reconfig_data_format(dfb::exps);
        sub_bcast_cols_init(dfb::in0, dfb::max);
        exp_tile_init<EXP_APPROX>();
        dfb_exps_obj.reserve_back(block_w * shk);
        for (std::uint32_t j = 0; j < shk; ++j) {
            for (std::uint32_t b = 0; b < block_w_unpadded; b += sbw) {
                const std::uint32_t n = (b + sbw > block_w_unpadded) ? (block_w_unpadded - b) : sbw;
                tile_regs_acquire();
                for (std::uint32_t d = 0; d < n; ++d) {
                    sub_tiles_bcast_cols(dfb::in0, dfb::max, j * block_w + b + d, j, d);
                }
                for (std::uint32_t d = 0; d < n; ++d) {
                    exp_sub_max_tile(d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (std::uint32_t d = 0; d < n; ++d) {
                    pack_tile<true>(d, dfb::exps, j * block_w + b + d);
                }
                tile_regs_release();
            }
        }
        reconfig_data_format_srca(dfb::in0, dfb::x);
        for (std::uint32_t j = 0; j < shk; j += sbw) {
            const std::uint32_t n = (j + sbw > shk) ? (shk - j) : sbw;
            tile_regs_acquire();
            for (std::uint32_t d = 0; d < n; ++d) {
                sub_tiles_bcast_cols(dfb::x, dfb::max, j + d, j + d, d);
            }
            for (std::uint32_t d = 0; d < n; ++d) {
                exp_sub_max_tile(d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (std::uint32_t d = 0; d < n; ++d) {
                pack_tile<true>(d, dfb::exps, (j + d) * block_w + block_w_unpadded);
            }
            tile_regs_release();
        }
        reconfig_data_format_srca(dfb::x, dfb::in0);
        dfb_exps_obj.push_back(block_w * shk);
        dfb_in0_obj.pop_front(block_w * shk);
        dfb_max_obj.pop_front(shk);
        dfb_x_obj.pop_front(shk);
        reconfig_data_format(dfb::exps, dfb::sum_scaler);
        dfb_exps_obj.wait_front(block_w * shk);
        compute_kernel_lib::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            dfb::exps,
            dfb::sum_scaler,
            dfb::recip_sum_exps,
            compute_kernel_lib::ReduceInputPolicy::NoWaitNoPop>(
            dfb_exps_obj,
            dfb_sum_scaler_obj,
            dfb_recip_sum_exps_obj,
            compute_kernel_lib::ReduceInputBlockShape::of(shk, block_w),
            compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
            compute_kernel_lib::NoAccumulation{},
            [](std::uint32_t) {
                if constexpr (DST_ACCUM_MODE) {
                    recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
                    recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(0);
                } else {
                    recip_tile_init();
                    recip_tile(0);
                }
            });
        dfb_recip_sum_exps_obj.wait_front(shk);
        reconfig_data_format(dfb::exps, dfb::recip_sum_exps);
        pack_reconfig_data_format(dfb::out0);
        mul_bcast_cols_init(dfb::exps, dfb::recip_sum_exps);
        dfb_out0_obj.reserve_back(block_w * shk);
        for (std::uint32_t j = 0; j < shk; ++j) {
            for (std::uint32_t b = 0; b < block_w; b += sbw) {
                const std::uint32_t n = (b + sbw > block_w) ? (block_w - b) : sbw;
                tile_regs_acquire();
                for (std::uint32_t d = 0; d < n; ++d) {
                    mul_tiles_bcast_cols(dfb::exps, dfb::recip_sum_exps, j * block_w + b + d, j, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (std::uint32_t d = 0; d < n; ++d) {
                    pack_tile(d, dfb::out0);
                }
                tile_regs_release();
            }
        }
        dfb_out0_obj.push_back(block_w * shk);
        dfb_exps_obj.pop_front(block_w * shk);
        dfb_recip_sum_exps_obj.pop_front(shk);
        dfb_out0_obj.wait_front(block_w * shk);
        dummy_unpack(dfb::out0);
        dfb_out0_obj.pop_front(block_w * shk);
    }
#elif defined(FP32_SFPU_PRE_EXP)
#if defined(NUMERIC_STABLE) && (defined(FUSED_SCALE_MASK) || defined(MASK_PADDED_DATA))
    // Scale, masks and padding are applied into x; the max and exp then read x.
    static constexpr auto dfb_src_id = dfb::x;
    DataflowBuffer& dfb_src_obj = dfb_x_obj;
#elif defined(NUMERIC_STABLE)
    static constexpr auto dfb_src_id = dfb::in0;
    DataflowBuffer& dfb_src_obj = dfb_in0_obj;
#endif
    for (std::uint32_t i = 0; i < block_h; i++) {
        dfb_in0_obj.reserve_back(block_w);
        dummy_pack(dfb::in0);
        dfb_in0_obj.push_back(block_w);
        dfb_in0_obj.wait_front(block_w);
#if defined(FUSED_SCALE_MASK) || defined(MASK_PADDED_DATA) || !defined(NUMERIC_STABLE)
#ifdef FUSED_SCALE_MASK
        dfb_fused_scale_obj.wait_front(1);
        if constexpr (!sharded_causal_mask) {
            dfb_fused_attn_obj.wait_front(block_w);
        }
#endif
#ifdef MASK_PADDED_DATA
        dfb_mask_padded_obj.wait_front(1);
#endif
        // Without NUMERIC_STABLE dfb_x is dfb_exps: exp here, with no max to subtract.
        sfpu_row_pass(dfb_in0_obj, dfb_x_obj, block_w, [&](std::uint32_t n, std::uint32_t t) {
#ifdef FUSED_SCALE_MASK
            // The parked scale does not outlive later SFPU inits, so it is loaded again for every group.
            copy_to_aux(dfb_fused_scale_obj, 0);
            sfpu_bcast_scalar_init();
            sfpu_bcast_scalar_load(aux_dst);
            for (std::uint32_t j = 0; j < n; ++j) {
                sfpu_mul_bcast_scalar(j);
            }
            for (std::uint32_t j = 0; j < n; ++j) {
                copy_to_aux(dfb_fused_attn_obj, t + j);
                if constexpr (causal_mask) {
                    add_binary_tile_init();
                    add_binary_tile(j, aux_dst, j);
                } else {
                    sfpu_bcast_row_init();
                    sfpu_add_bcast_row(j, aux_dst);
                }
            }
#endif
#ifdef MASK_PADDED_DATA
            // The user mask does not cover the tile padding, so the last tile also gets the -inf padding mask.
            if (t + n == block_w) {
                copy_to_aux(dfb_mask_padded_obj, 0);
                sfpu_bcast_row_init();
                sfpu_add_bcast_row(n - 1, aux_dst);
            }
#endif
            if constexpr (!numeric_stable) {
                exp_tile_init<EXP_APPROX>();
                for (std::uint32_t j = 0; j < n; ++j) {
                    exp_tile<EXP_APPROX>(j);
                }
            }
        });
        dfb_in0_obj.pop_front(block_w);
#ifdef FUSED_SCALE_MASK
        if constexpr (causal_mask) {
            dfb_fused_attn_obj.pop_front(block_w);
        }
#endif
#endif
#ifdef NUMERIC_STABLE
        compute_kernel_lib::reduce<
            PoolType::MAX,
            ReduceDim::REDUCE_ROW,
            dfb_src_id,
            dfb::max_scaler,
            dfb::max,
            compute_kernel_lib::ReduceInputPolicy::WaitUpfrontNoPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Accurate>(
            dfb_src_obj, dfb_max_scaler_obj, dfb_max_obj, compute_kernel_lib::ReduceInputBlockShape::row(block_w));
        broadcast_col_in_place(dfb_max_obj);
        dfb_max_obj.wait_front(1);
#ifdef FP32_SFPU_POST_EXP
        exp_sum_row_pass(dfb_src_obj, dfb_exps_obj, dfb_max_obj, dfb_recip_sum_exps_obj, block_w);
        dfb_src_obj.pop_front(block_w);
        dfb_max_obj.pop_front(1);
        dfb_exps_obj.wait_front(block_w);
        finish_recip_sum(dfb_recip_sum_exps_obj);
#else
        sfpu_row_pass(dfb_src_obj, dfb_exps_obj, block_w, [&](std::uint32_t n, std::uint32_t) {
            copy_to_aux(dfb_max_obj, 0);
            sub_binary_tile_init();
            for (std::uint32_t j = 0; j < n; ++j) {
                sub_binary_tile(j, aux_dst, j);
            }
            exp_tile_init<EXP_APPROX>();
            for (std::uint32_t j = 0; j < n; ++j) {
                exp_sub_max_tile(j);
            }
        });
        dfb_src_obj.pop_front(block_w);
        dfb_max_obj.pop_front(1);
#endif
#endif
#if !defined(NUMERIC_STABLE) || !defined(FP32_SFPU_POST_EXP)
        compute_kernel_lib::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            dfb::exps,
            dfb::sum_scaler,
            dfb::recip_sum_exps,
            compute_kernel_lib::ReduceInputPolicy::WaitUpfrontNoPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            sum_fp32_mode>(
            dfb_exps_obj,
            dfb_sum_scaler_obj,
            dfb_recip_sum_exps_obj,
            compute_kernel_lib::ReduceInputBlockShape::row(block_w),
            compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
            compute_kernel_lib::NoAccumulation{},
            [](std::uint32_t dst_idx) {
                recip_tile_init<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>();
                recip_tile<ReciprocalDestAcc::FP32, ReciprocalApproxMode::Precise>(dst_idx);
            });
#endif
#ifdef FP32_SFPU_POST_EXP
#ifndef NUMERIC_STABLE
        broadcast_col_in_place(dfb_recip_sum_exps_obj);  // the reduce packs column 0 only
#endif
        dfb_recip_sum_exps_obj.wait_front(1);
        sfpu_row_pass(dfb_exps_obj, dfb_out0_obj, block_w, [&](std::uint32_t n, std::uint32_t) {
            copy_to_aux(dfb_recip_sum_exps_obj, 0);
            mul_binary_tile_init();
            for (std::uint32_t j = 0; j < n; ++j) {
                mul_binary_tile(j, aux_dst, j);
            }
        });
        dfb_exps_obj.pop_front(block_w);
        dfb_recip_sum_exps_obj.pop_front(1);
#else
        ckl::mul<
            ckl::input(dfb::exps, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
            ckl::input(dfb::recip_sum_exps, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd),
            ckl::output(dfb::out0, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>(
            ckl::IterationShape::tiles(block_w).block_size(subblock_w),
            dfb_exps_obj,
            dfb_recip_sum_exps_obj,
            dfb_out0_obj);
#endif
        dfb_out0_obj.wait_front(block_w);
        dummy_unpack(dfb::out0);
        dfb_out0_obj.pop_front(block_w);
    }
#else
    for (std::uint32_t i = 0; i < block_h; i++) {
#ifndef ARCH_QUASAR
        // The in0 row is already resident in L1; advance the DFB to make it available (Quasar posted the
        // whole shard once above). dummy_pack is a no-op on WH/BH.
        dfb_in0_obj.reserve_back(block_w);
        dummy_pack(dfb::in0);
        dfb_in0_obj.push_back(block_w);
#endif
#ifdef FUSED_SCALE_MASK
#ifdef ARCH_QUASAR
        pack_init(dfb::scale_mask);  // Quasar: retarget the packer to the scale-mask ring (see calc_numeric_stable)
#endif
        if constexpr (block_w_unpadded > 0) {
            ckl::mul<
                ckl::input(dfb::in0, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                ckl::input(dfb::fused_scale, ckl::BroadcastDim::Scalar, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None),
                ckl::output(dfb::scale_mask, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>(
                ckl::IterationShape::tiles(block_w_unpadded).block_size(subblock_w),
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
                ckl::input(dfb::in0, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd),
                ckl::input(
                    dfb::fused_scale, ckl::BroadcastDim::Scalar, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None)>{
                dfb_in0_obj, dfb_fused_scale_obj},
            ckl::DestReuseBinary<
                ckl::BinaryFpuOp::Add,
                ckl::input(dfb::mask_padded, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None),
                ckl::DestReuseType::DEST_TO_SRCA>{dfb_mask_padded_obj},
            ckl::PackTile<ckl::output(dfb::scale_mask, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile)>{
                dfb_scale_mask_obj});
#endif

#ifdef ARCH_QUASAR
        pack_init(dfb_x_id);  // Quasar: retarget the packer from dfb::scale_mask to dfb_x (see calc_numeric_stable)
#endif
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(block_w).block_size(subblock_w),
            ckl::BinaryFpu<
                ckl::BinaryFpuOp::Add,
                ckl::input(
                    dfb::scale_mask, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                ckl::input(dfb::fused_attn, mask_bcast, mask_wait, mask_pop, ckl::InputTileMapping::Block)>{
                dfb_scale_mask_obj, dfb_fused_attn_obj},
            // Exp dropped when NUMERIC_STABLE (it is fused into calc_numeric_stable below).
            ckl::Optional<!numeric_stable, ckl::Exp<static_cast<ckl::Approx>(EXP_APPROX), ckl::Dst::D0>>{},
            ckl::PackTile<ckl::output(
                dfb_x_id, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd, ckl::DataFormatReconfig::Disabled)>{
                dfb_x_obj});

// add numeric_stable
// fuse exp with sub tiles
#ifdef NUMERIC_STABLE
        dfb_x_obj.wait_front(block_w);
        calc_numeric_stable<block_w, subblock_w, dfb_x_id, dfb::max_scaler, dfb::max, dfb::exps>(
            dfb_x_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_exps_obj);
#endif

        reconfig_data_format(dfb::exps, dfb::sum_scaler);

#else

#if defined(MASK_PADDED_DATA) && defined(NUMERIC_STABLE) && !defined(ARCH_QUASAR)
        // Only the last tile of the row holds padding. Mask that tile into x and read the other tiles straight
        // from in0, rather than first copying the whole row into x (one extra pass over every tile of every row).
        // Quasar keeps the copy below: it has no MAX + REDUCE_ROW accumulation.
        if constexpr (block_w_unpadded > 0) {
            compute_kernel_lib::reduce<
                PoolType::MAX,
                ReduceDim::REDUCE_ROW,
                dfb::in0,
                dfb::max_scaler,
                dfb::max,
                compute_kernel_lib::ReduceInputPolicy::NoWaitNoPop>(
                dfb_in0_obj,
                dfb_max_scaler_obj,
                dfb_max_obj,
                compute_kernel_lib::ReduceInputBlockShape::row(block_w_unpadded));
        }
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::BinaryFpu<
                ckl::BinaryFpuOp::Add,
                ckl::input(
                    dfb::in0,
                    ckl::WaitPolicy::None,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Scalar,
                    ckl::DataFormatReconfig::Enabled,
                    ckl::TileAddressing::Offset),
                ckl::input(dfb::mask_padded, ckl::BroadcastDim::Row, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None)>{
                dfb_in0_obj, dfb_mask_padded_obj, block_w_unpadded},
            ckl::PackTile<ckl::output(dfb::x, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile)>{dfb_x_obj});
        dfb_x_obj.wait_front(1);
        if constexpr (block_w_unpadded > 0) {
            // Fold the masked tile into the max of the other tiles (accumulator and output are both dfb::max).
            compute_kernel_lib::reduce<
                PoolType::MAX,
                ReduceDim::REDUCE_ROW,
                dfb::x,
                dfb::max_scaler,
                dfb::max,
                compute_kernel_lib::ReduceInputPolicy::NoWaitNoPop>(
                dfb_x_obj,
                dfb_max_scaler_obj,
                dfb_max_obj,
                compute_kernel_lib::ReduceInputBlockShape::row(1),
                compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
                compute_kernel_lib::Accumulate(dfb_max_obj, /*iter=*/1));
        } else {
            compute_kernel_lib::reduce<
                PoolType::MAX,
                ReduceDim::REDUCE_ROW,
                dfb::x,
                dfb::max_scaler,
                dfb::max,
                compute_kernel_lib::ReduceInputPolicy::NoWaitNoPop>(
                dfb_x_obj, dfb_max_scaler_obj, dfb_max_obj, compute_kernel_lib::ReduceInputBlockShape::row(1));
        }
        // exp(x - max): the unpadded tiles from in0 (keeping the max), then the masked tile from x.
        if constexpr (block_w_unpadded > 0) {
            ckl::eltwise_chain(
                ckl::IterationShape::tiles(block_w_unpadded).block_size(subblock_w),
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Sub,
                    ckl::input(dfb::in0, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                    ckl::input(dfb::max, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None)>{
                    dfb_in0_obj, dfb_max_obj},
                ExpSubMax{},
                ckl::PackTile<ckl::output(dfb::exps, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>{
                    dfb_exps_obj});
        }
        // The raw last tile was read through x; release it from in0.
        dfb_in0_obj.pop_front(1);
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::BinaryFpu<
                ckl::BinaryFpuOp::Sub,
                ckl::input(dfb::x, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd),
                ckl::input(dfb::max, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd)>{
                dfb_x_obj, dfb_max_obj},
            ExpSubMax{},
            ckl::PackTile<ckl::output(dfb::exps, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile)>{dfb_exps_obj});
        dfb_exps_obj.wait_front(block_w);
#elif defined(MASK_PADDED_DATA)
        // Copy the row so the last tile can get the -inf padding mask before the max and the exp.
        if constexpr (block_w_unpadded > 0) {
            ckl::eltwise_chain(
                ckl::IterationShape::tiles(block_w_unpadded).block_size(subblock_w),
                ckl::CopyTile<
                    ckl::input(dfb::in0, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                    ckl::Dst::D0>{dfb_in0_obj},
                ckl::Optional<!numeric_stable, ckl::Exp<static_cast<ckl::Approx>(EXP_APPROX), ckl::Dst::D0>>{},
                ckl::PackTile<ckl::output(dfb_x_id, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>{dfb_x_obj});
        }
        ckl::eltwise_chain(
            ckl::IterationShape::one_tile(),
            ckl::BinaryFpu<
                ckl::BinaryFpuOp::Add,
                ckl::input(dfb::in0, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd),
                ckl::input(dfb::mask_padded, ckl::BroadcastDim::Row, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None)>{
                dfb_in0_obj, dfb_mask_padded_obj},
            ckl::Optional<!numeric_stable, ckl::Exp<static_cast<ckl::Approx>(EXP_APPROX), ckl::Dst::D0>>{},
            ckl::PackTile<ckl::output(dfb_x_id, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile)>{dfb_x_obj});
#ifdef NUMERIC_STABLE
        dfb_x_obj.wait_front(block_w);
        calc_numeric_stable<block_w, subblock_w, dfb_x_id, dfb::max_scaler, dfb::max, dfb::exps>(
            dfb_x_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_exps_obj);
#endif
#elif defined(NUMERIC_STABLE)
        calc_numeric_stable<block_w, subblock_w, dfb::in0, dfb::max_scaler, dfb::max, dfb::exps>(
            dfb_in0_obj, dfb_max_scaler_obj, dfb_max_obj, dfb_exps_obj);
#else
#ifdef ARCH_QUASAR
        pack_init(dfb::exps);  // Quasar: retarget the packer (the previous row ended on dfb::out0)
#endif
        ckl::eltwise_chain(
            ckl::IterationShape::tiles(block_w).block_size(subblock_w),
            ckl::CopyTile<
                ckl::input(dfb::in0, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
                ckl::Dst::D0>{dfb_in0_obj},
            ckl::Exp<static_cast<ckl::Approx>(EXP_APPROX), ckl::Dst::D0>{},
            ckl::PackTile<ckl::output(dfb::exps, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>{dfb_exps_obj});
#endif
#endif  // FUSED_SCALE_MASK

        // SUM reduce with reciprocal operation using PRELOADED mode
        // PRELOADED is correct for sharded - all tiles loaded at once
        // Auto-detects FP32 mode from ENABLE_FP32_DEST_ACC define
        dfb_exps_obj.wait_front(block_w);
#ifdef ARCH_QUASAR
        pack_init(dfb::recip_sum_exps);  // Quasar: retarget the packer to the reduce output (see calc_numeric_stable)
#endif
        compute_kernel_lib::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            dfb::exps,
            dfb::sum_scaler,
            dfb::recip_sum_exps,
            compute_kernel_lib::ReduceInputPolicy::NoWaitNoPop>(
            dfb_exps_obj,
            dfb_sum_scaler_obj,
            dfb_recip_sum_exps_obj,
            compute_kernel_lib::ReduceInputBlockShape::row(block_w),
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

#ifdef ARCH_QUASAR
        pack_init(dfb::out0);  // Quasar: retarget the packer to the output (see calc_numeric_stable)
#endif
        ckl::mul<
            ckl::input(dfb::exps, ckl::WaitPolicy::None, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
            ckl::input(dfb::recip_sum_exps, ckl::BroadcastDim::Col, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd),
            ckl::output(dfb::out0, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>(
            ckl::IterationShape::tiles(block_w).block_size(subblock_w),
            dfb_exps_obj,
            dfb_recip_sum_exps_obj,
            dfb_out0_obj);
        // The out0 row stays in place in the output shard; release it. dummy_unpack orders the pop after the
        // wait on Quasar (nothing unpacks out0).
        dfb_out0_obj.wait_front(block_w);
        dummy_unpack(dfb::out0);
        dfb_out0_obj.pop_front(block_w);
    }
#endif
#ifdef FUSED_SCALE_MASK
    // The fused-scale scalar is a single tile pushed once by the reader and re-waited on every row
    // of the block; pop it once here so the buffer is left balanced.
    dfb_fused_scale_obj.pop_front(1);
    // A non-causal attention mask is one row of block_w tiles that every row of the block re-waits
    // and reuses, so it is popped once here rather than per row. The causal paths set mask_pop to
    // AtEnd and so pop it inside the loop instead, so don't pop here in that case.
    if constexpr (!causal_mask) {
        dfb_fused_attn_obj.pop_front(block_w);
    }
#endif  // FUSED_SCALE_MASK
    // compute_kernel_lib::reduce waits the buffer it is given as the scaler and never pops it, so
    // one pushed tile serves every reduce call. Pop each scaler here, under the same condition that
    // gated its reductions, so the buffers are left balanced.
#ifdef NUMERIC_STABLE
    dfb_max_scaler_obj.pop_front(1);
#else
    // The reader pushes the max scaler whether or not this build reduces with it; without the pop the
    // reader's kernel-scope DataflowBuffer never drains at kernel exit. dummy_unpack is the UNPACR the
    // TEN-4746 guard wants between the wait and the pop (nothing else unpacks it here).
    dfb_max_scaler_obj.wait_front(1);
    dummy_unpack(dfb::max_scaler);
    dfb_max_scaler_obj.pop_front(1);
#endif
    dfb_sum_scaler_obj.pop_front(1);
#ifdef MASK_PADDED_DATA
    // The padding mask is a single tile re-waited on the last tile of every row; pop it once here.
    dfb_mask_padded_obj.pop_front(1);
#endif
}
