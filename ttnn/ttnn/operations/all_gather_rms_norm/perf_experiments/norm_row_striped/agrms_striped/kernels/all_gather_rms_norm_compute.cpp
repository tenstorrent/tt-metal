// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — worker compute. Two roles, in this order:
//
//  1. statistics of this core's stats rows (each over the FULL gathered row, global tile-columns 0 .. GWt-1 in order):
//     a VERBATIM copy of ttnn.rms_norm's statistics, layernorm_large_tensor.cpp lines 295-382 (RMSNORM, no TILIZE_IN,
//     no FUSE_PRE_ADD, fp32_dest_acc_en, float32_reduction): per block of 4 tiles
//       x -> DEST, Square, pack fp32 (dfb_xmm2); copy the fp32 accumulator back into DEST (except the first block),
//       reduce_tile SUM/ROW of the 4 squared tiles with the 1.0 bf16 scaler, x (1/W) after the last block, pack to the
//       accumulator (or ex2 after the last block); then ex2 + eps, Rsqrt exact, broadcast column -> ex2pe.
//     The ex2pe tile (1/RMS broadcast over the tile) goes to the writer, which ships it to the normalize workers.
//     Equality with stock bit for bit is a hard requirement: keep this a copy of stock's code (same calls, same
//     order, same CB formats: Float32 xmm2 / accumulate (UnpackToDestFp32) / ex2 / ex2pe, bf16 scaler and eps).
//     Raw LLK in the accumulate loop (copy_tile / reduce_tile / mul_unary_tile): it IS stock's code; ckl::reduce
//     (ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp) has no form with stock's per-block fp32 accumulator round
//     trip followed by a x(1/W) multiply in DEST, so using it would change the fp32 rounding sequence.
//
//  2. normalize (row-striped): my stripe of every row of my row group, row by row as each row's 1/RMS lands in the
//     cb_rinv ring (all_gather_rms_norm_striped_walk.hpp), blocks of <= NORM_BLOCK tiles: stock's final pass,
//       x * ex2pe -> fp32 (dfb_fusion), then * gamma (row broadcast) -> output dtype (no gamma: x * ex2pe -> output).
//     Stock first copies x into a Float32 buffer (xmm) and multiplies that; srcA holds the same value either way
//     (bf16 is exact in srcA's tf32, a fp32 copy is lossless), so the copy is skipped.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "all_gather_rms_norm_striped_walk.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(1);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(2);
    constexpr uint32_t cb_xmm2 = get_compile_time_arg_val(3);
    constexpr uint32_t cb_accumulate = get_compile_time_arg_val(4);
    constexpr uint32_t cb_ex2 = get_compile_time_arg_val(5);
    constexpr uint32_t cb_ex2pe = get_compile_time_arg_val(6);
    constexpr uint32_t cb_rinv = get_compile_time_arg_val(7);
    constexpr uint32_t cb_xn = get_compile_time_arg_val(8);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(9);
    constexpr uint32_t cb_fusion = get_compile_time_arg_val(10);
    constexpr uint32_t cb_out = get_compile_time_arg_val(11);
    constexpr uint32_t has_gamma = get_compile_time_arg_val(12);
    constexpr uint32_t block_size = get_compile_time_arg_val(13);  // stock's block_size (4 at fp32 DEST)
    constexpr uint32_t norm_block = get_compile_time_arg_val(14);
    constexpr uint32_t Wt = get_compile_time_arg_val(15);          // tile-columns of the GATHERED row (stock's Wt)
    constexpr uint32_t inv_w_bits = get_compile_time_arg_val(16);  // bits of 1.0f / W, W = true gathered width
    constexpr uint32_t cb_ex2pe_b = get_compile_time_arg_val(17);  // the broadcast 1/RMS tile, for the writer
    constexpr uint32_t Mt = get_compile_time_arg_val(18);
    constexpr uint32_t R = get_compile_time_arg_val(19);  // row groups of the striped normalize

    size_t a = 0;
    const uint32_t n_stats_rows = get_arg_val<uint32_t>(a++);
    const uint32_t grp = get_arg_val<uint32_t>(a++);  // my row group
    const uint32_t Cg = get_arg_val<uint32_t>(a++);   // workers in it
    const uint32_t jw = get_arg_val<uint32_t>(a++);   // my index in it

    constexpr uint32_t onetile = 1;
    constexpr int dst0 = 0;

    compute_kernel_hw_startup(cb_in, cb_scaler, cb_xmm2);

    DataflowBuffer dfb_in(cb_in), dfb_scaler(cb_scaler), dfb_eps(cb_eps), dfb_xmm2(cb_xmm2),
        dfb_accumulate(cb_accumulate), dfb_ex2(cb_ex2), dfb_ex2pe(cb_ex2pe), dfb_rinv(cb_rinv), dfb_xn(cb_xn),
        dfb_gamma(cb_gamma), dfb_fusion(cb_fusion), dfb_out(cb_out), dfb_ex2pe_b(cb_ex2pe_b);

    // ---------------------------------------------------------------- 1. statistics (stock copy)
    if (n_stats_rows > 0) {
        constexpr auto in_input = ckl::input(
            cb_in, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
        dfb_scaler.wait_front(1);
        dfb_eps.wait_front(1);
        for (uint32_t ncht = 0; ncht < n_stats_rows; ncht++) {
            MaybeDeviceZoneScope("AGR-C-STATS");
#ifdef AGR_ABL_STATS_C
            // ablation: consume the row's blocks, emit an (unwritten) 1/RMS tile
            for (uint32_t bstart = 0; bstart < Wt; bstart += block_size) {
                dfb_in.wait_front(block_size);
                dfb_in.pop_front(block_size);
            }
            dfb_ex2pe_b.reserve_back(1);
            dfb_ex2pe_b.push_back(1);
            continue;
#endif
            // ---- layernorm_large_tensor.cpp:295-345 (RMSNORM branch) ----
            for (uint32_t bstart = 0; bstart < Wt; bstart += block_size) {
                const uint32_t bsize = (Wt - bstart) < block_size ? (Wt - bstart) : block_size;
                const bool is_first = bstart == 0;
                const bool final_iter = bstart + bsize == Wt;
                const auto block_shape =
                    ckl::IterationShape::tiles(bsize).block_size(block_size, ckl::BlockTailSync::FullBlock);
                ckl::eltwise_chain(
                    block_shape,
                    ckl::CopyTile<in_input, ckl::Dst::D0>{dfb_in},
                    ckl::Square<ckl::Dst::D0>{},
                    ckl::PackTile<ckl::output(
                        cb_xmm2, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{dfb_xmm2});

                tile_regs_acquire();
                if (!is_first) {
                    dfb_accumulate.wait_front(onetile);
                    reconfig_data_format_srca(cb_accumulate);
                    copy_init(cb_accumulate);
                    copy_tile(cb_accumulate, 0, dst0);
                    dfb_accumulate.pop_front(onetile);
                }
                dfb_xmm2.wait_front(static_cast<uint16_t>(block_size));

                reconfig_data_format(cb_scaler, cb_xmm2);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_xmm2, cb_scaler, cb_accumulate);
                for (uint32_t i = 0; i < bsize; ++i) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_xmm2, cb_scaler, i, 0, dst0);
                }

                dfb_xmm2.pop_front(static_cast<uint16_t>(block_size));

                const uint32_t pack_cb = final_iter ? cb_ex2 : cb_accumulate;
                auto& pack_obj = final_iter ? dfb_ex2 : dfb_accumulate;
                if (final_iter) {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(dst0, inv_w_bits);
                }

                reduce_uninit();
                tile_regs_commit();
                tile_regs_wait();

                pack_obj.reserve_back(onetile);
                pack_reconfig_data_format(pack_cb);
                pack_tile(dst0, pack_cb);
                tile_regs_release();
                pack_obj.push_back(onetile);
            }

            // ---- layernorm_large_tensor.cpp:357-382: 1 / sqrt(E[x^2] + eps), broadcast along the row ----
            ckl::eltwise_chain(
                ckl::IterationShape::one_tile(),
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Add,
                    ckl::input(cb_ex2),
                    ckl::input(cb_eps, ckl::WaitPolicy::None, ckl::PopPolicy::None)>{dfb_ex2, dfb_eps},
                ckl::Rsqrt<ckl::Approx::Exact, ckl::Dst::D0>{},
                ckl::PackTile<ckl::output(cb_ex2pe, ckl::ReservePolicy::None, ckl::PushPolicy::AtEnd)>{dfb_ex2pe});
            // stock broadcasts in place (output = dfb_ex2pe); here the broadcast tile goes to its own fp32 CB so the
            // writer can never pick up the column tile before the broadcast replaced it (same op, same format)
            ckl::unary_bcast<ckl::BroadcastDim::Col, ckl::input(cb_ex2pe), ckl::output(cb_ex2pe_b)>(
                ckl::IterationShape::one_tile(), dfb_ex2pe, dfb_ex2pe_b);
            // the writer pops the broadcast tile once it has shipped it to the row's normalize workers
        }
        dfb_scaler.pop_front(1);
        dfb_eps.pop_front(1);
    }

    // ---------------------------------------------------------------- 2. normalize (stock's final pass)
    {
        MaybeDeviceZoneScope("AGR-C-NORM");
        const uint32_t rows = stripe_rows(Mt, R, grp, Cg);
        for (uint32_t i = 0; i < rows; ++i) {
            {
                MaybeDeviceZoneScope("AGR-C-RINV-WAIT");
                dfb_rinv.wait_front(1);  // this row's 1/RMS (cb_rinv ring slot i % S)
            }
            const uint32_t row_n = stripe_row(i, Wt, Cg, jw).n;
            for (uint32_t m = 0; m < row_n; m += norm_block) {
                const uint32_t n = (row_n - m) < norm_block ? (row_n - m) : norm_block;
                const auto shape = ckl::IterationShape::tiles(n).block_size(norm_block, ckl::BlockTailSync::FullBlock);
#ifdef AGR_ABL_NORM_C
                (void)shape;
                dfb_xn.wait_front(norm_block);
                dfb_xn.pop_front(norm_block);
                if constexpr (has_gamma) {
                    dfb_gamma.wait_front(norm_block);
                    dfb_gamma.pop_front(norm_block);
                }
                dfb_out.reserve_back(norm_block);
                dfb_out.push_back(norm_block);
                continue;
#endif
                if constexpr (has_gamma) {
                    ckl::eltwise_chain(
                        shape,
                        ckl::BinaryFpu<
                            ckl::BinaryFpuOp::Mul,
                            ckl::input(
                                cb_xn,
                                ckl::WaitPolicy::PerBlockSize,
                                ckl::PopPolicy::PerBlockSize,
                                ckl::InputTileMapping::Block),
                            ckl::input(cb_rinv, ckl::WaitPolicy::None, ckl::PopPolicy::None)>{dfb_xn, dfb_rinv},
                        ckl::PackTile<ckl::output(
                            cb_fusion, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{dfb_fusion});
                    ckl::eltwise_chain(
                        shape,
                        ckl::BinaryFpu<
                            ckl::BinaryFpuOp::Mul,
                            ckl::input(
                                cb_fusion,
                                ckl::WaitPolicy::PerBlockSize,
                                ckl::PopPolicy::PerBlockSize,
                                ckl::InputTileMapping::Block),
                            ckl::input(
                                cb_gamma,
                                ckl::BroadcastDim::Row,
                                ckl::WaitPolicy::PerBlockSize,
                                ckl::PopPolicy::PerBlockSize,
                                ckl::InputTileMapping::Block)>{dfb_fusion, dfb_gamma},
                        ckl::PackTile<ckl::output(
                            cb_out, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{dfb_out});
                } else {
                    ckl::eltwise_chain(
                        shape,
                        ckl::BinaryFpu<
                            ckl::BinaryFpuOp::Mul,
                            ckl::input(
                                cb_xn,
                                ckl::WaitPolicy::PerBlockSize,
                                ckl::PopPolicy::PerBlockSize,
                                ckl::InputTileMapping::Block),
                            ckl::input(cb_rinv, ckl::WaitPolicy::None, ckl::PopPolicy::None)>{dfb_xn, dfb_rinv},
                        ckl::PackTile<ckl::output(
                            cb_out, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize)>{dfb_out});
                }
            }
            dfb_rinv.pop_front(1);  // frees the ring slot (the reader reports it to the producer of row i + S)
        }
    }
}
