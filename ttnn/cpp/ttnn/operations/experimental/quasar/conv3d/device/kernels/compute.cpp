// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include <algorithm>
#include <optional>
#include "api/tile_constants.h"

#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

// Quasar bakes the pack destination into the packer at its last PACK init, and none of the inits here
// (tilize, matmul_block, copy, add, add_bcast_rows) carries one there: every switch of the pack destination
// needs a pack_init. WH/BH: those inits and pack_reconfig_data_format retarget the packer themselves.
ALWI void retarget_packer([[maybe_unused]] uint32_t out_dfb) {
#ifdef ARCH_QUASAR
    pack_init(out_dfb);
#endif
}

// Slightly modified from compute_common.hpp
template <typename OutDFB>
void matmul_blocks(
    const uint32_t in0_cb,
    const uint32_t in1_cb,
    OutDFB& out_cb_obj,
    const uint32_t M,
    const uint32_t N,
    const uint32_t K,
    const uint32_t in0_num_subblocks,
    const uint32_t in1_num_subblocks,
    const uint32_t in0_block_w,
    const uint32_t subblock_h,
    const uint32_t subblock_w,
    const bool transpose) {
    const uint32_t out_cb = out_cb_obj.get_id();
    // precondition: in0_cb has M*K produced
    // precondition: in1_cb has K*N produced
    // postcondition: in0_cb is full, in1_cb is empty
    // postcondition: out_cb has M*N produced
    // Restore matmul formats before init validates them; the fp32 tail may have changed them.
    // Matmul maps input 0 to SrcB and input 1 to SrcA.
    reconfig_data_format(in1_cb, in0_cb);
    matmul_block_init(
        in0_cb, in1_cb, transpose /*transpose*/, subblock_w /*ct_dim*/, subblock_h /*rt_dim*/, in0_block_w /*kt_dim*/);
    retarget_packer(out_cb);

    uint32_t output_num_tiles = M * N;
    uint32_t out_subblock_num_tiles = subblock_h * subblock_w;
    uint32_t in0_index_offset = 0;

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; ++in0_subblock) {
        uint32_t in1_index_offset = 0;
        for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; ++in1_subblock) {
            tile_regs_acquire();

            uint32_t dst_index = 0;
            uint32_t in0_index = in0_index_offset;
            uint32_t in1_index = in1_index_offset;

            for (uint32_t inner_dim = 0; inner_dim < in0_block_w; inner_dim++) {
                matmul_block(
                    in0_cb, in1_cb, in0_index, in1_index, dst_index, transpose, subblock_w, subblock_h, in0_block_w);
                in0_index++;
                in1_index += N;
            }
            tile_regs_commit();

            out_cb_obj.reserve_back(out_subblock_num_tiles);
            tile_regs_wait();
            for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                pack_tile(i, out_cb);
            }
            out_cb_obj.push_back(out_subblock_num_tiles);
            tile_regs_release();
            in1_index_offset += subblock_w;
        }
        in0_index_offset += subblock_h * in0_block_w;
    }
}

ALWI void pack_tile_with_wh_destination_wait(uint32_t tile, uint32_t out_cb, uint32_t pack_sequence_idx) {
#if defined(ARCH_WORMHOLE)
    if (pack_sequence_idx != 0) {
        // Workaround for https://github.com/tenstorrent/tt-metal/issues/44077:
        // WH pack_tile reprograms the packer L1 destination. Wait before the
        // next tile rewrites that address while the previous pack is in flight.
        PACK(TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK));
    }
#endif
    pack_tile(tile, out_cb);
}

// Split-operand matmul: hi*hi + hi*lo + lo*hi, fp32 DST.
template <typename OutDFB>
void matmul_blocks_split(
    const uint32_t in0_hi_cb,
    const uint32_t in0_lo_cb,
    const uint32_t in1_hi_cb,
    const uint32_t in1_lo_cb,
    OutDFB& out_cb_obj,
    const uint32_t M,
    const uint32_t N,
    const uint32_t K,
    const uint32_t in0_num_subblocks,
    const uint32_t in1_num_subblocks,
    const uint32_t in0_block_w,
    const uint32_t subblock_h,
    const uint32_t subblock_w,
    const bool transpose) {
    const uint32_t out_cb = out_cb_obj.get_id();
    reconfig_data_format(in1_hi_cb, in0_hi_cb);
    matmul_block_init(
        in0_hi_cb,
        in1_hi_cb,
        transpose /*transpose*/,
        subblock_w /*ct_dim*/,
        subblock_h /*rt_dim*/,
        in0_block_w /*kt_dim*/);
    retarget_packer(out_cb);

    uint32_t out_subblock_num_tiles = subblock_h * subblock_w;
    uint32_t in0_index_offset = 0;

    const uint32_t in0_cbs[3] = {in0_hi_cb, in0_hi_cb, in0_lo_cb};
    const uint32_t in1_cbs[3] = {in1_hi_cb, in1_lo_cb, in1_hi_cb};

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; ++in0_subblock) {
        uint32_t in1_index_offset = 0;
        for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; ++in1_subblock) {
            tile_regs_acquire();

            for (uint32_t pass = 0; pass < 3; ++pass) {
                uint32_t dst_index = 0;
                uint32_t in0_index = in0_index_offset;
                uint32_t in1_index = in1_index_offset;
                for (uint32_t inner_dim = 0; inner_dim < in0_block_w; inner_dim++) {
                    matmul_block(
                        in0_cbs[pass],
                        in1_cbs[pass],
                        in0_index,
                        in1_index,
                        dst_index,
                        transpose,
                        subblock_w,
                        subblock_h,
                        in0_block_w);
                    in0_index++;
                    in1_index += N;
                }
            }
            tile_regs_commit();

            out_cb_obj.reserve_back(out_subblock_num_tiles);
            tile_regs_wait();
            for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                pack_tile(i, out_cb);
            }
            out_cb_obj.push_back(out_subblock_num_tiles);
            tile_regs_release();
            in1_index_offset += subblock_w;
        }
        in0_index_offset += subblock_h * in0_block_w;
    }
}

// Split fp32 tiles: hi = bf16(x), lo = x - hi; in_cb fp32.
template <uint32_t num_tiles, typename InDFB, typename HiDFB, typename LoDFB>
void split_operand_block(InDFB& in_cb_obj, HiDFB& hi_cb_obj, LoDFB& lo_cb_obj) {
    const uint32_t in_cb = in_cb_obj.get_id();
    const uint32_t hi_cb = hi_cb_obj.get_id();
    const uint32_t lo_cb = lo_cb_obj.get_id();
    constexpr uint32_t DST_LO = 0;
    constexpr uint32_t DST_HI = 1;
    in_cb_obj.wait_front(num_tiles);
    hi_cb_obj.reserve_back(num_tiles);
    lo_cb_obj.reserve_back(num_tiles);
    reconfig_data_format_srca(in_cb);
    copy_init(in_cb);
    pack_reconfig_data_format(hi_cb);
    typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
    sub_binary_tile_init();
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(in_cb, i, DST_LO);
        copy_tile(in_cb, i, DST_HI);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(DST_HI);
        sub_binary_tile(DST_LO, DST_HI, DST_LO);
        tile_regs_commit();
        tile_regs_wait();
        retarget_packer(hi_cb);
        pack_tile_with_wh_destination_wait(DST_HI, hi_cb, 2 * i);
        retarget_packer(lo_cb);
        pack_tile_with_wh_destination_wait(DST_LO, lo_cb, 2 * i + 1);
        tile_regs_release();
    }
    hi_cb_obj.push_back(num_tiles);
    lo_cb_obj.push_back(num_tiles);
    in_cb_obj.pop_front(num_tiles);
}

template <uint32_t rows, uint32_t cols, uint32_t add_dst_tiles, typename InoutDFB, typename BiasDFB>
void add_bias_inplace(InoutDFB& inout_cb_obj, BiasDFB& bias_cb_obj) {
    constexpr uint32_t num_tiles = rows * cols;

    const uint32_t inout_cb = inout_cb_obj.get_id();
    const uint32_t bias_cb = bias_cb_obj.get_id();

    add_bcast_rows_init(inout_cb, bias_cb);
    retarget_packer(inout_cb);
    inout_cb_obj.wait_front(num_tiles);
    bias_cb_obj.wait_front(cols);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t col_start = 0; col_start < cols; col_start += add_dst_tiles) {
            const uint32_t cols_cur = std::min(add_dst_tiles, cols - col_start);
            tile_regs_acquire();
            for (uint32_t j = 0; j < cols_cur; ++j) {
                add_tiles_bcast_rows(inout_cb, bias_cb, j, col_start + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            inout_cb_obj.pop_front(cols_cur);
            inout_cb_obj.reserve_back(cols_cur);
            for (uint32_t j = 0; j < cols_cur; ++j) {
                pack_tile_with_wh_destination_wait(j, inout_cb, i * cols + col_start + j);
            }
            inout_cb_obj.push_back(cols_cur);
            tile_regs_release();
        }
    }
}

template <uint32_t num_tiles, uint32_t add_dst_tiles, typename InoutDFB, typename AddDFB>
void add_block_inplace_math(InoutDFB& inout_cb_obj, AddDFB& add_cb_obj) {
    const uint32_t inout_cb = inout_cb_obj.get_id();
    const uint32_t add_cb = add_cb_obj.get_id();

    add_init(inout_cb, add_cb);
    retarget_packer(inout_cb);
    for (uint32_t i = 0; i < num_tiles; i += add_dst_tiles) {
        const uint32_t tiles_cur = std::min(add_dst_tiles, num_tiles - i);
        tile_regs_acquire();
        for (uint32_t tile = 0; tile < tiles_cur; ++tile) {
            add_tiles(inout_cb, add_cb, tile, tile, tile);
        }
        tile_regs_commit();
        tile_regs_wait();
        inout_cb_obj.pop_front(tiles_cur);
        add_cb_obj.pop_front(tiles_cur);
        inout_cb_obj.reserve_back(tiles_cur);
        for (uint32_t tile = 0; tile < tiles_cur; ++tile) {
            pack_tile_with_wh_destination_wait(tile, inout_cb, i + tile);
        }
        inout_cb_obj.push_back(tiles_cur);
        tile_regs_release();
    }
}

// fp32-exact reduction of worker partials. The FPU `add_tiles` form re-rounds the running
// partial to ~TF32 through SrcA/SrcB on every add, even though the CBs store fp32. Here the
// running partial lives in `acc_cb` between iterations, remote partials arrive in `remote_cb`,
// and all three CBs (local/remote/acc) are `UnpackToDestFp32`, so `copy_tile` +
// `add_binary_tile` keep the sum exact end to end. The last iteration packs back into
// `local_cb` for the bias/untilize tail. DST: 2 tiles. Blackhole remap stays enabled: these
// LLKs and the packer all use logical DST tile indices and observe the same row-address remap.
template <uint32_t num_tiles, typename LocalDFB, typename RemoteDFB, typename AccDFB>
void reduce_block_fp32_sfpu(
    LocalDFB& local_cb_obj, RemoteDFB& remote_cb_obj, AccDFB& acc_cb_obj, uint32_t num_workers) {
    const uint32_t local_cb = local_cb_obj.get_id();
    const uint32_t remote_cb = remote_cb_obj.get_id();
    const uint32_t acc_cb = acc_cb_obj.get_id();
    constexpr uint32_t DST_ACC = 0;
    constexpr uint32_t DST_OPERAND = 1;
    for (uint32_t w = 0; w < num_workers; ++w) {
        const bool from_local = (w == 0);
        const bool to_local = (w + 1 == num_workers);
        const uint32_t src_cb = from_local ? local_cb : acc_cb;
        auto& src_obj = from_local ? local_cb_obj : acc_cb_obj;
        const uint32_t dst_cb = to_local ? local_cb : acc_cb;
        auto& dst_obj = to_local ? local_cb_obj : acc_cb_obj;
        remote_cb_obj.wait_front(num_tiles);
        if (!from_local) {
            src_obj.wait_front(num_tiles);
        }
        retarget_packer(dst_cb);
        for (uint32_t i = 0; i < num_tiles; ++i) {
            tile_regs_acquire();
            copy_init(src_cb);
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(src_cb, 0, DST_ACC);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            copy_init(remote_cb);
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(remote_cb, 0, DST_OPERAND);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            add_binary_tile_init();
            add_binary_tile(DST_ACC, DST_OPERAND, DST_ACC);
            tile_regs_commit();
            tile_regs_wait();
            src_obj.pop_front(1);
            remote_cb_obj.pop_front(1);
            dst_obj.reserve_back(1);
            pack_tile_with_wh_destination_wait(DST_ACC, dst_cb, i);
            dst_obj.push_back(1);
            tile_regs_release();
        }
    }
}

// fp32-exact bias add. `add_tiles_bcast_rows` would unpack the finished output through
// SrcA/SrcB (rounding it to ~TF32) and cannot read an UnpackToDestFp32 CB at all; here the
// output tile reaches DST exactly via `copy_tile`, and the bias row is materialized by a
// ROW-broadcast datacopy. Both CBs must be flagged UnpackToDestFp32 by the host -- an unflagged
// fp32 bias CB would steer `unary_bcast` onto the SrcB/B2D route, which is broken with fp32
// dest (tt-llk#1338) and returns garbage on Wormhole. DST: 2 tiles.
template <uint32_t rows, uint32_t cols, typename InoutDFB, typename BiasDFB>
void add_bias_inplace_sfpu(InoutDFB& inout_cb_obj, BiasDFB& bias_cb_obj) {
    const uint32_t inout_cb = inout_cb_obj.get_id();
    const uint32_t bias_cb = bias_cb_obj.get_id();
    constexpr uint32_t DST_ACC = 0;
    constexpr uint32_t DST_OPERAND = 1;
    inout_cb_obj.wait_front(rows * cols);
    bias_cb_obj.wait_front(cols);
    retarget_packer(inout_cb);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            tile_regs_acquire();
            copy_init(inout_cb);
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(inout_cb, 0, DST_ACC);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            unary_bcast_init<BroadcastType::ROW>(bias_cb);
            unary_bcast<BroadcastType::ROW>(bias_cb, j, DST_OPERAND);
            add_binary_tile_init();
            add_binary_tile(DST_ACC, DST_OPERAND, DST_ACC);
            tile_regs_commit();
            tile_regs_wait();
            inout_cb_obj.pop_front(1);
            inout_cb_obj.reserve_back(1);
            pack_tile_with_wh_destination_wait(DST_ACC, inout_cb, i * cols + j);
            inout_cb_obj.push_back(1);
            tile_regs_release();
        }
    }
    // Deliberately no bias pop: the caller pops it once per C_out block, matching add_bias_inplace.
}

template <
    uint32_t rows,
    uint32_t cols,
    bool fp32_interm,
    uint32_t in_cb,
    uint32_t out_cb,
    typename InDFB,
    typename OutDFB>
void untilize_block(InDFB& in_dfb, OutDFB& out_dfb) {
    constexpr auto untilize_reconfig_mode =
        fp32_interm ? compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::UnpackReconfigure
                    : compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure;
    retarget_packer(out_cb);
    compute_kernel_lib::untilize<
        cols,
        in_cb,
        out_cb,
        compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::untilize_config::WaitMode::WaitUpfront,
        untilize_reconfig_mode,
        compute_kernel_lib::untilize_config::RemapMode::AssumeConfigured>(in_dfb, out_dfb, rows);
}

template <
    uint32_t rows,
    uint32_t cols,
    bool use_fp32_partials,
    bool use_fp32_exact,
    bool use_bias,
    uint32_t inout_cb,
    uint32_t bias_cb,
    uint32_t out_cb,
    typename InoutDFB,
    typename OutDFB>
void bias_untilize_fullblock_math(
    InoutDFB& inout_cb_obj, std::optional<DataflowBufferAnyPattern>& bias_cb_obj, OutDFB& out_cb_obj) {
    inout_cb_obj.wait_front(rows * cols);
    if constexpr (use_bias) {
        if constexpr (use_fp32_exact) {
            // The interm CB is UnpackToDestFp32 on this path; the FPU bcast add cannot read it.
            reconfig_data_format(inout_cb, bias_cb);
            add_bias_inplace_sfpu<rows, cols>(inout_cb_obj, *bias_cb_obj);
        } else {
            if constexpr (use_fp32_partials) {
                reconfig_data_format(inout_cb, bias_cb);
            }
            add_bias_inplace<rows, cols, compute_kernel_lib::DEST_AUTO_LIMIT>(inout_cb_obj, *bias_cb_obj);
        }
    }
    untilize_block<rows, cols, use_fp32_partials || use_fp32_exact, inout_cb, out_cb>(inout_cb_obj, out_cb_obj);
}

template <
    uint32_t rows,
    uint32_t cols,
    bool use_fp32_partials,
    bool use_fp32_exact,
    uint32_t local_cb,
    uint32_t remote_cb,
    typename LocalDFB>
void reduce_fullblock_inplace_math(
    LocalDFB& local_cb_obj,
    std::optional<DataflowBufferAnyPattern>& remote_cb_obj,
    std::optional<DataflowBufferAnyPattern>& acc_cb_obj,
    uint32_t num_workers) {
    constexpr uint32_t num_tiles = rows * cols;

    local_cb_obj.wait_front(num_tiles);

    if constexpr (use_fp32_exact) {
        reconfig_data_format(local_cb, remote_cb);
        pack_reconfig_data_format(local_cb);
        reduce_block_fp32_sfpu<num_tiles>(local_cb_obj, *remote_cb_obj, *acc_cb_obj, num_workers);
    } else {
        if constexpr (use_fp32_partials) {
            // fp32-FORMAT partial CBs under a non-fp32 output: the FPU adds are fine (the CBs are
            // not UnpackToDestFp32 here) but unpack/pack must be reconfigured for the wider format.
            reconfig_data_format(local_cb, remote_cb);
            pack_reconfig_data_format(local_cb);
        }
        for (uint32_t i = 0; i < num_workers; i++) {
            remote_cb_obj->wait_front(num_tiles);
            add_block_inplace_math<num_tiles, compute_kernel_lib::DEST_AUTO_LIMIT>(local_cb_obj, *remote_cb_obj);
        }
    }
}

template <
    uint32_t rows,
    uint32_t cols,
    bool use_fp32_partials,
    bool use_fp32_exact,
    bool use_bias,
    uint32_t local_cb,
    uint32_t remote_cb,
    uint32_t bias_cb,
    uint32_t out_cb,
    typename LocalDFB,
    typename OutDFB>
void reduce_bias_untilize_fullblock(
    LocalDFB& local_cb_obj,
    std::optional<DataflowBufferAnyPattern>& remote_cb_obj,
    std::optional<DataflowBufferAnyPattern>& bias_cb_obj,
    OutDFB& out_cb_obj,
    std::optional<DataflowBufferAnyPattern>& acc_cb_obj,
    uint32_t num_workers) {
    if (num_workers > 0) {
        reduce_fullblock_inplace_math<rows, cols, use_fp32_partials, use_fp32_exact, local_cb, remote_cb>(
            local_cb_obj, remote_cb_obj, acc_cb_obj, num_workers);
    }
    bias_untilize_fullblock_math<rows, cols, use_fp32_partials, use_fp32_exact, use_bias, local_cb, bias_cb, out_cb>(
        local_cb_obj, bias_cb_obj, out_cb_obj);
}

// The id of an optional DFB, or `unbound` when the program does not bind it. A pointer test on the
// token itself fails -Werror both ways (the address is never null / a null `this`), so it is done here.
template <typename Token>
constexpr uint32_t dfb_id_or(const Token* token, uint32_t unbound) {
    return token != nullptr ? static_cast<uint32_t>(*token) : unbound;
}

void kernel_main() {
    constexpr uint32_t cb_vol2col_rm = dfb::vol2col_rm;
    constexpr uint32_t cb_vol2col_tiled = dfb::vol2col_tiled;
    constexpr uint32_t cb_weight_tiled = dfb::weight_tiled;
    constexpr uint32_t cb_matmul_interm_tiled = dfb::interm;
    constexpr uint32_t cb_matmul_result_rm = dfb::result_rm;
    // The optional DFBs take id 32 when they are not bound; only code paths that never run see it.
    constexpr uint32_t cb_bias_tiled = dfb_id_or(dfb::get_token_if_present<"bias_tiled">(), 32);
    constexpr uint32_t cb_reduction_tiled = dfb_id_or(dfb::get_token_if_present<"reduction">(), 32);
    constexpr uint32_t cb_partials_ready = dfb_id_or(dfb::get_token_if_present<"partials_ready">(), 32);
    constexpr uint32_t cb_worker_ack_back = dfb_id_or(dfb::get_token_if_present<"worker_ack">(), 32);
    constexpr uint32_t cb_reduction_acc_tiled = dfb_id_or(dfb::get_token_if_present<"reduction_acc">(), 32);
    constexpr uint32_t cb_x_hi_tiled = dfb_id_or(dfb::get_token_if_present<"x_hi">(), 32);
    constexpr uint32_t cb_x_lo_tiled = dfb_id_or(dfb::get_token_if_present<"x_lo">(), 32);
    constexpr uint32_t cb_weight_lo_tiled = dfb_id_or(dfb::get_token_if_present<"weight_lo_tiled">(), 32);

    constexpr uint32_t N = get_arg(args::N);

    constexpr uint32_t num_patches = get_arg(args::num_patches);
    constexpr uint32_t matmul_M_t = get_arg(args::matmul_M_t);
    constexpr uint32_t matmul_K_t = get_arg(args::matmul_K_t);
    constexpr uint32_t matmul_N_t = get_arg(args::matmul_N_t);

    constexpr bool use_bias = get_arg(args::use_bias) == 1;
    constexpr uint32_t T_block_size = get_arg(args::T_block_size);
    constexpr uint32_t H_block_size = get_arg(args::H_block_size);
    constexpr uint32_t W_block_size = get_arg(args::W_block_size);

    // matmul parameters
    constexpr uint32_t in0_num_subblocks = get_arg(args::in0_num_subblocks);
    constexpr uint32_t in1_num_subblocks = get_arg(args::in1_num_subblocks);
    constexpr uint32_t in0_block_w = get_arg(args::in0_block_w);
    constexpr uint32_t subblock_h = get_arg(args::subblock_h);
    constexpr uint32_t subblock_w = get_arg(args::subblock_w);

    // fp32-FORMAT partial DFBs (multi-C_in-block with fp32 dest): format reconfigs required around
    // the interm reads even when the data dtype is bf16.
    constexpr bool use_fp32_partials = get_arg(args::use_fp32_partials) == 1;
    // Stream final single-tile C_out rows through bias/untilize when the writer can overlap the compute tail.
    constexpr bool enable_streaming_output = get_arg(args::enable_streaming_output) == 1;
    // fp32-exact output path: SFPU reduction/bias + UnpackToDest DFB reads (fp32 dtype + fp32 dest).
    constexpr bool use_fp32_exact = get_arg(args::use_fp32_exact) == 1;
    constexpr bool operand_split = get_arg(args::operand_split) == 1;
    constexpr uint32_t cb_matmul_in0 = operand_split ? cb_x_hi_tiled : cb_vol2col_tiled;

    constexpr uint32_t weight_tiles = matmul_K_t * matmul_N_t;
    constexpr uint32_t output_tiles = matmul_M_t * matmul_N_t;
    constexpr uint32_t batch_tiles = subblock_h * matmul_K_t;
    constexpr uint32_t subblock_tiles = subblock_h * matmul_N_t;

    DataflowBuffer cb_vol2col_rm_cb(dfb::vol2col_rm);
    DataflowBuffer cb_vol2col_tiled_cb(dfb::vol2col_tiled);
    DataflowBuffer cb_weight_tiled_cb(dfb::weight_tiled);
    // Any-pattern: reduce_block_fp32_sfpu picks between interm and reduction_acc at run time, so both need one type.
    DataflowBufferAnyPattern cb_matmul_interm_tiled_cb(dfb::interm);
    DataflowBuffer cb_matmul_result_rm_cb(dfb::result_rm);
    std::optional<DataflowBufferAnyPattern> cb_bias_tiled_cb, cb_reduction_tiled_cb, partials_ready, worker_ack,
        cb_reduction_acc_tiled_cb, cb_x_hi_tiled_cb, cb_x_lo_tiled_cb, cb_weight_lo_tiled_cb;
    if constexpr (use_bias) {
        cb_bias_tiled_cb.emplace(cb_bias_tiled);
    }
    // The reduction DFBs have no compile-time flag of their own; an unbound one has id 32 (see above).
    if constexpr (cb_reduction_tiled != 32) {
        cb_reduction_tiled_cb.emplace(cb_reduction_tiled);
        partials_ready.emplace(cb_partials_ready);
        worker_ack.emplace(cb_worker_ack_back);
    }
    if constexpr (cb_reduction_acc_tiled != 32) {
        cb_reduction_acc_tiled_cb.emplace(cb_reduction_acc_tiled);
    }
    if constexpr (operand_split) {
        cb_x_hi_tiled_cb.emplace(cb_x_hi_tiled);
        cb_x_lo_tiled_cb.emplace(cb_x_lo_tiled);
        cb_weight_lo_tiled_cb.emplace(cb_weight_lo_tiled);
    }

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_matmul_in0, cb_weight_tiled, cb_matmul_interm_tiled);
    matmul_init(cb_matmul_in0, cb_weight_tiled);
    MATH((llk_math_reconfig_remap(true)));

    // Load range parameters
    const uint32_t c_in_block_start = get_arg(args::c_in_block_start);
    const uint32_t c_in_block_end = get_arg(args::c_in_block_end);
    const uint32_t c_out_block_start = get_arg(args::c_out_block_start);
    const uint32_t c_out_block_end = get_arg(args::c_out_block_end);
    const uint32_t t_out_start = get_arg(args::t_out_start);
    const uint32_t t_out_end = get_arg(args::t_out_end);
    const uint32_t h_out_start = get_arg(args::h_out_start);
    const uint32_t h_out_end = get_arg(args::h_out_end);
    const uint32_t w_out_start = get_arg(args::w_out_start);
    const uint32_t w_out_end = get_arg(args::w_out_end);
    const uint32_t is_reducer = get_arg(args::is_reducer);
    const uint32_t num_workers = get_arg(args::num_workers);

    // Process each batch element
    for (uint32_t batch_idx = 0; batch_idx < N; batch_idx++) {
        for (uint32_t c_in_block = c_in_block_start; c_in_block < c_in_block_end; c_in_block++) {
            // Process only assigned C_out blocks
            for (uint32_t c_out_block = c_out_block_start; c_out_block < c_out_block_end; c_out_block++) {
                // Bias must be ready before the first spatial block's reduction.
                // Weight wait is deferred to right before matmul so the first
                // tilize overlaps with BRISC's DRAM weight read.
                if constexpr (use_bias) {
                    if (is_reducer) {
                        cb_bias_tiled_cb->wait_front(matmul_N_t);
                    }
                }

                // 3D blocking loops over assigned ranges:
                for (uint32_t t_block = t_out_start; t_block < t_out_end; t_block += T_block_size) {
                    for (uint32_t h_block = h_out_start; h_block < h_out_end; h_block += H_block_size) {
                        for (uint32_t w_block = w_out_start; w_block < w_out_end; w_block += W_block_size) {
                            // Fused tilize+matmul: tilize subblock_h rows, then
                            // matmul the batch. Repeat matmul_M_t/subblock_h times.
                            // Saves (M_t - subblock_h) * K_t tiles of L1 vs full M_t*K_t.
                            {
                                uint32_t patches_left = num_patches;
                                for (uint32_t m_start = 0; m_start < matmul_M_t; m_start += subblock_h) {
                                    // Phase 1: tilize subblock_h rows into cb_vol2col_tiled
                                    for (uint32_t m = 0; m < subblock_h; m++) {
                                        const uint32_t patches_this_row = (patches_left >= tt::constants::TILE_HEIGHT)
                                                                              ? tt::constants::TILE_HEIGHT
                                                                              : patches_left;
                                        if constexpr (use_fp32_partials || use_fp32_exact) {
                                            pack_reconfig_data_format(cb_vol2col_tiled);
                                            reconfig_data_format_srca(cb_vol2col_rm);
                                        }
                                        retarget_packer(cb_vol2col_tiled);
                                        compute_kernel_lib::tilize<
                                            matmul_K_t,
                                            cb_vol2col_rm,
                                            cb_vol2col_tiled,
                                            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
                                            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
                                            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::
                                                NoReconfigure,
                                            compute_kernel_lib::tilize_config::Fp32Mode::Fast,
                                            compute_kernel_lib::tilize_config::RemapMode::AssumeConfigured>(
                                            cb_vol2col_rm_cb, cb_vol2col_tiled_cb, 1, patches_this_row);
                                        patches_left -= patches_this_row;
                                    }

                                    if constexpr (use_fp32_partials || use_fp32_exact) {
                                        pack_reconfig_data_format(cb_matmul_interm_tiled);
                                    }

                                    // Wait for weights — deferred so tilize overlaps with BRISC's DRAM read.
                                    cb_weight_tiled_cb.wait_front(weight_tiles);

                                    // Phase 2: matmul the batch
                                    if constexpr (operand_split) {
                                        cb_weight_lo_tiled_cb->wait_front(weight_tiles);
                                        split_operand_block<batch_tiles>(
                                            cb_vol2col_tiled_cb, *cb_x_hi_tiled_cb, *cb_x_lo_tiled_cb);
                                        pack_reconfig_data_format(cb_matmul_interm_tiled);
                                        cb_x_hi_tiled_cb->wait_front(batch_tiles);
                                        cb_x_lo_tiled_cb->wait_front(batch_tiles);
                                        matmul_blocks_split(
                                            cb_x_hi_tiled,
                                            cb_x_lo_tiled,
                                            cb_weight_tiled,
                                            cb_weight_lo_tiled,
                                            cb_matmul_interm_tiled_cb,
                                            subblock_h,
                                            matmul_N_t,
                                            matmul_K_t,
                                            in0_num_subblocks,
                                            in1_num_subblocks,
                                            in0_block_w,
                                            subblock_h,
                                            subblock_w,
                                            false /* transpose */);
                                        cb_x_hi_tiled_cb->pop_front(batch_tiles);
                                        cb_x_lo_tiled_cb->pop_front(batch_tiles);
                                    } else {
                                        cb_vol2col_tiled_cb.wait_front(batch_tiles);
                                        matmul_blocks(
                                            cb_vol2col_tiled,
                                            cb_weight_tiled,
                                            cb_matmul_interm_tiled_cb,
                                            subblock_h,
                                            matmul_N_t,
                                            matmul_K_t,
                                            in0_num_subblocks,
                                            in1_num_subblocks,
                                            in0_block_w,
                                            subblock_h,
                                            subblock_w,
                                            false /* transpose */);
                                        cb_vol2col_tiled_cb.pop_front(batch_tiles);
                                    }

                                    if constexpr (enable_streaming_output) {
                                        // Streaming emits subblocks before cb_matmul_interm_tiled is physically full,
                                        // so bias uses math add and untilizes immediately.
                                        cb_matmul_interm_tiled_cb.wait_front(subblock_tiles);

                                        if constexpr (use_bias) {
                                            if constexpr (use_fp32_exact) {
                                                reconfig_data_format(cb_matmul_interm_tiled, cb_bias_tiled);
                                                add_bias_inplace_sfpu<subblock_h, matmul_N_t>(
                                                    cb_matmul_interm_tiled_cb, *cb_bias_tiled_cb);
                                            } else {
                                                if constexpr (use_fp32_partials) {
                                                    reconfig_data_format(cb_matmul_interm_tiled, cb_bias_tiled);
                                                }
                                                add_bias_inplace<
                                                    subblock_h,
                                                    matmul_N_t,
                                                    compute_kernel_lib::DEST_AUTO_LIMIT>(
                                                    cb_matmul_interm_tiled_cb, *cb_bias_tiled_cb);
                                            }
                                        }

                                        constexpr auto untilize_reconfig_mode_sb =
                                            use_fp32_exact ? compute_kernel_lib::untilize_config::
                                                                 ReconfigureRegisterDatatypeMode::UnpackReconfigure
                                                           : compute_kernel_lib::untilize_config::
                                                                 ReconfigureRegisterDatatypeMode::NoReconfigure;
                                        retarget_packer(cb_matmul_result_rm);
                                        compute_kernel_lib::untilize<
                                            matmul_N_t,
                                            cb_matmul_interm_tiled,
                                            cb_matmul_result_rm,
                                            compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
                                            compute_kernel_lib::untilize_config::WaitMode::WaitUpfront,
                                            untilize_reconfig_mode_sb,
                                            compute_kernel_lib::untilize_config::RemapMode::AssumeConfigured>(
                                            cb_matmul_interm_tiled_cb, cb_matmul_result_rm_cb, subblock_h);
                                    }
                                }
                            }

                            if constexpr (!enable_streaming_output) {
                                // Stall on matmul/bias to finish
                                cb_matmul_interm_tiled_cb.wait_front(output_tiles);

                                if (!is_reducer) {
                                    // not reducer implies that we are a worker and there are multiple workers in this
                                    // reduction group

                                    // Signal to writer that we have partial results. The reserve/push and the
                                    // wait/pops below carry no data; the dummy pack/unpack order them on Quasar
                                    // (TEN-4746) and are no-ops on Wormhole/Blackhole.
                                    partials_ready->reserve_back(output_tiles);
                                    dummy_pack(cb_partials_ready);
                                    partials_ready->push_back(output_tiles);

                                    // Wait for writer to ack that our data has been used
                                    worker_ack->wait_front(1);
                                    dummy_unpack(cb_worker_ack_back);
                                    worker_ack->pop_front(1);

                                    // Clear our partial results and continue
                                    dummy_unpack(cb_matmul_interm_tiled);
                                    cb_matmul_interm_tiled_cb.pop_front(output_tiles);
                                } else {
                                    // We are a reducer core.
                                    reduce_bias_untilize_fullblock<
                                        matmul_M_t,
                                        matmul_N_t,
                                        use_fp32_partials,
                                        use_fp32_exact,
                                        use_bias,
                                        cb_matmul_interm_tiled,
                                        cb_reduction_tiled,
                                        cb_bias_tiled,
                                        cb_matmul_result_rm>(
                                        cb_matmul_interm_tiled_cb,
                                        cb_reduction_tiled_cb,
                                        cb_bias_tiled_cb,
                                        cb_matmul_result_rm_cb,
                                        cb_reduction_acc_tiled_cb,
                                        num_workers);
                                }
                            }  // end if constexpr (!enable_streaming_output)
                        }
                    }
                }
                // Free space for next block of weights
                cb_weight_tiled_cb.pop_front(weight_tiles);
                if constexpr (operand_split) {
                    cb_weight_lo_tiled_cb->pop_front(weight_tiles);
                }
                if constexpr (use_bias) {
                    if (is_reducer) {
                        cb_bias_tiled_cb->pop_front(matmul_N_t);
                    }
                }
            }
        }
    }
}
