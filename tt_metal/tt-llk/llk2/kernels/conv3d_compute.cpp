// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/experimental/conv3d/device/kernels/compute.cpp: the same compile-time args
// (positions 0..34), runtime args and buffer protocol, in LLK 2.0 calls. The program factory selects it (TT_LLK2=1)
// for the forms implemented here:
//   bf16 activations, weights, bias and output; fp32 Dest (half sync); out_subblock_h 1 and one in1 subblock
//   (matmul_N_t tiles fit a Dest section); partials bf16 or Float32 (the C_in blocks of an output reduced over the
//   workers with the FPU add); full-block or streamed output; no fp32-exact tail and no fp32 operand split.
// Per spatial block, per tile row of the output: tilize one tile row of patches (fast plan, 1.0's 4/2+3 chunks) ->
// matmul [1, K] x [K, N] into one Dest section -> pack to the partials buffer. Then, on a reducer, the workers'
// partials added in (FPU add, Dest-sized chunks), the bias added (row broadcast), and each tile row untilized to the
// row-major output; a worker hands its partials to the writer instead. Streamed output does bias + untilize per row.
// Named args: data_format (activations, weights, bias, output), partial_format (the partials and reduction buffers).
// Defines: LLK2_DEST_FP32 (must be 1), LLK2_MATH_FIDELITY.

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/tilize.h"
#include "compute_api/untilize.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace
{

// ---- Compile-time args (1.0's positions) ----
constexpr std::uint32_t cb_vol2col_rm          = get_compile_time_arg_val(0);
constexpr std::uint32_t cb_vol2col_tiled       = get_compile_time_arg_val(1);
constexpr std::uint32_t cb_weight_tiled        = get_compile_time_arg_val(2);
constexpr std::uint32_t cb_bias_tiled          = get_compile_time_arg_val(3);
constexpr std::uint32_t cb_matmul_interm_tiled = get_compile_time_arg_val(4);
constexpr std::uint32_t cb_matmul_result_rm    = get_compile_time_arg_val(5);
constexpr std::uint32_t cb_reduction_tiled     = get_compile_time_arg_val(6);
constexpr std::uint32_t cb_worker_ack_back     = get_compile_time_arg_val(7);
constexpr std::uint32_t N                      = get_compile_time_arg_val(8);
constexpr std::uint32_t num_patches            = get_compile_time_arg_val(9);
constexpr std::uint32_t matmul_M_t             = get_compile_time_arg_val(10);
constexpr std::uint32_t matmul_K_t             = get_compile_time_arg_val(11);
constexpr std::uint32_t matmul_N_t             = get_compile_time_arg_val(12);
constexpr bool use_bias                        = get_compile_time_arg_val(13) == 1;
constexpr std::uint32_t T_block_size           = get_compile_time_arg_val(17);
constexpr std::uint32_t H_block_size           = get_compile_time_arg_val(18);
constexpr std::uint32_t W_block_size           = get_compile_time_arg_val(19);
constexpr std::uint32_t in0_num_subblocks      = get_compile_time_arg_val(21);
constexpr std::uint32_t in1_num_subblocks      = get_compile_time_arg_val(22);
constexpr std::uint32_t in0_block_w            = get_compile_time_arg_val(23);
constexpr std::uint32_t subblock_h             = get_compile_time_arg_val(24);
constexpr std::uint32_t subblock_w             = get_compile_time_arg_val(25);
constexpr bool use_fp32_partials               = get_compile_time_arg_val(27) == 1;
constexpr bool enable_streaming_output         = get_compile_time_arg_val(28) == 1;
constexpr bool use_fp32_exact                  = get_compile_time_arg_val(30) == 1;
constexpr bool operand_split                   = get_compile_time_arg_val(34) == 1;

// The forms this kernel implements (the factory selects it only for them).
static_assert(!use_fp32_exact && !operand_split, "conv3d (2.0): no fp32-exact tail, no fp32 operand split");
static_assert(subblock_h == 1 && in0_num_subblocks == 1, "conv3d (2.0): one output tile row per matmul (out_subblock_h 1)");
static_assert(in1_num_subblocks == 1 && subblock_w == matmul_N_t, "conv3d (2.0): the whole C_out block in one subblock");
static_assert(in0_block_w == matmul_K_t, "conv3d (2.0): in0_block_w is K (host invariant)");
static_assert(matmul_M_t % subblock_h == 0, "host invariant");

// ---- Formats ----
constexpr llk::DataFormat f32         = llk::DataFormat::Float32;
constexpr llk::DataFormat data_fmt    = LLK2_FORMAT_ARG("data_format");
constexpr llk::DataFormat partial_fmt = LLK2_FORMAT_ARG("partial_format");
static_assert(!use_fp32_partials || partial_fmt == f32, "fp32 partials are Float32");

// The reduction and ack buffers exist only with several C_in blocks (else their ids are 32, invalid).
constexpr bool has_reduction_cbs     = cb_reduction_tiled < 32 && cb_worker_ack_back < 32;
constexpr std::uint32_t output_tiles = matmul_M_t * matmul_N_t;
constexpr std::uint32_t weight_tiles = matmul_K_t * matmul_N_t;

// ---- Specs ----
constexpr const llk::Spec& rm_row     = llk::l1_rows_spec<32, 32 * matmul_K_t, data_fmt>; // 32 patches, row-major
constexpr const llk::Spec& tiled_row  = llk::l1_spec<32, 32 * matmul_K_t, data_fmt>;      // the same, tilized
constexpr const llk::Spec& weight     = llk::l1_spec<32 * matmul_K_t, 32 * matmul_N_t, data_fmt>;
constexpr const llk::Spec& part_row   = llk::l1_spec<32, 32 * matmul_N_t, partial_fmt>; // one output tile row
constexpr const llk::Spec& bias_row   = llk::l1_spec<32, 32 * matmul_N_t, data_fmt>;
constexpr const llk::Spec& result_row = llk::l1_rows_spec<32, 32 * matmul_N_t, data_fmt>;
constexpr const llk::Spec& acc_row    = llk::dst_spec<32, 32 * matmul_N_t, f32>;
using RowRing                         = llk::DestRing<acc_row>;
// The row-major patches as the unpacker reads them (a run-time page wait, so not wait_front's tensor). Named here: the
// device compilers reject a reference variable template as a dependent template argument inside a template.
using RmFront = llk::Tensor<llk::spec_object<llk::with_owner(rm_row, llk::Thread::Unpack, llk::Exu::Unpacker)>>;

// The reducer's adds: Dest-sized chunks of the flat output_tiles (1.0's add_block_inplace with DEST_AUTO_LIMIT).
constexpr std::uint32_t section_tiles = llk::llk_lib::dest_section_space / 64;
static_assert(matmul_N_t <= section_tiles, "conv3d (2.0): an output tile row fits a Dest section");
constexpr std::uint32_t red_full          = output_tiles / section_tiles;
constexpr std::uint32_t red_tail          = output_tiles % section_tiles;
constexpr std::uint32_t red_tail_n        = red_tail == 0 ? 1 : red_tail;
constexpr const llk::Spec& red_chunk      = llk::l1_spec<32, 32 * section_tiles, partial_fmt>;
constexpr const llk::Spec& red_tail_chunk = llk::l1_spec<32, 32 * red_tail_n, partial_fmt>;
using RedRing                             = llk::DestRing<llk::dst_spec<32, 32 * section_tiles, f32>>;
using RedTailRing                         = llk::DestRing<llk::dst_spec<32, 32 * red_tail_n, f32>>;

constexpr llk::eltwise_binary_modifiers bcast_row = llk::eltwise_binary_modifiers {llk::Broadcast::Row, false};
constexpr llk::eltwise_binary_modifiers plain_add = llk::eltwise_binary_modifiers {llk::Broadcast::None, false};
// 1.0's kernel_lib untilize: fast_untilize for bf16 in and out at width >= 2, else pack_untilize; a Float32 partial
// goes through SrcA (the CBs are not UnpackToDestFp32).
constexpr llk::untilize_modifiers untilize_mods = llk::untilize_modifiers {true, false};
constexpr llk::tilize_modifiers tilize_mods     = llk::tilize_modifiers {};

// ---- Tilize: one tile row of patches, as 1.0's fast_tilize_block splits it ----
template <std::uint32_t Tiles, class X, class O>
inline void tilize_chunk(const X& x, const O& o, const std::uint32_t c0)
{
    constexpr llk::Spec view           = llk::narrowed(X::spec, llk::Cols, Tiles);
    constexpr llk::DataFormat dest_fmt = llk::tilize_dest_format(view, tilize_mods, llk::kernel_settings);
    using Ring                         = llk::DestRing<llk::dst_spec<32, 32 * Tiles, dest_fmt>>;
    auto t                             = llk::tilize<tilize_mods>(llk::cols<Tiles>(x, c0), llk::reserve_back<Ring>());
    llk::pack(t, llk::cols<Tiles>(o, c0));
    llk::release(t);
}

template <class X, class O>
inline void tilize_row(const X& x, const O& o)
{
    constexpr std::uint32_t K = matmul_K_t;
    static_assert(K >= 2, "the fast tilize plan takes 2..4 tiles: K = 1 is not ported");
    // 1.0's fast_tilize_block: chunks of 4 while more than 5 remain, then 2 + 3 for 5, else the rest.
    constexpr std::uint32_t fours = K > 5 ? (K - 5 + 3) / 4 : 0;
    constexpr std::uint32_t tail  = K - 4 * fours;
    if constexpr (fours != 0)
    {
        for (std::uint32_t k = 0; k < fours; k++)
        {
            tilize_chunk<4>(x, o, 4 * k);
        }
    }
    if constexpr (tail == 5)
    {
        tilize_chunk<2>(x, o, 4 * fours);
        tilize_chunk<3>(x, o, 4 * fours + 2);
    }
    else
    {
        tilize_chunk<tail>(x, o, 4 * fours);
    }
}

// patches_this_row rows of the row-major buffer (the rest of the 32 rows is whatever lies there, as in 1.0) -> one
// tilized tile row pushed to cb_vol2col_tiled.
template <class RmBuf, class TiledBuf>
inline void tilize_patches(RmBuf& rm, TiledBuf& tiled, const std::uint32_t patches_this_row)
{
    rm.wait_front(patches_this_row);
    const RmFront x(llk::read_address(rm));
    auto o = llk::reserve_back<tiled_row>(tiled);
    tilize_row(x, o);
    llk::release(o);
    rm.pop_front(patches_this_row);
}

// ---- Matmul: one tile row of patches [1, K] x the weight block [K, N] -> the partials buffer ----
template <class TiledBuf, class W, class PartBuf>
inline void matmul_row(TiledBuf& tiled, const W& w, PartBuf& part)
{
    auto x = llk::wait_front<tiled_row>(tiled);
    auto y = llk::matmul(x, w, llk::reserve_back<RowRing>());
    auto o = llk::reserve_back<part_row>(part);
    llk::pack(y, o);
    llk::release(o);
    llk::release(y);
    llk::release(x);
}

// ---- Bias: rows tile rows of the partials buffer, in place, + the bias row (1.0's add_bias_inplace) ----
template <std::uint32_t rows, class PartBuf, class BiasBuf>
inline void add_bias_inplace(PartBuf& part, BiasBuf& bias_buf)
{
    const auto bias = llk::peek_front<bias_row>(bias_buf);
    for (std::uint32_t i = 0; i < rows; ++i)
    {
        auto x = llk::wait_front<part_row>(part);
        auto y = llk::add<bcast_row>(x, bias, llk::reserve_back<RowRing>());
        llk::release(x);
        auto o = llk::reserve_back<part_row>(part);
        llk::pack(y, o);
        llk::release(o);
        llk::release(y);
    }
}

// ---- Untilize: rows tile rows of the partials buffer -> row-major output rows ----
template <std::uint32_t rows, class PartBuf, class OutBuf>
inline void untilize_rows(PartBuf& part, OutBuf& out)
{
    for (std::uint32_t i = 0; i < rows; ++i)
    {
        auto o = llk::reserve_back<result_row>(out);
        auto x = llk::wait_front<part_row>(part);
        llk::untilize<untilize_mods>(x, o);
        llk::release(x);
        llk::release(o);
    }
}

// ---- Reducer: the workers' partials added into the local ones, in place (1.0's add_block_inplace_math) ----
template <const auto& Chunk, class Ring, class PartBuf, class RedBuf>
inline void add_chunk_inplace(PartBuf& part, RedBuf& red)
{
    auto a = llk::wait_front<Chunk>(part);
    auto b = llk::wait_front<Chunk>(red);
    auto y = llk::add<plain_add>(a, b, llk::reserve_back<Ring>());
    llk::release(a);
    llk::release(b);
    auto o = llk::reserve_back<Chunk>(part);
    llk::pack(y, o);
    llk::release(o);
    llk::release(y);
}

template <class PartBuf, class RedBuf>
inline void reduce_partials(PartBuf& part, RedBuf& red, const std::uint32_t num_workers)
{
    for (std::uint32_t w = 0; w < num_workers; ++w)
    {
        red.wait_front(output_tiles);
        for (std::uint32_t c = 0; c < red_full; ++c)
        {
            add_chunk_inplace<red_chunk, RedRing>(part, red);
        }
        if constexpr (red_tail != 0)
        {
            add_chunk_inplace<red_tail_chunk, RedTailRing>(part, red);
        }
    }
}

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    static_assert(llk::kernel_settings.dest_fp32, "conv3d (2.0): fp32 Dest (the traced form)");

    std::uint32_t argidx                  = 0;
    const std::uint32_t c_in_block_start  = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t c_in_block_end    = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t c_out_block_start = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t c_out_block_end   = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t t_out_start       = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t t_out_end         = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t h_out_start       = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t h_out_end         = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t w_out_start       = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t w_out_end         = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t is_reducer        = get_arg_val<std::uint32_t>(argidx++);
    const std::uint32_t num_workers       = get_arg_val<std::uint32_t>(argidx++);

    DataflowBuffer vol2col_rm(cb_vol2col_rm);
    DataflowBuffer vol2col_tiled(cb_vol2col_tiled);
    DataflowBuffer weight_buf(cb_weight_tiled);
    DataflowBuffer bias_buf(use_bias ? cb_bias_tiled : cb_weight_tiled);
    DataflowBuffer interm(cb_matmul_interm_tiled);
    DataflowBuffer result_rm(cb_matmul_result_rm);
    DataflowBuffer reduction(has_reduction_cbs ? cb_reduction_tiled : cb_matmul_interm_tiled);
    DataflowBuffer worker_ack(has_reduction_cbs ? cb_worker_ack_back : cb_matmul_interm_tiled);

    for (std::uint32_t batch_idx = 0; batch_idx < N; batch_idx++)
    {
        for (std::uint32_t c_in_block = c_in_block_start; c_in_block < c_in_block_end; c_in_block++)
        {
            for (std::uint32_t c_out_block = c_out_block_start; c_out_block < c_out_block_end; c_out_block++)
            {
                // Bias ready before the first spatial block's reduction (1.0's wait; the weight's is deferred).
                if constexpr (use_bias)
                {
                    if (is_reducer)
                    {
                        bias_buf.wait_front(matmul_N_t);
                    }
                }

                for (std::uint32_t t_block = t_out_start; t_block < t_out_end; t_block += T_block_size)
                {
                    for (std::uint32_t h_block = h_out_start; h_block < h_out_end; h_block += H_block_size)
                    {
                        for (std::uint32_t w_block = w_out_start; w_block < w_out_end; w_block += W_block_size)
                        {
                            std::uint32_t patches_left = num_patches;
                            for (std::uint32_t m_start = 0; m_start < matmul_M_t; m_start += subblock_h)
                            {
                                // Phase 1: tilize one tile row of patches.
                                const std::uint32_t patches_this_row = patches_left >= 32 ? 32 : patches_left;
                                tilize_patches(vol2col_rm, vol2col_tiled, patches_this_row);
                                patches_left -= patches_this_row;

                                // Phase 2: matmul it (the weight wait deferred to here, as 1.0).
                                const auto w = llk::peek_front<weight>(weight_buf);
                                matmul_row(vol2col_tiled, w, interm);

                                if constexpr (enable_streaming_output)
                                {
                                    interm.wait_front(matmul_N_t);
                                    if constexpr (use_bias)
                                    {
                                        add_bias_inplace<1>(interm, bias_buf);
                                    }
                                    untilize_rows<1>(interm, result_rm);
                                }
                            }

                            if constexpr (!enable_streaming_output)
                            {
                                interm.wait_front(output_tiles);
                                if (!is_reducer)
                                {
                                    if constexpr (has_reduction_cbs)
                                    {
                                        // A worker: signal the writer that the partials are ready, wait for its ack,
                                        // then drop them.
                                        reduction.reserve_back(output_tiles);
                                        reduction.push_back(output_tiles);
                                        worker_ack.wait_front(1);
                                        worker_ack.pop_front(1);
                                        interm.pop_front(output_tiles);
                                    }
                                }
                                else
                                {
                                    if constexpr (has_reduction_cbs)
                                    {
                                        reduce_partials(interm, reduction, num_workers);
                                    }
                                    if constexpr (use_bias)
                                    {
                                        add_bias_inplace<matmul_M_t>(interm, bias_buf);
                                    }
                                    untilize_rows<matmul_M_t>(interm, result_rm);
                                }
                            }
                        }
                    }
                }
                // Free the weight block (and the bias) for the next C_out block.
                weight_buf.pop_front(weight_tiles);
                if constexpr (use_bias)
                {
                    if (is_reducer)
                    {
                        bias_buf.pop_front(matmul_N_t);
                    }
                }
            }
        }
    }
}
