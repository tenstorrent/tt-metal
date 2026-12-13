// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/.../dit_fused_distributed_rmsnorm/device/kernels/compute/dit_rmsnorm_fused_compute.cpp (RMS):
// the same compile-time args (positions 0..36 and 43), runtime args and buffer protocol, in LLK 2.0 calls. The
// program factory selects it (TT_LLK2=1) for the forms implemented here:
//   streaming_low_l1 + block_major_post (the input is read twice, block by block; the POST is one loop per block),
//   whole-row norm (no per_head_norm), broadcast weight, no bias, broadcast RoPE or none (fuse_mm_rope off), and the
//   stats either all-gathered over a ring of 2 (packed AG: the local stat is transposed to row 0, the gathered pair
//   summed, transposed back in Dest) or reduced locally (is_tp_1 with one stat tile).
// Per row: PRE sum(x^2) -> stat tile; [AG] -> 1/rms; POST per block x * 1/rms -> * weight -> [rotate, RoPE] -> out.
// Named args: input_format, output_format, weight_format, rope_format (tt-metal DataFormat values). Defines:
// LLK2_DEST_FP32 (must be 1: the op requires fp32_dest_acc_en), LLK2_MATH_FIDELITY.

// Configured state, compile-time scope form (spec A1): each streamed step configures its ops up front
// (llk::prepare_*, before it waits for data, as 1.0's *_init calls do) and calls them with .kept = true.

#include <cstdint>
#include <utility>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/configured.h"
#include "tt_metal/tt-llk/llk2/kernels/dit_norm.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"

namespace
{

namespace norm = llk2_dit_norm;

// ---- Compile-time args (1.0's positions) ----
constexpr std::uint32_t input_cb                     = get_compile_time_arg_val(0);
constexpr std::uint32_t stats_local_cb               = get_compile_time_arg_val(1);
constexpr std::uint32_t stats_gathered_cb            = get_compile_time_arg_val(2);
constexpr std::uint32_t weight_cb                    = get_compile_time_arg_val(3);
constexpr std::uint32_t reduce_scalar_sum_cb         = get_compile_time_arg_val(4);
constexpr std::uint32_t reduce_scalar_avg_cb         = get_compile_time_arg_val(5);
constexpr std::uint32_t epsilon_cb                   = get_compile_time_arg_val(6);
constexpr std::uint32_t reduce_result_cb             = get_compile_time_arg_val(7);
constexpr std::uint32_t intermediate_cb              = get_compile_time_arg_val(8);
constexpr std::uint32_t pre_intermediate_cb          = get_compile_time_arg_val(9);
constexpr std::uint32_t output_cb                    = get_compile_time_arg_val(10);
constexpr std::uint32_t transformation_mat_cb        = get_compile_time_arg_val(11);
constexpr std::uint32_t rope_cos_cb                  = get_compile_time_arg_val(12);
constexpr std::uint32_t rope_sin_cb                  = get_compile_time_arg_val(13);
constexpr std::uint32_t rotated_input_cb             = get_compile_time_arg_val(14);
constexpr std::uint32_t num_tile_cols                = get_compile_time_arg_val(15);
constexpr std::uint32_t block_size                   = get_compile_time_arg_val(16);
constexpr std::uint32_t stats_tiles_cols             = get_compile_time_arg_val(17);
constexpr std::uint32_t has_weight                   = get_compile_time_arg_val(18);
constexpr std::uint32_t fuse_rope                    = get_compile_time_arg_val(19);
constexpr std::uint32_t head_dim_tiles               = get_compile_time_arg_val(20);
constexpr std::uint32_t is_tp_1                      = get_compile_time_arg_val(21);
constexpr std::uint32_t stats_transposed_local_cb    = get_compile_time_arg_val(22);
constexpr std::uint32_t stats_transposed_gathered_cb = get_compile_time_arg_val(23);
constexpr std::uint32_t packed_ag_enabled            = get_compile_time_arg_val(24);
constexpr std::uint32_t per_head_rope                = get_compile_time_arg_val(25);
constexpr std::uint32_t has_bias                     = get_compile_time_arg_val(27);
constexpr std::uint32_t per_head_norm                = get_compile_time_arg_val(28);
constexpr std::uint32_t per_token_weight             = get_compile_time_arg_val(30);
constexpr std::uint32_t per_token_bias               = get_compile_time_arg_val(31);
constexpr std::uint32_t eps_bits                     = get_compile_time_arg_val(32);
constexpr std::uint32_t streaming_low_l1             = get_compile_time_arg_val(33);
constexpr std::uint32_t fuse_mm_rope                 = get_compile_time_arg_val(34);
constexpr std::uint32_t block_major_post             = get_compile_time_arg_val(35);
constexpr std::uint32_t norm_type                    = get_compile_time_arg_val(36);
constexpr std::uint32_t num_workers                  = get_compile_time_arg_val(43);

// The forms this kernel implements (the factory selects it only for them).
static_assert(norm_type == 0, "dit_rmsnorm_fused (2.0): RMSNorm only");
static_assert(streaming_low_l1 && block_major_post, "dit_rmsnorm_fused (2.0): the streamed, block-major POST only");
static_assert(per_head_norm == 0 && fuse_mm_rope == 0, "dit_rmsnorm_fused (2.0): whole-row norm, no fuse_mm_rope");
static_assert(has_weight && !has_bias && !per_token_weight && !per_token_bias, "dit_rmsnorm_fused (2.0): broadcast weight, no bias");
static_assert(!fuse_rope || per_head_rope == 0, "dit_rmsnorm_fused (2.0): broadcast RoPE only");
static_assert(
    (is_tp_1 && stats_tiles_cols == 1 && !packed_ag_enabled) || (!is_tp_1 && packed_ag_enabled && stats_tiles_cols == 2),
    "dit_rmsnorm_fused (2.0): a local reduce (TP 1) or the packed all-gather of a ring of 2");
static_assert(num_tile_cols % block_size == 0, "the streamed POST takes whole blocks (host invariant)");
static_assert(!fuse_rope || head_dim_tiles % block_size == 0, "a RoPE block is a contiguous run of the head's cos/sin tiles");

constexpr std::uint32_t num_blocks = num_tile_cols / block_size;

// ---- Formats ----
constexpr llk::DataFormat f32         = llk::DataFormat::Float32;
constexpr llk::DataFormat bf16        = llk::DataFormat::Float16_b;
constexpr llk::DataFormat in_format   = LLK2_FORMAT_ARG("input_format");
constexpr llk::DataFormat out_format  = LLK2_FORMAT_ARG("output_format");
constexpr llk::DataFormat w_format    = LLK2_FORMAT_ARG("weight_format");
constexpr llk::DataFormat rope_format = LLK2_FORMAT_ARG("rope_format");
// The weight result goes to intermediate_cb (Float32) when RoPE follows, else straight to output_cb.
constexpr llk::DataFormat weighted_format = fuse_rope ? f32 : out_format;

// ---- Specs ----
constexpr std::uint32_t W             = 32 * block_size;
constexpr const llk::Spec& in_block   = llk::l1_spec<32, W, in_format>;       // a streamed input block [1, B]
constexpr const llk::Spec& f32_block  = llk::l1_spec<32, W, f32>;             // intermediate / rotated block
constexpr const llk::Spec& weighted   = llk::l1_spec<32, W, weighted_format>; // the weight step's output
constexpr const llk::Spec& out_block  = llk::l1_spec<32, W, out_format>;
constexpr const llk::Spec& f32_tile   = llk::l1_spec<32, 32, f32>;  // stats, scalers, 1/rms
constexpr const llk::Spec& bf16_tile  = llk::l1_spec<32, 32, bf16>; // epsilon_cb, transformation_mat
constexpr const llk::Spec& gathered   = llk::l1_spec<32, 32 * stats_tiles_cols, f32>;
constexpr const llk::Spec& weight_row = llk::l1_spec<32, 32 * num_tile_cols, w_format>;
constexpr const llk::Spec& rope_row   = llk::l1_spec<32, 32 * head_dim_tiles, rope_format>;
constexpr const llk::Spec& mm_in      = llk::l1_spec<W, 32, f32>; // the block as B tile rows
constexpr const llk::Spec& acc_block  = llk::dst_spec<32, W, f32>;
constexpr const llk::Spec& acc_tile   = llk::dst_spec<32, 32, f32>;
constexpr const llk::Spec& acc_mm     = llk::dst_spec<W, 32, f32>;
using BlockRing                       = llk::DestRing<acc_block>;
// The spec of a weight block (a column view of the resident weight row) and whether the weight step's pack keeps
// the scale step's pack configuration (both pack Float32 blocks).
using WeightRowT                      = decltype(llk::peek_front<weight_row>(std::declval<DataflowBuffer&>()));
constexpr const llk::Spec& gamma_spec = llk::spec_of<decltype(llk::cols<block_size>(std::declval<const WeightRowT&>(), 0u))>;
constexpr bool gamma_pack_kept        = &weighted == &f32_block;
using TileRing                        = llk::DestRing<acc_tile>;
using MmRing                          = llk::DestRing<acc_mm>;

// 1 / H over the whole (gathered) row, as 1.0's recip_h_full_bits.
constexpr std::uint32_t recip_h_full_bits = __builtin_bit_cast(std::uint32_t, 1.0f / static_cast<float>(num_tile_cols * 32u * stats_tiles_cols));

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    static_assert(llk::kernel_settings.dest_fp32, "the op keeps every intermediate in Float32 (fp32_dest_acc_en)");

    const std::uint32_t total_tile_rows = get_common_arg_val<std::uint32_t>(0);
    const std::uint32_t worker_index    = get_arg_val<std::uint32_t>(0);
    const std::uint32_t rows_per_worker = ttnn::runtime_length::div_up(total_tile_rows, num_workers);
    const std::uint32_t num_tile_rows   = ttnn::runtime_length::core_end(worker_index, rows_per_worker, total_tile_rows) -
                                        ttnn::runtime_length::core_start(worker_index, rows_per_worker, total_tile_rows);

    DataflowBuffer input(input_cb);
    DataflowBuffer stats_local(stats_local_cb);
    DataflowBuffer stats_gathered(stats_gathered_cb);
    DataflowBuffer weight_buf(weight_cb);
    DataflowBuffer scalar_sum_buf(reduce_scalar_sum_cb);
    DataflowBuffer scalar_avg_buf(reduce_scalar_avg_cb);
    DataflowBuffer epsilon_buf(epsilon_cb);
    DataflowBuffer reduce_result(reduce_result_cb);
    DataflowBuffer intermediate(intermediate_cb);
    DataflowBuffer pre_intermediate(pre_intermediate_cb);
    DataflowBuffer output(output_cb);
    DataflowBuffer trans_buf(transformation_mat_cb);
    DataflowBuffer cos_buf(rope_cos_cb);
    DataflowBuffer sin_buf(rope_sin_cb);
    DataflowBuffer rotated(rotated_input_cb);
    DataflowBuffer stats_t_local(stats_transposed_local_cb);
    DataflowBuffer stats_t_gathered(stats_transposed_gathered_cb);

    // The reader's singletons, held for the whole kernel (1.0 waits all of them; epsilon_cb is unused since the
    // epsilon became a compile-time scalar, and the AVG scaler is used only by the local reduce).
    const auto scaler_sum = llk::peek_front<f32_tile>(scalar_sum_buf);
    const auto scaler_avg = llk::peek_front<f32_tile>(scalar_avg_buf);
    (void)llk::peek_front<bf16_tile>(epsilon_buf);
    (void)scaler_avg;
    // The RoPE rotation matrix, one tile, held for the whole kernel (1.0 waits it here too).
    const auto trans = norm::peek_front_if<bf16_tile>(trans_buf, fuse_rope != 0);

    // The weight result is the rotation's input with RoPE, else the output.
    DataflowBuffer& weighted_buf = fuse_rope ? intermediate : output;

    for (std::uint32_t row = 0; row < num_tile_rows; ++row)
    {
        // ---- PRE: sum(x^2) of the row (first input pass) -> one stat tile, column 0 ----
        llk::prepare_eltwise_binary<llk::mul_op, norm::plain, in_block, in_block>();
        llk::prepare_pack<norm::sum_into_one_tile, acc_block, f32_tile>();
        norm::square_sum_streamed<in_block, BlockRing, f32_tile, true>(input, pre_intermediate, num_blocks);
        if constexpr (is_tp_1)
        {
            norm::row_sum<f32_tile, TileRing, f32_tile>(pre_intermediate, scaler_sum, stats_gathered);
        }
        else
        {
            norm::row_sum<f32_tile, TileRing, f32_tile>(pre_intermediate, scaler_sum, stats_local);
            // Column 0 -> row 0 for the packed all-gather (the worker writer sends row 0's two face rows).
            norm::transpose_tile<f32_tile, TileRing>(stats_local, stats_t_local);
        }

        // ---- 1/rms of the row ----
        if constexpr (is_tp_1)
        {
            // 1.0: reduce<AVG> by the AVG scaler (1/H), + eps, rsqrt, as the reduce's post-op.
            auto g = llk::wait_front<f32_tile>(stats_gathered);
            auto m = llk::reduce<norm::row_sum_mods>(g, scaler_avg, llk::reserve_back<TileRing>());
            llk::release(g);
            auto r = norm::inv_rms(m, eps_bits);
            auto o = llk::reserve_back<f32_tile>(reduce_result);
            llk::pack(r, o);
            llk::release(o);
            llk::release(r);
        }
        else
        {
            // The ring's partial sums land in row 0 of each gathered tile: add them, transpose the sum back to column
            // 0 in Dest (all 32 bits), then * 1/H + eps, rsqrt.
            auto g = llk::wait_front<gathered>(stats_t_gathered);
            auto s = llk::add(llk::tile(g, 0), llk::tile(g, 1), llk::reserve_back<TileRing>());
            auto r = norm::inv_rms(llk::transpose_dest(s), recip_h_full_bits, eps_bits);
            auto o = llk::reserve_back<f32_tile>(reduce_result);
            llk::pack(r, o);
            llk::release(o);
            llk::release(r);
            llk::release(g);
        }

        // ---- POST, block-major over the second input pass ----
        const auto inv = llk::peek_front<f32_tile>(reduce_result);
        const auto w   = llk::peek_front<weight_row>(weight_buf); // broadcast weight: resident, pushed before this pass
        // Broadcast RoPE: the head's cos/sin tiles, pushed per row before this pass, indexed cyclically.
        const auto cs           = norm::peek_front_if<rope_row>(cos_buf, fuse_rope != 0);
        const auto sn           = norm::peek_front_if<rope_row>(sin_buf, fuse_rope != 0);
        std::uint32_t rope_base = 0;
        for (std::uint32_t b = 0; b < num_blocks; ++b)
        {
            const std::uint32_t col = b * block_size;
            {
                llk::prepare_eltwise_binary<llk::mul_op, norm::bcast_col, in_block, f32_tile>();
                llk::prepare_pack<llk::pack_modifiers {}, acc_block, f32_block>();
                auto x = llk::wait_front<in_block>(input);
                norm::scale_rows<BlockRing, f32_block, true, true>(x, inv, intermediate);
                llk::release(x);
            }
            {
                // The weight step packs as the step before when its output is Float32 too (RoPE): kept as is.
                llk::prepare_eltwise_binary<llk::mul_op, norm::bcast_row, f32_block, gamma_spec>();
                if constexpr (!gamma_pack_kept)
                {
                    llk::prepare_pack<llk::pack_modifiers {}, acc_block, weighted>();
                }
                auto xn = llk::wait_front<f32_block>(intermediate);
                norm::apply_gamma<BlockRing, weighted, true, true>(xn, llk::cols<block_size>(w, col), weighted_buf);
                llk::release(xn);
            }
            if constexpr (fuse_rope)
            {
                norm::rope_rotate<mm_in, MmRing, mm_in>(intermediate, trans, rotated);
                auto xa = llk::wait_front<f32_block>(intermediate);
                auto xr = llk::wait_front<f32_block>(rotated);
                norm::rope_finalize<BlockRing, out_block>(xa, xr, llk::cols<block_size>(cs, rope_base), llk::cols<block_size>(sn, rope_base), output);
                llk::release(xa);
                llk::release(xr);
                rope_base = (rope_base + block_size) % head_dim_tiles;
            }
        }
        llk::pop_front<f32_tile>(reduce_result);
        if constexpr (fuse_rope)
        {
            llk::pop_front<rope_row>(cos_buf);
            llk::pop_front<rope_row>(sin_buf);
        }
    }

    llk::pop_front<f32_tile>(scalar_sum_buf);
    llk::pop_front<f32_tile>(scalar_avg_buf);
    llk::pop_front<bf16_tile>(epsilon_buf);
    llk::pop_front<weight_row>(weight_buf);
    if constexpr (fuse_rope)
    {
        llk::pop_front<bf16_tile>(trans_buf);
    }
}
