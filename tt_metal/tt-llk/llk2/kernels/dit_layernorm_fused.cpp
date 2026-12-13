// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/.../dit_fused_distributed_rmsnorm/device/kernels/compute/dit_layernorm_fused_compute.cpp
// (Welford LayerNorm): the same compile-time args (1.0's positions), runtime args and buffer protocol, in LLK 2.0
// calls. The program factory selects it (TT_LLK2=1) for the forms implemented here:
//   streaming_low_l1 + block_major_post (the input is read twice, block by block; the POST is one loop per block),
//   Welford with the reciprocal table (use_recip_lut), broadcast weight and bias, and the stats either all-gathered
//   over a ring of 2 (the local (mean, var) pair out, the gathered pairs merged by the equal-count Welford combine)
//   or local (is_tp_1).
// Per row: PRE Welford over the streamed row -> (mean, var) in row 0; [AG + combine] -> mean, 1/std in column 0;
// POST per block (x - mean) -> * 1/std -> * weight -> + bias -> out, every step through L1 as in 1.0.
// Named args: input_format, output_format, weight_format, bias_format (tt-metal DataFormat values). Defines:
// LLK2_DEST_FP32 (must be 1: the op requires fp32_dest_acc_en), LLK2_MATH_FIDELITY.

// Configured state, compile-time scope form (spec A1): the streamed steps configure their ops up front
// (llk::prepare_*, before they wait for data, as 1.0's *_init calls do) and call them with .kept = true.

#include <cstdint>
#include <utility>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/configured.h"
#include "compute_api/sync.h"
#include "compute_api/vec_binary.h"
#include "compute_api/vec_welford.h"
#include "tt_metal/tt-llk/llk2/kernels/dit_norm.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"

namespace
{

namespace norm = llk2_dit_norm;

// ---- Compile-time args (1.0's positions; the LayerNorm kernel reads a subset of the shared list) ----
constexpr std::uint32_t input_cb          = get_compile_time_arg_val(0);
constexpr std::uint32_t mean_cb           = get_compile_time_arg_val(1); // per-token mean (column 0)
constexpr std::uint32_t combine_cb        = get_compile_time_arg_val(2); // merged [mean, 1/std] (row 0)
constexpr std::uint32_t weight_cb         = get_compile_time_arg_val(3);
constexpr std::uint32_t invstd_cb         = get_compile_time_arg_val(7); // 1/std (column 0)
constexpr std::uint32_t intermediate_cb   = get_compile_time_arg_val(8); // norm and weight results (Float32)
constexpr std::uint32_t output_cb         = get_compile_time_arg_val(10);
constexpr std::uint32_t xmm_cb            = get_compile_time_arg_val(14); // x - mean (Float32)
constexpr std::uint32_t num_tile_cols     = get_compile_time_arg_val(15);
constexpr std::uint32_t block_size        = get_compile_time_arg_val(16);
constexpr std::uint32_t ring_size         = get_compile_time_arg_val(17);
constexpr std::uint32_t has_weight        = get_compile_time_arg_val(18);
constexpr std::uint32_t fuse_rope         = get_compile_time_arg_val(19);
constexpr std::uint32_t is_tp_1           = get_compile_time_arg_val(21);
constexpr std::uint32_t stats_local_cb    = get_compile_time_arg_val(22); // local partial (mean, var), row 0
constexpr std::uint32_t stats_gathered_cb = get_compile_time_arg_val(23); // ring partials [mean_d, var_d], row 0
constexpr std::uint32_t bias_cb           = get_compile_time_arg_val(26);
constexpr std::uint32_t has_bias          = get_compile_time_arg_val(27);
constexpr std::uint32_t per_head_norm     = get_compile_time_arg_val(28);
constexpr std::uint32_t per_token_weight  = get_compile_time_arg_val(30);
constexpr std::uint32_t per_token_bias    = get_compile_time_arg_val(31);
constexpr std::uint32_t eps_bits          = get_compile_time_arg_val(32);
constexpr std::uint32_t streaming_low_l1  = get_compile_time_arg_val(33);
constexpr std::uint32_t block_major_post  = get_compile_time_arg_val(35);
constexpr std::uint32_t norm_type         = get_compile_time_arg_val(36);
constexpr std::uint32_t recip_lut_cb      = get_compile_time_arg_val(37);
constexpr std::uint32_t use_recip_lut     = get_compile_time_arg_val(38);
constexpr std::uint32_t welford_zero_cb   = get_compile_time_arg_val(39);
constexpr std::uint32_t per_batch_weight  = get_compile_time_arg_val(40);
constexpr std::uint32_t per_batch_bias    = get_compile_time_arg_val(41);
constexpr std::uint32_t num_workers       = get_compile_time_arg_val(43);

// The forms this kernel implements (the factory selects it only for them).
static_assert(norm_type == 1, "dit_layernorm_fused (2.0): Welford LayerNorm only");
static_assert(streaming_low_l1 && block_major_post, "dit_layernorm_fused (2.0): the streamed, block-major POST only");
static_assert(use_recip_lut, "dit_layernorm_fused (2.0): Welford with the reciprocal table");
static_assert(per_head_norm == 0 && fuse_rope == 0, "dit_layernorm_fused (2.0): whole-row norm, no RoPE");
static_assert(
    has_weight && has_bias && !per_token_weight && !per_token_bias && !per_batch_weight && !per_batch_bias,
    "dit_layernorm_fused (2.0): broadcast weight and bias");
static_assert((is_tp_1 && ring_size == 1) || (!is_tp_1 && ring_size == 2), "dit_layernorm_fused (2.0): TP 1, or the all-gather of a ring of 2");
static_assert(num_tile_cols % block_size == 0, "the streamed passes take whole blocks (host invariant)");

constexpr std::uint32_t num_blocks   = num_tile_cols / block_size;
constexpr std::uint32_t reduce_width = num_tile_cols * 32; // Welford samples per row: the local shard's features
// Input tiles per vec_welford call: x and the two stats tiles share one Dest section (4 Float32 tiles).
constexpr std::uint32_t wf_tiles = 2;
static_assert(block_size % wf_tiles == 0, "a block is whole Welford steps");

// ---- Formats ----
constexpr llk::DataFormat f32        = llk::DataFormat::Float32;
constexpr llk::DataFormat in_format  = LLK2_FORMAT_ARG("input_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("output_format");
constexpr llk::DataFormat w_format   = LLK2_FORMAT_ARG("weight_format");
constexpr llk::DataFormat b_format   = LLK2_FORMAT_ARG("bias_format");

// ---- Specs ----
constexpr std::uint32_t W             = 32 * block_size;
constexpr const llk::Spec& in_block   = llk::l1_spec<32, W, in_format>; // a streamed input block [1, B]
constexpr const llk::Spec& f32_block  = llk::l1_spec<32, W, f32>;       // xmm / intermediate block
constexpr const llk::Spec& out_block  = llk::l1_spec<32, W, out_format>;
constexpr const llk::Spec& f32_tile   = llk::l1_spec<32, 32, f32>;             // mean, 1/std
constexpr const llk::Spec& f32_pair   = llk::l1_spec<32, 64, f32>;             // (mean, var) / (mean, 1/std) / zero state
constexpr const llk::Spec& gathered   = llk::l1_spec<32, 64 * ring_size, f32>; // [mean_0, var_0, mean_1, var_1]
constexpr const llk::Spec& weight_row = llk::l1_spec<32, 32 * num_tile_cols, w_format>;
constexpr const llk::Spec& bias_row   = llk::l1_spec<32, 32 * num_tile_cols, b_format>;
constexpr const llk::Spec& recip_tab  = llk::words_spec<reduce_width, f32>; // [1/1 .. 1/reduce_width], one page
constexpr const llk::Spec& acc_block  = llk::dst_spec<32, W, f32>;
constexpr const llk::Spec& acc_four   = llk::dst_spec<32, 128, f32>;
constexpr const llk::Spec& acc_pair   = llk::dst_spec<32, 64, f32>;
using BlockRing                       = llk::DestRing<acc_block>;
using FourRing                        = llk::DestRing<acc_four>;
using PairRing                        = llk::DestRing<acc_pair>;

// 1.0's copy_tile of a Float32 buffer (Default unpack mode: through SrcA as Tf32).
constexpr llk::copy_modifiers through_srca = llk::copy_modifiers {false, llk::Broadcast::None, false};

// Kept forms (spec A1 scope form).
constexpr llk::copy_modifiers transpose_kept     = norm::kept_if<true>(norm::transpose_mods);
constexpr llk::pack_modifiers pack_kept          = norm::kept_if<true>(llk::pack_modifiers {});
constexpr llk::eltwise_binary_modifiers sub_kept = norm::kept_if<true>(norm::bcast_col);
constexpr llk::eltwise_binary_modifiers add_kept = norm::kept_if<true>(norm::bcast_row);
// The specs the prepared ops see: a Welford step's input (a column view of an input block) and Dest slots, a
// weight and a bias block (column views of the resident rows).
using InBlockT                        = decltype(llk::wait_front<in_block>(std::declval<DataflowBuffer&>()));
using FourT                           = decltype(llk::reserve_back<FourRing>());
constexpr const llk::Spec& wf_in_spec = llk::spec_of<decltype(llk::cols<wf_tiles>(std::declval<const InBlockT&>(), 0u))>;
constexpr const llk::Spec& wf_x_spec  = llk::spec_of<decltype(llk::cols<wf_tiles>(std::declval<const FourT&>(), 0u))>;
using WeightRowT                      = decltype(llk::peek_front<weight_row>(std::declval<DataflowBuffer&>()));
using BiasRowT                        = decltype(llk::peek_front<bias_row>(std::declval<DataflowBuffer&>()));
constexpr const llk::Spec& gamma_spec = llk::spec_of<decltype(llk::cols<block_size>(std::declval<const WeightRowT&>(), 0u))>;
constexpr const llk::Spec& beta_spec  = llk::spec_of<decltype(llk::cols<block_size>(std::declval<const BiasRowT&>(), 0u))>;
// The output pack keeps the Float32 steps' pack configuration when the output is Float32 too.
constexpr bool out_pack_kept = &out_block == &f32_block;

// 1 / K for the equal-count combine.
constexpr std::uint32_t recip_k_bits = __builtin_bit_cast(std::uint32_t, 1.0f / static_cast<float>(ring_size));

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
    DataflowBuffer mean_buf(mean_cb);
    DataflowBuffer combine(combine_cb);
    DataflowBuffer weight_buf(weight_cb);
    DataflowBuffer invstd_buf(invstd_cb);
    DataflowBuffer intermediate(intermediate_cb);
    DataflowBuffer output(output_cb);
    DataflowBuffer xmm(xmm_cb);
    DataflowBuffer stats_local(stats_local_cb);
    DataflowBuffer stats_gathered(stats_gathered_cb);
    DataflowBuffer bias_buf(bias_cb);
    DataflowBuffer recip_buf(recip_lut_cb);
    DataflowBuffer zero_buf(welford_zero_cb);

    // The reciprocal table (the reader fills it once; resident, never popped), read by math.
    const auto recip = llk::share_l1_address(llk::peek_front<recip_tab>(recip_buf));

    // A zeroed Welford state (mean, M2), captured once and reloaded at every row (1.0: welford_init +
    // welford_save_state into welford_zero_cb, then copy_tile + welford_restore_state per row).
    {
        auto acc = llk::reserve_back<PairRing>();
        auto z   = llk::vec_fill(acc, 0u);
        auto o   = llk::reserve_back<f32_pair>(zero_buf);
        llk::pack(z, o);
        llk::release(o);
        llk::release(acc);
    }
    const auto zero_state = llk::peek_front<f32_pair>(zero_buf);

    for (std::uint32_t row = 0; row < num_tile_rows; ++row)
    {
        // ---- PRE: Welford over the row (first input pass) -> mean in row 0 of one tile, var in the next ----
        {
            auto acc          = llk::reserve_back<FourRing>();
            const auto x      = llk::cols<wf_tiles>(acc, 0);
            const auto x_sfpu = llk::as_owned<llk::Thread::Math, llk::Exu::Sfpu>(x);
            auto s0           = llk::copy<through_srca>(zero_state, llk::cols<2>(acc, wf_tiles));
            llk::prepare_copy<norm::transpose_mods, wf_in_spec, wf_x_spec>();
            auto in0          = llk::wait_front<in_block>(input);
            auto stats        = llk::vec_welford(llk::copy<transpose_kept>(llk::cols<wf_tiles>(in0, 0), x), s0, recip, 0);
            for (std::uint32_t c = wf_tiles; c < block_size; c += wf_tiles)
            {
                llk::complete<llk::Thread::Math>(x_sfpu); // the SFPU is done with x before the next copy overwrites it
                stats = llk::vec_welford(llk::copy<transpose_kept>(llk::cols<wf_tiles>(in0, c), x), stats, recip, 32 * c);
            }
            llk::release(in0);
            for (std::uint32_t b = 1; b < num_blocks; ++b)
            {
                auto in = llk::wait_front<in_block>(input);
                for (std::uint32_t c = 0; c < block_size; c += wf_tiles)
                {
                    llk::complete<llk::Thread::Math>(x_sfpu);
                    stats = llk::vec_welford(llk::copy<transpose_kept>(llk::cols<wf_tiles>(in, c), x), stats, recip, 32 * (b * block_size + c));
                }
                llk::release(in);
            }
            auto mv = llk::vec_welford_finalize(stats, recip, reduce_width);
            if constexpr (is_tp_1)
            {
                // The local stat is the whole row's: mean -> mean_cb, var -> invstd_cb, for the transpose below.
                auto om = llk::reserve_back<f32_tile>(mean_buf);
                auto ov = llk::reserve_back<f32_tile>(invstd_buf);
                llk::pack(llk::tile(mv, 0), om);
                llk::pack(llk::tile(mv, 1), ov);
                llk::release(om);
                llk::release(ov);
            }
            else
            {
                // The local (mean, var) partial for the worker writer's ring gather.
                auto o = llk::reserve_back<f32_pair>(stats_local);
                llk::pack(mv, o);
                llk::release(o);
            }
            llk::release(acc);
        }

        // ---- mean and 1/std in column 0 ----
        if constexpr (is_tp_1)
        {
            // Row 0 -> column 0; 1/std = rsqrt(var + eps).
            auto m   = llk::wait_front<f32_tile>(mean_buf);
            auto v   = llk::wait_front<f32_tile>(invstd_buf);
            auto acc = llk::reserve_back<PairRing>();
            auto mt  = llk::copy<norm::transpose_mods>(m, llk::tile(acc, 0));
            auto vt  = llk::copy<norm::transpose_mods>(v, llk::tile(acc, 1));
            auto is  = norm::inv_rms(vt, eps_bits);
            llk::release(m);
            llk::release(v);
            auto om = llk::reserve_back<f32_tile>(mean_buf);
            auto oi = llk::reserve_back<f32_tile>(invstd_buf);
            llk::pack(mt, om);
            llk::pack(is, oi);
            llk::release(om);
            llk::release(oi);
            llk::release(acc);
        }
        else
        {
            // Equal-count Welford (Chan) combine of the ring's partials (1.0's closed form):
            //   mean_g = (1/K) sum mean_i;  var_g = (sum var_i + sum (mean_i - mean_g)^2) / K;  1/std = rsqrt(var_g + eps)
            {
                auto g             = llk::wait_front<gathered>(stats_gathered);
                auto acc           = llk::reserve_back<FourRing>();
                auto dm            = llk::add(llk::tile(g, 0), llk::tile(g, 2), llk::tile(acc, 0)); // sum mean_i (FPU)
                auto dv            = llk::add(llk::tile(g, 1), llk::tile(g, 3), llk::tile(acc, 1)); // sum var_i (FPU)
                auto mg            = llk::vec_mul_scalar(dm, recip_k_bits);                         // mean_g
                auto dmm           = llk::vec_fill(llk::tile(acc, 2), 0u);
                const auto dt_slot = llk::tile(acc, 3);
                for (std::uint32_t i = 0; i < ring_size; ++i)
                {
                    if (i != 0)
                    {
                        llk::complete<llk::Thread::Math>(llk::as_owned<llk::Thread::Math, llk::Exu::Sfpu>(dt_slot));
                    }
                    auto dt = llk::copy<through_srca>(llk::tile(g, 2 * i), dt_slot); // mean_i
                    dmm     = llk::vec_add(dmm, llk::vec_square(llk::vec_sub(dt, mg)));
                }
                auto var = llk::vec_add(dv, dmm);
                var      = llk::vec_mul_scalar(var, recip_k_bits);
                auto is  = norm::inv_rms(var, eps_bits);
                (void)is;
                auto o = llk::reserve_back<f32_pair>(combine);
                llk::pack(llk::cols<2>(acc, 0), o); // [mean_g, 1/std]
                llk::release(o);
                llk::release(acc);
                llk::release(g);
            }
            // Row 0 -> column 0 of both.
            {
                auto c   = llk::wait_front<f32_pair>(combine);
                auto acc = llk::reserve_back<PairRing>();
                auto t   = llk::copy<norm::transpose_mods>(c, acc);
                llk::release(c);
                auto om = llk::reserve_back<f32_tile>(mean_buf);
                auto oi = llk::reserve_back<f32_tile>(invstd_buf);
                llk::pack(llk::tile(t, 0), om);
                llk::pack(llk::tile(t, 1), oi);
                llk::release(om);
                llk::release(oi);
                llk::release(acc);
            }
        }

        // ---- POST, block-major over the second input pass: (x - mean) * 1/std * weight + bias ----
        const auto mean = llk::peek_front<f32_tile>(mean_buf);
        const auto inv  = llk::peek_front<f32_tile>(invstd_buf);
        const auto w    = llk::peek_front<weight_row>(weight_buf); // broadcast: resident, pushed before this pass
        const auto bs   = llk::peek_front<bias_row>(bias_buf);
        for (std::uint32_t b = 0; b < num_blocks; ++b)
        {
            const std::uint32_t col = b * block_size;
            // Every step packs a Float32 block: one pack configuration for the first three steps.
            {
                llk::prepare_eltwise_binary<llk::sub_op, norm::bcast_col, in_block, f32_tile>();
                llk::prepare_pack<llk::pack_modifiers {}, acc_block, f32_block>();
                auto x = llk::wait_front<in_block>(input);
                auto y = llk::sub<sub_kept>(x, mean, llk::reserve_back<BlockRing>());
                auto o = llk::reserve_back<f32_block>(xmm);
                llk::pack<pack_kept>(y, o);
                llk::release(o);
                llk::release(y);
                llk::release(x);
            }
            {
                llk::prepare_eltwise_binary<llk::mul_op, norm::bcast_col, f32_block, f32_tile>();
                auto xm = llk::wait_front<f32_block>(xmm);
                norm::scale_rows<BlockRing, f32_block, true, true>(xm, inv, intermediate);
                llk::release(xm);
            }
            {
                llk::prepare_eltwise_binary<llk::mul_op, norm::bcast_row, f32_block, gamma_spec>();
                auto xn = llk::wait_front<f32_block>(intermediate);
                norm::apply_gamma<BlockRing, f32_block, true, true>(xn, llk::cols<block_size>(w, col), intermediate);
                llk::release(xn);
            }
            {
                llk::prepare_eltwise_binary<llk::add_op, norm::bcast_row, f32_block, beta_spec>();
                if constexpr (!out_pack_kept)
                {
                    llk::prepare_pack<llk::pack_modifiers {}, acc_block, out_block>();
                }
                auto xw = llk::wait_front<f32_block>(intermediate);
                auto y  = llk::add<add_kept>(xw, llk::cols<block_size>(bs, col), llk::reserve_back<BlockRing>());
                auto o  = llk::reserve_back<out_block>(output);
                llk::pack<pack_kept>(y, o);
                llk::release(o);
                llk::release(y);
                llk::release(xw);
            }
        }
        llk::pop_front<f32_tile>(mean_buf);
        llk::pop_front<f32_tile>(invstd_buf);
    }
}
