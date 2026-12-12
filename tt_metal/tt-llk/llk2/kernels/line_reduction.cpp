// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/.../reduce_scatter_minimal_async/device/kernels/line_reduction.cpp: the reduction add of the
// line reduce-scatter (received slice + local slice -> output), with 1.0's compile-time args (positions 0..7),
// runtime args, common args and buffer protocol. Per step it takes tile_granularity pages from the input and the
// intermediate buffer, adds the first n of them (n = the pages left in this worker's range, at most
// tile_granularity) into one Dest ring section, frees the inputs, packs the n sums and pushes tile_granularity pages.
// Named args: in_format, out_format (tt-metal DataFormat values; 1.0 gives every buffer the input's format).
// Defines: LLK2_DEST_FP32, LLK2_MATH_FIDELITY (add runs LoFi whatever the fidelity, as 1.0's add_tiles).

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/circular_buffer.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"
#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"

namespace
{

// ---- Compile-time args (1.0's positions) ----
constexpr std::uint32_t input_cb_id      = get_compile_time_arg_val(0);
constexpr std::uint32_t intermediate_cb  = get_compile_time_arg_val(1);
constexpr std::uint32_t output_cb        = get_compile_time_arg_val(2);
constexpr std::uint32_t tile_granularity = get_compile_time_arg_val(3);
constexpr std::uint32_t input_tensor_B   = get_compile_time_arg_val(4);
constexpr std::uint32_t slice_C          = get_compile_time_arg_val(5);
constexpr std::uint32_t slice_Wt         = get_compile_time_arg_val(6);
constexpr bool runtime_rows              = get_compile_time_arg_val(7);

constexpr llk::DataFormat in_format   = LLK2_FORMAT_ARG("in_format");
constexpr llk::DataFormat out_format  = LLK2_FORMAT_ARG("out_format");
constexpr llk::DataFormat dest_format = llk::dest_float_format(in_format, llk::kernel_settings.dest_fp32);

// One step: tile_granularity pages, as one tile row (the pages are consecutive output tiles; add is elementwise).
constexpr std::uint32_t G            = tile_granularity;
constexpr const llk::Spec& in_block  = llk::l1_spec<32, 32 * G, in_format>;
constexpr const llk::Spec& out_block = llk::l1_spec<32, 32 * G, out_format>;
constexpr const llk::Spec& acc_block = llk::dst_spec<32, 32 * G, dest_format>;
using AccRing                        = llk::DestRing<acc_block>;

// One step of n (1..G) pages: the full block when n == G (compile-time size), else a run-time column count.
template <class Input, class Intermediate, class Output>
inline __attribute__((always_inline)) void reduce_step(Input& cb_input, Intermediate& cb_intermediate, Output& cb_output, const std::uint32_t n)
{
    auto x   = llk::wait_front<in_block>(cb_input);
    auto w   = llk::wait_front<in_block>(cb_intermediate);
    auto acc = llk::reserve_back<AccRing>();
    if (n == G)
    {
        auto y = llk::add(x, w, acc);
        llk::release(x);
        llk::release(w);
        auto o = llk::reserve_back<out_block>(cb_output);
        llk::pack(y, o);
        llk::release(acc);
        llk::release(o);
    }
    else
    {
        auto y = llk::add(llk::cols_up_to<G>(x, 0, n), llk::cols_up_to<G>(w, 0, n), llk::cols_up_to<G>(acc, 0, n));
        llk::release(x);
        llk::release(w);
        auto o = llk::reserve_back<out_block>(cb_output);
        llk::pack(y, llk::cols_up_to<G>(o, 0, n));
        llk::release(acc);
        llk::release(o);
    }
}

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    std::uint32_t arg_idx                         = 0;
    const std::uint32_t num_total_reduction_steps = get_arg_val<std::uint32_t>(arg_idx++);
    const std::uint32_t start_tiles_read          = get_arg_val<std::uint32_t>(arg_idx++);
    const std::uint32_t start_tiles_to_read       = get_arg_val<std::uint32_t>(arg_idx++);
    const std::uint32_t worker_id                 = get_arg_val<std::uint32_t>(arg_idx++);
    const std::uint32_t num_workers               = get_arg_val<std::uint32_t>(arg_idx++);

    std::uint32_t tiles_read_begin = start_tiles_read;
    std::uint32_t tiles_read_end   = start_tiles_to_read;
    if constexpr (runtime_rows)
    {
        const std::uint32_t output_channel_num_pages = get_common_arg_val<std::uint32_t>(ttnn::ccl::ReduceScatterCommonArgs::input_Ht) * slice_Wt;
        tiles_read_begin                             = ttnn::runtime_length::balanced_start(worker_id, output_channel_num_pages, num_workers);
        tiles_read_end                               = ttnn::runtime_length::balanced_end(worker_id, output_channel_num_pages, num_workers);
    }

    CircularBuffer cb_input(input_cb_id);
    CircularBuffer cb_intermediate(intermediate_cb);
    CircularBuffer cb_output(output_cb);

    for (std::uint32_t b = 0; b < input_tensor_B; b++)
    {
        for (std::uint32_t i = 0; i < num_total_reduction_steps; i++)
        {
            for (std::uint32_t c = 0; c < slice_C; ++c)
            {
                for (std::uint32_t tiles_read = tiles_read_begin; tiles_read < tiles_read_end;)
                {
                    const std::uint32_t remaining = tiles_read_end - tiles_read;
                    const std::uint32_t n         = remaining < G ? remaining : G;
                    reduce_step(cb_input, cb_intermediate, cb_output, n);
                    tiles_read += n;
                }
            }
        }
    }
}
