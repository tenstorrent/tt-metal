// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// trunc_fast bake-off compute kernel. Same signature as the op's compute kernel (CT args: cb_input_tiles,
// cb_output_tiles, recipe id; named "recipe_<name>" ids; RT args: num_blocks, block_tiles), so it drops into the op's
// ProgramDescriptor unchanged; one eltwise chain per core, synchronized per block (the op's structure).
//
// Defines:
//   TRUNC_VARIANT=<id>   implementation of the float -> int32 truncation (trunc_sfpu.hpp)
//   TRUNC_SELF_FEED      compute-only bench: the input CB is backed by this core's L1 shard, so compute publishes all
//                        of it up front (no reader / writer kernels; nothing consumes the output CB, which holds it
//                        all)
//
// Recipes: trunc (Float32 / Float16_b -> Int32) and trunc_wrap16 / trunc_wrap8 / trunc_wrapu8 (trunc, then the op's
// WrapInt narrowing on the Int32 DEST value, in the same chain).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/ttnn/operations/aten_typecast/kernels/aten_typecast_elements.hpp"
#include "trunc_sfpu.hpp"

#ifndef TRUNC_VARIANT
#define TRUNC_VARIANT TRUNC_V_BASELINE
#endif

namespace recipe {
constexpr uint32_t TRUNC = get_named_compile_time_arg_val("recipe_trunc");
constexpr uint32_t TRUNC_WRAP16 = get_named_compile_time_arg_val("recipe_trunc_wrap16");
constexpr uint32_t TRUNC_WRAP8 = get_named_compile_time_arg_val("recipe_trunc_wrap8");
constexpr uint32_t TRUNC_WRAPU8 = get_named_compile_time_arg_val("recipe_trunc_wrapu8");
}  // namespace recipe

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t recipe_id = get_compile_time_arg_val(2);
    constexpr int variant = TRUNC_VARIANT;

    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block_tiles = get_arg_val<uint32_t>(1);

    DataflowBuffer input_tiles(cb_input_tiles);
    DataflowBuffer output_tiles(cb_output_tiles);

    compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles);

#ifdef TRUNC_SELF_FEED
    cb_reserve_back(cb_input_tiles, num_blocks * block_tiles);
    cb_push_back(cb_input_tiles, num_blocks * block_tiles);
#endif

    using namespace compute_kernel_lib;
    constexpr uint32_t FLOAT32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t FLOAT16_B = static_cast<uint32_t>(DataFormat::Float16_b);
    constexpr uint32_t INT32 = static_cast<uint32_t>(DataFormat::Int32);
    constexpr uint32_t in_df = dfb_l1_format<cb_input_tiles>();
    constexpr uint32_t out_df = dfb_l1_format<cb_output_tiles>();
    constexpr bool wrap16 = recipe_id == recipe::TRUNC_WRAP16;
    constexpr bool wrap8 = recipe_id == recipe::TRUNC_WRAP8;
    constexpr bool wrapu8 = recipe_id == recipe::TRUNC_WRAPU8;
    constexpr bool is_wrap = wrap16 || wrap8 || wrapu8;
    static_assert(
        (recipe_id == recipe::TRUNC || is_wrap) && (in_df == FLOAT32 || in_df == FLOAT16_B) && out_df == INT32,
        "bench kernel: trunc / trunc_wrap* (Float32 | Float16_b -> Int32) only");
    using Wrap = aten_typecast::WrapInt<wrap16 ? 16u : 8u, !wrapu8>;

    constexpr InputSpec in_block =
        input(cb_input_tiles, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block);
    constexpr OutputSpec out_block = output(cb_output_tiles, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize);
    const IterationShape core_shape =
        IterationShape::tiles(num_blocks * block_tiles).block_size(block_tiles, BlockTailSync::FullBlock);

    // Same entry as the op's compute kernel: the unpack thread waits for the first input block outside the chain (the
    // chain's wait on block 0 then returns at once), and the same profiler zones.
    {
        MaybeDeviceZoneScope("compute_wait_first");
        input_tiles.wait_front(block_tiles);
    }
    MaybeDeviceZoneScope("compute_convert");
    if constexpr (!is_wrap) {
        if constexpr (variant == TRUNC_V_BASELINE) {
            typecast<in_block, out_block>(core_shape, input_tiles, output_tiles);
        } else {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                trunc_bench::Trunc<variant>{},
                PackTile<out_block>{output_tiles});
        }
    } else {
        if constexpr (variant == TRUNC_V_BASELINE) {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                Typecast<in_df, INT32>{},
                Wrap{},
                PackTile<out_block>{output_tiles});
        } else {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                trunc_bench::Trunc<variant>{},
                Wrap{},
                PackTile<out_block>{output_tiles});
        }
    }
}
