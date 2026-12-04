// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// rne_bf16_fast bake-off compute kernel. Same signature as the op's compute kernel (CT args: cb_input_tiles,
// cb_output_tiles, recipe id; named "recipe_<name>" ids; RT args: num_blocks, block_tiles), so it drops into the op's
// ProgramDescriptor unchanged; one eltwise chain per core, synchronized per block (the op's structure).
//
// Defines:
//   RNE_VARIANT=<id>   implementation of the f32 -> bf16 RNE step (rne_sfpu.hpp)
//   RNE_SELF_FEED      compute-only bench: the input CB is backed by this core's L1 shard, so compute publishes all
//                      of it up front (no reader / writer kernels; nothing consumes the output CB, which holds it all)
//
// Recipes: rne_bf16 (Float32 -> Float16_b) and i2f_rne_bf16 (Int32 -> Float16_b: Typecast<Int32, Float32> then RNE).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "rne_sfpu.hpp"
#ifdef TRISC_PACK
#include "ckernel.h"
#endif

#ifndef RNE_VARIANT
#define RNE_VARIANT RNE_V_BASELINE
#endif

namespace recipe {
constexpr uint32_t RNE_BF16 = get_named_compile_time_arg_val("recipe_rne_bf16");
constexpr uint32_t I2F_RNE_BF16 = get_named_compile_time_arg_val("recipe_i2f_rne_bf16");
}  // namespace recipe

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t recipe_id = get_compile_time_arg_val(2);
    constexpr int variant = RNE_VARIANT;

    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block_tiles = get_arg_val<uint32_t>(1);

    DataflowBuffer input_tiles(cb_input_tiles);
    DataflowBuffer output_tiles(cb_output_tiles);

    compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles);

#if RNE_VARIANT_USES_RAW_PACK(RNE_VARIANT)
    // Packer early conversion Float32 DEST -> Float16_b: raw read (truncate to the high 16 bits) instead of the default
    // round-to-nearest-ties-away. Written after hw_startup (which programs the whole PCK_DEST_RD_CTRL word); the
    // chain's pack reconfig RMW does not cover this bit.
    PACK((ckernel::cfg_reg_rmw_tensix<PCK_DEST_RD_CTRL_Read_int8_RMW>(1)));
#endif

#ifdef RNE_SELF_FEED
    cb_reserve_back(cb_input_tiles, num_blocks * block_tiles);
    cb_push_back(cb_input_tiles, num_blocks * block_tiles);
#endif

    using namespace compute_kernel_lib;
    constexpr uint32_t FLOAT32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t FLOAT16_B = static_cast<uint32_t>(DataFormat::Float16_b);
    constexpr uint32_t INT32 = static_cast<uint32_t>(DataFormat::Int32);
    constexpr uint32_t in_df = dfb_l1_format<cb_input_tiles>();
    constexpr uint32_t out_df = dfb_l1_format<cb_output_tiles>();
    static_assert(
        (recipe_id == recipe::RNE_BF16 && in_df == FLOAT32 && out_df == FLOAT16_B) ||
            (recipe_id == recipe::I2F_RNE_BF16 && in_df == INT32 && out_df == FLOAT16_B),
        "bench kernel: rne_bf16 (Float32 -> Float16_b) or i2f_rne_bf16 (Int32 -> Float16_b) only");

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
    if constexpr (recipe_id == recipe::RNE_BF16) {
        if constexpr (variant == RNE_V_BASELINE) {
            typecast<in_block, out_block>(core_shape, input_tiles, output_tiles);
        } else if constexpr (variant == RNE_V_PACKER) {
            eltwise_chain(core_shape, CopyTile<in_block>{input_tiles}, PackTile<out_block>{output_tiles});
        } else {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                rne_bench::Rne<variant>{},
                PackTile<out_block>{output_tiles});
        }
    } else {
        if constexpr (variant == RNE_V_BASELINE) {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                Typecast<INT32, FLOAT32>{},
                Typecast<FLOAT32, FLOAT16_B>{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (variant == RNE_V_PACKER) {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                Typecast<INT32, FLOAT32>{},
                PackTile<out_block>{output_tiles});
        } else {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                Typecast<INT32, FLOAT32>{},
                rne_bench::Rne<variant>{},
                PackTile<out_block>{output_tiles});
        }
    }
}
