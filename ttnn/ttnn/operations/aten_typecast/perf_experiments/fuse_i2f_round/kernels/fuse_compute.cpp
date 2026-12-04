// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// fuse_i2f_round bake-off compute kernel. Same signature as the op's compute kernel (CT args: cb_input_tiles,
// cb_output_tiles, recipe id; named "recipe_<name>" ids; RT args: num_blocks, block_tiles), so it drops into the op's
// ProgramDescriptor unchanged; one eltwise chain per core, synchronized per block (the op's structure).
//
// Defines:
//   FUSE_VARIANT=<id>  0 old_base : Typecast<Int32, Float32> + the op's current second element
//                                   (bf16: Typecast<Float32, Float16_b>; e4m3: the op's sfpi E4m3, verbatim copy)
//                      1 base     : Typecast<Int32, Float32> + this round's improved second element
//                                   (bf16: m3t_rz, rne_bf16_fast; e4m3: mad3nan_lm_tile, e4m3_loadmacro) — frozen
//                                   copies in base_rne_sfpu.hpp / base_e4m3_variants.hpp
//                      2 fused_plain : one fused element, plain SFPU instructions (fuse_sfpu.hpp / fuse_e4m3.hpp)
//                      3 fused_lm    : one fused element, SFPLOADMACRO pipeline (bf16: fused_lm6, period 6;
//                                      e4m3: fused_lm7, period 7)
//                      9 nosfpu   : CopyTile + PackTile only (WRONG values by design: the SFPU-free floor)
//   E4M3_IMPL=<n>      selects the e4m3 second element of base_e4m3_variants.hpp (0 = op's, 5 = mad3nan_lm_tile)
//   FUSE_SELF_FEED     compute-only bench: the input CB is backed by this core's L1 shard, so compute publishes all
//                      of it up front (no reader / writer kernels; nothing consumes the output CB, which holds it all)
//
// Recipes: i2f_rne_bf16 (Int32 -> Float16_b) and i2f_e4m3 (Int32 -> float8_e4m3fn held in Float16_b).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "base_rne_sfpu.hpp"
#include "base_e4m3_variants.hpp"
#include "fuse_sfpu.hpp"
#include "fuse_e4m3.hpp"

#ifndef FUSE_VARIANT
#define FUSE_VARIANT 0
#endif

namespace recipe {
constexpr uint32_t I2F_RNE_BF16 = get_named_compile_time_arg_val("recipe_i2f_rne_bf16");
constexpr uint32_t I2F_E4M3 = get_named_compile_time_arg_val("recipe_i2f_e4m3");
}  // namespace recipe

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t recipe_id = get_compile_time_arg_val(2);
    constexpr int variant = FUSE_VARIANT;

    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block_tiles = get_arg_val<uint32_t>(1);

    DataflowBuffer input_tiles(cb_input_tiles);
    DataflowBuffer output_tiles(cb_output_tiles);

    compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles);

#ifdef FUSE_SELF_FEED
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
        (recipe_id == recipe::I2F_RNE_BF16 || recipe_id == recipe::I2F_E4M3) && in_df == INT32 && out_df == FLOAT16_B,
        "bench kernel: i2f_rne_bf16 / i2f_e4m3 (Int32 -> Float16_b) only");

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
    if constexpr (variant == 9) {
        eltwise_chain(core_shape, CopyTile<in_block>{input_tiles}, PackTile<out_block>{output_tiles});
    } else if constexpr (recipe_id == recipe::I2F_RNE_BF16) {
        if constexpr (variant == 0) {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                Typecast<INT32, FLOAT32>{},
                Typecast<FLOAT32, FLOAT16_B>{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (variant == 1) {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                Typecast<INT32, FLOAT32>{},
                rne_bench::Rne<RNE_V_M3T_RZ>{},
                PackTile<out_block>{output_tiles});
        } else {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                fuse_bench::I2fRneBf16<variant>{},
                PackTile<out_block>{output_tiles});
        }
    } else {
        if constexpr (variant == 0 || variant == 1) {
            // E4M3_IMPL (host define) picks the op's element (0) or mad3nan_lm_tile (5).
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                Typecast<INT32, FLOAT32>{},
                aten_typecast::E4m3Sel<>{},
                PackTile<out_block>{output_tiles});
        } else {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                fuse_bench::I2fE4m3<variant>{},
                PackTile<out_block>{output_tiles});
        }
    }
}
