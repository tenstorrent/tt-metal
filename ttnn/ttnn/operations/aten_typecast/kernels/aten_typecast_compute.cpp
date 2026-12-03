// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast compute (unpack / math / pack TRISCs) — block operation `convert_block`.
//
// One eltwise chain call per block of block_tiles tiles: wait the whole input block upfront, unpack each tile into
// DEST (Float32 / Int32 input raw to DEST via UnpackToDestFp32; Float16_b input widens exactly to fp32 through srcA),
// apply the recipe's DEST-only elements, pack into cb_output_tiles in holder(dst), pop / push the whole block at the
// end.
// The chain owns the DEST groups (<= DEST_AUTO_LIMIT tiles each), per-element init and unpack / pack reconfig.
//
// The selected recipe id is positional compile-time arg 2, chosen by the host's single (src, dst) -> recipe table
// (aten_typecast_program_descriptor.py). The id of every recipe arrives as a named compile-time arg
// "recipe_<name>" from that same module, so no id number is written here.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

namespace recipe {
// identity in DEST; unpack / pack formats do the (exact) widening
constexpr uint32_t COPY = get_named_compile_time_arg_val("recipe_copy");
// f32 -> bf16, round to nearest even in DEST; the Float16_b pack is then exact
constexpr uint32_t RNE_BF16 = get_named_compile_time_arg_val("recipe_rne_bf16");
// f32 / bf16 -> int32, toward zero, on the fp32 DEST value
constexpr uint32_t TRUNC = get_named_compile_time_arg_val("recipe_trunc");
// int32 -> f32, round to nearest even
constexpr uint32_t I2F = get_named_compile_time_arg_val("recipe_i2f");
// int32 -> f32 -> bf16: torch's two roundings (both to nearest even), two chain elements in one DEST group
constexpr uint32_t I2F_RNE_BF16 = get_named_compile_time_arg_val("recipe_i2f_rne_bf16");
}  // namespace recipe

namespace df {
constexpr uint32_t FLOAT32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t FLOAT16_B = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t INT32 = static_cast<uint32_t>(DataFormat::Int32);
}  // namespace df

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t recipe_id = get_compile_time_arg_val(2);

    const uint32_t num_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block_tiles = get_arg_val<uint32_t>(1);

    DataflowBuffer input_tiles(cb_input_tiles);
    DataflowBuffer output_tiles(cb_output_tiles);

    compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles);

    using namespace compute_kernel_lib;
    // The bound CBs' L1 formats: holder(src) / holder(dst). Each recipe is asserted against the formats it is defined
    // for, so a host table entry that maps a pair to the wrong recipe fails to compile instead of converting wrongly.
    // (Written as implications: kernel_main is not a template, so a static_assert inside a discarded `if constexpr`
    // branch would still fire.)
    constexpr uint32_t in_df = dfb_l1_format<cb_input_tiles>();
    constexpr uint32_t out_df = dfb_l1_format<cb_output_tiles>();
    static_assert(
        recipe_id != recipe::RNE_BF16 || (in_df == df::FLOAT32 && out_df == df::FLOAT16_B),
        "rne_bf16 is Float32 -> Float16_b");
    static_assert(
        recipe_id != recipe::TRUNC || ((in_df == df::FLOAT32 || in_df == df::FLOAT16_B) && out_df == df::INT32),
        "trunc is Float32 / Float16_b -> Int32");
    static_assert(recipe_id != recipe::I2F || (in_df == df::INT32 && out_df == df::FLOAT32), "i2f is Int32 -> Float32");
    static_assert(
        recipe_id != recipe::I2F_RNE_BF16 || (in_df == df::INT32 && out_df == df::FLOAT16_B),
        "i2f + rne_bf16 is Int32 -> Float16_b");
    constexpr InputSpec in_block =
        input(cb_input_tiles, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block);
    constexpr OutputSpec out_block = output(cb_output_tiles, ReservePolicy::Upfront, PushPolicy::AtEnd);
    const IterationShape block_shape = IterationShape::tiles(block_tiles).block_size(block_tiles);

    for (uint32_t block = 0; block < num_blocks; ++block) {
        if constexpr (recipe_id == recipe::COPY) {
            copy<in_block, out_block>(block_shape, input_tiles, output_tiles);
        } else if constexpr (recipe_id == recipe::RNE_BF16) {
            // Typecast<Float32, Float16_b>: formats derived from the bound CBs.
            typecast<in_block, out_block>(block_shape, input_tiles, output_tiles);
        } else if constexpr (recipe_id == recipe::TRUNC) {
            // Typecast<Float32 | Float16_b, Int32>: both run calculate_typecast_fp32_to_int32 on the fp32 DEST value.
            typecast<in_block, out_block>(block_shape, input_tiles, output_tiles);
        } else if constexpr (recipe_id == recipe::I2F) {
            // Typecast<Int32, Float32>: round to nearest even.
            typecast<in_block, out_block>(block_shape, input_tiles, output_tiles);
        } else if constexpr (recipe_id == recipe::I2F_RNE_BF16) {
            // Never Typecast<Int32, Float16_b>: it rounds once, ties away from zero. The two Typecast inits both
            // program LREG12 (vConstIntPrgm0), so the SFPU cohort is non-uniform and the chain re-emits each
            // element's init per DEST group (chain.inl, chain_sfpu_inits_uniform) instead of hoisting them.
            eltwise_chain(
                block_shape,
                CopyTile<in_block>{input_tiles},
                Typecast<df::INT32, df::FLOAT32>{},
                Typecast<df::FLOAT32, df::FLOAT16_B>{},
                PackTile<out_block>{output_tiles});
        } else {
            static_assert(
                recipe_id == recipe::COPY || recipe_id == recipe::RNE_BF16 || recipe_id == recipe::TRUNC ||
                    recipe_id == recipe::I2F || recipe_id == recipe::I2F_RNE_BF16,
                "aten_typecast: unknown recipe id");
        }
    }
}
