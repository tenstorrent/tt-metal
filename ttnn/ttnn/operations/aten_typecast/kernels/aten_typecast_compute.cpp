// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast compute (unpack / math / pack TRISCs) — block operation `convert_block`.
//
// One eltwise chain call per block of block_tiles tiles: wait the whole input block upfront, unpack each tile into
// fp32 DEST (Float32 input straight to DEST via UnpackToDestFp32; Float16_b input widens exactly through srcA), apply
// the recipe's DEST-only elements, pack into cb_output_tiles in holder(dst), pop / push the whole block at the end.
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
}  // namespace recipe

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
        } else {
            static_assert(
                recipe_id == recipe::COPY || recipe_id == recipe::RNE_BF16, "aten_typecast: unknown recipe id");
        }
    }
}
