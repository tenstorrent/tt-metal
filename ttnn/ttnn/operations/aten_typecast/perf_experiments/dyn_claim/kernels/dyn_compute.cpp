// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// dyn_claim compute: the op's compute kernel (aten_typecast_compute.cpp, copied verbatim below the loop) with the
// single per-core chain call replaced by: one chain call over the static base (base_blocks, a runtime arg), then one
// chain call per claimed chunk, its block count read from cb_ctrl_c (read_tile_value: UNPACK reads it and mailboxes it
// to MATH / PACK, so all three TRISCs run the same loop) until a 0 message.
//
// ORIGINAL HEADER:
// aten_typecast compute (unpack / math / pack TRISCs) — block operation `convert_block`.
//
// ONE eltwise chain call per core, over its num_blocks blocks of block_tiles tiles, synchronized per block: wait one
// input block, unpack each tile into DEST (Float32 / Int32 input raw to DEST via UnpackToDestFp32; Float16_b input
// widens exactly to fp32 through srcA), apply the recipe's DEST-only elements, pack into cb_output_tiles in
// holder(dst), then pop the input block and publish the output block. One block is one DEST group (the host keeps
// block_tiles <= the fp32 half-sync DEST capacity, so `BlockTailSync::FullBlock` is a physical CB contract the chain
// can honour), so the writer starts after the core's first block while the reader's later blocks are still in flight.
// The chain owns per-element init (once per core, or per DEST group for a non-uniform SFPU cohort), unpack / pack
// reconfig and the DEST-group handshake.
//
// The selected recipe id is positional compile-time arg 2, chosen by the host's single (src, dst) -> recipe table
// (aten_typecast_program_descriptor.py). The id of every recipe arrives as a named compile-time arg
// "recipe_<name>" from that same module, so no id number is written here.
//
// The Refinement 2 elements (WrapInt, NonzeroFloat, NonzeroInt) are custom sfpi DEST-only chain elements in
// aten_typecast_elements.hpp. The rounding recipes' elements (RneBf16, TruncInt32, I2fRneBf16, E4m3, I2fE4m3) are
// SFPLOADMACRO elements in aten_typecast_lm_elements.hpp (Perf 1): RAW LLK that bypasses compute_kernel_lib::Typecast
// <Float32, Float16_b> / <Float32|Float16_b, Int32> and the two-element Typecast<Int32, Float32> chains, for a measured
// 1.6-5.4x less SFPU time per tile and 6-34% less whole-op device time on the SFPU-bound cells. That header states the
// mechanisms no helper reaches and the measurements.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "../../../kernels/aten_typecast_elements.hpp"
#include "../../../kernels/aten_typecast_lm_elements.hpp"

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
// int32 -> int16 / int8 / uint8: two's-complement narrowing of the Int32 DEST value
constexpr uint32_t WRAP16 = get_named_compile_time_arg_val("recipe_wrap16");
constexpr uint32_t WRAP8 = get_named_compile_time_arg_val("recipe_wrap8");
constexpr uint32_t WRAPU8 = get_named_compile_time_arg_val("recipe_wrapu8");
// f32 / bf16 -> int16 / int8 / uint8: truncate toward zero (trunc), then narrow (wrap*)
constexpr uint32_t TRUNC_WRAP16 = get_named_compile_time_arg_val("recipe_trunc_wrap16");
constexpr uint32_t TRUNC_WRAP8 = get_named_compile_time_arg_val("recipe_trunc_wrap8");
constexpr uint32_t TRUNC_WRAPU8 = get_named_compile_time_arg_val("recipe_trunc_wrapu8");
// f32 / bf16 -> bool: integer test on the magnitude bits (NaN -> 1, -0.0 -> 0), written as 1.0 / 0.0
constexpr uint32_t NONZERO_F = get_named_compile_time_arg_val("recipe_nonzero_f");
// int32 -> bool: v != 0, written as 1.0 / 0.0
constexpr uint32_t NONZERO_I = get_named_compile_time_arg_val("recipe_nonzero_i");
// f32 / bf16 -> float8_e4m3fn: the float8 grid, round to nearest even, held as fp32 (the Float16_b pack is then exact)
constexpr uint32_t E4M3 = get_named_compile_time_arg_val("recipe_e4m3");
// int32 -> float8_e4m3fn: int32 -> f32 (RNE), then e4m3 (torch converts the integer to float first)
constexpr uint32_t I2F_E4M3 = get_named_compile_time_arg_val("recipe_i2f_e4m3");
}  // namespace recipe

namespace df {
constexpr uint32_t FLOAT32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t FLOAT16_B = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t INT32 = static_cast<uint32_t>(DataFormat::Int32);
}  // namespace df

// The wrap recipes' narrowing: the target integer's width and signedness, derived from the recipe id (one place).
template <uint32_t recipe_id>
struct WrapOf {
    static constexpr bool truncates_first =
        recipe_id == recipe::TRUNC_WRAP16 || recipe_id == recipe::TRUNC_WRAP8 || recipe_id == recipe::TRUNC_WRAPU8;
    static constexpr bool is_wrap =
        truncates_first || recipe_id == recipe::WRAP16 || recipe_id == recipe::WRAP8 || recipe_id == recipe::WRAPU8;
    static constexpr uint32_t bits = (recipe_id == recipe::WRAP16 || recipe_id == recipe::TRUNC_WRAP16) ? 16u : 8u;
    static constexpr bool is_signed = !(recipe_id == recipe::WRAPU8 || recipe_id == recipe::TRUNC_WRAPU8);
    using Element = aten_typecast::WrapInt<bits, is_signed>;
};

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t recipe_id = get_compile_time_arg_val(2);

    constexpr uint32_t cb_ctrl_c = get_compile_time_arg_val(3);
    const uint32_t base_blocks = get_arg_val<uint32_t>(0);
    const uint32_t block_tiles = get_arg_val<uint32_t>(1);

    DataflowBuffer input_tiles(cb_input_tiles);
    DataflowBuffer output_tiles(cb_output_tiles);

    compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles);

    using namespace compute_kernel_lib;
    using Wrap = WrapOf<recipe_id>;
    // The bound CBs' L1 formats: holder(src) / holder(dst). Each recipe is asserted against the formats it is defined
    // for, so a host table entry that maps a pair to the wrong recipe fails to compile instead of converting wrongly.
    // (Written as implications: kernel_main is not a template, so a static_assert inside a discarded `if constexpr`
    // branch would still fire.)
    constexpr uint32_t in_df = dfb_l1_format<cb_input_tiles>();
    constexpr uint32_t out_df = dfb_l1_format<cb_output_tiles>();
    constexpr bool float_in = in_df == df::FLOAT32 || in_df == df::FLOAT16_B;
    static_assert(
        recipe_id != recipe::COPY || in_df == out_df || (in_df == df::FLOAT16_B && out_df == df::FLOAT32),
        "copy is same-format or the exact Float16_b -> Float32 widening");
    static_assert(
        recipe_id != recipe::RNE_BF16 || (in_df == df::FLOAT32 && out_df == df::FLOAT16_B),
        "rne_bf16 is Float32 -> Float16_b");
    static_assert(
        recipe_id != recipe::TRUNC || (float_in && out_df == df::INT32), "trunc is Float32 / Float16_b -> Int32");
    static_assert(recipe_id != recipe::I2F || (in_df == df::INT32 && out_df == df::FLOAT32), "i2f is Int32 -> Float32");
    static_assert(
        recipe_id != recipe::I2F_RNE_BF16 || (in_df == df::INT32 && out_df == df::FLOAT16_B),
        "i2f + rne_bf16 is Int32 -> Float16_b");
    static_assert(
        !Wrap::is_wrap || ((Wrap::truncates_first ? float_in : in_df == df::INT32) && out_df == df::INT32),
        "wrap* is Int32 -> Int32; trunc + wrap* is Float32 / Float16_b -> Int32");
    static_assert(
        recipe_id != recipe::NONZERO_F || (float_in && out_df == df::FLOAT16_B),
        "nonzero_f is Float32 / Float16_b -> bool");
    static_assert(
        recipe_id != recipe::NONZERO_I || (in_df == df::INT32 && out_df == df::FLOAT16_B),
        "nonzero_i is Int32 -> bool");
    static_assert(
        recipe_id != recipe::E4M3 || (float_in && out_df == df::FLOAT16_B),
        "e4m3 is Float32 / Float16_b -> float8_e4m3fn (held in Float16_b)");
    static_assert(
        recipe_id != recipe::I2F_E4M3 || (in_df == df::INT32 && out_df == df::FLOAT16_B),
        "i2f + e4m3 is Int32 -> float8_e4m3fn (held in Float16_b)");
    // Per-block CB lifecycle on both sides; the walk covers every block of the core at the nominal block_tiles (the
    // reader pushes and the writer pops the nominal count on a short final block too), so there is no partial block.
    constexpr InputSpec in_block =
        input(cb_input_tiles, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block);
    constexpr OutputSpec out_block = output(cb_output_tiles, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize);
    auto run_blocks = [&](uint32_t num_blocks) {
        const IterationShape core_shape =
            IterationShape::tiles(num_blocks * block_tiles).block_size(block_tiles, BlockTailSync::FullBlock);
#ifdef ATEN_TYPECAST_ABLATE_SFPU
        // Ablation only: unpack + pack with no recipe element (wrong values by design).
        if constexpr (true) {
            eltwise_chain(core_shape, CopyTile<in_block>{input_tiles}, PackTile<out_block>{output_tiles});
        } else
#endif
            if constexpr (recipe_id == recipe::COPY) {
            copy<in_block, out_block>(core_shape, input_tiles, output_tiles);
        } else if constexpr (recipe_id == recipe::RNE_BF16) {
            // RNE to bf16 on the fp32 DEST value (raw Float32 via UnpackToDestFp32); the Float16_b pack is then exact.
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                aten_typecast::RneBf16<>{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (recipe_id == recipe::TRUNC) {
            // Toward zero on the fp32 DEST value (Float32 raw, Float16_b widened exactly), stored as Int32.
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                aten_typecast::TruncInt32<>{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (recipe_id == recipe::I2F) {
            // Typecast<Int32, Float32>: round to nearest even.
            typecast<in_block, out_block>(core_shape, input_tiles, output_tiles);
        } else if constexpr (recipe_id == recipe::I2F_RNE_BF16) {
            // Never Typecast<Int32, Float16_b>: it rounds once, ties away from zero. I2fRneBf16 keeps torch's two
            // roundings (int -> f32 RNE, then f32 -> bf16 RNE) in registers: one element, one init per core.
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                aten_typecast::I2fRneBf16<>{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (Wrap::is_wrap && !Wrap::truncates_first) {
            // Int32 -> narrow integer: one DEST-only element; the chain hoists its init (uniform SFPU cohort).
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                typename Wrap::Element{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (Wrap::is_wrap && Wrap::truncates_first) {
            // float -> narrow integer: trunc (TruncInt32, stores Int32), then wrap on the Int32 DEST value. Two SFPU
            // element types: the chain emits each init right before its element per group.
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                aten_typecast::TruncInt32<>{},
                typename Wrap::Element{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (recipe_id == recipe::NONZERO_F) {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                aten_typecast::NonzeroFloat<>{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (recipe_id == recipe::NONZERO_I) {
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                aten_typecast::NonzeroInt<>{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (recipe_id == recipe::E4M3) {
            // One DEST-only element on the fp32 DEST value (Float32 raw via UnpackToDestFp32, Float16_b widened
            // exactly): SFPMAD magic-number rounding onto the float8 grid (aten_typecast_lm_elements.hpp).
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                aten_typecast::E4m3<>{},
                PackTile<out_block>{output_tiles});
        } else if constexpr (recipe_id == recipe::I2F_E4M3) {
            // int -> f32 (exact wherever the float8 result is finite) then e4m3, in registers: one element, one init.
            eltwise_chain(
                core_shape,
                CopyTile<in_block>{input_tiles},
                aten_typecast::I2fE4m3<>{},
                PackTile<out_block>{output_tiles});
        } else {
            static_assert(
                recipe_id == recipe::COPY || recipe_id == recipe::RNE_BF16 || recipe_id == recipe::TRUNC ||
                    recipe_id == recipe::I2F || recipe_id == recipe::I2F_RNE_BF16 || Wrap::is_wrap ||
                    recipe_id == recipe::NONZERO_F || recipe_id == recipe::NONZERO_I || recipe_id == recipe::E4M3 ||
                    recipe_id == recipe::I2F_E4M3,
                "aten_typecast: unknown recipe id");
        }
    };  // run_blocks

    if (base_blocks > 0) {
        run_blocks(base_blocks);
    }
    for (;;) {
        cb_wait_front(cb_ctrl_c, 1);
        UNPACK(asm volatile("fence" :: : "memory"));
        const uint32_t n = read_tile_value(cb_ctrl_c, 0, 0);
        cb_pop_front(cb_ctrl_c, 1);
        if (n == 0) {
            break;
        }
        run_blocks(n);
    }
}
