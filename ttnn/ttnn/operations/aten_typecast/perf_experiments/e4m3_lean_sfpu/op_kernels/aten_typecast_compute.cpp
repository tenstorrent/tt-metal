// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// e4m3_lean_sfpu bake-off copy of the op's compute kernel: identical except that the two float8 recipes run
// e4m3_lean::E4m3V<variant> (named compile-time arg "e4m3_variant") instead of aten_typecast::E4m3.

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
// The Refinement 2 elements (WrapInt, NonzeroFloat, NonzeroInt) and the Refinement 4 element (E4m3) are custom
// DEST-only chain elements in aten_typecast_elements.hpp; that header states why no existing LLK API / helper element
// covers them.

// e4m3_lean_sfpu copy: the same zones under an "e4l_" prefix, so the device profiler never sees two source
// locations (this copy and the op's own kernel) with one zone name.
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN("e4l_" name)
#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "../../../kernels/aten_typecast_elements.hpp"
#include "../e4m3_variants.hpp"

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

constexpr int kE4m3Variant = static_cast<int>(get_named_compile_time_arg_val("e4m3_variant"));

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
    const IterationShape core_shape =
        IterationShape::tiles(num_blocks * block_tiles).block_size(block_tiles, BlockTailSync::FullBlock);

    {
        // Starvation before the first input block (unpack is the only thread that waits on tiles; the chain's wait on
        // block 0 then returns at once). Every core owns at least one block.
        MaybeDeviceZoneScope("compute_wait_first");
        input_tiles.wait_front(block_tiles);
    }
    MaybeDeviceZoneScope("compute_convert");
#ifdef ATEN_TYPECAST_ABLATE_SFPU
    // Ablation only: unpack + pack with no recipe element (wrong values by design).
    if constexpr (true) {
        eltwise_chain(core_shape, CopyTile<in_block>{input_tiles}, PackTile<out_block>{output_tiles});
    } else
#endif
        if constexpr (recipe_id == recipe::COPY) {
        copy<in_block, out_block>(core_shape, input_tiles, output_tiles);
    } else if constexpr (recipe_id == recipe::RNE_BF16) {
        // Typecast<Float32, Float16_b>: formats derived from the bound CBs.
        typecast<in_block, out_block>(core_shape, input_tiles, output_tiles);
    } else if constexpr (recipe_id == recipe::TRUNC) {
        // Typecast<Float32 | Float16_b, Int32>: both run calculate_typecast_fp32_to_int32 on the fp32 DEST value.
        typecast<in_block, out_block>(core_shape, input_tiles, output_tiles);
    } else if constexpr (recipe_id == recipe::I2F) {
        // Typecast<Int32, Float32>: round to nearest even.
        typecast<in_block, out_block>(core_shape, input_tiles, output_tiles);
    } else if constexpr (recipe_id == recipe::I2F_RNE_BF16) {
        // Never Typecast<Int32, Float16_b>: it rounds once, ties away from zero. The two Typecast inits both
        // program LREG12 (vConstIntPrgm0), so the SFPU cohort is non-uniform and the chain re-emits each
        // element's init per DEST group (chain.inl, chain_sfpu_inits_uniform) instead of hoisting them.
        eltwise_chain(
            core_shape,
            CopyTile<in_block>{input_tiles},
            Typecast<df::INT32, df::FLOAT32>{},
            Typecast<df::FLOAT32, df::FLOAT16_B>{},
            PackTile<out_block>{output_tiles});
    } else if constexpr (Wrap::is_wrap && !Wrap::truncates_first) {
        // Int32 -> narrow integer: one DEST-only element; the chain hoists its init (uniform SFPU cohort).
        eltwise_chain(
            core_shape, CopyTile<in_block>{input_tiles}, typename Wrap::Element{}, PackTile<out_block>{output_tiles});
    } else if constexpr (Wrap::is_wrap && Wrap::truncates_first) {
        // float -> narrow integer: trunc (Typecast<Float32 | Float16_b, Int32>, stores Int32), then wrap on the
        // Int32 DEST value. Two SFPU element types: the chain emits each init right before its element per group.
        eltwise_chain(
            core_shape,
            CopyTile<in_block>{input_tiles},
            Typecast<in_df, df::INT32>{},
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
        // One DEST-only element on the fp32 DEST value (Float32 raw via UnpackToDestFp32, Float16_b widened exactly).
        eltwise_chain(
            core_shape,
            CopyTile<in_block>{input_tiles},
            e4m3_lean::E4m3V<kE4m3Variant>{},
            PackTile<out_block>{output_tiles});
    } else if constexpr (recipe_id == recipe::I2F_E4M3) {
        // i2f (Typecast<Int32, Float32>, RNE) then e4m3 on the fp32 result: two SFPU element types, so the chain
        // emits each init right before its element per DEST group (Typecast's init programs LREG12 / load macros).
        eltwise_chain(
            core_shape,
            CopyTile<in_block>{input_tiles},
            Typecast<df::INT32, df::FLOAT32>{},
            e4m3_lean::E4m3V<kE4m3Variant>{},
            PackTile<out_block>{output_tiles});
    } else {
        static_assert(
            recipe_id == recipe::COPY || recipe_id == recipe::RNE_BF16 || recipe_id == recipe::TRUNC ||
                recipe_id == recipe::I2F || recipe_id == recipe::I2F_RNE_BF16 || Wrap::is_wrap ||
                recipe_id == recipe::NONZERO_F || recipe_id == recipe::NONZERO_I || recipe_id == recipe::E4M3 ||
                recipe_id == recipe::I2F_E4M3,
            "aten_typecast: unknown recipe id");
    }
}
