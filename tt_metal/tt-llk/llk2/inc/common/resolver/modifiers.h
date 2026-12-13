// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The modifier structs: what a call asks of an op beyond its tensors. They sit beside the layers, next to the Plan
// (resolver/plan.h): a kernel writes one in a Compute API call, the Compute API hands it to the Resolver, and
// the Resolver's accepts / options / plan read it. Arch-independent.
//
// Modifiers. One named modifier struct per op (one per family), passed as a template argument on every call. Every
// field has a default, so a call names only what it changes: matmul<matmul_modifiers{.transpose_in1 = true}>(in0, in1,
// acc). A modifier the hardware has but the stack does not do yet is still a field, rejected by the Resolver's accepts
// as "not ported" (reduce's dim, .accumulate for add and sub, a matmul that overwrites).
//
// One name for one thing across the ops. .accumulate: an FPU op folds its result into what acc holds in Dest instead
// of overwriting it (mul adds, reduce takes the max or adds; matmul has only this; add and sub do not have it yet).
// .l1_acc is the packer's: it adds into what L1 holds.
// Class-type template arguments in C++17 rely on the device compiler's -ftt-nttp.
//
// A modifier that is a single config bit is a Toggle (resolver/plan.h): Off, On or Runtime.
//   Off, On   fixed at compile time; the call takes no extra argument and the bit is written as an immediate
//   Runtime   the call takes the value as a run-time argument (after its tensors), and the bit is written from it;
//             one build serves both values. Compile-time checks treat the feature as possibly on, so a Runtime
//             modifier is accepted only where On would be.
//   pack<pack_modifiers{.l1_acc = Toggle::Runtime}>(acc, out, /* l1_acc */ block > 0);

#pragma once

#include <cstdint>

#include "resolver/plan.h"            // Broadcast, Toggle
#include "resolver/reduce_function.h" // ReduceKind, ReduceDim
#include "resolver/vec_function.h"    // VecFunction
#include "tensor/tensor.h"            // Thread

namespace llk
{

/// Modifiers of matmul.
struct matmul_modifiers
{
    bool transpose_in1 = false; ///< use each in1 tile transposed, the tile grid unchanged (LLK 1.0's matmul transpose, a product with K^T)
    bool accumulate    = true;  ///< add the products into acc (y = acc + in0 * in1): what the FPU's MVMUL does, and a Dest ring
                                ///< section starts at zero. Overwriting acc (false) is not ported, rejected at compile time
};

/// Modifiers of add, sub and mul: one family, one struct.
struct eltwise_binary_modifiers
{
    Broadcast bcast = Broadcast::None; ///< how in1 is spread over in0: Row is LLK 1.0's add_tiles_bcast_rows /
                                       ///< sub_tiles_bcast<BroadcastType::ROW>, Col LLK 1.0's mul_tiles_bcast_cols
    bool accumulate = false;           ///< add the result into acc (y = acc + in0 * in1) instead of overwriting acc. mul only:
                                       ///< not ported for add and sub, rejected at compile time
};

using add_modifiers = eltwise_binary_modifiers; ///< Modifiers of add.
using sub_modifiers = eltwise_binary_modifiers; ///< Modifiers of sub.
using mul_modifiers = eltwise_binary_modifiers; ///< Modifiers of mul.

/// Modifiers of reduce.
struct reduce_modifiers
{
    ReduceKind kind = ReduceKind::Max; ///< Max (LLK 1.0's PoolType::MAX) or Sum (PoolType::SUM)
    ReduceDim dim   = ReduceDim::Row;  ///< Row: over each row's columns, into column 0 (LLK 1.0's REDUCE_ROW); the only one ported
    bool accumulate = false;           ///< fold the reduction into what acc holds instead of overwriting it (y = max(acc, row max),
                                       ///< y = acc + row sum). acc then holds a seed where the reduction folds: compute_api/reduce.h
    bool by_product = false;           ///< a row sum in a 16-bit Dest as a product with the scaler (MVMUL), as in a 32-bit Dest,
                                       ///< instead of by pooling: LLK 1.0's reduce_tile<SUM, REDUCE_ROW> on Blackhole is MVMUL in
                                       ///< both Dest modes (tt_llk_blackhole llk_math_reduce.h), data in SrcB and its fidelity
                                       ///< phases outside the faces, which the pooled sum (data in SrcA) does not round the same
                                       ///< way (extension llk2.ext.reduce_by_product; resolver/reduce.h)
};

/// Modifiers of copy.
struct copy_modifiers
{
    bool transpose = false; ///< width-height transpose of each tile on the way to Dest (LLK 1.0's transpose_wh_tile)
    /// src is stored row-major in L1, not in tiles: its 32 rows of datums one after another, each row_pitch_tiles
    /// tiles wide; the unpacker makes the tiles (LLK 1.0's tilize_block; extension llk2.ext.tilize). One tile row,
    /// Float16_b (resolver/copy.h)
    bool tilize = false;
    /// tilize only, optional: tile widths (32 datums) from one row of src in L1 to the next, as a check. The pitch is
    /// src's: its block's width for a row_major_cols window (tensor/tensor.h), else its own width. 0: no check; any
    /// other value must equal it (resolver/copy.h refuses the call otherwise)
    std::uint32_t row_pitch_tiles = 0;
    /// place the tiles in Dest in the order pack<.untilize> reads them (extension llk2.ext.untilize), not as tiles: the
    /// Dest tensor is then only pack<.untilize>'s input. One tile row of 2, 3 or 4 tiles, Float16_b, a 16-bit Dest
    /// (resolver/copy.h, llk_lib/copy.h). LLK 1.0's fast_untilize math (llk_math_fast_untilize.h)
    bool untilize = false;
    /// turn Dest's address remap on (once per kernel launch, on the first call that asks; extension llk2.ext.untilize)
    /// before writing: the strided read of a later pack<.untilize> of ordinary Dest tiles needs it (LLK 1.0's
    /// pack_untilize_init / pack_untilize_dest_init: llk_math_reconfig_remap(true)). The remap permutes Dest rows the
    /// same way for every unit, so it changes nothing else; it must not change under Dest data that is still live,
    /// so ask for it on the launch's first math op (and on any later one, where it is a no-op). .untilize implies it
    bool dest_remap = false;
    /// tilize only: leave each tile's rows as the unpacker's tileize mode interleaves them (face 0's row r at Dest row 2r,
    /// face 1's at 2r + 1, faces 2 and 3 the same from row 32), for pack<.interleaved_rows> to write in face order
    /// (LLK 1.0's tilize_block with PackMode::Tilize; extension llk2.ext.tilize32). Through SrcA it saves math the row
    /// reorder; straight to Dest (Float32) it is required, as nothing there can reorder the rows
    bool interleaved_rows = false;
};

/// Modifiers of every SFPU function (vec_silu, vec_tanh, vec_exp, ...): one family, one struct. What a function does
/// not have (a form, a region, a scale) is refused by the Resolver's accepts.
struct vec_modifiers
{
    VecForm form = VecForm::Exact;            ///< which of the function's algorithms: Exact, Fast (the functions that have one) or
                                              ///< Polynomial (exp on LeftFacesEvenColumns)
    VecRegion region = VecRegion::All;        ///< the datums of each tile the function rewrites: All, LeftFaces or LeftFacesEvenColumns
    bool clamp_input = true;                  ///< the result is right for every input. false: the caller keeps the input in the form's
                                              ///< range. The fast exp has only that: Schraudolph's approximation without input clamping,
                                              ///< right for input_scale x in [-88, 0.72] and negative below (LLK 1.0's InputClamping::None)
    Thread thread = Thread::Math;             ///< the thread that drives the SFPU: Thread::Math or Thread::Pack (the target kernel's choice).
                                              ///< One thread for all of a kernel's vec_ calls that may overlap (compute_api/vec.h)
    std::uint32_t input_scale = vec_fp32_one; ///< exp only: y = exp(input_scale x), an FP32 bit pattern known at compile time (the
                                              ///< fast exp folds it into its constants; the other forms round it to bf16)
    VecAccuracy accuracy = VecAccuracy::DestFormat; ///< Bf16: the 16-bit Dest's arithmetic on a 32-bit Dest (exp, silu, softplus: Exact,
                                                    ///< not on LeftFacesEvenColumns), the fp32 result unrounded; ext.vec_accuracy_modifier
};

/// What a vec_ call hands the Resolver: the function it names and the caller's modifiers.
struct vec_call
{
    VecFunction function; ///< which function
    vec_modifiers mods;   ///< the caller's modifiers
};

/// Modifiers of pack.
struct pack_modifiers
{
    bool relu      = false;       ///< ReLU on the way out: negatives become 0 (the packer's ZERO_RELU mode)
    Toggle l1_acc  = Toggle::Off; ///< add into what is already in L1 instead of overwriting it (the packer's L1 accumulation, Pack_L1_Acc)
    bool untilize  = false;       ///< write rows instead of tiles (extension llk2.ext.untilize): src's tile row as 32 row-major
                                  ///< rows. To a tiled dst: src must be a copy<.untilize> result (1.0's fast_untilize). To a
                                  ///< row_major_cols window: src is ordinary Dest tiles written behind copy<.dest_remap> (1.0's
                                  ///< pack_untilize). resolver/pack.h
    bool sum_tiles = false;       ///< dst is one tile: every tile of src is added up into it, in dst's format in L1 (the packer's
                                  ///< L1 accumulation from the second tile on). l1_acc then says what the first tile does:
                                  ///< Off overwrites dst (dst = the sum), On adds as well (dst += the sum)
    /// src's rows are as copy<.tilize> straight to Dest leaves them (llk2.ext.tilize32): in each Dest tile, face 0's row
    /// r at row 2r, face 1's at 2r + 1, faces 2 and 3 the same from row 32. The packer writes the faces in order
    /// (LLK 1.0's PackMode::Tilize). 32x32 tiles; no l1_acc, no sum_tiles
    bool interleaved_rows = false;
};

} // namespace llk
