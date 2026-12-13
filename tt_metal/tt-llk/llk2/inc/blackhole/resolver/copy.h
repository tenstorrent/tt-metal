// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Copy's OpApi on Blackhole: an L1 tensor into a Dest tensor, tile by tile, optionally transposed (width <-> height).
// Copy has one input; the Resolver's second operand is the same tensor and is not read.
//
//   accepts   src in L1 in 32x32 tiles, contiguous, in a float format the unpacker can write to Src, or straight to
//             Dest
//   options   unpacker 0 to SrcA (math moves the tiles) or straight to Dest; the result is src's shape in Dest
//   work      one output tile per src tile
//   plan      one run over every tile of src in L1 order; math moves, or only waits
//
// Two ways to reach Dest, decided here and nowhere else:
//   through SrcA   unpacker 0 writes the tile to SrcA, math moves it to Dest (MOVA2D). Every format the unpacker
//                  can write to Src
//   straight       unpacker 0 writes the tile to Dest itself; math only waits for it. Only for 32-bit L1 formats
//                  with a 32-bit Dest, where the trip through 19-bit SrcA would lose bits (Float32 -> TF32), and only
//                  when src's buffer is configured to unpack to Dest (TensorSpec::unpack_to_dest: tt-metal's
//                  UnpackToDestFp32 for its CB, through LLK2_CB_ID_FORMAT). A 32-bit buffer that is not goes through
//                  SrcA as TF32, as LLK 1.0's copy_tile does for the same CB (llk-regen TI-5)
// With transpose, through SrcA: the unpacker transposes inside each face (Haloize_mode) and math writes the faces
// back in transposed order (face 1 <-> face 2). Straight to Dest the unpacker cannot transpose (ISA: UNPACR to Dest
// with Haloize_mode is undefined), so math transposes each tile in Dest after the unpack, 32 bits kept (the high and
// low 16 bits of every datum through SrcB separately: llk_lib/copy.h; extension llk2.ext.copy_transpose32). This is
// LLK 1.0's transpose_tile on the same CB: a CB that unpacks to Dest is transposed in Dest (exact), any other
// 32-bit CB goes through SrcA as TF32 (llk-regen TI-5, U04 verification F1).
//
// Tilize (copy_modifiers::tilize, extension llk2.ext.tilize): src is one tile row stored row-major in L1 (32 rows,
// src's row pitch apart: its block's width for a row_major_cols window, else its own width; tensor/tensor.h). Unpacker 0 makes each tile in tileize mode
// (Tileize_mode, one UNPACR for the whole tile, the row pitch as its shift), through SrcA, from an L1 address one tile
// width (32 datums) further on per tile; math moves the rows into face order through a SrcB bank that unpacker 1
// hands over with each tile (llk_lib/copy.h). Pack is unchanged.
// LLK 1.0's tilize_block (llk_unpack_tilize.h, the whole-tile Blackhole path) on the same data. Float16_b (pr_tilize,
// attn2), not transposed.
//
// Tilize straight to Dest (extension llk2.ext.tilize32: ttnn's tilize of a Float32 tensor, whose buffer unpacks to
// Dest). Float32 from a buffer that unpacks to Dest, with a 32-bit Dest: unpacker 0 makes each tile in tileize mode
// as above, but writes it to Dest, exactly (no trip through 19-bit SrcA), and math only hands off. The rows stay as the
// unpacker interleaves them (llk_lib/copy.h, "Tilize"): acc does NOT hold ordinary tiles, and the only op that may
// read it is pack<.interleaved_rows>, which writes the faces in order (1.0's PackMode::Tilize). The call says so with
// copy_modifiers::interleaved_rows (refused without it). Through SrcA (Float16_b) interleaved_rows is a choice: math
// then moves the rows as they are (one MOVA2D transfer, as 1.0's tilize_block) and leaves the reorder to the packer. This is LLK 1.0's
// tilize_block for the same CB (unpack_to_dest in llk_unpack_tilize.h, pack in PackMode::Tilize).
//
// Untilize (copy_modifiers::untilize, extension llk2.ext.untilize): a plain copy through SrcA whose math places the
// faces in Dest where pack<.untilize> reads them (llk_lib/copy.h), not as tiles. One tile row of 2, 3 or 4 Float16_b
// tiles, a 16-bit Dest: LLK 1.0's fast_untilize domain on Blackhole (untilize_helpers.inl, can_use_fast_untilize).
//
// Not ported: integer formats (through SrcA they need the integer datapath; to Dest only INT32 / UINT32 work),
// broadcasts, tiles other than 32x32, a window of a wider tile grid as src.

#pragma once

#include <cstdint>

#include "resolver/formats.h" // src_register_format, is_integer_format, has_5bit_exponent
#include "resolver/modifiers.h"
#include "resolver/resolver.h"

namespace llk
{

/// True when copy unpacks src straight to Dest instead of through SrcA: src's buffer is configured so, its format is
/// 32-bit and Dest is 32-bit. With transpose, math then transposes in Dest.
constexpr bool copy_unpacks_to_dest(const Spec& src, const copy_modifiers& mods, const KernelSettings& settings)
{
    // Tilize: only Float32 goes straight to Dest (llk2.ext.tilize32); integers are not ported.
    return src.unpack_to_dest && is_32bit_format(src.format) && settings.dest_fp32 && (!mods.tilize || src.format == DataFormat::Float32);
}

/// Tilize: tile widths from one row of src to the next: a row_major_cols window's block width, else src's own width.
constexpr std::uint32_t copy_row_pitch_tiles(const Spec& src)
{
    return is_row_major(src) ? src.row_major_pitch : src.shape.sizes[TileX];
}

/// Tilize: the L1 bytes from one row of src to the next.
constexpr std::uint32_t copy_row_pitch_bytes(const Spec& src)
{
    return copy_row_pitch_tiles(src) * default_tile_dim * datum_bits(src.format) / bits_per_byte;
}

/// Tilize: what copy takes row-major (see the file comment): one tile row, Float16_b through SrcA, or Float32 straight
/// to Dest (a buffer that unpacks to Dest, a 32-bit Dest: llk2.ext.tilize32), a row_pitch_tiles of 0 or src's own
/// pitch, no transpose.
constexpr bool copy_tilize_accepts(const Spec& src, const copy_modifiers& mods, const KernelSettings& settings)
{
    // Through SrcA the moves through SrcB carry BF16 (llk_lib/copy.h); straight to Dest nothing moves the datums.
    const bool format = src.format == DataFormat::Float16_b || (src.format == DataFormat::Float32 && copy_unpacks_to_dest(src, mods, settings));
    const bool pitch  = (mods.row_pitch_tiles == 0 || mods.row_pitch_tiles == copy_row_pitch_tiles(src)) && copy_row_pitch_bytes(src) % l1_word_bytes == 0;
    // Straight to Dest the rows stay interleaved: the call must say so (interleaved_rows).
    const bool rows = mods.interleaved_rows || src.format != DataFormat::Float32;
    return format && pitch && rows && src.shape.sizes[TileY] == 1 && !mods.transpose;
}

/// Whether a copy goes through the FPU as SrcA + 0 (ELWADD with a cleared SrcB bank) instead of MOVA2D: a plain copy
/// (not tilize, not transposed) through SrcA into a 32-bit Dest, as 1.0's datacopy MOP with fp32 Dest
/// (eltwise_unary_configure_mop: ELWADD unless UInt16; integers are not accepted here). Coordinator decision P2-DN1:
/// the FPU add and the move differ on silicon for exponent-0 datums and the smallest normals (llk_lib/copy.h).
/// copy<.untilize> (extension llk2.ext.untilize): one tile row of 2, 3 or 4 Float16_b tiles into a 16-bit Dest, plain
/// otherwise. The Dest layout it writes spans the first 256 rows of acc's section (llk_lib/copy.h), which every
/// 16-bit section holds.
inline constexpr std::uint32_t copy_untilize_max_tiles = 4;

constexpr bool copy_untilize_accepts(const Spec& src, const copy_modifiers& mods, const KernelSettings& settings)
{
    const std::uint32_t tiles = src.shape.sizes[TileX];
    return src.format == DataFormat::Float16_b && !settings.dest_fp32 && src.shape.sizes[TileY] == 1 && tiles >= 2 &&
           tiles <= copy_untilize_max_tiles && !mods.transpose && !mods.tilize && !src.unpack_to_dest;
}

constexpr bool copy_adds_zero(Where in0, const copy_modifiers& mods, bool dest_fp32)
{
    return in0 == Where::SrcA && !mods.tilize && !mods.transpose && dest_fp32;
}

/// The Dest format a copy of src produces.
constexpr DataFormat copy_dest_format(const Spec& src, const copy_modifiers& mods, const KernelSettings& settings)
{
    const DataFormat l1 = src.format;
    if (copy_unpacks_to_dest(src, mods, settings))
    {
        return l1; // the unpacker writes FP32 / INT32 / UINT32 unchanged
    }
    if (settings.dest_fp32)
    {
        return DataFormat::Float32; // MOVA2D widens BF16 / TF32 to FP32 when Dest is 32-bit
    }
    return has_5bit_exponent(l1) ? DataFormat::Float16 : DataFormat::Float16_b;
}

/// accepts: see the file comment.
constexpr Accepts copy_accepts(const Spec& src, const Spec&, const copy_modifiers& mods, const KernelSettings& settings)
{
    const bool storage = src.storage == Storage::L1;
    const bool tiles   = has_default_tiles(src.shape);
    // steps come from sizes, not strides; tilize: see copy_tilize_accepts
    const bool layout = is_contiguous(src.shape) && (!mods.tilize || copy_tilize_accepts(src, mods, settings)) && (mods.tilize || (mods.row_pitch_tiles == 0 && !mods.interleaved_rows)) &&
                        (!mods.untilize || copy_untilize_accepts(src, mods, settings));
    // Integers: not ported.
    const bool formats = !is_integer_format(src.format) &&
                         (copy_unpacks_to_dest(src, mods, settings) || src_register_format(src.format, settings.dest_fp32) != DataFormat::Invalid);
    const bool runtime = !has_runtime_size(src); // a run-time size: not ported (resolver/work_counts.h)
    return {.storage = storage, .tiles = tiles, .layout = layout, .formats = formats, .runtime = runtime};
}

/// options: unpacker 0 to SrcA (math moves the tiles) or straight to Dest; the result is src's shape in Dest.
constexpr OpConfig copy_options(const Spec& src, const Spec&, const copy_modifiers& mods, const KernelSettings& settings)
{
    const bool to_dest = copy_unpacks_to_dest(src, mods, settings);
    return {
        .in0           = to_dest ? OperandRep {.where = Where::Dest, .format = src.format}
                                 : OperandRep {.where = Where::SrcA, .format = src_register_format(src.format, settings.dest_fp32)},
        .in1           = {.where = Where::None, .format = DataFormat::Invalid},
        .math_fidelity = math_fidelity_lofi, // no fidelity phases
        .result        = laid_out(src.shape.sizes, copy_dest_format(src, mods, settings), Storage::Dest),
    };
}

/// work: one output tile per src tile; no K.
constexpr Work copy_work(const Spec& src, const Spec&, const OpConfig&)
{
    return tile_grid_work(src);
}

/// plan: the unpack walk of one copy: one step, one run, every tile of src streamed in L1 order, each one tile further
/// on. Tile i of src lands in tile i of acc.
constexpr Plan copy_plan(const Spec& src, const Spec&, const copy_modifiers& mods, const OpConfig& config, const Work& work)
{
    constexpr std::uint32_t next_tile = 1; // tiles from src tile i to tile i + 1
    const UnpackPlan src_plan {
        .to              = config.in0.where,
        .reads           = src.format,
        .writes          = config.in0.format,
        .face_r_dim      = work.face_r_dim,
        .num_faces       = work.num_faces,
        // Tilize: tile i starts one tile width of row 0 further on in L1 (32 datums), and its rows are row_pitch_bytes apart.
        .tile_bytes      = mods.tilize ? default_tile_dim * datum_bits(src.format) / bits_per_byte : tile_bytes(src),
        .layout          = mods.tilize ? Layout::RowMajor : Layout::Tilized,
        .broadcast       = Broadcast::None,
        .transpose_faces = mods.transpose && config.in0.where != Where::Dest, // to Dest: math transposes in Dest
        .per_tile        = next_tile,
        .per_run         = 0, // one run
        .per_step        = 0, // one step
        // Transposed straight to Dest: math's in-Dest transpose moves data through SrcA and SrcB, so the unpackers
        // hand it a cleared bank of each per tile once the tiles are in Dest.
        .src_banks_per_dest_tile = config.in0.where == Where::Dest && mods.transpose,
        .row_pitch_bytes         = mods.tilize ? copy_row_pitch_bytes(src) : 0,
        // Tilize: math reorders each tile's rows through a SrcB bank (llk_lib/copy.h). A plain copy into a 32-bit Dest
        // adds a zero SrcB bank to each tile, as 1.0's datacopy (llk_lib/copy.h, copy_through_fpu).
        // Tilize straight to Dest, or with the rows left interleaved: math reorders nothing, so no bank.
        .src_b_bank_per_tile     = (mods.tilize && !mods.interleaved_rows && config.in0.where == Where::SrcA) || copy_adds_zero(config.in0.where, mods, is_32bit_format(config.result.format)),
    };
    const UnpackWalk walk {.steps = 1, .runs = 1, .tiles_per_run = work.tile_rows * work.tile_cols, .held = Where::None};
    const MathPlan math {
        .math_fidelity   = config.math_fidelity,
        .dest_fp32       = is_32bit_format(config.result.format),
        .format          = config.in0.format,
        .transpose_faces = mods.transpose,
        .untilize        = mods.untilize,
        .dest_remap      = mods.untilize || mods.dest_remap,
        .interleaved_rows = mods.tilize && mods.interleaved_rows,
    };
    return {
        .in0  = src_plan,
        .in1  = {}, // to = Where::None: unpacker 1 idles
        .walk = walk,
        .math = math,
        .pack = {},
        .work = work,
    };
}

inline constexpr OpApi<copy_modifiers> copy_op {&copy_accepts, &copy_options, &copy_work, &copy_plan};

} // namespace llk
