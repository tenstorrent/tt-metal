// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API: copy (the form of an op: compute_api/modifiers.h). Threads: unpack, math. src's L1 address is read on
// the unpack thread.
//
//   y = copy(src, acc);                                        // y = src; src: [M, N] in L1, acc: [M, N] in Dest
//   y = copy<copy_modifiers{.transpose = true}>(src, acc);     // y = each tile of src transposed (width <-> height)
//   y = copy<copy_modifiers{.tilize = true}>(src, acc);        // src stored row-major in L1: y = its tiles
//
// Tilize (extension llk2.ext.tilize; replaces 1.0's tilize_block + tilize_init). src is one tile row, [1, N], stored
// row-major: 32 rows of N * 32 datums. A row-major block wider than Dest holds is copied in windows of its tile
// columns, each a view at the window's first datum, row_major_cols<N>(block, c0), with the block's width as the row
// pitch:
//   const auto raw = llk::wait_front<raw_spec>(in);                        // [1, Ct] row-major, Ct pages
//   const auto x = llk::copy<copy_modifiers{.tilize = true, .row_pitch_tiles = Ct}>(llk::row_major_cols<8>(raw, c), acc);
// Float16_b only (resolver/copy.h).
//
// Tile i of src goes to tile i of acc. Replaces 1.0's copy_tile / copy_block (+ copy_init) and transpose_wh_tile
// (+ transpose_wh_init).
//
// Result and owners. acc is a Dest tensor (compute_api/dest.h); copy overwrites it in place and returns it as y: the
// same rows and release, the FPU's (math's), whichever way the tiles went, since math waits for an unpack to Dest
// inside copy. It takes src over for the unpackers and acc for the FPU first (compute_api/sync.h).
//
// Resolver and llk-lib. copy_op (resolver/copy.h); llk-lib's unpack (TRISC0) and copy (TRISC1). The Resolver decides
// whether the tiles go through SrcA (math moves them to Dest) or straight to Dest (32-bit data with a 32-bit Dest, from
// a buffer configured to unpack to Dest: src's spec says so, l1_spec of an L1Format with unpack_to_dest; in tt-metal
// LLK2_CB_ID_FORMAT carries the CB's UnpackToDestFp32). FP32 from any other buffer goes through SrcA as TF32, as in
// LLK 1.0. A transposed copy follows the same rule, as LLK 1.0's transpose_tile does per CB: through SrcA the unpacker
// transposes (TF32 for FP32), straight to Dest math transposes each tile in Dest afterwards and keeps all 32 bits
// (extension llk2.ext.copy_transpose32). Both threads follow the Plan. copy has one input: the Resolver's second operand is src again, and is not read.
// copy takes no run-time size: its counts are always empty.

#pragma once

#include "compute_api/counts.h"
#include "compute_api/modifiers.h"
#include "llk_lib/copy.h"
#include "llk_lib/sync.h"
#include "llk_lib/unpack.h"
#include "resolver/copy.h"

namespace llk
{

/// N tile columns of a row-major block t (one tile row, rows stored one after another), from tile column c0: a
/// Tensor of N tile columns at the first datum of column c0 in row 0, for copy<{.tilize = true, .row_pitch_tiles =
/// t's width}>. Unlike cols (tensor/tensor.h), whose address moves by whole tiles, the address moves by c0 tile
/// widths of one row.
template <std::uint32_t N, const auto& S, class R>
constexpr auto row_major_cols(const Tensor<S, R>& t, std::uint32_t c0)
{
    static_assert(S.storage == Storage::L1 && S.shape.sizes[TileY] == 1, "row_major_cols is a window of a row-major block one tile row tall in L1");
    static_assert(!has_runtime_size(S), "row_major_cols of a tensor with a run-time size: not ported");
    static_assert(N >= 1 && N <= S.shape.sizes[TileX], "row_major_cols: from 1 to the block's width");
    return Tensor<narrowed_spec<S, Cols, N>>(t.address + c0 * default_tile_dim * datum_bits(S.format) / bits_per_byte);
}

/// src, tile i to tile i, each tile transposed when Mods.transpose is set, written to acc and returned as math's.
template <copy_modifiers Mods = copy_modifiers {}, const auto& SrcSpec, class RA, const auto& AccSpec, class RD>
inline __attribute__((always_inline)) auto copy(const Tensor<SrcSpec, RA>& src, const Tensor<AccSpec, RD>& acc)
{
    static_assert(AccSpec.storage == Storage::Dest, "copy writes Dest");
    constexpr const Accepts& ok = accepted_parts<copy_op, SrcSpec, SrcSpec, Mods>;
    static_assert(ok.storage, "copy reads src from L1");
    static_assert(ok.tiles, "copy takes 32x32 tiles. Not ported: other tile sizes");
    static_assert(
        ok.layout || !Mods.tilize,
        "copy<.tilize> takes one tile row in Float16_b, row_pitch_tiles 0 or at least src's width, not transposed");
    static_assert(ok.layout || Mods.tilize, "copy takes a contiguous tensor (row_pitch_tiles only with tilize). Not ported: a window of a wider tensor");
    static_assert(ok.formats, "copy takes a float format the unpacker can write to Src or Dest. Not ported: integer formats");
    static_assert(ok.runtime, "copy takes no run-time size (not ported)");

    constexpr const Resolved& r = resolved<copy_op, SrcSpec, SrcSpec, Mods>;
    static_assert(
        equal(r.config.result.shape.sizes, AccSpec.shape.sizes) && r.config.result.format == AccSpec.format,
        "acc must have src's shape and the format copy writes to Dest (FP32 with a 32-bit Dest, else BF16 or FP16)");

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SrcSpec>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, AccSpec>();
    const auto counts = work_counts<r.work>(src, src); // the Work's run-time counts; empty: copy takes no run-time size
    llk_lib::unpack<Thread::Unpack, r.plan>(counts, src.address);
    llk_lib::copy<Thread::Math, r.plan>(counts, acc.address);
    return result_of<Thread::Math, Exu::Fpu, r.work>(acc, counts);
}

} // namespace llk
