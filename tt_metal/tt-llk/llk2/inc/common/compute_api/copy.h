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
// columns, row_major_cols<N>(block, c0) (tensor/tensor.h), whose spec carries the block's width as the row pitch:
//   const auto raw = llk::wait_front<raw_spec>(in);                        // [1, Ct] row-major, Ct pages
//   const auto x = llk::copy<copy_modifiers{.tilize = true}>(llk::row_major_cols<8>(raw, c), acc);
// .row_pitch_tiles is an optional check: 0, or src's pitch. A row_major_cols window goes to copy<.tilize> only.
// Float16_b through SrcA; Float32 from a buffer that unpacks to Dest goes straight to Dest with a 32-bit Dest
// (llk2.ext.tilize32), where its rows stay interleaved: the call says .interleaved_rows = true, and only
// pack<pack_modifiers{.interleaved_rows = true}> may read the result. Float16_b may take .interleaved_rows too (math
// then skips the row reorder and leaves it to that pack). See resolver/copy.h.
//
// Untilize (extension llk2.ext.untilize; with pack<.untilize>, replaces 1.0's fast_untilize_block + its init / uninit
// on Blackhole): src is one tile row of 2, 3 or 4 Float16_b tiles, and copy places its faces in acc where pack's strided
// read takes them, so acc is no longer tiles and only pack<.untilize> reads it:
//   const auto y = llk::copy<copy_modifiers{.untilize = true}>(src, acc);
//   llk::pack<pack_modifiers{.untilize = true}>(y, dst);                    // dst: src's row as 32 row-major rows
//
// .dest_remap (llk2.ext.untilize): turn Dest's address remap on before writing, once per kernel launch, for a later
// pack<.untilize> of acc's ordinary tiles to a row_major_cols window (1.0's pack_untilize); .untilize implies it. Ask
// for it on the launch's first math op: the remap must not change under live Dest data (resolver/modifiers.h).
//   const auto y = llk::copy<copy_modifiers{.dest_remap = true}>(src, acc);
//   llk::pack<pack_modifiers{.untilize = true}>(y, llk::row_major_cols<N>(out, 0));  // out: N tiles, the whole row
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
#include "compute_api/deferred_ops.h"
#include "compute_api/modifiers.h"
#include "llk_lib/copy.h"
#include "llk_lib/sync.h"
#include "llk_lib/unpack.h"
#include "resolver/copy.h"

namespace llk
{

namespace detail
{
/// copy's body; arrive: src's deferred wait between the unpack configure and execute (deferred_ops.h).
template <copy_modifiers Mods, const auto& SrcSpec, class RA, const auto& AccSpec, class RD, class Arrive>
inline __attribute__((always_inline)) auto copy(const Tensor<SrcSpec, RA>& src, const Tensor<AccSpec, RD>& acc, const Arrive& arrive)
{
    static_assert(AccSpec.storage == Storage::Dest, "copy writes Dest");
    constexpr const Accepts& ok = accepted_parts<copy_op, SrcSpec, SrcSpec, Mods>;
    static_assert(ok.storage, "copy reads src from L1");
    static_assert(ok.tiles, "copy takes 32x32 tiles. Not ported: other tile sizes");
    static_assert(
        ok.layout || !Mods.tilize,
        "copy<.tilize> takes one tile row in Float16_b (or Float32 from a buffer that unpacks to Dest, with a 32-bit Dest), not transposed, "
        "with row_pitch_tiles 0 or src's row pitch (a row_major_cols window's block width, else src's width)");
    static_assert(
        ok.layout || !Mods.untilize,
        "copy<.untilize> takes one tile row of 2, 3 or 4 Float16_b tiles with a 16-bit Dest, not transposed or tilized");
    static_assert(
        ok.layout || Mods.tilize || Mods.untilize,
        "copy takes a contiguous tensor in tiles (a row_major_cols window only with .tilize; row_pitch_tiles only with tilize). Not ported: a window of "
        "a wider tensor");
    static_assert(ok.formats, "copy takes a float format the unpacker can write to Src or Dest. Not ported: integer formats");
    static_assert(ok.runtime, "copy takes no run-time size (not ported)");

    constexpr const Resolved& r = resolved<copy_op, SrcSpec, SrcSpec, Mods>;
    static_assert(
        equal(r.config.result.shape.sizes, AccSpec.shape.sizes) && r.config.result.format == AccSpec.format,
        "acc must have src's shape and the format copy writes to Dest (FP32 with a 32-bit Dest, else BF16 or FP16)");

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SrcSpec>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, AccSpec>();
    const auto counts = work_counts<r.work>(src, src); // the Work's run-time counts; empty: copy takes no run-time size
    unpack_arriving<r.plan>(counts, arrive, src.address);
    llk_lib::copy<Thread::Math, r.plan>(counts, acc.address);
    return result_of<Thread::Math, Exu::Fpu, r.work>(acc, counts);
}
} // namespace detail

/// src, tile i to tile i, each tile transposed when Mods.transpose is set, written to acc and returned as math's.
template <copy_modifiers Mods = copy_modifiers {}, const auto& SrcSpec, class RA, const auto& AccSpec, class RD>
inline __attribute__((always_inline)) auto copy(const Tensor<SrcSpec, RA>& src, const Tensor<AccSpec, RD>& acc)
{
    return detail::copy<Mods>(src, acc, detail::NoArrive {});
}

namespace detail
{
/// copy's deferred entry: makes the DeferredKeys to the handle's tensor.
struct CopyDeferred
{
    template <copy_modifiers Mods, class Src, const auto& AccSpec, class RD>
    static inline __attribute__((always_inline)) auto run(const Src& src, const Tensor<AccSpec, RD>& acc)
    {
        return copy<Mods>(operand_tensor(DeferredKey(), src), acc, [&]() __attribute__((always_inline)) { arrive(src); });
    }
};
} // namespace detail

/// copy of a deferred src (compute_api/deferred.h): waited for after the unpack configure.
template <copy_modifiers Mods = copy_modifiers {}, class Src, const auto& AccSpec, class RD, if_deferred_operands<Src> = 0>
inline __attribute__((always_inline)) auto copy(const Src& src, const Tensor<AccSpec, RD>& acc)
{
    return detail::CopyDeferred::run<Mods>(src, acc);
}

} // namespace llk
