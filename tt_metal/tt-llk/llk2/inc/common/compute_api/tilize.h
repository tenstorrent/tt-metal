// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// tilize(src_rows, acc): one tile row of row-major L1 data -> Dest tiles.
//   src_rows  a row-major L1 tensor (l1_rows_spec, wait_front's; or cols<N>(t, c0) of one), one tile row (32
//             rows) of C tiles: 2..4 for the fast plan, any C whose tiles fit a Dest section for the exact one
//   acc       a Dest tensor [1, C] in tilize_dest_format (Float16_b on the fast plan; else Float32 straight to
//             Dest, UInt16, or the Dest mode's float); on the fast plan it starts a Dest section (the chunk
//             takes the whole section)
//   returns   acc owned by Math·Fpu, laid out DestStrided (fast) or DestRowPairs (exact): pack reads it
// Modifiers (tilize_modifiers): .exact keeps 1.0's tilize_block plan for bf16 too.
// Replaces 1.0's tilize_init/_block/_uninit, fast_tilize_init(_skip_remap)/_block/_uninit and the hand-toggled
// Dest remap (llk_math_reconfig_remap) around them.

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/sync.h"
#include "llk_lib/tilize.h"
#include "resolver/tilize.h"
#include "tensor/tensor.h"

namespace llk
{

// acc's spec under Math·Fpu in the layout the tilize left.
constexpr Spec tilized(Spec s, const Layout layout)
{
    s.thread = Thread::Math;
    s.exu    = Exu::Fpu;
    s.layout = layout;
    return s;
}

template <tilize_modifiers M = tilize_modifiers {}, const auto& SS, class RS, const auto& SD, class RD>
inline auto tilize(const Tensor<SS, RS>& src_rows, const Tensor<SD, RD>& acc)
{
    constexpr Accepts ok = accepted_parts<tilize_op, SS, SD, M>;
    static_assert(ok.storage, "tilize reads src_rows from L1");
    static_assert(ok.tiles, "tilize makes 32x32 tiles");
    static_assert(ok.shapes, "tilize takes one tile row (32 rows); the fast plan (bf16, not .exact) 2..4 tiles of it");
    static_assert(ok.layout, "tilize reads a row-major tensor (l1_rows_spec) or a column view of one");
    static_assert(ok.formats, "tilize takes Float16_b, Float16, UInt16, or Float32 with a 32-bit Dest. Not ported: 8-bit formats");
    static_assert(ok.dest_mode, "tilize of UInt16 needs a 16-bit Dest (LLK2_DEST_FP32 = 0)");
    static_assert(ok.runtime, "tilize takes compile-time sizes");
    constexpr const Resolved& r = resolved<tilize_op, SS, SD, M>;
    static_assert(SD.storage == Storage::Dest && is_contiguous(SD), "tilize writes acc, a contiguous Dest tensor");
    static_assert(SD.shape.sizes[TileY] == 1 && SD.shape.sizes[TileX] == SS.shape.sizes[TileX], "acc has src_rows' tile grid");
    static_assert(SD.format == r.config.result.format, "acc's format is what tilize leaves in Dest (tilize_dest_format)");

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SS>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, SD>();
    llk_lib::tilize<Thread::Unpack, r.plan>(src_rows.address, acc.address);
    llk_lib::tilize<Thread::Math, r.plan>(src_rows.address, acc.address);
    return Tensor<spec_object<tilized(SD, r.config.result.layout)>, RD>(acc.address, acc.release_action());
}

} // namespace llk
