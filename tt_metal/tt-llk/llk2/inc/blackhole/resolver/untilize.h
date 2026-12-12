// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// untilize: L1 tiles -> row-major L1 rows, through Dest. in0 is the tiled src, in1 the row-major dst.
//   accepts  src in L1, contiguous, 32x32 tiles, a format copy takes; dst a row-major L1 tensor (l1_rows_spec or a
//            column window of a wider one) with src's tile grid, a format the packer writes (no block float).
//            Plain plan: one tile row fits a Dest section (8 tiles, 4 with a 32-bit Dest, halved with one
//            section). Fast plan: rows narrow enough for the packer's carried row offset.
//   options  the fast plan when .fast, Float16_b in and out, and at least 2 tiles wide (1.0's kernel_lib rule);
//            in0 as copy places it (SrcA, or straight to Dest for a 32-bit format with a 32-bit Dest); result: dst
//            under Pack·Packer
//   work     src's tile rows and columns, compile time
//   plan     in0 and math: copy's plan. pack: untilize, the dst row stride; untilize_chunk = 4 for the fast plan.
//            Plain: per tile row, every tile into one Dest section, then one strided pack of the section (1.0's
//            pack_untilize_block). Fast: per tile row, chunks of 4 tiles (a 5-tile tail as 2 + 3), each through
//            its own Dest section in the layout the four-interface pack reads (1.0's fast_untilize_block).
//
// Not ported: block-float inputs to the fast plan (1.0 unpacks them tile by tile); rows wider than the packer's
// carried row offset reaches (1.0 rebases the L1 address every few rows); partial faces; run-time sizes.

#include <cstdint>

#include "kernel_settings.h"
#include "resolver/copy.h"
#include "resolver/formats.h"
#include "resolver/modifiers.h"
#include "resolver/pack.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

inline constexpr std::uint32_t untilize_fast_chunk = 4;

// Tiles a Dest section holds.
constexpr std::uint32_t dest_section_tiles(const KernelSettings& k)
{
    return (1024 / k.dest_sections) / (k.dest_fp32 ? 2 : 1) / 64;
}

constexpr copy_modifiers untilize_copy_mods(const untilize_modifiers& m)
{
    copy_modifiers c {};
    c.straight = m.straight;
    return c;
}

constexpr std::uint32_t row_bytes(const Spec& rows)
{
    return rows.shape.strides[DatumY] * datum_bits(rows.format) / 8;
}

constexpr bool untilize_fast(const Spec& in0, const Spec& in1, const untilize_modifiers& m)
{
    return m.fast && in0.format == DataFormat::Float16_b && in1.format == DataFormat::Float16_b && in0.shape.sizes[TileX] >= 2;
}

constexpr Accepts untilize_accepts(const Spec& in0, const Spec& in1, const untilize_modifiers& m, const KernelSettings& k)
{
    const Accepts c    = copy_accepts(in0, in0, untilize_copy_mods(m), k);
    const bool fast    = untilize_fast(in0, in1, m);
    const DataFormat d = copy_dest_format(in0, untilize_copy_mods(m), k);
    Accepts a;
    a.storage = c.storage && is_l1(in1);
    a.tiles   = c.tiles && has_default_tiles(in1.shape);
    a.shapes  = in0.shape.sizes[TileY] == in1.shape.sizes[TileY] && in0.shape.sizes[TileX] == in1.shape.sizes[TileX] &&
               (fast ? 31 * row_bytes(in1) < 256 * 1024 : in0.shape.sizes[TileX] <= dest_section_tiles(k));
    a.layout    = c.layout && in1.layout == Layout::RowMajor;
    a.formats   = c.formats && packer_converts(d, in1.format) && !is_bfp(in1.format);
    a.modifiers = c.modifiers;
    a.dest_mode = c.dest_mode;
    a.runtime   = c.runtime && !has_runtime_size(in1);
    return a;
}

constexpr OpConfig untilize_options(const Spec& in0, const Spec& in1, const untilize_modifiers& m, const KernelSettings& k)
{
    OpConfig c = copy_options(in0, in0, untilize_copy_mods(m), k);
    c.in1      = OperandRep {Where::None, in1.format};
    c.result   = with_owner(in1, Thread::Pack, Exu::Packer);
    return c;
}

constexpr Work untilize_work(const Spec& in0, const Spec& in1, const OpConfig& c)
{
    return copy_work(in0, in1, c);
}

constexpr Plan untilize_plan(const Spec& in0, const Spec& in1, const untilize_modifiers& m, const OpConfig& c, const Work& w)
{
    const copy_modifiers cm = untilize_copy_mods(m);
    OpConfig cc             = c;
    cc.result               = laid_out(in0.shape.sizes, copy_dest_format(in0, cm, kernel_settings), Storage::Dest);
    Plan p                  = copy_plan(in0, in0, cm, cc, w);
    p.pack.writes           = in1.format;
    p.pack.face_r_dim       = w.face_r_dim;
    p.pack.num_faces        = w.num_faces;
    p.pack.tile_bytes       = tile_bytes(in1);
    p.pack.untilize         = true;
    p.pack.in_format        = pack_in_format(cc.result.format, in1.format, kernel_settings.dest_fp32);
    p.pack.dest_fp32        = kernel_settings.dest_fp32;
    p.pack.dst_row_bytes    = row_bytes(in1);
    p.pack.untilize_chunk   = untilize_fast(in0, in1, m) ? untilize_fast_chunk : 0;
    return p;
}

inline constexpr OpApi<untilize_modifiers> untilize_op {&untilize_accepts, &untilize_options, &untilize_work, &untilize_plan};

} // namespace llk
