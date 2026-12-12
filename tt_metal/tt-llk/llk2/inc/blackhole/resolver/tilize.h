// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// tilize: one tile row of a row-major L1 tensor (32 rows) -> Dest tiles.
//   accepts  src: row-major L1 (l1_rows_spec, or a column view of one), one tile row (32 rows) of C tiles, 32x32
//            windows; a 16-bit float, Float32 or UInt16 format. The fast plan takes C = 2..4 (one Dest section per
//            chunk, as 1.0 chunks a row); the exact plan any C that fits a Dest section.
//   options  fast: Float16_b, C >= 2, two Dest sections, not .exact (1.0 kernel_lib's choice: fast_tilize_*). The
//            unpacker reads each L1 row 32 C datums wide into 8 SrcA rows; math moves 8-row groups 16 Dest rows
//            apart over the whole section, in a 16-bit view of Dest whatever the Dest mode; Dest holds Float16_b.
//            exact (1.0's tilize_*): the unpacker's tileize mode reads one 32x32 window per tile; Float32 with a
//            32-bit Dest goes straight to Dest (1.0 UnpackToDestFp32), the rest through SrcA (MOVA2D, ELWADD with
//            a 32-bit Dest), as copy does.
//   work     1 x C tiles, compile time
//   plan     one stream in0 (layout RowMajor, row_datums = the L1 row length); math.dest_layout DestStrided (fast)
//            or DestRowPairs (exact): the result is only pack's (pack reads that layout).
// Not ported: 8-bit formats (1.0's per-face path), partial faces, Float32 on the fast plan (1.0 lowers it to bf16),
// several tile rows per call (a kernel loops over tile rows), a run-time size.

#include <cstdint>

#include "kernel_settings.h"
#include "resolver/formats.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

namespace tilize_detail
{

constexpr std::uint32_t row_datums(const Spec& in0)
{
    return in0.shape.strides[DatumY];
}

constexpr bool format_ok(const DataFormat f)
{
    return f == DataFormat::Float16_b || f == DataFormat::Float16 || f == DataFormat::Float32 || f == DataFormat::UInt16;
}

} // namespace tilize_detail

// The fast plan (1.0's fast_tilize_*): bf16 rows, a chunk of 2..4 tiles, a two-section Dest ring.
constexpr bool tilize_fast(const Spec& in0, const tilize_modifiers& m, const KernelSettings& k)
{
    return !m.exact && in0.format == DataFormat::Float16_b && in0.shape.sizes[TileX] >= 2 && k.dest_sections == 2;
}

constexpr bool tilize_straight(const Spec& in0, const tilize_modifiers& m, const KernelSettings& k)
{
    return !tilize_fast(in0, m, k) && in0.format == DataFormat::Float32 && k.dest_fp32;
}

// What Dest holds after the tilize.
constexpr DataFormat tilize_dest_format(const Spec& in0, const tilize_modifiers& m, const KernelSettings& k)
{
    if (tilize_fast(in0, m, k))
    {
        return DataFormat::Float16_b;
    }
    if (tilize_straight(in0, m, k) || is_integer_format(in0.format))
    {
        return in0.format;
    }
    return dest_float_format(in0.format, k.dest_fp32);
}

constexpr Accepts tilize_accepts(const Spec& in0, const Spec&, const tilize_modifiers& m, const KernelSettings& k)
{
    Accepts a;
    a.storage   = is_l1(in0);
    a.tiles     = has_default_tiles(in0.shape);
    a.shapes    = in0.shape.sizes[TileY] == 1 && (!tilize_fast(in0, m, k) || in0.shape.sizes[TileX] <= 4);
    a.layout    = in0.layout == Layout::RowMajor && tilize_detail::row_datums(in0) >= tile_width(in0.shape) * in0.shape.sizes[TileX];
    a.formats   = tilize_detail::format_ok(in0.format) && (in0.format != DataFormat::Float32 || k.dest_fp32);
    a.dest_mode = in0.format != DataFormat::UInt16 || !k.dest_fp32;
    a.runtime   = !has_runtime_size(in0);
    return a;
}

constexpr OpConfig tilize_options(const Spec& in0, const Spec&, const tilize_modifiers& m, const KernelSettings& k)
{
    OpConfig c {};
    if (tilize_straight(in0, m, k))
    {
        c.in0 = OperandRep {Where::Dest, in0.format};
    }
    else
    {
        c.in0 = OperandRep {Where::SrcA, tilize_fast(in0, m, k) ? DataFormat::Float16_b : src_register_format(in0.format, k.dest_fp32)};
    }
    c.in1           = OperandRep {};
    c.math_fidelity = 0;
    Spec r          = laid_out(tiled(1, in0.shape.sizes[TileX], 32, 32), tilize_dest_format(in0, m, k), Storage::Dest);
    r.layout        = tilize_fast(in0, m, k) ? Layout::DestStrided : Layout::DestRowPairs;
    c.result        = r;
    return c;
}

constexpr Work tilize_work(const Spec& in0, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = 1;
    w.tile_cols  = in0.shape.sizes[TileX];
    w.k_tiles    = 1;
    w.face_r_dim = 16;
    w.num_faces  = 4;
    return w;
}

constexpr Plan tilize_plan(const Spec& in0, const Spec&, const tilize_modifiers&, const OpConfig& c, const Work& w)
{
    Plan p {};
    p.work                  = w;
    p.in0.to                = c.in0.where;
    p.in0.reads             = in0.format;
    p.in0.writes            = c.in0.format;
    p.in0.face_r_dim        = 16;
    p.in0.num_faces         = 4;
    p.in0.tile_bytes        = tile_width(in0.shape) * datum_bits(in0.format) / 8; // one tile column of a row
    p.in0.layout            = Layout::RowMajor;
    p.in0.row_datums        = tilize_detail::row_datums(in0);
    p.in0.per_tile          = 1;
    p.walk.steps            = 1;
    p.walk.runs             = 1;
    p.walk.tiles_per_run    = w.tile_cols;
    p.walk.tiles_of         = WorkCount::Cols;
    p.math.dest_fp32        = kernel_settings.dest_fp32;
    p.math.format           = c.result.format;
    p.math.straight_to_dest = c.in0.where == Where::Dest;
    p.math.dest_layout      = c.result.layout;
    return p;
}

inline constexpr OpApi<tilize_modifiers> tilize_op {&tilize_accepts, &tilize_options, &tilize_work, &tilize_plan};

} // namespace llk
