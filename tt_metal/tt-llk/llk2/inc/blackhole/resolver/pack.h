// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// pack: Dest -> L1. in0 is the Dest tensor, in1 the L1 tensor written (its format is the caller's choice).
//   accepts  Dest in, L1 out; 32x32; the same tile grid (one tile with sum_tiles); dst contiguous or a window of a
//            wider tile grid; a Dest format the Dest mode holds; a conversion the packer can do; L1 accumulation
//            only into Float32, Float16_b, Float16
//   options  in0: Dest at pack_in_format; in1: written, not read; no fidelity phases; result: dst under Pack·Packer
//   work     the Dest tensor's tile rows and columns; a run-time size of in0 is the count
//   plan     PackPlan: formats, relu, l1_acc, sum_tiles, the dst tile-row step
// .untilize (1.0's pack_untilize_dest): dst is a row-major L1 tensor (l1_rows_spec, or a column window of a wider
// one) with src's tile grid; src Tiled and at most 8 tiles wide; no L1 accumulation, no sum_tiles, no block-float
// output.
// Tilize's results (extension): a DestRowPairs src packs with 1.0's tilize MOP; a DestStrided src (fast tilize,
// 2..4 tiles, Float16_b in a 16-bit view of Dest whatever the Dest mode) packs strided, as 1.0's fast tilize pack.
// Not ported: a tilize result packed with .untilize.

#include "kernel_settings.h"
#include "resolver/formats.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

constexpr bool l1_acc_format(const DataFormat f)
{
    return f == DataFormat::Float32 || f == DataFormat::Float16_b || f == DataFormat::Float16;
}

// Tiled, or a tilize result packed plainly (no sum_tiles, no L1 accumulation; a strided one of 2..4 tiles).
constexpr bool pack_detail_src_layout_ok(const Spec& in0, const pack_modifiers& m)
{
    if (in0.layout == Layout::Tiled)
    {
        return true;
    }
    const bool plain = !m.sum_tiles && m.l1_acc == Toggle::Off && in0.shape.sizes[TileY] == 1;
    if (in0.layout == Layout::DestRowPairs)
    {
        return plain;
    }
    return in0.layout == Layout::DestStrided && plain && in0.shape.sizes[TileX] >= 2 && in0.shape.sizes[TileX] <= 4;
}

// A strided (fast tilize) src is read as a 16-bit Dest in either Dest mode.
constexpr bool pack_reads_dest_fp32(const Spec& in0, const KernelSettings& k)
{
    return k.dest_fp32 && in0.layout != Layout::DestStrided;
}

constexpr Accepts pack_accepts(const Spec& in0, const Spec& in1, const pack_modifiers& m, const KernelSettings& k)
{
    Accepts a;
    a.storage = is_dest(in0) && is_l1(in1);
    a.tiles   = has_default_tiles(in0.shape) && has_default_tiles(in1.shape);
    a.shapes  = m.sum_tiles ? tile_count(in1.shape) == 1 : in0.shape.sizes[TileY] == in1.shape.sizes[TileY] && in0.shape.sizes[TileX] == in1.shape.sizes[TileX];
    a.shapes  = a.shapes && (!m.untilize || in0.shape.sizes[TileX] <= 8);
    a.layout  = is_contiguous(in0) && (m.untilize ? in1.layout == Layout::RowMajor && in0.layout == Layout::Tiled
                                                  : in1.layout == Layout::Tiled && has_dense_tile_rows(in1) && pack_detail_src_layout_ok(in0, m));
    a.formats =
        packer_converts(in0.format, in1.format) && (m.l1_acc == Toggle::Off || l1_acc_format(in1.format)) && (!m.sum_tiles || l1_acc_format(in1.format));
    a.formats   = a.formats && !(m.untilize && is_bfp(in1.format));
    a.modifiers = !m.untilize || (m.l1_acc == Toggle::Off && !m.sum_tiles);
    a.dest_mode = fits_dest_mode(in0.format, k.dest_fp32);
    a.runtime   = !has_runtime_size(in1) || (same_runtime_size(in0, in1) && !m.sum_tiles);
    return a;
}

constexpr OpConfig pack_options(const Spec& in0, const Spec& in1, const pack_modifiers&, const KernelSettings& k)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::Dest, pack_in_format(in0.format, in1.format, pack_reads_dest_fp32(in0, k))};
    c.in1           = OperandRep {Where::None, in1.format};
    c.math_fidelity = 0;
    c.result        = with_owner(in1, Thread::Pack, Exu::Packer);
    return c;
}

constexpr Work pack_work(const Spec& in0, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in0.shape.sizes[TileY];
    w.tile_cols  = in0.shape.sizes[TileX];
    w.k_tiles    = 1;
    w.face_r_dim = in0.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in0.shape);
    w.rows_from  = count_source(in0, TileY, true);
    w.cols_from  = count_source(in0, TileX, true);
    return w;
}

constexpr Plan pack_plan(const Spec& in0, const Spec& in1, const pack_modifiers& m, const OpConfig& c, const Work& w)
{
    Plan p {};
    p.work                = w;
    p.pack.writes         = in1.format;
    p.pack.face_r_dim     = w.face_r_dim;
    p.pack.num_faces      = w.num_faces;
    p.pack.tile_bytes     = tile_bytes(in1);
    p.pack.relu           = m.relu;
    p.pack.relu_threshold = m.relu_threshold;
    p.pack.l1_acc         = m.l1_acc;
    p.pack.untilize       = m.untilize;
    p.pack.in_format      = c.in0.format;
    p.pack.dest_fp32      = pack_reads_dest_fp32(in0, kernel_settings);
    p.pack.src_layout     = in0.layout;
    p.pack.sum_tiles      = m.sum_tiles;
    p.pack.dst_row_step   = m.sum_tiles || m.untilize ? 0 : tile_row_step(in1);
    p.pack.dst_row_bytes  = m.untilize ? in1.shape.strides[DatumY] * datum_bits(in1.format) / 8 : 0;
    p.pack.src_tile_rows  = in0.shape.strides[TileX] / dest_row_datums;
    p.math.dest_fp32      = kernel_settings.dest_fp32;
    p.math.format         = in0.format;
    return p;
}

inline constexpr OpApi<pack_modifiers> pack_op {&pack_accepts, &pack_options, &pack_work, &pack_plan};

} // namespace llk
