// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// datacopy: the minimal L1 -> Dest copy the base's end-to-end tests run (unpack -> datacopy -> pack). The full
// copy op (transpose, broadcast, its own modifiers) is a later item; it may reuse this file's rules.
//   accepts  src in L1, contiguous, 32x32 tiles, a float format; a 32-bit format straight to Dest needs a 32-bit Dest
//   options  straight to Dest when the format is 32-bit, Dest is 32-bit and .straight (the spec's copy rule):
//            the unpacker writes Dest, math only hands off. Otherwise src -> SrcA and the FPU moves it.
//   work     src's tiles, all compile time
//   plan     one SrcA (or Dest) stream, tiles_per_run = every tile; MathPlan with the Dest format
// Not ported: a window as src; integer formats; a run-time size.

#include "kernel_settings.h"
#include "resolver/formats.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

constexpr bool datacopy_straight(const Spec& in0, const datacopy_modifiers& m, const KernelSettings& k)
{
    return m.straight && is_32bit_format(in0.format) && k.dest_fp32;
}

constexpr Accepts datacopy_accepts(const Spec& in0, const Spec&, const datacopy_modifiers& m, const KernelSettings& k)
{
    Accepts a;
    a.storage   = is_l1(in0);
    a.tiles     = has_default_tiles(in0.shape);
    a.layout    = is_contiguous(in0) && in0.layout == Layout::Tiled;
    a.formats   = !is_integer_format(in0.format) && (datacopy_straight(in0, m, k) || src_register_format(in0.format, k.dest_fp32) != DataFormat::Invalid);
    a.dest_mode = true;
    a.runtime   = !has_runtime_size(in0);
    return a;
}

constexpr OpConfig datacopy_options(const Spec& in0, const Spec&, const datacopy_modifiers& m, const KernelSettings& k)
{
    const bool straight = datacopy_straight(in0, m, k);
    OpConfig c {};
    c.in0           = straight ? OperandRep {Where::Dest, in0.format} : OperandRep {Where::SrcA, src_register_format(in0.format, k.dest_fp32)};
    c.in1           = OperandRep {};
    c.math_fidelity = 0;
    c.result        = laid_out(in0.shape.sizes, straight ? in0.format : dest_float_format(in0.format, k.dest_fp32), Storage::Dest);
    return c;
}

constexpr Work datacopy_work(const Spec& in0, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in0.shape.sizes[TileY];
    w.tile_cols  = in0.shape.sizes[TileX];
    w.k_tiles    = 1;
    w.face_r_dim = in0.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in0.shape);
    return w;
}

constexpr Plan datacopy_plan(const Spec& in0, const Spec&, const datacopy_modifiers&, const OpConfig& c, const Work& w)
{
    Plan p {};
    p.work                  = w;
    p.in0.to                = c.in0.where;
    p.in0.reads             = in0.format;
    p.in0.writes            = c.in0.format;
    p.in0.face_r_dim        = w.face_r_dim;
    p.in0.num_faces         = w.num_faces;
    p.in0.tile_bytes        = tile_bytes(in0);
    p.in0.per_tile          = 1;
    p.walk.steps            = 1;
    p.walk.runs             = 1;
    p.walk.tiles_per_run    = w.tile_rows * w.tile_cols;
    p.walk.tiles_of         = WorkCount::RowsTimesCols;
    p.math.dest_fp32        = kernel_settings.dest_fp32;
    p.math.format           = c.result.format;
    p.math.straight_to_dest = c.in0.where == Where::Dest;
    return p;
}

inline constexpr OpApi<datacopy_modifiers> datacopy_op {&datacopy_accepts, &datacopy_options, &datacopy_work, &datacopy_plan};

} // namespace llk
