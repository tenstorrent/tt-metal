// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// transpose_dest: each 32x32 tile of a Dest tensor transposed in place (1.0's transpose_dest<is_32bit, true>).
//   accepts  d in Dest, contiguous, 32x32 tiles, compile-time size; Float32 with a 32-bit Dest or Float16_b with a
//            16-bit one (the Dest mode picks the sequence: 32-bit datums move as two 16-bit halves)
//   options  d stays in Dest (in0 = Dest); no unpack stream; the result is d's spec
//   work     d's tiles
//   plan     no stream: the unpacker only sets SrcA and SrcB valid per tile (1.0's set_srcb_dummy_valid); math
//            transposes inside each face and swaps faces 1 and 2 through SrcB (MathPlan.transpose_faces)
//
// Not ported: Float16 or integer data in Dest (untested; the 16-bit sequence reads the Src format the unpackers
// were last configured with, as 1.0 does); the inner-face-only form; a run-time size.

#include "kernel_settings.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

constexpr Accepts transpose_dest_accepts(const Spec& in0, const Spec&, const transpose_modifiers&, const KernelSettings& k)
{
    Accepts a;
    a.storage   = is_dest(in0);
    a.tiles     = has_default_tiles(in0.shape);
    a.layout    = is_contiguous(in0) && in0.layout == Layout::Tiled;
    a.formats   = in0.format == DataFormat::Float32 || in0.format == DataFormat::Float16_b;
    a.dest_mode = (in0.format == DataFormat::Float32) == k.dest_fp32;
    a.runtime   = !has_runtime_size(in0);
    return a;
}

constexpr OpConfig transpose_dest_options(const Spec& in0, const Spec&, const transpose_modifiers&, const KernelSettings&)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::Dest, in0.format};
    c.in1           = OperandRep {};
    c.math_fidelity = 0; // no multiply phases
    c.result        = in0;
    return c;
}

constexpr Work transpose_dest_work(const Spec& in0, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in0.shape.sizes[TileY];
    w.tile_cols  = in0.shape.sizes[TileX];
    w.k_tiles    = 1;
    w.face_r_dim = in0.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in0.shape);
    return w;
}

constexpr Plan transpose_dest_plan(const Spec&, const Spec&, const transpose_modifiers&, const OpConfig& c, const Work& w)
{
    Plan p {};
    p.work                 = w;
    p.walk.steps           = 1;
    p.walk.runs            = 1;
    p.walk.tiles_per_run   = w.tile_rows * w.tile_cols;
    p.walk.tiles_of        = WorkCount::RowsTimesCols;
    p.math.dest_fp32       = kernel_settings.dest_fp32;
    p.math.format          = c.result.format;
    p.math.transpose_faces = true;
    return p;
}

inline constexpr OpApi<transpose_modifiers> transpose_dest_op {&transpose_dest_accepts, &transpose_dest_options, &transpose_dest_work, &transpose_dest_plan};

} // namespace llk
