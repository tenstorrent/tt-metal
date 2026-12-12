// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_welford: Welford's running mean and M2 on the SFPU, state in a Dest tensor (no state between ops). Mods is a
// vec_welford_call {function, modifiers, table}.
//   Welford          in0 = x (the samples: each tile's 32 rows, one statistic per tile column), in1 = stats
//   WelfordFinalize  in0 = in1 = stats
//   accepts  x and stats in Dest, contiguous, 32x32 tiles, Float32 with a 32-bit Dest (the state is stored and
//            reloaded every call: a 16-bit Dest would round it, which 1.0, keeping it in LRegs, does not); stats
//            one tile row of two tiles (mean, M2); compile-time sizes; finalize on one tensor
//   options  both stay in Dest as Float32; Sfpu; no fidelity phases; the result is stats
//   work     x's tile rows and columns (finalize: one)
//   plan     no unpack; MathPlan: the step, the Dest mode, accumulate, whether a table gives the reciprocals
// The reciprocal table is not an operand of the Resolver: the Compute API checks it (an L1 tensor of 32-bit words).
//
// Not ported: a 16-bit Dest, the pack thread, run-time sizes, windows of a wider Dest grid, 1.0's partial-tile
// (welford_update_rows), group (welford_*_group) and raw-finalize (welford_finalize_to_face) forms.

#include <cstdint>

#include "kernel_settings.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"
#include "resolver/vec_welford_call.h"

namespace llk
{

constexpr bool is_welford_step(const VecFunction f)
{
    return f == VecFunction::Welford || f == VecFunction::WelfordFinalize;
}

constexpr bool is_welford_stats(const Spec& s)
{
    return s.shape.sizes[TileY] == 1 && s.shape.sizes[TileX] == 2;
}

constexpr Accepts vec_welford_accepts(const Spec& in0, const Spec& in1, const vec_welford_call& c, const KernelSettings& k)
{
    Accepts a;
    a.storage   = is_dest(in0) && is_dest(in1);
    a.tiles     = has_default_tiles(in0.shape) && has_default_tiles(in1.shape);
    a.shapes    = is_welford_stats(in1) && (c.function != VecFunction::WelfordFinalize || same_except_owner(in0, in1));
    a.layout    = is_contiguous(in0) && is_contiguous(in1) && in0.layout == Layout::Tiled && in1.layout == Layout::Tiled;
    a.formats   = in0.format == DataFormat::Float32 && in1.format == DataFormat::Float32;
    a.modifiers = is_welford_step(c.function) && (c.function == VecFunction::Welford || c.mods.accumulate);
    a.dest_mode = k.dest_fp32;
    a.runtime   = !has_runtime_size(in0) && !has_runtime_size(in1);
    return a;
}

constexpr OpConfig vec_welford_options(const Spec& in0, const Spec& in1, const vec_welford_call&, const KernelSettings&)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::Dest, in0.format};
    c.in1           = OperandRep {Where::Dest, in1.format};
    c.math_fidelity = 0;
    c.result        = in1;
    return c;
}

constexpr Work vec_welford_work(const Spec& in0, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in0.shape.sizes[TileY];
    w.tile_cols  = in0.shape.sizes[TileX];
    w.k_tiles    = 1;
    w.face_r_dim = in0.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in0.shape);
    return w;
}

constexpr Plan vec_welford_plan(const Spec&, const Spec& in1, const vec_welford_call& c, const OpConfig&, const Work& w)
{
    Plan p {};
    p.work            = w;
    p.math.dest_fp32  = kernel_settings.dest_fp32;
    p.math.format     = in1.format;
    p.math.vec        = c.function;
    p.math.accumulate = c.mods.accumulate;
    p.math.vec_table  = c.table;
    return p;
}

inline constexpr OpApi<vec_welford_call> vec_welford_op {&vec_welford_accepts, &vec_welford_options, &vec_welford_work, &vec_welford_plan};

} // namespace llk
