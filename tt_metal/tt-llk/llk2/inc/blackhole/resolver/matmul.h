// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// matmul: y = acc + in0 * in1 over every K step. in0 [M, K] and in1 [K, N] in L1, the result [M, N] in Dest.
//   accepts  both in L1, 32x32 tiles, in0's tile columns are in1's tile rows, each contiguous or a window of a
//            wider tile grid, formats the unpacker can write to Src (both float or both integer; integers need a
//            32-bit Dest), .accumulate, and a run-time size only as K (both marked) or as N when in0 is one row
//   options  in0 -> SrcB, in1 -> SrcA (as 1.0 and tt-llk); the kernel's fidelity; [M, N] in the kernel's Dest format
//   work     rows = in0's tile rows (1.0's rt_dim), cols = in1's tile columns (ct_dim), k = in0's tile columns
//   plan     the reuse walk below, and the MathPlan (fidelity, Dest mode, transpose)
//
// The walk. A K step multiplies in0's tile column k by in1's tile row k. The operand on the shorter side is held
// in its Src bank and the longer side streams past it, so the longer output dimension gets the reuse; on a tie
// in0 is held (1.0's reuse_a = ct_dim >= rt_dim):
//   cols >= rows: steps = k, runs = rows, tiles/run = cols, held SrcB (in0)
//                 in0 -> SrcB (tile 0, run row step, step 1)   in1 -> SrcA (tile 1, run 0, step row step)
//   cols <  rows: steps = k, runs = cols, tiles/run = rows, held SrcA (in1)
//                 in0 -> SrcB (tile row step, run 0, step 1)   in1 -> SrcA (tile 0, run 1, step row step)
// "row step" is the operand's tile-row step: its width when contiguous, its parent's for a window. Output tile
// (r, c) is Dest tile r * cols + c in either walk, and every output tile adds its K products in k order, as 1.0's
// matmul_block called once per K step does: the two are bit-exact.
// transpose_in1 uses each in1 tile transposed (Q K^T); the walk does not change.
//
// Not ported: .accumulate = false; tiles other than 32x32; a run-time M, or a run-time N with more than one in0 row.

#include "kernel_settings.h"
#include "resolver/formats.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

// in0 is held (the reuse operand) when the output is at least as wide as it is tall.
constexpr bool matmul_holds_in0(const Work& w)
{
    return w.tile_cols >= w.tile_rows;
}

constexpr bool matmul_formats(const Spec& in0, const Spec& in1, const KernelSettings& k)
{
    const DataFormat a = src_register_format(in0.format, k.dest_fp32);
    const DataFormat b = src_register_format(in1.format, k.dest_fp32);
    return a != DataFormat::Invalid && b != DataFormat::Invalid && is_integer_format(in0.format) == is_integer_format(in1.format);
}

constexpr bool matmul_runtime(const Spec& in0, const Spec& in1)
{
    const bool none      = !has_runtime_size(in0) && !has_runtime_size(in1);
    const bool k_runtime = is_runtime_size(in0, TileX) && is_runtime_size(in1, TileY);
    const bool n_runtime = !has_runtime_size(in0) && is_runtime_size(in1, TileX) && in0.shape.sizes[TileY] == 1;
    return none || k_runtime || n_runtime;
}

constexpr Accepts matmul_accepts(const Spec& in0, const Spec& in1, const matmul_modifiers& m, const KernelSettings& k)
{
    Accepts a;
    a.storage   = is_l1(in0) && is_l1(in1);
    a.tiles     = has_default_tiles(in0.shape) && has_default_tiles(in1.shape);
    a.shapes    = in0.shape.sizes[TileX] == in1.shape.sizes[TileY];
    a.layout    = in0.layout == Layout::Tiled && in1.layout == Layout::Tiled && has_dense_tile_rows(in0) && has_dense_tile_rows(in1);
    a.formats   = matmul_formats(in0, in1, k);
    a.modifiers = m.accumulate;
    a.dest_mode = !is_integer_format(in0.format) || k.dest_fp32;
    a.runtime   = matmul_runtime(in0, in1);
    return a;
}

constexpr OpConfig matmul_options(const Spec& in0, const Spec& in1, const matmul_modifiers& m, const KernelSettings& k)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::SrcB, src_register_format(in0.format, k.dest_fp32)};
    c.in1           = OperandRep {Where::SrcA, src_register_format(in1.format, k.dest_fp32)};
    c.math_fidelity = m.low_fidelity ? 0 : k.math_fidelity;
    Extents sizes   = in0.shape.sizes;
    sizes[TileX]    = in1.shape.sizes[TileX];
    c.result        = laid_out(sizes, dest_format_for(k), Storage::Dest);
    return c;
}

constexpr Work matmul_work(const Spec& in0, const Spec& in1, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in0.shape.sizes[TileY];
    w.tile_cols  = in1.shape.sizes[TileX];
    w.k_tiles    = in0.shape.sizes[TileX];
    w.face_r_dim = in0.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in0.shape);
    w.rows_from  = CountSource::Fixed;
    w.cols_from  = count_source(in1, TileX, false);
    w.k_from     = count_source(in0, TileX, true);
    return w;
}

constexpr UnpackPlan matmul_stream(const Spec& s, const OperandRep& rep, const Work& w)
{
    UnpackPlan u {};
    u.to         = rep.where;
    u.reads      = s.format;
    u.writes     = rep.format;
    u.face_r_dim = w.face_r_dim;
    u.num_faces  = w.num_faces;
    u.tile_bytes = tile_bytes(s);
    return u;
}

constexpr Plan matmul_plan(const Spec& in0, const Spec& in1, const matmul_modifiers& m, const OpConfig& c, const Work& w)
{
    Plan p {};
    p.work                = w;
    p.in0                 = matmul_stream(in0, c.in0, w);
    p.in1                 = matmul_stream(in1, c.in1, w);
    p.in1.transpose_faces = m.transpose_in1;
    p.walk.steps          = w.k_tiles;
    p.walk.steps_of       = WorkCount::K;
    if (matmul_holds_in0(w))
    {
        p.walk.held          = Where::SrcB;
        p.walk.runs          = w.tile_rows;
        p.walk.runs_of       = WorkCount::Rows;
        p.walk.tiles_per_run = w.tile_cols;
        p.walk.tiles_of      = WorkCount::Cols;
        p.in0.per_tile       = 0;
        p.in0.per_run        = tile_row_step(in0);
        p.in0.per_step       = 1;
        p.in1.per_tile       = 1;
        p.in1.per_run        = 0;
        p.in1.per_step       = tile_row_step(in1);
    }
    else
    {
        p.walk.held          = Where::SrcA;
        p.walk.runs          = w.tile_cols;
        p.walk.runs_of       = WorkCount::Cols;
        p.walk.tiles_per_run = w.tile_rows;
        p.walk.tiles_of      = WorkCount::Rows;
        p.in0.per_tile       = tile_row_step(in0);
        p.in0.per_run        = 0;
        p.in0.per_step       = 1;
        p.in1.per_tile       = 0;
        p.in1.per_run        = 1;
        p.in1.per_step       = tile_row_step(in1);
    }
    p.math.math_fidelity   = c.math_fidelity;
    p.math.dest_fp32       = kernel_settings.dest_fp32;
    p.math.format          = c.result.format;
    p.math.transpose_faces = m.transpose_in1;
    p.math.accumulate      = true;
    return p;
}

inline constexpr OpApi<matmul_modifiers> matmul_op {&matmul_accepts, &matmul_options, &matmul_work, &matmul_plan};

} // namespace llk
