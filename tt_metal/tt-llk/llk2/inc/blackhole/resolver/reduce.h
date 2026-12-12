// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// reduce: each row of in [R, N] reduced to one value (max or sum, times the scaler) in column 0 of [R, 1] Dest
// tiles.
//   accepts  in and a one-tile scaler in L1, 32x32 tiles of an 8-bit-exponent float format, in contiguous or a
//            window of a wider tile grid, the scaler contiguous; a run-time size only as N (in's tile columns), at
//            most 16 tiles per row
//   options  Max: in -> SrcA (faces transposed on the way in), scaler -> SrcB, one phase (LoFi).
//            Sum: in -> SrcB, scaler -> SrcA (faces transposed), the kernel's fidelity: an MVMUL product with the
//            scaler, in both Dest modes, as 1.0 does on Blackhole (the spec plans a 16-bit-Dest sum as a pool).
//            The result [R, 1] in the kernel's Dest format.
//   work     rows = R, k = N (run time when in's tile columns are), cols = 1
//   plan     steps 1, runs = rows, tiles/run = k, the scaler held (SrcB for max, SrcA for sum);
//            in (tile 1, run row step, step 0), scaler (0, 0, 0)
//
// Max (1.0's reduce_block_max_row): GMPOOL pools each transposed face pair into Dest row 0 (faces 0, 1) and row 32
// (faces 2, 3), as a max with what Dest holds; then one transpose per output tile moves both rows into column 0.
// Sum (1.0's reduce_tile REDUCE_ROW SUM): per 8-row half of each data face, MVMUL by the scaler's transposed face,
// faces 0 and 2 by the scaler's face 0, faces 1 and 3 by its face 1, accumulating in Dest.
//
// The seed (reduce(in, scaler, seed, acc), SDPA's running max): seed [R, 1] in L1 is copied into acc with each face
// transposed inside itself and no face swap (1.0's sdpa_reduce_copy_tile_to_dst_init_short), so its column 0 lands
// in Dest rows 0 and 32, where the max pools into. reduce_seed_resolved is copy's resolution with that stream.
//
// Not ported: column and scalar reduce; 5-bit-exponent formats; other tile sizes; more than 16 tiles per row;
// SDPA's respect_trigger split (a pack -> unpack semaphore hand-off, spec-feedback "No pack -> unpack hand-off").

#include <cstdint>

#include "kernel_settings.h"
#include "resolver/copy.h"
#include "resolver/formats.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

// The unpack walk holds the scaler and streams a row's tiles past it, one MOP run (Template 0 mask) per row.
inline constexpr std::uint32_t reduce_max_row_tiles = 16;

constexpr bool reduce_format(const DataFormat f)
{
    return has_8bit_exponent(f) && !is_integer_format(f);
}

constexpr Accepts reduce_accepts(const Spec& in, const Spec& scaler, const reduce_modifiers&, const KernelSettings&)
{
    Accepts a;
    a.storage   = is_l1(in) && is_l1(scaler);
    a.tiles     = has_default_tiles(in.shape) && has_default_tiles(scaler.shape);
    a.shapes    = scaler.shape.sizes[TileY] == 1 && scaler.shape.sizes[TileX] == 1 && in.shape.sizes[TileX] <= reduce_max_row_tiles;
    a.layout    = in.layout == Layout::Tiled && scaler.layout == Layout::Tiled && has_dense_tile_rows(in) && is_contiguous(scaler);
    a.formats   = reduce_format(in.format) && reduce_format(scaler.format);
    a.modifiers = true;
    a.dest_mode = true;
    a.runtime   = !has_runtime_size(scaler) && (!has_runtime_size(in) || is_runtime_size(in, TileX));
    return a;
}

constexpr OpConfig reduce_options(const Spec& in, const Spec& scaler, const reduce_modifiers& m, const KernelSettings& k)
{
    const bool max = m.kind == ReduceKind::Max;
    OpConfig c {};
    c.in0           = OperandRep {max ? Where::SrcA : Where::SrcB, src_register_format(in.format, k.dest_fp32)};
    c.in1           = OperandRep {max ? Where::SrcB : Where::SrcA, src_register_format(scaler.format, k.dest_fp32)};
    c.math_fidelity = max ? 0 : k.math_fidelity; // a max has no multiply phases
    Extents sizes   = in.shape.sizes;
    sizes[TileX]    = 1;
    c.result        = laid_out(sizes, dest_format_for(k), Storage::Dest);
    return c;
}

constexpr Work reduce_work(const Spec& in, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in.shape.sizes[TileY];
    w.tile_cols  = 1;
    w.k_tiles    = in.shape.sizes[TileX];
    w.face_r_dim = in.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in.shape);
    w.k_from     = count_source(in, TileX, true);
    return w;
}

constexpr UnpackPlan reduce_stream(const Spec& s, const OperandRep& rep, const Work& w)
{
    UnpackPlan u {};
    u.to              = rep.where;
    u.reads           = s.format;
    u.writes          = rep.format;
    u.face_r_dim      = w.face_r_dim;
    u.num_faces       = w.num_faces;
    u.tile_bytes      = tile_bytes(s);
    u.transpose_faces = rep.where == Where::SrcA; // the operand math reads transposed: in for a max, the scaler for a sum
    return u;
}

constexpr Plan reduce_plan(const Spec& in, const Spec& scaler, const reduce_modifiers& m, const OpConfig& c, const Work& w)
{
    Plan p {};
    p.work               = w;
    p.in0                = reduce_stream(in, c.in0, w);
    p.in1                = reduce_stream(scaler, c.in1, w);
    p.in0.per_tile       = 1;
    p.in0.per_run        = tile_row_step(in);
    p.walk.steps         = 1;
    p.walk.runs          = w.tile_rows;
    p.walk.runs_of       = WorkCount::Rows;
    p.walk.tiles_per_run = w.k_tiles;
    p.walk.tiles_of      = WorkCount::K;
    p.walk.held          = c.in1.where;
    p.math.math_fidelity = c.math_fidelity;
    p.math.dest_fp32     = kernel_settings.dest_fp32;
    p.math.format        = c.result.format;
    p.math.reduce        = m.kind == ReduceKind::Max ? ReduceOp::Max : ReduceOp::Sum;
    p.math.by_product    = m.kind == ReduceKind::Sum;
    p.math.accumulate    = true;
    return p;
}

inline constexpr OpApi<reduce_modifiers> reduce_op {&reduce_accepts, &reduce_options, &reduce_work, &reduce_plan};

// The seed of a running max: copy's plan for seed -> acc through SrcA (never straight to Dest), each face
// transposed inside itself, faces in order.
constexpr bool reduce_seed_accepts(const Spec& seed, const Spec& result)
{
    return is_l1(seed) && has_default_tiles(seed.shape) && is_contiguous(seed) && seed.layout == Layout::Tiled && reduce_format(seed.format) &&
           !has_runtime_size(seed) && seed.shape.sizes[TileY] == result.shape.sizes[TileY] && seed.shape.sizes[TileX] == 1;
}

constexpr Resolved reduce_seed_resolved(const Spec& seed, const Spec& acc)
{
    copy_modifiers via_src {};
    via_src.straight           = false;
    Resolved r                 = resolve(copy_op, seed, acc, via_src, kernel_settings);
    r.plan.in0.transpose_faces = true;
    r.plan.in0.swap_faces      = false;
    return r;
}

template <const Spec& Seed, const Spec& Acc>
inline constexpr Resolved reduce_seed_resolution = reduce_seed_resolved(Seed, Acc);

} // namespace llk
