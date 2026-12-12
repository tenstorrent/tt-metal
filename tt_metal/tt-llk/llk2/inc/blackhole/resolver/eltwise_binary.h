// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// add, sub, mul: in0 op in1 -> Dest on the FPU. One family: the three OpApis differ only in the op and its fidelity.
//   accepts  in0 and in1 in L1, 32x32 tiles, each contiguous or a window of a wider tile grid; in1 shaped as its
//            broadcast needs (None [rt, ct], Row [1, ct], Col [rt, 1], Scalar [1, 1]); float formats the unpacker
//            writes to Src, both of one exponent width; .accumulate for mul only; a run-time size as in0's tile rows,
//            or as the tile columns of one tile row, in1 marking the same size unless its broadcast leaves it 1 there
//   options  in0 -> SrcA, in1 -> SrcB, each at src_register_format; add and sub one phase (LoFi), mul the kernel's
//            fidelity (ELWMUL multiplies a few mantissa bits per phase); result: in0's tile grid in Dest, in
//            dest_float_format(in0's format, the Dest mode)
//   work     in0's tile rows and tile columns; a run-time size of in0 is the count
//   plan     one step, tile_rows runs of tile_cols tiles, nothing held. (tile, run) steps: in0 (1, row step);
//            in1 None (1, row step), Row (1, 0), Col (0, row step), Scalar (0, 0). MathPlan: the op, the
//            broadcast, the phases, the Dest format.
//
// The walk is the one unpack.h runs for every op; math writes the tiles in the same order, row-major into acc.
// 1.0's SDPA blocked sub_tiles_bcast_cols_custom (one held SrcB over ct_dim tiles) is the same result as this walk
// with in1's tile unpacked again per tile; holding it is a later optimization of the walk, not a different op.
// Not ported: integer formats; .accumulate for add and sub; dest reuse (no traced kernel uses it).

#include <cstdint>

#include "kernel_settings.h"
#include "resolver/formats.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

// in1's tile grid for its broadcast: None in0's, Row one tile row, Col one tile column, Scalar one tile.
constexpr bool binary_in1_fits(const Spec& in0, const Spec& in1, const Broadcast b)
{
    const std::uint32_t rows0 = in0.shape.sizes[TileY];
    const std::uint32_t cols0 = in0.shape.sizes[TileX];
    const std::uint32_t rows1 = in1.shape.sizes[TileY];
    const std::uint32_t cols1 = in1.shape.sizes[TileX];
    switch (b)
    {
        case Broadcast::Row:
            return rows1 == 1 && cols1 == cols0;
        case Broadcast::Col:
            return rows1 == rows0 && cols1 == 1;
        case Broadcast::Scalar:
            return rows1 == 1 && cols1 == 1;
        default:
            return rows1 == rows0 && cols1 == cols0;
    }
}

// A float format the unpacker can write to Src.
constexpr bool binary_format(const DataFormat f, const KernelSettings& k)
{
    return !is_integer_format(f) && src_register_format(f, k.dest_fp32) != DataFormat::Invalid;
}

// in1 marks the run-time size in0 marks, unless its broadcast leaves in1 one tile long in that dim.
constexpr bool binary_runtime(const Spec& in0, const Spec& in1, const Broadcast b)
{
    if (!has_runtime_size(in0))
    {
        return !has_runtime_size(in1);
    }
    const bool rows = is_runtime_size(in0, TileY);
    if (!rows && !(is_runtime_size(in0, TileX) && in0.shape.sizes[TileY] == 1))
    {
        return false;
    }
    const bool in1_spans = rows ? (b == Broadcast::None || b == Broadcast::Col) : (b == Broadcast::None || b == Broadcast::Row);
    return in1_spans ? same_runtime_size(in0, in1) : !has_runtime_size(in1);
}

constexpr Accepts eltwise_binary_accepts(const Spec& in0, const Spec& in1, const eltwise_binary_modifiers& m, const KernelSettings& k, const BinaryOp op)
{
    Accepts a;
    a.storage   = is_l1(in0) && is_l1(in1);
    a.tiles     = has_default_tiles(in0.shape) && has_default_tiles(in1.shape);
    a.shapes    = binary_in1_fits(in0, in1, m.bcast);
    a.layout    = in0.layout == Layout::Tiled && in1.layout == Layout::Tiled && has_dense_tile_rows(in0) && has_dense_tile_rows(in1);
    a.formats   = binary_format(in0.format, k) && binary_format(in1.format, k) && has_8bit_exponent(in0.format) == has_8bit_exponent(in1.format);
    a.modifiers = !m.accumulate || op == BinaryOp::Mul;
    a.dest_mode = true;
    a.runtime   = binary_runtime(in0, in1, m.bcast);
    return a;
}

constexpr OpConfig eltwise_binary_options(const Spec& in0, const Spec& in1, const KernelSettings& k, const BinaryOp op)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::SrcA, src_register_format(in0.format, k.dest_fp32)};
    c.in1           = OperandRep {Where::SrcB, src_register_format(in1.format, k.dest_fp32)};
    c.math_fidelity = op == BinaryOp::Mul ? k.math_fidelity : 0;
    c.result        = laid_out(in0.shape.sizes, dest_float_format(in0.format, k.dest_fp32), Storage::Dest);
    return c;
}

constexpr Work eltwise_binary_work(const Spec& in0, const Spec&, const OpConfig&)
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

// One operand's stream: (per tile, per run) in tiles of that operand.
constexpr UnpackPlan binary_stream(const Spec& s, const OperandRep& rep, const Work& w, const std::uint32_t per_tile, const std::uint32_t per_run)
{
    UnpackPlan u {};
    u.to         = rep.where;
    u.reads      = s.format;
    u.writes     = rep.format;
    u.face_r_dim = w.face_r_dim;
    u.num_faces  = w.num_faces;
    u.tile_bytes = tile_bytes(s);
    u.layout     = s.layout;
    u.per_tile   = per_tile;
    u.per_run    = per_run;
    u.per_step   = 0;
    return u;
}

constexpr Plan eltwise_binary_plan(const Spec& in0, const Spec& in1, const eltwise_binary_modifiers& m, const OpConfig& c, const Work& w, const BinaryOp op)
{
    const bool in1_tiles = m.bcast == Broadcast::None || m.bcast == Broadcast::Row;
    const bool in1_runs  = m.bcast == Broadcast::None || m.bcast == Broadcast::Col;

    Plan p {};
    p.work               = w;
    p.in0                = binary_stream(in0, c.in0, w, 1, tile_row_step(in0));
    p.in1                = binary_stream(in1, c.in1, w, in1_tiles ? 1 : 0, in1_runs ? tile_row_step(in1) : 0);
    p.in1.broadcast      = m.bcast;
    p.walk.steps         = 1;
    p.walk.runs          = w.tile_rows;
    p.walk.tiles_per_run = w.tile_cols;
    p.walk.held          = Where::None;
    p.walk.steps_of      = WorkCount::Fixed;
    p.walk.runs_of       = WorkCount::Rows;
    p.walk.tiles_of      = WorkCount::Cols;
    p.math.math_fidelity = c.math_fidelity;
    p.math.dest_fp32     = kernel_settings.dest_fp32;
    p.math.format        = c.result.format;
    p.math.binary        = op;
    p.math.broadcast     = m.bcast;
    p.math.accumulate    = m.accumulate;
    return p;
}

// The three OpApis: plain functions (the OpApi holds function pointers), each naming its op.
constexpr Accepts add_accepts(const Spec& a, const Spec& b, const eltwise_binary_modifiers& m, const KernelSettings& k)
{
    return eltwise_binary_accepts(a, b, m, k, BinaryOp::Add);
}

constexpr Accepts sub_accepts(const Spec& a, const Spec& b, const eltwise_binary_modifiers& m, const KernelSettings& k)
{
    return eltwise_binary_accepts(a, b, m, k, BinaryOp::Sub);
}

constexpr Accepts mul_accepts(const Spec& a, const Spec& b, const eltwise_binary_modifiers& m, const KernelSettings& k)
{
    return eltwise_binary_accepts(a, b, m, k, BinaryOp::Mul);
}

constexpr OpConfig add_options(const Spec& a, const Spec& b, const eltwise_binary_modifiers&, const KernelSettings& k)
{
    return eltwise_binary_options(a, b, k, BinaryOp::Add);
}

constexpr OpConfig sub_options(const Spec& a, const Spec& b, const eltwise_binary_modifiers&, const KernelSettings& k)
{
    return eltwise_binary_options(a, b, k, BinaryOp::Sub);
}

constexpr OpConfig mul_options(const Spec& a, const Spec& b, const eltwise_binary_modifiers&, const KernelSettings& k)
{
    return eltwise_binary_options(a, b, k, BinaryOp::Mul);
}

constexpr Plan add_plan(const Spec& a, const Spec& b, const eltwise_binary_modifiers& m, const OpConfig& c, const Work& w)
{
    return eltwise_binary_plan(a, b, m, c, w, BinaryOp::Add);
}

constexpr Plan sub_plan(const Spec& a, const Spec& b, const eltwise_binary_modifiers& m, const OpConfig& c, const Work& w)
{
    return eltwise_binary_plan(a, b, m, c, w, BinaryOp::Sub);
}

constexpr Plan mul_plan(const Spec& a, const Spec& b, const eltwise_binary_modifiers& m, const OpConfig& c, const Work& w)
{
    return eltwise_binary_plan(a, b, m, c, w, BinaryOp::Mul);
}

inline constexpr OpApi<eltwise_binary_modifiers> add_op {&add_accepts, &add_options, &eltwise_binary_work, &add_plan};
inline constexpr OpApi<eltwise_binary_modifiers> sub_op {&sub_accepts, &sub_options, &eltwise_binary_work, &sub_plan};
inline constexpr OpApi<eltwise_binary_modifiers> mul_op {&mul_accepts, &mul_options, &eltwise_binary_work, &mul_plan};

} // namespace llk
