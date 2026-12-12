// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_binary: a = a OP b on the SFPU, a and b Dest tensors, OP one of Add, Sub, Mul, Max; the result is a, in place.
// One OpApi for the four calls; Mods is a vec_binary_call {op, vec_binary_modifiers}. The Resolver's two slots are
// used as written: in0 = a, in1 = b.
//   accepts  a and b in Dest, contiguous, 32x32 tiles, in the kernel's Dest format (Float16_b, or Float32 with a
//            32-bit Dest), the same format; b has a's tile grid, or with .bcast = Col one tile column per tile row
//            of a (Add, Sub, Mul, with a 32-bit Dest, as 1.0's sfpu_*_bcast_col); driven from Math or Pack;
//            .round = NearestEven for Add and Sub only; compile-time sizes
//   options  both stay in Dest in their format; Sfpu; no fidelity phases; the result is a itself
//   work     a's tile rows and columns
//   plan     no unpack (the walk is empty); MathPlan: the operation (binary), the broadcast, the rounding, the Dest
//            mode and format
//
// Where a and b sit in Dest is the caller's: two tile views of one ring tensor (tile(d, i), cols<N>(d, c)) keep
// both in one ring section; two ring tensors take two sections (the whole default ring) until both are released.
//
// Not ported: run-time sizes; Row and Scalar broadcasts (no traced call); partial regions (every traced call is
// 1.0's VectorMode::RC); integer and FP16 Dest tensors; Min, Div and the other 1.0 binary SFPU ops.

#include <cstdint>

#include "kernel_settings.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"
#include "resolver/vec_binary_call.h"

namespace llk
{

namespace vec_binary_detail
{

constexpr bool op_ok(const BinaryOp op)
{
    return op == BinaryOp::Add || op == BinaryOp::Sub || op == BinaryOp::Mul || op == BinaryOp::Max;
}

constexpr bool bcast_ok(const vec_binary_call& c)
{
    return c.mods.bcast == Broadcast::None || (c.mods.bcast == Broadcast::Col && c.op != BinaryOp::Max);
}

constexpr bool round_ok(const vec_binary_call& c)
{
    return c.mods.round == Rounding::Truncate || c.op == BinaryOp::Add || c.op == BinaryOp::Sub;
}

constexpr bool shapes_ok(const Spec& a, const Spec& b, const Broadcast bcast)
{
    const std::uint32_t b_cols = bcast == Broadcast::Col ? 1 : a.shape.sizes[TileX];
    return b.shape.sizes[TileY] == a.shape.sizes[TileY] && b.shape.sizes[TileX] == b_cols;
}

} // namespace vec_binary_detail

constexpr Accepts vec_binary_accepts(const Spec& in0, const Spec& in1, const vec_binary_call& c, const KernelSettings& k)
{
    using namespace vec_binary_detail;
    const bool float_dest = in0.format == DataFormat::Float16_b || in0.format == DataFormat::Float32;
    Accepts a;
    a.storage   = is_dest(in0) && is_dest(in1);
    a.tiles     = has_default_tiles(in0.shape) && has_default_tiles(in1.shape);
    a.shapes    = shapes_ok(in0, in1, c.mods.bcast);
    a.layout    = is_contiguous(in0) && is_contiguous(in1) && in0.layout == Layout::Tiled && in1.layout == Layout::Tiled;
    a.formats   = float_dest && in1.format == in0.format && (c.mods.bcast != Broadcast::Col || in0.format == DataFormat::Float32);
    a.modifiers = op_ok(c.op) && bcast_ok(c) && round_ok(c) && (c.mods.thread == Thread::Math || c.mods.thread == Thread::Pack);
    a.dest_mode = in0.format == dest_format_for(k);
    a.runtime   = !has_runtime_size(in0) && !has_runtime_size(in1);
    return a;
}

constexpr OpConfig vec_binary_options(const Spec& in0, const Spec& in1, const vec_binary_call&, const KernelSettings&)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::Dest, in0.format};
    c.in1           = OperandRep {Where::Dest, in1.format};
    c.math_fidelity = 0; // no multiply phases
    c.result        = in0;
    return c;
}

constexpr Work vec_binary_work(const Spec& in0, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in0.shape.sizes[TileY];
    w.tile_cols  = in0.shape.sizes[TileX];
    w.k_tiles    = 1;
    w.face_r_dim = in0.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in0.shape);
    return w;
}

constexpr Plan vec_binary_plan(const Spec& in0, const Spec&, const vec_binary_call& c, const OpConfig&, const Work& w)
{
    Plan p {};
    p.work                    = w;
    p.math.dest_fp32          = kernel_settings.dest_fp32;
    p.math.format             = in0.format;
    p.math.binary             = c.op;
    p.math.broadcast          = c.mods.bcast;
    p.math.round_nearest_even = c.mods.round == Rounding::NearestEven && !kernel_settings.dest_fp32;
    return p;
}

inline constexpr OpApi<vec_binary_call> vec_binary_op {&vec_binary_accepts, &vec_binary_options, &vec_binary_work, &vec_binary_plan};

} // namespace llk
