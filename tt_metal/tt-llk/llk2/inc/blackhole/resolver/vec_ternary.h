// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_ternary: a = f(a, b, c) on the SFPU, a, b and c Dest tensors of one shape, f one of Addcmul (a + v * b * c) or
// Lerp (a + c * (b - a)); the result is a, in place. One OpApi for both; Mods is a vec_call {function,
// vec_modifiers}, as the vec family's.
//
// Three operands, two slots. The Resolver judges one pair (in0, in1): the Compute API asks it twice, (a, b) and
// (a, c), and accepts the call when both pairs are accepted; the Plan comes from (a, b). Both pairs carry the same
// rules (the second operand has the first's shape and format), so the three agree.
//   accepts  in0 and in1 in Dest, contiguous, 32x32 tiles, the same tile grid, the kernel's Dest format (Float16_b,
//            or Float32 with a 32-bit Dest), one format; Addcmul or Lerp in the Exact form on the All region, driven
//            from Math or Pack (exp's clamp and scale left at their defaults); compile-time sizes
//   options  both stay in Dest in their format; Sfpu; no fidelity phases; the result is in0 itself
//   work     in0's tile rows and columns
//   plan     no unpack (the walk is empty); MathPlan: the function (vec), the Dest mode and format
//
// Where a, b and c sit in Dest is the caller's: tile views of one ring tensor (tile(d, i), cols<N>(d, c)) keep all
// three in one ring section; three ring tensors would need three sections, more than the default ring has.
//
// Not ported: run-time sizes; 1.0's lerp fast_interpolate (Lerp's Fast form: untraced); partial regions (1.0's
// addcmul_tile with a VectorMode: untraced; every traced call walks the whole tile); a result tile other than a
// (1.0's odst: every traced call writes idst0); integer, FP16 and Bfp8_b-specific Dest forms.

#include <cstdint>

#include "kernel_settings.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"
#include "resolver/vec_function.h"

namespace llk
{

namespace vec_ternary_detail
{

constexpr bool function_ok(const VecFunction f)
{
    return f == VecFunction::Addcmul || f == VecFunction::Lerp;
}

constexpr bool modifiers_ok(const vec_call& c)
{
    const vec_modifiers& m = c.mods;
    return function_ok(c.function) && m.form == VecForm::Exact && m.region == VecRegion::All && (m.thread == Thread::Math || m.thread == Thread::Pack) &&
           m.clamp_input && m.input_scale == vec_fp32_one;
}

} // namespace vec_ternary_detail

constexpr Accepts vec_ternary_accepts(const Spec& in0, const Spec& in1, const vec_call& c, const KernelSettings& k)
{
    const bool float_dest = in0.format == DataFormat::Float16_b || in0.format == DataFormat::Float32;
    Accepts a;
    a.storage   = is_dest(in0) && is_dest(in1);
    a.tiles     = has_default_tiles(in0.shape) && has_default_tiles(in1.shape);
    a.shapes    = in1.shape.sizes[TileY] == in0.shape.sizes[TileY] && in1.shape.sizes[TileX] == in0.shape.sizes[TileX];
    a.layout    = is_contiguous(in0) && is_contiguous(in1) && in0.layout == Layout::Tiled && in1.layout == Layout::Tiled;
    a.formats   = float_dest && in1.format == in0.format;
    a.modifiers = vec_ternary_detail::modifiers_ok(c);
    a.dest_mode = in0.format == dest_format_for(k);
    a.runtime   = !has_runtime_size(in0) && !has_runtime_size(in1);
    return a;
}

constexpr OpConfig vec_ternary_options(const Spec& in0, const Spec& in1, const vec_call&, const KernelSettings&)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::Dest, in0.format};
    c.in1           = OperandRep {Where::Dest, in1.format};
    c.math_fidelity = 0; // no multiply phases
    c.result        = in0;
    return c;
}

constexpr Work vec_ternary_work(const Spec& in0, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in0.shape.sizes[TileY];
    w.tile_cols  = in0.shape.sizes[TileX];
    w.k_tiles    = 1;
    w.face_r_dim = in0.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in0.shape);
    return w;
}

constexpr Plan vec_ternary_plan(const Spec& in0, const Spec&, const vec_call& c, const OpConfig&, const Work& w)
{
    Plan p {};
    p.work           = w;
    p.math.dest_fp32 = kernel_settings.dest_fp32;
    p.math.format    = in0.format;
    p.math.vec       = c.function;
    return p;
}

inline constexpr OpApi<vec_call> vec_ternary_op {&vec_ternary_accepts, &vec_ternary_options, &vec_ternary_work, &vec_ternary_plan};

} // namespace llk
