// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec: an SFPU function on every tile of a Dest tensor, in place. The vec_ calls are one family with one OpApi;
// Mods is a vec_call {function, vec_modifiers}, so the function reaches the Plan as data. in1 is in0 again, not read.
//   accepts  in0 in Dest, contiguous, 32x32 tiles, in the kernel's Dest format (Float16_b, or Float32 with a 32-bit
//            Dest); a known function, in a form and on a region it has (vec_traits, vec_combination_ok: exp's clamp
//            and scale), driven from Math or Pack; a run-time size as tile rows, or as the tile columns of one
//            tile row; vec_reduce: one tile column (vec_shape_ok)
//   options  in0 stays in Dest in its format; Sfpu; no fidelity phases; the result is in0 itself
//   work     in0's tile rows and columns; a run-time size of in0 is the count
//   plan     no unpack (the walk is empty); MathPlan: the function, form, region, exp's input scale, the Dest mode
//            and format
//
// Each function's row of vec_traits says which forms and regions it has; llk-lib's vec/<function>.h has its code.
//
// Not ported: a window of a wider Dest grid; integer and FP16 Dest tensors; partial faces.

#include <cstdint>

#include "kernel_settings.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"
#include "resolver/vec_function.h"

namespace llk
{

// Bit sets of forms and regions, one bit per enumerator (vec_bit).
constexpr std::uint8_t vec_bit(const VecForm f)
{
    return static_cast<std::uint8_t>(1u << static_cast<std::uint8_t>(f));
}

constexpr std::uint8_t vec_bit(const VecRegion r)
{
    return static_cast<std::uint8_t>(1u << static_cast<std::uint8_t>(r));
}

struct VecTraits
{
    bool known           = false;
    std::uint8_t forms   = 0; // vec_bit(VecForm) set
    std::uint8_t regions = 0; // vec_bit(VecRegion) set
};

inline constexpr std::uint8_t all_and_left_faces = vec_bit(VecRegion::All) | vec_bit(VecRegion::LeftFaces);

// What each function has on Blackhole. A new function adds its row here.
constexpr VecTraits vec_traits(const VecFunction f)
{
    switch (f)
    {
        case VecFunction::Square:
        case VecFunction::Fill:
        case VecFunction::Hardtanh:
        case VecFunction::AddScalar:
        case VecFunction::MulScalar:
            return VecTraits {true, vec_bit(VecForm::Exact), all_and_left_faces};
        case VecFunction::Sin: // 1.0's APPROX does not change sin and cos: one form
        case VecFunction::Cos:
            return VecTraits {true, vec_bit(VecForm::Exact), all_and_left_faces};
        case VecFunction::Exp:
            return VecTraits {
                true,
                static_cast<std::uint8_t>(vec_bit(VecForm::Exact) | vec_bit(VecForm::Fast) | vec_bit(VecForm::Polynomial)),
                static_cast<std::uint8_t>(all_and_left_faces | vec_bit(VecRegion::LeftFacesEvenColumns))};
        case VecFunction::Rsqrt: // Fast: 1.0's APPROX (math_approx_mode) rsqrt
            return VecTraits {true, static_cast<std::uint8_t>(vec_bit(VecForm::Exact) | vec_bit(VecForm::Fast)), all_and_left_faces};
        case VecFunction::GeluTanh: // Exact; Fast, Polynomial (spec experiment, 32-bit Dest)
            return VecTraits {
                true, static_cast<std::uint8_t>(vec_bit(VecForm::Exact) | vec_bit(VecForm::Fast) | vec_bit(VecForm::Polynomial)), all_and_left_faces};
        case VecFunction::Reciprocal: // Exact: 1.0's recip_tile (All, LeftFaces), first-column helper (EvenColumns)
            return VecTraits {
                true,
                static_cast<std::uint8_t>(vec_bit(VecForm::Exact) | vec_bit(VecForm::Fast)),
                static_cast<std::uint8_t>(all_and_left_faces | vec_bit(VecRegion::LeftFacesEvenColumns))};
        case VecFunction::Silu: // Exact only: 1.0's silu has one algorithm per Dest mode (APPROX does not change it)
            return VecTraits {true, vec_bit(VecForm::Exact), all_and_left_faces};
        case VecFunction::ReduceMax: // vec_reduce: a whole tile (its rows into column 0)
        case VecFunction::ReduceSum:
            return VecTraits {true, vec_bit(VecForm::Exact), vec_bit(VecRegion::All)};
        default:
            return VecTraits {};
    }
}

// vec_reduce takes one tile column ([R, 1]): each tile's rows reduce into its column 0. Not ported: 1.0's cross-tile
// combine of a row of tiles (sfpu_reduce's ct_dim > 1).
constexpr bool vec_shape_ok(const Spec& in0, const VecFunction f)
{
    return (f != VecFunction::ReduceMax && f != VecFunction::ReduceSum) || in0.shape.sizes[TileX] == 1;
}

constexpr bool vec_thread_ok(const Thread t)
{
    return t == Thread::Math || t == Thread::Pack;
}

// The rows of vec_traits are per form and per region; a few functions have only some of their pairs, and only exp
// takes the clamp and the scale.
//   exp Exact       All, LeftFaces; clamp_input (1.0 exp_tile<false>; both Dest modes)
//   exp Fast        All, without clamp_input, 16-bit Dest (1.0 exp_tile<true, false, InputClamping::None, 32> on the
//                   whole tile, its scale in exp_tile_init). Not ported: with clamp, on a region, 32-bit Dest
//   exp Polynomial  LeftFacesEvenColumns, clamp_input (SDPA's exp_tile_first_column<false, scale>)
constexpr bool vec_combination_ok(const vec_call& c, const KernelSettings& k)
{
    const vec_modifiers& m = c.mods;
    if (c.function != VecFunction::Exp)
    {
        return m.clamp_input && m.input_scale == vec_fp32_one;
    }
    switch (m.form)
    {
        case VecForm::Exact:
            return m.clamp_input && (m.region == VecRegion::All || m.region == VecRegion::LeftFaces);
        case VecForm::Fast:
            return !m.clamp_input && m.region == VecRegion::All && !k.dest_fp32;
        case VecForm::Polynomial:
            return m.clamp_input && m.region == VecRegion::LeftFacesEvenColumns;
    }
    return false;
}

constexpr Accepts vec_accepts(const Spec& in0, const Spec&, const vec_call& c, const KernelSettings& k)
{
    const VecTraits t = vec_traits(c.function);
    Accepts a;
    a.storage   = is_dest(in0);
    a.tiles     = has_default_tiles(in0.shape);
    a.shapes    = vec_shape_ok(in0, c.function);
    a.layout    = is_contiguous(in0) && in0.layout == Layout::Tiled;
    a.formats   = in0.format == DataFormat::Float16_b || in0.format == DataFormat::Float32;
    a.modifiers = t.known && (t.forms & vec_bit(c.mods.form)) != 0 && (t.regions & vec_bit(c.mods.region)) != 0 && vec_thread_ok(c.mods.thread) &&
                  vec_combination_ok(c, k);
    a.dest_mode = in0.format == dest_format_for(k);
    a.runtime   = !is_runtime_size(in0, TileX) || in0.shape.sizes[TileY] == 1;
    return a;
}

constexpr OpConfig vec_options(const Spec& in0, const Spec&, const vec_call&, const KernelSettings&)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::Dest, in0.format};
    c.in1           = OperandRep {};
    c.math_fidelity = 0; // no multiply phases
    c.result        = in0;
    return c;
}

constexpr Work vec_work(const Spec& in0, const Spec&, const OpConfig&)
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

constexpr Plan vec_plan(const Spec& in0, const Spec&, const vec_call& c, const OpConfig&, const Work& w)
{
    Plan p {};
    p.work            = w;
    p.math.dest_fp32  = kernel_settings.dest_fp32;
    p.math.format     = in0.format;
    p.math.vec        = c.function;
    p.math.vec_form   = c.mods.form;
    p.math.vec_region = c.mods.region;
    p.math.scale      = c.mods.input_scale;
    return p;
}

inline constexpr OpApi<vec_call> vec_op {&vec_accepts, &vec_options, &vec_work, &vec_plan};

} // namespace llk
