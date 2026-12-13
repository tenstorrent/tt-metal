// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The OpApi of the SFPU functions with more than one Dest operand (ext.vec_binary_family: vec_add, vec_sub, vec_mul,
// vec_max, vec_copy, vec_silu_glu) on Blackhole. Two Dest operands a and b (for vec_copy b is a again and is not
// read); the result goes to a third Dest tensor out, which the Compute API checks against the result spec (as
// eltwise_binary checks acc). out may be a, b, or another tensor. Nothing is unpacked: the Plan's unpack streams are
// None and its walk is empty; MathPlan.vec_region is the region, the function is the call's (llk_lib/vec_binary.h
// takes it from the vec_binary_call, as the Plan has no field for a two-operand function).
//
//   accepts   a and b in Dest, in FP32 with a 32-bit Dest (mul: also BF16 with a 16-bit Dest), in 32x32 tiles, with equal tile grids (Copy: b is a); the
//             Exact form, region All or TopFaces (1.0's VectorMode::R), no input scale,
//             input clamping on (the default); driven from math or pack
//   options   the SFPU reads and writes Dest in FP32; the result has a's spec
//   work      a's tile grid and the tile geometry
//   plan      the region and the Dest mode
//
// Not ported (refused at compile time): a 16-bit Dest for every function but mul (1.0's bf16 rounding arm of silu_glu
// and the DstRoundingMode of add / sub; mul's bf16 arm is ported for binary_ng's eltwise_binary_sfpu_scalar in
// bert_tiny, llk-regen unit u05-sfpu-scalar);
// LeftFaces / LeftFacesEvenColumns (1.0's VectorMode::C is not used with these functions); the Fast and Polynomial
// forms (these functions have one form); integer max / min, min. Note: 1.0's copy_dest_values takes no VectorMode (it
// always copies the whole tile); vec_copy's TopFaces copies rows 0..15 only.

#pragma once

#include <cstdint>

#include "resolver/resolver.h"
#include "resolver/vec_binary_function.h"

namespace llk
{

/// Whether function f runs on the region.
constexpr bool vec_binary_has_region(VecBinaryFunction f, VecRegion region)
{
    if (region == VecRegion::All)
    {
        return f != VecBinaryFunction::None;
    }
    // TopFaces: the same per-face body on faces 0 and 1 (1.0's VectorMode::R, which _llk_math_eltwise_binary_sfpu_params_
    // applies to every binary function).
    return region == VecRegion::TopFaces && f != VecBinaryFunction::None;
}

/// accepts: see the file comment.
constexpr Accepts vec_binary_accepts(const Spec& a, const Spec& b, const vec_binary_call& call, const KernelSettings& settings)
{
    const vec_modifiers& mods = call.mods;
    const bool storage        = a.storage == Storage::Dest && b.storage == Storage::Dest;
    const bool tiles          = has_default_tiles(a.shape) && has_default_tiles(b.shape);
    const bool shapes         = equal(a.shape.sizes, b.shape.sizes) && same_runtime_size(a, b);
    // FP32 with a 32-bit Dest; mul also BF16 with a 16-bit Dest (1.0's bf16 RNE and zero fix-up: llk_lib/vec/binary_arith.h).
    const bool fp32_dest   = settings.dest_fp32 && a.format == DataFormat::Float32 && b.format == DataFormat::Float32;
    const bool bf16_dest   = !settings.dest_fp32 && call.function == VecBinaryFunction::Mul && a.format == DataFormat::Float16_b &&
                           b.format == DataFormat::Float16_b;
    const bool formats     = fp32_dest || bf16_dest;
    const bool modifiers      = call.function != VecBinaryFunction::None && mods.form == VecForm::Exact && vec_binary_has_region(call.function, mods.region) &&
                           mods.clamp_input && mods.input_scale == vec_fp32_one && (mods.thread == Thread::Math || mods.thread == Thread::Pack);
    // A run-time size (resolver/work_counts.h): tile rows, or the tile columns of one tile row (the tiles follow each other).
    const bool runtime = !is_runtime_size(a, TileX) || a.shape.sizes[TileY] == 1;
    return {.storage = storage, .tiles = tiles, .shapes = shapes, .formats = formats, .modifiers = modifiers, .runtime = runtime};
}

/// options: the SFPU reads and writes Dest in FP32; the result has a's spec.
constexpr OpConfig vec_binary_options(const Spec& a, const Spec& b, const vec_binary_call&, const KernelSettings&)
{
    return {
        .in0           = {.where = Where::Dest, .format = a.format},
        .in1           = {.where = Where::Dest, .format = b.format},
        .math_fidelity = math_fidelity_lofi, // no fidelity phases
        .result        = a,
    };
}

/// work: a's tile grid and the tile geometry; no K.
constexpr Work vec_binary_work(const Spec& a, const Spec&, const OpConfig&)
{
    return in0_tile_grid_work(a);
}

/// plan: nothing unpacked; the region and the Dest mode on the SFPU.
constexpr Plan vec_binary_plan(const Spec&, const Spec&, const vec_binary_call& call, const OpConfig& config, const Work& work)
{
    const MathPlan math {
        .math_fidelity   = config.math_fidelity,
        .dest_fp32       = is_32bit_format(config.result.format),
        .format          = config.in0.format,
        .transpose_faces = false,
        .vec_region      = call.mods.region,
    };
    return {.in0 = {}, .in1 = {}, .walk = {}, .math = math, .pack = {}, .work = work};
}

inline constexpr OpApi<vec_binary_call> vec_binary_op {&vec_binary_accepts, &vec_binary_options, &vec_binary_work, &vec_binary_plan};

} // namespace llk
