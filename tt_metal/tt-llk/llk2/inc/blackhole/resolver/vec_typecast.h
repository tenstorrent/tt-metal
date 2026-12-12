// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_typecast: a Dest tensor's datums converted to the format M.to, in place; the result is the tensor re-typed (same
// rows, same release; owned by Sfpu on the driving thread when the SFPU ran). in1 is in0 again, not read.
//   accepts  in0 in Dest, contiguous, 32x32 tiles, a 32-bit Dest; in0 a float (Float32, or Float16_b already
//            converted) and M.to Float16_b, Float32 or UInt8; driven from Math or Pack; a run-time size as in vec
//   options  in0 stays in Dest in its format; Sfpu; no fidelity phases; the result is in0 in M.to
//   work     vec's (in0's tile rows and columns)
//   plan     no unpack; MathPlan: the conversion (vec), All, the Dest mode, the result format. No conversion (vec =
//            None, nothing runs) when the 32-bit Dest words already hold the result: Float16_b -> Float32 (the
//            packer writes the word as it is, 1.0's typecast_tile<Float16_b, Float32> issues nothing) and a format
//            to itself (a bf16 copied into a 32-bit Dest is already Float32)
//
// The pairs are the traced ones (1.0 typecast_tile with fp32_dest_acc_en, weight conversion at model load):
//   Float32 -> Float16_b  TypecastFp16b: bf16 nearest even, stored as FP32 with the low half 0
//   Float16_b -> Float32  none
//   Float16_b -> UInt8    TypecastUInt8 (a bf16 copied into a 32-bit Dest is a Float32 there; Float32 -> UInt8 is
//                         the same code, 1.0's too): the integer part mod 256 as a 32-bit integer; pack then reads
//                         Dest as UInt8 (Read_32b, unsigned) as 1.0 does
// Not ported: the other 1.0 pairs (integers in, Bfp in or out, 16-bit Dest), regions other than All.

#include "kernel_settings.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"
#include "resolver/typecast_modifiers.h"
#include "resolver/vec.h"

namespace llk
{

constexpr bool typecast_from_ok(const DataFormat f)
{
    return f == DataFormat::Float32 || f == DataFormat::Float16_b;
}

constexpr bool typecast_to_ok(const DataFormat f)
{
    return f == DataFormat::Float32 || f == DataFormat::Float16_b || f == DataFormat::UInt8;
}

// The SFPU conversion from -> to in a 32-bit Dest; None when the words already hold the result.
constexpr VecFunction typecast_function(const DataFormat from, const DataFormat to)
{
    if (to == DataFormat::UInt8)
    {
        return VecFunction::TypecastUInt8;
    }
    if (from == DataFormat::Float32 && to == DataFormat::Float16_b)
    {
        return VecFunction::TypecastFp16b;
    }
    return VecFunction::None;
}

constexpr Accepts vec_typecast_accepts(const Spec& in0, const Spec&, const typecast_modifiers& m, const KernelSettings& k)
{
    Accepts a;
    a.storage   = is_dest(in0);
    a.tiles     = has_default_tiles(in0.shape);
    a.layout    = is_contiguous(in0) && in0.layout == Layout::Tiled;
    a.formats   = typecast_from_ok(in0.format) && typecast_to_ok(m.to);
    a.modifiers = vec_thread_ok(m.thread);
    a.dest_mode = k.dest_fp32;
    a.runtime   = !is_runtime_size(in0, TileX) || in0.shape.sizes[TileY] == 1;
    return a;
}

constexpr OpConfig vec_typecast_options(const Spec& in0, const Spec&, const typecast_modifiers& m, const KernelSettings&)
{
    OpConfig c {};
    c.in0           = OperandRep {Where::Dest, in0.format};
    c.in1           = OperandRep {};
    c.math_fidelity = 0;
    c.result        = with_format(in0, m.to);
    return c;
}

constexpr Plan vec_typecast_plan(const Spec& in0, const Spec&, const typecast_modifiers& m, const OpConfig&, const Work& w)
{
    Plan p {};
    p.work            = w;
    p.math.dest_fp32  = kernel_settings.dest_fp32;
    p.math.format     = m.to;
    p.math.vec        = typecast_function(in0.format, m.to);
    p.math.vec_form   = VecForm::Exact;
    p.math.vec_region = VecRegion::All;
    p.math.scale      = vec_fp32_one;
    return p;
}

inline constexpr OpApi<typecast_modifiers> vec_typecast_op {&vec_typecast_accepts, &vec_typecast_options, &vec_work, &vec_typecast_plan};

} // namespace llk
