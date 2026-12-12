// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of vec_ternary's Resolver rules (resolver/vec_ternary.h), at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/vec_ternary_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/vec_ternary.h"

#include "resolver/vec.h"

namespace
{

using namespace llk;

constexpr const Spec& ring     = dst_spec<32, 192, kernel_dest_format>; // 6 tiles: three views of 2, or of 1
constexpr const Spec& two      = spec_object<narrowed(ring, TileX, 2)>;
constexpr const Spec& one_tile = tile_spec<ring>;
constexpr const Spec& grid2x2  = dst_spec<64, 64, kernel_dest_format>;
constexpr const Spec &other    = dst_spec < 32, 64, kernel_settings.dest_fp32 ? DataFormat::Float16_b : DataFormat::Float32 > ;
constexpr const Spec& l1       = l1_spec<32, 64, DataFormat::Float16_b>;
constexpr const Spec& wide     = dst_spec<64, 128, kernel_dest_format>;
constexpr const Spec& window   = spec_object<narrowed(wide, TileX, 2)>; // 2x2 of a 2x4 Dest grid

constexpr vec_call addcmul {VecFunction::Addcmul, {}};
constexpr vec_call lerp {VecFunction::Lerp, {}};
constexpr vec_call lerp_pack {VecFunction::Lerp, vec_modifiers {VecForm::Exact, VecRegion::All, Thread::Pack}};
constexpr vec_call lerp_fast {VecFunction::Lerp, vec_modifiers {VecForm::Fast}};
constexpr vec_call addcmul_left {VecFunction::Addcmul, vec_modifiers {VecForm::Exact, VecRegion::LeftFaces}};
constexpr vec_call addcmul_unpack {VecFunction::Addcmul, vec_modifiers {VecForm::Exact, VecRegion::All, Thread::Unpack}};
constexpr vec_call addcmul_scaled {VecFunction::Addcmul, vec_modifiers {VecForm::Exact, VecRegion::All, Thread::Math, true, 0x40000000}};
constexpr vec_call square {VecFunction::Square, {}};

// Both functions on tile views, wider views, a grid; on the pack thread.
static_assert(accepted<vec_ternary_op, one_tile, one_tile, addcmul>);
static_assert(accepted<vec_ternary_op, two, two, lerp>);
static_assert(accepted<vec_ternary_op, grid2x2, grid2x2, lerp_pack>);

// The Plan: no unpack, the function as data, no fidelity, the result is in0.
static_assert(resolved<vec_ternary_op, two, two, addcmul>.plan.walk.steps == 0);
static_assert(resolved<vec_ternary_op, two, two, addcmul>.plan.in0.to == Where::None);
static_assert(resolved<vec_ternary_op, two, two, addcmul>.plan.math.vec == VecFunction::Addcmul);
static_assert(resolved<vec_ternary_op, two, two, lerp>.plan.math.vec == VecFunction::Lerp);
static_assert(resolved<vec_ternary_op, two, two, addcmul>.config.math_fidelity == 0);
static_assert(resolved<vec_ternary_op, two, two, addcmul>.config.in1.where == Where::Dest);
static_assert(same(resolved<vec_ternary_op, two, two, addcmul>.config.result, two));
static_assert(resolved<vec_ternary_op, two, two, addcmul>.work.tile_cols == 2);
static_assert(resolved<vec_ternary_op, grid2x2, grid2x2, lerp>.work.tile_rows == 2);
static_assert(resolved<vec_ternary_op, two, two, lerp>.plan.math.dest_fp32 == kernel_settings.dest_fp32);

// Rejections name their part.
static_assert(!accepted_parts<vec_ternary_op, two, one_tile, addcmul>.shapes);
static_assert(!accepted_parts<vec_ternary_op, l1, l1, addcmul>.storage);
static_assert(!accepted_parts<vec_ternary_op, two, l1, lerp>.storage);
static_assert(!accepted_parts<vec_ternary_op, other, other, addcmul>.dest_mode);
static_assert(!accepted_parts<vec_ternary_op, two, other, addcmul>.formats);
static_assert(!accepted_parts<vec_ternary_op, window, window, lerp>.layout);
static_assert(!accepted_parts<vec_ternary_op, runtime_cols<two>, runtime_cols<two>, lerp>.runtime);
static_assert(!accepted_parts<vec_ternary_op, two, two, lerp_fast>.modifiers);      // fast_interpolate: untraced
static_assert(!accepted_parts<vec_ternary_op, two, two, addcmul_left>.modifiers);   // whole tiles only
static_assert(!accepted_parts<vec_ternary_op, two, two, addcmul_unpack>.modifiers); // the unpacker has no SFPU
static_assert(!accepted_parts<vec_ternary_op, two, two, addcmul_scaled>.modifiers); // exp's scale
static_assert(!accepted_parts<vec_ternary_op, two, two, square>.modifiers);         // a one-operand function

// The one-operand vec family does not take them.
static_assert(!accepted_parts<vec_op, two, two, addcmul>.modifiers);
static_assert(!accepted_parts<vec_op, two, two, lerp>.modifiers);

} // namespace

int main()
{
    return 0;
}
