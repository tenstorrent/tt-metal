// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of vec's Resolver rules (resolver/vec.h) and its per-thread parameters, all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/vec_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/vec.h"

#include <cstdint>

namespace
{

using namespace llk;

constexpr const Spec& acc      = dst_spec<32, 128, kernel_dest_format>;
constexpr const Spec& acc2x2   = dst_spec<64, 64, kernel_dest_format>;
constexpr const Spec& one_tile = tile_spec<acc>;
constexpr const Spec &other    = dst_spec < 32, 128, kernel_settings.dest_fp32 ? DataFormat::Float16_b : DataFormat::Float32 > ;
constexpr const Spec& l1       = l1_spec<32, 128, DataFormat::Float16_b>;
constexpr const Spec& wide     = dst_spec<64, 128, kernel_dest_format>;
constexpr const Spec& window   = spec_object<narrowed(wide, TileX, 2)>; // 2x2 of a 2x4 Dest grid
constexpr const Spec& u16      = dst_spec<32, 128, DataFormat::UInt16>;

constexpr vec_call square {VecFunction::Square, {}};
constexpr vec_call mul_left {VecFunction::MulScalar, {VecForm::Exact, VecRegion::LeftFaces, Thread::Math}};
constexpr vec_call fill_pack {VecFunction::Fill, {VecForm::Exact, VecRegion::All, Thread::Pack}};
constexpr vec_call hardtanh {VecFunction::Hardtanh, {}};
constexpr vec_call add {VecFunction::AddScalar, {}};
constexpr vec_call square_fast {VecFunction::Square, {VecForm::Fast, VecRegion::All, Thread::Math}};
constexpr vec_call square_even {VecFunction::Square, {VecForm::Exact, VecRegion::LeftFacesEvenColumns, Thread::Math}};
constexpr vec_call square_unpack {VecFunction::Square, {VecForm::Exact, VecRegion::All, Thread::Unpack}};
constexpr vec_call none {VecFunction::None, {}};
constexpr vec_call gelu_tanh {VecFunction::GeluTanh, {}};
constexpr vec_call gelu_tanh_left_pack {VecFunction::GeluTanh, {VecForm::Exact, VecRegion::LeftFaces, Thread::Pack}};
constexpr vec_call gelu_tanh_fast {VecFunction::GeluTanh, {VecForm::Fast, VecRegion::All, Thread::Math}};
constexpr vec_call gelu_tanh_even {VecFunction::GeluTanh, {VecForm::Exact, VecRegion::LeftFacesEvenColumns, Thread::Math}};

// exp: 1.0's forms (the scale 1/sqrt(128), SDPA's).
constexpr std::uint32_t sdpa_scale = 0x3DB504F3;
constexpr vec_call exp_exact {VecFunction::Exp, {}};
constexpr vec_call exp_scaled {VecFunction::Exp, {VecForm::Exact, VecRegion::All, Thread::Math, true, sdpa_scale}};
constexpr vec_call exp_left {VecFunction::Exp, {VecForm::Exact, VecRegion::LeftFaces, Thread::Math}};
constexpr vec_call exp_fast {VecFunction::Exp, {VecForm::Fast, VecRegion::All, Thread::Pack, false, sdpa_scale}};
constexpr vec_call exp_poly {VecFunction::Exp, {VecForm::Polynomial, VecRegion::LeftFacesEvenColumns, Thread::Pack, true, sdpa_scale}};
constexpr vec_call exp_fast_clamped {VecFunction::Exp, {VecForm::Fast, VecRegion::All, Thread::Pack, true, sdpa_scale}};
constexpr vec_call exp_fast_left {VecFunction::Exp, {VecForm::Fast, VecRegion::LeftFaces, Thread::Pack, false, sdpa_scale}};
constexpr vec_call exp_poly_all {VecFunction::Exp, {VecForm::Polynomial, VecRegion::All, Thread::Math}};
constexpr vec_call exp_exact_even {VecFunction::Exp, {VecForm::Exact, VecRegion::LeftFacesEvenColumns, Thread::Math}};
constexpr vec_call exp_exact_unclamped {VecFunction::Exp, {VecForm::Exact, VecRegion::All, Thread::Math, false}};
constexpr vec_call square_scaled {VecFunction::Square, {VecForm::Exact, VecRegion::All, Thread::Math, true, sdpa_scale}};
constexpr vec_call square_unclamped {VecFunction::Square, {VecForm::Exact, VecRegion::All, Thread::Math, false}};

// Every function of the item, on a block, a 2x2 grid and one tile.
static_assert(accepted<vec_op, acc, acc, square>);
static_assert(accepted<vec_op, acc2x2, acc2x2, mul_left>);
static_assert(accepted<vec_op, one_tile, one_tile, fill_pack>);
static_assert(accepted<vec_op, acc, acc, hardtanh>);
static_assert(accepted<vec_op, acc, acc, add>);

// The Plan: no unpack, the function as data, no fidelity, the result is the operand.
static_assert(resolved<vec_op, acc, acc, square>.plan.walk.steps == 0);
static_assert(resolved<vec_op, acc, acc, square>.plan.in0.to == Where::None);
static_assert(resolved<vec_op, acc, acc, square>.plan.math.vec == VecFunction::Square);
static_assert(resolved<vec_op, acc2x2, acc2x2, mul_left>.plan.math.vec_region == VecRegion::LeftFaces);
static_assert(resolved<vec_op, acc2x2, acc2x2, mul_left>.work.tile_rows == 2);
static_assert(resolved<vec_op, acc2x2, acc2x2, mul_left>.work.tile_cols == 2);
static_assert(resolved<vec_op, acc, acc, square>.config.math_fidelity == 0);
static_assert(same(resolved<vec_op, acc, acc, square>.config.result, acc));
static_assert(resolved<vec_op, acc, acc, square>.plan.math.dest_fp32 == kernel_settings.dest_fp32);

// Run-time sizes: tile rows, or the columns of one tile row.
static_assert(accepted<vec_op, runtime_rows<acc2x2>, runtime_rows<acc2x2>, square>);
static_assert(resolved<vec_op, runtime_rows<acc2x2>, runtime_rows<acc2x2>, square>.work.rows_from == CountSource::In0TileY);
static_assert(accepted<vec_op, runtime_cols<acc>, runtime_cols<acc>, square>);
static_assert(resolved<vec_op, runtime_cols<acc>, runtime_cols<acc>, square>.work.cols_from == CountSource::In0TileX);
static_assert(!accepted_parts<vec_op, runtime_cols<acc2x2>, runtime_cols<acc2x2>, square>.runtime);

// vec_gelu_tanh: Exact on All and LeftFaces, either thread, either Dest mode; 1.0's fast form is not ported.
static_assert(accepted<vec_op, acc, acc, gelu_tanh>);
static_assert(accepted<vec_op, one_tile, one_tile, gelu_tanh_left_pack>);
static_assert(resolved<vec_op, acc, acc, gelu_tanh>.plan.math.vec == VecFunction::GeluTanh);
static_assert(resolved<vec_op, acc, acc, gelu_tanh>.plan.math.vec_form == VecForm::Exact);
static_assert(!accepted_parts<vec_op, acc, acc, gelu_tanh_fast>.modifiers);
static_assert(!accepted_parts<vec_op, acc, acc, gelu_tanh_even>.modifiers);
static_assert(!accepted_parts<vec_op, other, other, gelu_tanh>.dest_mode);

// Rejections name their part.
static_assert(!accepted_parts<vec_op, l1, l1, square>.storage);
static_assert(!accepted_parts<vec_op, other, other, square>.dest_mode);
static_assert(!accepted_parts<vec_op, u16, u16, square>.formats);
static_assert(!accepted_parts<vec_op, window, window, square>.layout);
static_assert(!accepted_parts<vec_op, acc, acc, square_fast>.modifiers);   // no Fast form
static_assert(!accepted_parts<vec_op, acc, acc, square_even>.modifiers);   // not on the even columns
static_assert(!accepted_parts<vec_op, acc, acc, square_unpack>.modifiers); // the unpacker has no SFPU
static_assert(!accepted_parts<vec_op, acc, acc, none>.modifiers);

// exp: Exact (All, LeftFaces, either Dest mode), Fast (All, 16-bit Dest, no clamp), Polynomial (the even columns).
static_assert(accepted<vec_op, acc, acc, exp_exact>);
static_assert(accepted<vec_op, acc, acc, exp_scaled>);
static_assert(accepted<vec_op, acc2x2, acc2x2, exp_left>);
static_assert(accepted<vec_op, one_tile, one_tile, exp_poly>);
static_assert(accepted_parts<vec_op, acc, acc, exp_fast>.modifiers == !kernel_settings.dest_fp32);
static_assert(resolved<vec_op, acc, acc, exp_scaled>.plan.math.scale == sdpa_scale);
static_assert(resolved<vec_op, acc, acc, exp_exact>.plan.math.scale == vec_fp32_one);
static_assert(resolved<vec_op, one_tile, one_tile, exp_poly>.plan.math.vec_form == VecForm::Polynomial);
static_assert(resolved<vec_op, one_tile, one_tile, exp_poly>.plan.math.vec_region == VecRegion::LeftFacesEvenColumns);
static_assert(!accepted_parts<vec_op, acc, acc, exp_fast_clamped>.modifiers);    // not ported: the clamped fast exp
static_assert(!accepted_parts<vec_op, acc, acc, exp_fast_left>.modifiers);       // not ported: the fast exp on a region
static_assert(!accepted_parts<vec_op, acc, acc, exp_poly_all>.modifiers);        // Polynomial: the even columns only
static_assert(!accepted_parts<vec_op, acc, acc, exp_exact_even>.modifiers);      // not ported: Exact on the even columns
static_assert(!accepted_parts<vec_op, acc, acc, exp_exact_unclamped>.modifiers); // Exact is right for every input
static_assert(!accepted_parts<vec_op, acc, acc, square_scaled>.modifiers);       // a scale only for exp
static_assert(!accepted_parts<vec_op, acc, acc, square_unclamped>.modifiers);

// rsqrt: Exact and Fast (1.0's APPROX), All and LeftFaces, math or pack; the form reaches the Plan.
constexpr vec_call rsqrt {VecFunction::Rsqrt, {}};
constexpr vec_call rsqrt_fast {VecFunction::Rsqrt, {VecForm::Fast, VecRegion::All, Thread::Math}};
constexpr vec_call rsqrt_left_pack {VecFunction::Rsqrt, {VecForm::Exact, VecRegion::LeftFaces, Thread::Pack}};
constexpr vec_call rsqrt_poly {VecFunction::Rsqrt, {VecForm::Polynomial, VecRegion::All, Thread::Math}};
constexpr vec_call rsqrt_even {VecFunction::Rsqrt, {VecForm::Exact, VecRegion::LeftFacesEvenColumns, Thread::Math}};
static_assert(accepted<vec_op, acc, acc, rsqrt>);
static_assert(accepted<vec_op, one_tile, one_tile, rsqrt_fast>);
static_assert(accepted<vec_op, acc2x2, acc2x2, rsqrt_left_pack>);
static_assert(resolved<vec_op, acc, acc, rsqrt>.plan.math.vec == VecFunction::Rsqrt);
static_assert(resolved<vec_op, acc, acc, rsqrt>.plan.math.vec_form == VecForm::Exact);
static_assert(resolved<vec_op, one_tile, one_tile, rsqrt_fast>.plan.math.vec_form == VecForm::Fast);
static_assert(!accepted_parts<vec_op, acc, acc, rsqrt_poly>.modifiers);
static_assert(!accepted_parts<vec_op, acc, acc, rsqrt_even>.modifiers);
static_assert(!accepted_parts<vec_op, other, other, rsqrt>.dest_mode);
// vec_recip (llk2::vec_recip): Exact and Fast, on All, LeftFaces and LeftFacesEvenColumns, Math or Pack.
constexpr vec_call recip {VecFunction::Reciprocal, {}};
constexpr vec_call recip_left {VecFunction::Reciprocal, {VecForm::Exact, VecRegion::LeftFaces, Thread::Math}};
constexpr vec_call recip_even {VecFunction::Reciprocal, {VecForm::Exact, VecRegion::LeftFacesEvenColumns, Thread::Math}};
constexpr vec_call recip_fast {VecFunction::Reciprocal, {VecForm::Fast, VecRegion::All, Thread::Pack}};
constexpr vec_call recip_poly {VecFunction::Reciprocal, {VecForm::Polynomial, VecRegion::All, Thread::Math}};
static_assert(accepted<vec_op, acc, acc, recip>);
static_assert(accepted<vec_op, acc2x2, acc2x2, recip_left>);
static_assert(accepted<vec_op, one_tile, one_tile, recip_even>);
static_assert(accepted<vec_op, acc, acc, recip_fast>);
static_assert(!accepted_parts<vec_op, acc, acc, recip_poly>.modifiers); // no Polynomial form
static_assert(!accepted_parts<vec_op, other, other, recip>.dest_mode);
static_assert(resolved<vec_op, acc, acc, recip>.plan.math.vec == VecFunction::Reciprocal);
static_assert(resolved<vec_op, one_tile, one_tile, recip_even>.plan.math.vec_region == VecRegion::LeftFacesEvenColumns);
static_assert(resolved<vec_op, acc, acc, recip_fast>.plan.math.vec_form == VecForm::Fast);

// vec_silu (llk2::vec_silu): Exact on All and LeftFaces, Math or Pack; no Fast (1.0's APPROX does not change silu),
// no first-column region.
constexpr vec_call silu {VecFunction::Silu, {}};
constexpr vec_call silu_left_pack {VecFunction::Silu, {VecForm::Exact, VecRegion::LeftFaces, Thread::Pack}};
constexpr vec_call silu_fast {VecFunction::Silu, {VecForm::Fast, VecRegion::All, Thread::Math}};
constexpr vec_call silu_even {VecFunction::Silu, {VecForm::Exact, VecRegion::LeftFacesEvenColumns, Thread::Math}};
static_assert(accepted<vec_op, acc, acc, silu>);
static_assert(accepted<vec_op, acc2x2, acc2x2, silu_left_pack>);
static_assert(!accepted_parts<vec_op, acc, acc, silu_fast>.modifiers);
static_assert(!accepted_parts<vec_op, acc, acc, silu_even>.modifiers);
static_assert(!accepted_parts<vec_op, other, other, silu>.dest_mode);
static_assert(resolved<vec_op, acc, acc, silu>.plan.math.vec == VecFunction::Silu);

// sin, cos: Exact on All and LeftFaces, either thread; no other form, no even columns, no scale.
constexpr vec_call sin_all {VecFunction::Sin, {}};
constexpr vec_call cos_left_pack {VecFunction::Cos, {VecForm::Exact, VecRegion::LeftFaces, Thread::Pack}};
constexpr vec_call sin_fast {VecFunction::Sin, {VecForm::Fast, VecRegion::All, Thread::Math}};
constexpr vec_call cos_even {VecFunction::Cos, {VecForm::Exact, VecRegion::LeftFacesEvenColumns, Thread::Math}};
constexpr vec_call cos_scaled {VecFunction::Cos, {VecForm::Exact, VecRegion::All, Thread::Math, true, sdpa_scale}};
static_assert(accepted<vec_op, acc, acc, sin_all>);
static_assert(accepted<vec_op, acc2x2, acc2x2, cos_left_pack>);
static_assert(resolved<vec_op, acc, acc, sin_all>.plan.math.vec == VecFunction::Sin);
static_assert(resolved<vec_op, acc2x2, acc2x2, cos_left_pack>.plan.math.vec == VecFunction::Cos);
static_assert(resolved<vec_op, acc2x2, acc2x2, cos_left_pack>.plan.math.vec_region == VecRegion::LeftFaces);
static_assert(!accepted_parts<vec_op, acc, acc, sin_fast>.modifiers);   // one form: 1.0's APPROX changes nothing
static_assert(!accepted_parts<vec_op, acc, acc, cos_even>.modifiers);   // not on the even columns
static_assert(!accepted_parts<vec_op, acc, acc, cos_scaled>.modifiers); // a scale only for exp

} // namespace

int main()
{
    return 0;
}
