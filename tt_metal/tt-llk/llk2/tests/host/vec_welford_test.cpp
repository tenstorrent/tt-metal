// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of vec_welford's Resolver rules (resolver/vec_welford.h), all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/vec_welford_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/vec_welford.h"

namespace
{

using namespace llk;

[[maybe_unused]] constexpr const Spec& x1     = dst_spec<32, 32, DataFormat::Float32>;
[[maybe_unused]] constexpr const Spec& x2     = dst_spec<32, 64, DataFormat::Float32>;
[[maybe_unused]] constexpr const Spec& stats  = dst_spec<32, 64, DataFormat::Float32>;
[[maybe_unused]] constexpr const Spec& acc    = dst_spec<32, 128, DataFormat::Float32>;
[[maybe_unused]] constexpr const Spec& tile0  = tile_spec<acc>;
[[maybe_unused]] constexpr const Spec& view2  = narrow_spec<acc, TileX, 2>; // tiles 1..2 of acc: a stats view
[[maybe_unused]] constexpr const Spec& bf16   = dst_spec<32, 32, DataFormat::Float16_b>;
[[maybe_unused]] constexpr const Spec& three  = dst_spec<32, 96, DataFormat::Float32>;
[[maybe_unused]] constexpr const Spec& l1     = l1_spec<32, 32, DataFormat::Float32>;
[[maybe_unused]] constexpr const Spec& wide   = dst_spec<64, 128, DataFormat::Float32>;
[[maybe_unused]] constexpr const Spec& window = spec_object<narrowed(wide, TileX, 2)>; // 2x2 of a 2x4 grid: not contiguous

[[maybe_unused]] constexpr vec_welford_call update {VecFunction::Welford, {}, true};
[[maybe_unused]] constexpr vec_welford_call first {VecFunction::Welford, {false}, false};
[[maybe_unused]] constexpr vec_welford_call finalize {VecFunction::WelfordFinalize, {}, true};
[[maybe_unused]] constexpr vec_welford_call finalize_clear {VecFunction::WelfordFinalize, {false}, true};
[[maybe_unused]] constexpr vec_welford_call square {VecFunction::Square, {}, false};

#if LLK2_DEST_FP32
// One tile, two tiles, a tile view of a ring tensor; finalize on stats alone.
static_assert(accepted<vec_welford_op, x1, stats, update>);
static_assert(accepted<vec_welford_op, x2, stats, first>);
static_assert(accepted<vec_welford_op, tile0, view2, update>);
static_assert(accepted<vec_welford_op, stats, stats, finalize>);
static_assert(accepted<vec_welford_op, view2, view2, finalize>);

// The Plan: no unpack, the step, accumulate and the table as data; the result is stats.
static_assert(resolved<vec_welford_op, x2, stats, update>.plan.walk.steps == 0);
static_assert(resolved<vec_welford_op, x2, stats, update>.plan.in0.to == Where::None);
static_assert(resolved<vec_welford_op, x2, stats, update>.plan.math.vec == VecFunction::Welford);
static_assert(resolved<vec_welford_op, x2, stats, update>.plan.math.accumulate);
static_assert(resolved<vec_welford_op, x2, stats, update>.plan.math.vec_table);
static_assert(!resolved<vec_welford_op, x2, stats, first>.plan.math.accumulate);
static_assert(!resolved<vec_welford_op, x2, stats, first>.plan.math.vec_table);
static_assert(resolved<vec_welford_op, x2, stats, update>.work.tile_cols == 2);
static_assert(resolved<vec_welford_op, x2, stats, update>.work.tile_rows == 1);
static_assert(resolved<vec_welford_op, stats, stats, finalize>.plan.math.vec == VecFunction::WelfordFinalize);
static_assert(same(resolved<vec_welford_op, x1, stats, update>.config.result, stats));
static_assert(resolved<vec_welford_op, x1, stats, update>.config.math_fidelity == 0);

// Rejections name their part.
static_assert(!accepted_parts<vec_welford_op, l1, stats, update>.storage);
static_assert(!accepted_parts<vec_welford_op, bf16, stats, update>.formats);
static_assert(!accepted_parts<vec_welford_op, x1, three, update>.shapes);     // stats is two tiles
static_assert(!accepted_parts<vec_welford_op, x1, stats, finalize>.shapes);   // finalize takes stats alone
static_assert(!accepted_parts<vec_welford_op, window, stats, update>.layout); // a window of a wider grid
static_assert(!accepted_parts<vec_welford_op, stats, stats, finalize_clear>.modifiers);
static_assert(!accepted_parts<vec_welford_op, x1, stats, square>.modifiers);
static_assert(!accepted_parts<vec_welford_op, runtime_cols<x2>, stats, update>.runtime);
#else
// A 16-bit Dest would round the state stored between calls: rejected.
static_assert(!accepted_parts<vec_welford_op, x1, stats, update>.dest_mode);
#endif

} // namespace

int main()
{
    return 0;
}
