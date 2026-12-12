// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of vec_reduce's Resolver rules (resolver/vec.h: ReduceMax, ReduceSum), all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/vec_reduce_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/vec.h"

namespace
{

using namespace llk;

constexpr const Spec& one   = dst_spec<32, 32, kernel_dest_format>;  // one tile
constexpr const Spec& col   = dst_spec<128, 32, kernel_dest_format>; // [4, 1] tiles
constexpr const Spec& row   = dst_spec<32, 64, kernel_dest_format>;  // [1, 2] tiles: a row of tiles
constexpr const Spec& ring  = dst_spec<32, 128, kernel_dest_format>;
constexpr const Spec& tile1 = spec_object<narrowed(ring, TileX, 1)>; // tile 0 of a ring tensor
constexpr const Spec &other = dst_spec < 32, 32, kernel_settings.dest_fp32 ? DataFormat::Float16_b : DataFormat::Float32 > ;
constexpr const Spec& l1    = l1_spec<32, 32, DataFormat::Float32>;

constexpr vec_call vmax {VecFunction::ReduceMax, {}};
constexpr vec_call vsum {VecFunction::ReduceSum, {}};
constexpr vec_call max_left {VecFunction::ReduceMax, {VecForm::Exact, VecRegion::LeftFaces, Thread::Math}};
constexpr vec_call sum_fast {VecFunction::ReduceSum, {VecForm::Fast, VecRegion::All, Thread::Math}};
constexpr vec_call max_scaled {VecFunction::ReduceMax, {VecForm::Exact, VecRegion::All, Thread::Math, true, 0x3DB504F3}};

// One tile, a column of tiles, one tile of a ring tensor; both kinds.
static_assert(accepted<vec_op, one, one, vmax>);
static_assert(accepted<vec_op, one, one, vsum>);
static_assert(accepted<vec_op, col, col, vmax>);
static_assert(accepted<vec_op, tile1, tile1, vsum>);
static_assert(accepted<vec_op, runtime_rows<col>, runtime_rows<col>, vmax>);

// The Plan: no unpack, the function as data, the result is the operand; work = tile rows.
static_assert(resolved<vec_op, col, col, vmax>.plan.walk.steps == 0);
static_assert(resolved<vec_op, col, col, vmax>.plan.math.vec == VecFunction::ReduceMax);
static_assert(resolved<vec_op, col, col, vsum>.plan.math.vec == VecFunction::ReduceSum);
static_assert(resolved<vec_op, col, col, vsum>.plan.math.dest_fp32 == kernel_settings.dest_fp32);
static_assert(resolved<vec_op, col, col, vsum>.work.tile_rows == 4);
static_assert(resolved<vec_op, col, col, vsum>.work.tile_cols == 1);
static_assert(resolved<vec_op, runtime_rows<col>, runtime_rows<col>, vmax>.work.rows_from == CountSource::In0TileY);
static_assert(same(resolved<vec_op, one, one, vmax>.config.result, one));

// Refusals name their part: a row of tiles (1.0's cross-tile combine, not ported), a region or form it has not,
// exp's scale, L1, the other Dest format.
static_assert(!accepted_parts<vec_op, row, row, vmax>.shapes);
static_assert(!accepted_parts<vec_op, ring, ring, vsum>.shapes);
static_assert(accepted_parts<vec_op, row, row, vmax>.modifiers);
static_assert(!accepted_parts<vec_op, one, one, max_left>.modifiers);
static_assert(!accepted_parts<vec_op, one, one, sum_fast>.modifiers);
static_assert(!accepted_parts<vec_op, one, one, max_scaled>.modifiers);
static_assert(!accepted_parts<vec_op, l1, l1, vmax>.storage);
static_assert(!accepted_parts<vec_op, other, other, vmax>.dest_mode);

// The other functions keep their shapes: a row of tiles is fine for them.
static_assert(accepted<vec_op, row, row, vec_call {VecFunction::Square, {}}>);

} // namespace
