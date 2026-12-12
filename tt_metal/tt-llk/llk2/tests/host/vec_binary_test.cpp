// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of vec_binary's Resolver rules (resolver/vec_binary.h) and its llk-lib parameters, at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/vec_binary_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/vec_binary.h"

namespace
{

using namespace llk;

constexpr const Spec& ring     = dst_spec<32, 256, kernel_dest_format>; // 8 tiles: two views of 4, or 3 + 1
constexpr const Spec& a4       = spec_object<narrowed(ring, TileX, 4)>;
constexpr const Spec& a3       = spec_object<narrowed(ring, TileX, 3)>;
constexpr const Spec& one_tile = tile_spec<ring>;
constexpr const Spec& grid2x2  = dst_spec<64, 64, kernel_dest_format>;
constexpr const Spec& col2     = dst_spec<64, 32, kernel_dest_format>;
constexpr const Spec &other    = dst_spec < 32, 128, kernel_settings.dest_fp32 ? DataFormat::Float16_b : DataFormat::Float32 > ;
constexpr const Spec& l1       = l1_spec<32, 128, DataFormat::Float16_b>;
constexpr const Spec& wide     = dst_spec<64, 128, kernel_dest_format>;
constexpr const Spec& window   = spec_object<narrowed(wide, TileX, 2)>; // 2x2 of a 2x4 Dest grid

constexpr vec_binary_call add {BinaryOp::Add, {}};
constexpr vec_binary_call sub_ne {BinaryOp::Sub, {Broadcast::None, Thread::Math, Rounding::NearestEven}};
constexpr vec_binary_call mul_pack {BinaryOp::Mul, {Broadcast::None, Thread::Pack, Rounding::Truncate}};
constexpr vec_binary_call max {BinaryOp::Max, {}};
constexpr vec_binary_call sub_col {BinaryOp::Sub, {Broadcast::Col, Thread::Math, Rounding::Truncate}};
constexpr vec_binary_call mul_col {BinaryOp::Mul, {Broadcast::Col, Thread::Math, Rounding::Truncate}};
constexpr vec_binary_call max_col {BinaryOp::Max, {Broadcast::Col, Thread::Math, Rounding::Truncate}};
constexpr vec_binary_call add_row {BinaryOp::Add, {Broadcast::Row, Thread::Math, Rounding::Truncate}};
constexpr vec_binary_call mul_ne {BinaryOp::Mul, {Broadcast::None, Thread::Math, Rounding::NearestEven}};
constexpr vec_binary_call add_unpack {BinaryOp::Add, {Broadcast::None, Thread::Unpack, Rounding::Truncate}};
constexpr vec_binary_call none {BinaryOp::None, {}};

// The four operations on views of one ring tensor, a grid, one tile; on the pack thread.
static_assert(accepted<vec_binary_op, a4, a4, add>);
static_assert(accepted<vec_binary_op, one_tile, one_tile, sub_ne>);
static_assert(accepted<vec_binary_op, grid2x2, grid2x2, mul_pack>);
static_assert(accepted<vec_binary_op, a4, a4, max>);

// The Plan: no unpack, the operation as data, no fidelity, the result is a.
static_assert(resolved<vec_binary_op, a4, a4, add>.plan.walk.steps == 0);
static_assert(resolved<vec_binary_op, a4, a4, add>.plan.in0.to == Where::None);
static_assert(resolved<vec_binary_op, a4, a4, add>.plan.math.binary == BinaryOp::Add);
static_assert(resolved<vec_binary_op, a4, a4, max>.plan.math.binary == BinaryOp::Max);
static_assert(resolved<vec_binary_op, a4, a4, add>.plan.math.broadcast == Broadcast::None);
static_assert(resolved<vec_binary_op, a4, a4, add>.config.math_fidelity == 0);
static_assert(resolved<vec_binary_op, a4, a4, add>.config.in1.where == Where::Dest);
static_assert(same(resolved<vec_binary_op, a4, a4, add>.config.result, a4));
static_assert(resolved<vec_binary_op, grid2x2, grid2x2, mul_pack>.work.tile_rows == 2);
static_assert(resolved<vec_binary_op, grid2x2, grid2x2, mul_pack>.work.tile_cols == 2);
static_assert(resolved<vec_binary_op, a4, a4, add>.plan.math.dest_fp32 == kernel_settings.dest_fp32);
// NearestEven narrows only into a 16-bit Dest.
static_assert(resolved<vec_binary_op, one_tile, one_tile, sub_ne>.plan.math.round_nearest_even == !kernel_settings.dest_fp32);
static_assert(!resolved<vec_binary_op, a4, a4, add>.plan.math.round_nearest_even);

// Column broadcast: b is [R, 1]; a 32-bit Dest only, as 1.0.
static_assert(accepted_parts<vec_binary_op, a3, one_tile, sub_col>.shapes);
static_assert(accepted_parts<vec_binary_op, grid2x2, col2, mul_col>.shapes);
static_assert(!accepted_parts<vec_binary_op, grid2x2, one_tile, mul_col>.shapes); // b needs one tile per tile row
static_assert(!accepted_parts<vec_binary_op, a3, a3, sub_col>.shapes);
static_assert(accepted_parts<vec_binary_op, a3, one_tile, sub_col>.formats == kernel_settings.dest_fp32);
static_assert(!kernel_settings.dest_fp32 || accepted<vec_binary_op, a3, one_tile, sub_col>);
static_assert(!kernel_settings.dest_fp32 || resolved<vec_binary_op, a3, one_tile, sub_col>.plan.math.broadcast == Broadcast::Col);

// Rejections name their part.
static_assert(!accepted_parts<vec_binary_op, a4, one_tile, add>.shapes);
static_assert(!accepted_parts<vec_binary_op, l1, l1, add>.storage);
static_assert(!accepted_parts<vec_binary_op, a4, l1, add>.storage);
static_assert(!accepted_parts<vec_binary_op, other, other, add>.dest_mode);
static_assert(!accepted_parts<vec_binary_op, a4, other, add>.formats);
static_assert(!accepted_parts<vec_binary_op, window, window, add>.layout);
static_assert(!accepted_parts<vec_binary_op, runtime_cols<a4>, runtime_cols<a4>, add>.runtime);
static_assert(!accepted_parts<vec_binary_op, a3, one_tile, max_col>.modifiers); // no max with a broadcast
static_assert(!accepted_parts<vec_binary_op, a4, a4, add_row>.modifiers);       // Row: no traced call
static_assert(!accepted_parts<vec_binary_op, a4, a4, mul_ne>.modifiers);        // mul rounds as 1.0 does
static_assert(!accepted_parts<vec_binary_op, a4, a4, add_unpack>.modifiers);    // the unpacker has no SFPU
static_assert(!accepted_parts<vec_binary_op, a4, a4, none>.modifiers);

} // namespace

int main()
{
    return 0;
}
