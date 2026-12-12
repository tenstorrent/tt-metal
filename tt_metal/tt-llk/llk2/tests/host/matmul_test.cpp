// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of matmul's Resolver rules, all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/matmul_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks.

#include "resolver/matmul.h"

namespace
{

using namespace llk;

constexpr matmul_modifiers plain {};
constexpr matmul_modifiers transposed {.transpose_in1 = true};
constexpr matmul_modifiers overwrite {.accumulate = false};

// minimal_matmul's blocks: in0 [M_block, K_block] = [2, 8] tiles, in1 [K_block, N_block] = [8, 4] tiles.
constexpr const Spec& in0_block = l1_spec<64, 256, DataFormat::Float16_b>;
constexpr const Spec& in1_block = l1_spec<256, 128, DataFormat::Float16_b>;
// A subblock: in0's 2 rows (contiguous), in1's 2 columns (a window: tile rows 4 tiles apart).
constexpr const Spec& in1_sub  = narrow_spec<in1_block, Cols, 2>;
constexpr const Spec& fp32_in0 = l1_spec<64, 256, DataFormat::Float32>;
constexpr const Spec& bfp8_in1 = l1_spec<256, 128, DataFormat::Bfp8_b>;
constexpr const Spec& int8_in1 = l1_spec<256, 128, DataFormat::Int8>;
constexpr const Spec& tall_in0 = l1_spec<128, 32, DataFormat::Float16_b>; // [4, 1]
constexpr const Spec& one_col  = l1_spec<32, 32, DataFormat::Float16_b>;  // [1, 1]

// Accepts: the traced forms, and each rejection names its part.
static_assert(accepted<matmul_op, in0_block, in1_block, plain>);
static_assert(accepted<matmul_op, in0_block, in1_sub, transposed>);
static_assert(accepted<matmul_op, fp32_in0, in1_block, plain>);
static_assert(accepted<matmul_op, in0_block, bfp8_in1, plain>);
static_assert(!accepted_parts<matmul_op, in0_block, in1_block, overwrite>.modifiers);
static_assert(!accepted_parts<matmul_op, in0_block, l1_spec<128, 128, DataFormat::Float16_b>, plain>.shapes);
static_assert(!accepted_parts<matmul_op, in0_block, dst_spec<256, 128, DataFormat::Float16_b>, plain>.storage);
static_assert(!accepted_parts<matmul_op, in0_block, int8_in1, plain>.formats);
static_assert(accepted_parts<matmul_op, in0_block, runtime_cols<in1_sub>, plain>.runtime == false);  // N run time, in0 2 rows
static_assert(accepted<matmul_op, narrow_spec<in0_block, Rows, 1>, runtime_cols<in1_block>, plain>); // N run time, in0 1 row

// Work: rows = in0's tile rows, cols = in1's tile columns, k = in0's tile columns.
constexpr const Resolved& wide = resolved<matmul_op, in0_block, in1_sub, plain>;
static_assert(wide.work.tile_rows == 2 && wide.work.tile_cols == 2 && wide.work.k_tiles == 8);
static_assert(wide.config.result.shape.sizes[TileY] == 2 && wide.config.result.shape.sizes[TileX] == 2);
static_assert(wide.config.in0.where == Where::SrcB && wide.config.in1.where == Where::SrcA);

// The walk on a tie holds in0 (1.0's reuse_a = ct_dim >= rt_dim): runs = rows, tiles = cols.
static_assert(wide.plan.walk.held == Where::SrcB && wide.plan.walk.steps == 8 && wide.plan.walk.runs == 2 && wide.plan.walk.tiles_per_run == 2);
static_assert(wide.plan.in0.per_tile == 0 && wide.plan.in0.per_run == 8 && wide.plan.in0.per_step == 1);
static_assert(wide.plan.in1.per_tile == 1 && wide.plan.in1.per_run == 0 && wide.plan.in1.per_step == 4); // the window's parent width

// A tall output holds in1: runs = cols, tiles = rows.
constexpr const Resolved& tall = resolved<matmul_op, tall_in0, one_col, plain>;
static_assert(tall.plan.walk.held == Where::SrcA && tall.plan.walk.runs == 1 && tall.plan.walk.tiles_per_run == 4 && tall.plan.walk.steps == 1);
static_assert(tall.plan.in0.per_tile == 1 && tall.plan.in0.per_run == 0 && tall.plan.in1.per_tile == 0 && tall.plan.in1.per_run == 1);

// transpose_in1 transposes in1's faces; the walk is the same.
static_assert(resolved<matmul_op, in0_block, in1_sub, transposed>.plan.in1.transpose_faces);
static_assert(!resolved<matmul_op, in0_block, in1_sub, transposed>.plan.in0.transpose_faces);
static_assert(resolved<matmul_op, in0_block, in1_sub, transposed>.plan.math.transpose_faces);

#if LLK2_DEST_FP32
static_assert(wide.config.result.format == DataFormat::Float32);
static_assert(resolved<matmul_op, fp32_in0, in1_block, plain>.config.in0.format == DataFormat::Tf32);
static_assert(wide.plan.math.dest_fp32);
#else
static_assert(wide.config.result.format == DataFormat::Float16_b);
static_assert(resolved<matmul_op, fp32_in0, in1_block, plain>.config.in0.format == DataFormat::Float16_b);
#endif

} // namespace
