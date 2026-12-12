// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of add / sub / mul's Resolver rules (resolver/eltwise_binary.h), all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/eltwise_binary_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks, -DLLK2_MATH_FIDELITY=4 for mul's phases.

#include "resolver/eltwise_binary.h"

namespace
{

using namespace llk;

constexpr const Spec& a_bf16    = l1_spec<64, 128, DataFormat::Float16_b>; // [2, 4] tiles
constexpr const Spec& a_fp32    = l1_spec<64, 128, DataFormat::Float32>;
constexpr const Spec& a_fp16    = l1_spec<64, 128, DataFormat::Float16>;
constexpr const Spec& a_int32   = l1_spec<64, 128, DataFormat::Int32>;
constexpr const Spec& row_bf16  = l1_spec<32, 128, DataFormat::Float16_b>; // [1, 4]
constexpr const Spec& col_bf16  = l1_spec<64, 32, DataFormat::Float16_b>;  // [2, 1]
constexpr const Spec& one_bfp4  = l1_spec<32, 32, DataFormat::Bfp4_b>;     // [1, 1]
constexpr const Spec& wide_bf16 = l1_spec<64, 256, DataFormat::Float16_b>; // [2, 8]: windows below

constexpr eltwise_binary_modifiers none {};
constexpr eltwise_binary_modifiers row {.bcast = Broadcast::Row};
constexpr eltwise_binary_modifiers col {.bcast = Broadcast::Col};
constexpr eltwise_binary_modifiers scalar {.bcast = Broadcast::Scalar};
constexpr eltwise_binary_modifiers acc_on {.accumulate = true};

// Shapes per broadcast.
static_assert(accepted<add_op, a_bf16, a_bf16, none>);
static_assert(accepted<add_op, a_bf16, row_bf16, row>);
static_assert(accepted<sub_op, a_bf16, col_bf16, col>);
static_assert(accepted<mul_op, a_bf16, one_bfp4, scalar>);
static_assert(!accepted_parts<add_op, a_bf16, row_bf16, none>.shapes);
static_assert(!accepted_parts<add_op, a_bf16, col_bf16, row>.shapes);
static_assert(!accepted_parts<sub_op, a_bf16, row_bf16, col>.shapes);
static_assert(!accepted_parts<mul_op, a_bf16, row_bf16, scalar>.shapes);

// Formats: floats of one exponent width; Float32 mixes with Float16_b and the bfp_b formats, not with Float16.
static_assert(accepted<add_op, a_fp32, row_bf16, row>);
static_assert(!accepted_parts<add_op, a_fp16, a_bf16, none>.formats);
static_assert(!accepted_parts<add_op, a_int32, a_int32, none>.formats);

// .accumulate is mul's.
static_assert(accepted<mul_op, a_bf16, a_bf16, acc_on>);
static_assert(!accepted_parts<add_op, a_bf16, a_bf16, acc_on>.modifiers);
static_assert(!accepted_parts<sub_op, a_bf16, a_bf16, acc_on>.modifiers);

// Storage: both from L1.
static_assert(!accepted_parts<add_op, a_bf16, dst_spec<64, 128, DataFormat::Float16_b>, none>.storage);

// The walk: one step, tile_rows runs of tile_cols tiles; in1's (tile, run) steps per broadcast.
constexpr Plan p_none = resolved<add_op, a_bf16, a_bf16, none>.plan;
static_assert(p_none.walk.steps == 1 && p_none.walk.runs == 2 && p_none.walk.tiles_per_run == 4);
static_assert(p_none.walk.runs_of == WorkCount::Rows && p_none.walk.tiles_of == WorkCount::Cols);
static_assert(p_none.in0.to == Where::SrcA && p_none.in0.per_tile == 1 && p_none.in0.per_run == 4);
static_assert(p_none.in1.to == Where::SrcB && p_none.in1.per_tile == 1 && p_none.in1.per_run == 4);
static_assert(p_none.math.binary == BinaryOp::Add && p_none.math.math_fidelity == 0);

constexpr Plan p_row = resolved<add_op, a_bf16, row_bf16, row>.plan;
static_assert(p_row.in1.per_tile == 1 && p_row.in1.per_run == 0 && p_row.in1.broadcast == Broadcast::Row);
static_assert(p_row.math.broadcast == Broadcast::Row);

constexpr Plan p_col = resolved<sub_op, a_bf16, col_bf16, col>.plan;
static_assert(p_col.in1.per_tile == 0 && p_col.in1.per_run == 1 && p_col.in1.broadcast == Broadcast::Col);
static_assert(p_col.math.binary == BinaryOp::Sub);

constexpr Plan p_scalar = resolved<mul_op, a_bf16, one_bfp4, scalar>.plan;
static_assert(p_scalar.in1.per_tile == 0 && p_scalar.in1.per_run == 0 && p_scalar.in1.reads == DataFormat::Bfp4_b);

// Windows: a [2, 4] block of the [2, 8] grid steps 8 tiles per run; its column 0 is a Col operand.
constexpr const Spec& block_2x4 = spec_object<narrowed(wide_bf16, TileX, 4)>;
constexpr const Spec& column    = spec_object<narrowed(wide_bf16, TileX, 1)>;
static_assert(accepted<sub_op, block_2x4, column, col>);
static_assert(resolved<sub_op, block_2x4, column, col>.plan.in0.per_run == 8);
static_assert(resolved<sub_op, block_2x4, column, col>.plan.in1.per_run == 8);

// Fidelity: add and sub one phase, mul the kernel's.
static_assert(resolved<sub_op, a_bf16, a_bf16, none>.plan.math.math_fidelity == 0);
static_assert(resolved<mul_op, a_bf16, a_bf16, none>.plan.math.math_fidelity == LLK2_MATH_FIDELITY);

// Result: in0's grid in Dest, in the Dest mode's float format.
#if LLK2_DEST_FP32
static_assert(resolved<add_op, a_bf16, a_bf16, none>.config.result.format == DataFormat::Float32);
static_assert(resolved<add_op, a_fp32, a_fp32, none>.plan.in0.writes == DataFormat::Tf32);
#else
static_assert(resolved<add_op, a_bf16, a_bf16, none>.config.result.format == DataFormat::Float16_b);
static_assert(resolved<add_op, a_fp16, a_fp16, none>.config.result.format == DataFormat::Float16);
static_assert(resolved<add_op, a_fp32, a_fp32, none>.plan.in0.writes == DataFormat::Float16_b);
#endif
static_assert(resolved<add_op, a_bf16, a_bf16, none>.config.result.shape.sizes[TileY] == 2);
static_assert(resolved<add_op, a_bf16, a_bf16, none>.config.result.shape.sizes[TileX] == 4);

// Run-time sizes: in0's rows (in1 marks them unless it is one tile row), or the columns of one tile row.
constexpr const Spec& rt_rows     = runtime_rows<a_bf16>;
constexpr const Spec& rt_rows_col = runtime_rows<col_bf16>;
constexpr const Spec& rt_cols     = runtime_cols<row_bf16>;
static_assert(accepted<add_op, rt_rows, rt_rows, none>);
static_assert(accepted<add_op, rt_rows, row_bf16, row>);
static_assert(accepted<sub_op, rt_rows, rt_rows_col, col>);
static_assert(accepted<add_op, rt_cols, rt_cols, none>);
static_assert(!accepted_parts<add_op, rt_rows, a_bf16, none>.runtime);
static_assert(!accepted_parts<add_op, runtime_cols<a_bf16>, runtime_cols<a_bf16>, none>.runtime);
static_assert(resolved<add_op, rt_rows, rt_rows, none>.work.rows_from == CountSource::In0TileY);

} // namespace

int main()
{
    return 0;
}
