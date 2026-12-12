// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of reduce's Resolver rules, all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/reduce_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks.

#include "resolver/reduce.h"

namespace
{

using namespace llk;

constexpr reduce_modifiers max_mods {ReduceKind::Max};
constexpr reduce_modifiers sum_mods {ReduceKind::Sum};

// SDPA: a Q subblock's rows of a K chunk's scores, [2, 16] tiles; the scaler one bf16 tile.
constexpr const Spec& scores = l1_spec<64, 512, DataFormat::Float16_b>;
constexpr const Spec& scaler = l1_spec<32, 32, DataFormat::Float16_b>;
// layernorm / DiT rmsnorm: one row of Float32 tiles, a Float32 scaler.
constexpr const Spec& row_fp32    = l1_spec<32, 256, DataFormat::Float32>;
constexpr const Spec& scaler_fp32 = l1_spec<32, 32, DataFormat::Float32>;
// A run-time row length: 1 .. 16 of the chunk's columns, a window of the scores' first row.
constexpr const Spec& active = narrow_up_to_spec<narrow_spec<scores, Rows, 1>, Cols, 16>;

static_assert(accepted<reduce_op, scores, scaler, max_mods>);
static_assert(accepted<reduce_op, row_fp32, scaler_fp32, sum_mods>);
static_assert(accepted<reduce_op, row_fp32, scaler, sum_mods>);
static_assert(accepted<reduce_op, active, scaler, max_mods>);
static_assert(accepted<reduce_op, narrow_spec<scores, Cols, 4>, scaler, max_mods>);                          // a window
static_assert(!accepted_parts<reduce_op, l1_spec<32, 544, DataFormat::Float16_b>, scaler, max_mods>.shapes); // 17 tiles
static_assert(!accepted_parts<reduce_op, scores, l1_spec<32, 64, DataFormat::Float16_b>, max_mods>.shapes);  // two scaler tiles
static_assert(!accepted_parts<reduce_op, l1_spec<32, 64, DataFormat::Float16>, scaler, max_mods>.formats);
static_assert(!accepted_parts<reduce_op, dst_spec<32, 64, DataFormat::Float16_b>, scaler, max_mods>.storage);
static_assert(!accepted_parts<reduce_op, runtime_rows<scores>, scaler, max_mods>.runtime);

// Max: in -> SrcA transposed, the scaler held in SrcB, LoFi; one run per row, the row's tiles streamed.
constexpr const Resolved& mx = resolved<reduce_op, scores, scaler, max_mods>;
static_assert(mx.config.in0.where == Where::SrcA && mx.config.in1.where == Where::SrcB && mx.config.math_fidelity == 0);
static_assert(mx.plan.in0.transpose_faces && !mx.plan.in1.transpose_faces);
static_assert(mx.plan.walk.held == Where::SrcB && mx.plan.walk.steps == 1 && mx.plan.walk.runs == 2 && mx.plan.walk.tiles_per_run == 16);
static_assert(mx.plan.in0.per_tile == 1 && mx.plan.in0.per_run == 16 && mx.plan.in1.per_tile == 0 && mx.plan.in1.per_run == 0);
static_assert(mx.config.result.shape.sizes[TileY] == 2 && mx.config.result.shape.sizes[TileX] == 1);
static_assert(mx.plan.math.reduce == ReduceOp::Max);
// The window keeps its parent's row step.
static_assert(resolved<reduce_op, narrow_spec<scores, Cols, 4>, scaler, max_mods>.plan.in0.per_run == 16);
// The run-time row length is the K count, read from in's tile columns.
static_assert(resolved<reduce_op, active, scaler, max_mods>.work.k_from == CountSource::In0TileX);
static_assert(resolved<reduce_op, active, scaler, max_mods>.plan.walk.tiles_of == WorkCount::K);

// Sum: in -> SrcB, the scaler transposed and held in SrcA, the kernel's fidelity.
constexpr const Resolved& sm = resolved<reduce_op, row_fp32, scaler_fp32, sum_mods>;
static_assert(sm.config.in0.where == Where::SrcB && sm.config.in1.where == Where::SrcA);
static_assert(sm.plan.in1.transpose_faces && !sm.plan.in0.transpose_faces);
static_assert(sm.plan.walk.held == Where::SrcA && sm.plan.walk.runs == 1 && sm.plan.walk.tiles_per_run == 8);
static_assert(sm.plan.math.reduce == ReduceOp::Sum && sm.plan.math.by_product);
static_assert(sm.config.math_fidelity == kernel_settings.math_fidelity);

// The seed: copy's plan through SrcA, within-face transpose, no face swap.
constexpr const Spec& seed = l1_spec<64, 32, DataFormat::Float16_b>;
// A named Dest spec, not mx.config.result: the device compilers reject a subobject as a template argument.
constexpr const Spec& acc = dst_spec<64, 32, mx.config.result.format>;
static_assert(reduce_seed_accepts(seed, acc));
static_assert(!reduce_seed_accepts(l1_spec<64, 64, DataFormat::Float16_b>, mx.config.result));
constexpr const Resolved& sd = reduce_seed_resolution<seed, acc>;
static_assert(sd.plan.in0.to == Where::SrcA && sd.plan.in0.transpose_faces && !sd.plan.in0.swap_faces);
static_assert(sd.plan.walk.tiles_per_run == 2);

#if LLK2_DEST_FP32
static_assert(mx.config.result.format == DataFormat::Float32);
static_assert(sm.config.in0.format == DataFormat::Tf32 && sm.config.in1.format == DataFormat::Tf32);
static_assert(resolved<reduce_op, row_fp32, scaler, sum_mods>.config.in1.format == DataFormat::Float16_b);
// A Float32 seed with a 32-bit Dest still goes through SrcA (1.0's Default unpack mode).
static_assert(reduce_seed_resolution<l1_spec<64, 32, DataFormat::Float32>, acc>.plan.in0.to == Where::SrcA);
#else
static_assert(mx.config.result.format == DataFormat::Float16_b);
static_assert(sm.config.in0.format == DataFormat::Float16_b);
#endif

} // namespace
