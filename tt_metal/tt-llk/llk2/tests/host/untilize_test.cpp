// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of untilize's Resolver rules (resolver/untilize.h) and pack's .untilize (resolver/pack.h).
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/untilize_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/untilize.h"

#include "resolver/pack.h"

namespace
{

using namespace llk;

constexpr bool fp32_dest = kernel_settings.dest_fp32;

constexpr const Spec& bf16_3       = l1_spec<32, 96, DataFormat::Float16_b>;
constexpr const Spec& rows_3       = l1_rows_spec<32, 96, DataFormat::Float16_b>;
constexpr const Spec& bf16_6       = l1_spec<32, 192, DataFormat::Float16_b>;
constexpr const Spec& rows_12      = l1_rows_spec<32, 384, DataFormat::Float16_b>;
constexpr const Spec& rows_6of12   = spec_object<narrowed(rows_12, TileX, 6)>;
constexpr const Spec& rows_6       = l1_rows_spec<32, 192, DataFormat::Float16_b>;
constexpr const Spec& fp32_1       = l1_spec<32, 32, DataFormat::Float32>;
constexpr const Spec& rows_f1      = l1_rows_spec<32, 32, DataFormat::Float32>;
constexpr const Spec& bf16_13      = l1_spec<32, 416, DataFormat::Float16_b>;
constexpr const Spec& rows_13      = l1_rows_spec<32, 416, DataFormat::Float16_b>;
constexpr const Spec& tiles_6      = l1_spec<32, 192, DataFormat::Float16_b>;
constexpr const Spec& d_4          = dst_spec<32, 128, kernel_dest_format>;
constexpr const Spec& rows_4       = l1_rows_spec<32, 128, DataFormat::Float16_b>;
constexpr untilize_modifiers fast  = {};
constexpr untilize_modifiers plain = {.fast = false};

// Plain plan: width 3 into a 3-wide row-major tensor; a column window of a 12-wide one keeps its row stride.
static_assert(accepted<untilize_op, bf16_3, rows_3, plain>);
static_assert(resolved<untilize_op, bf16_3, rows_3, plain>.plan.pack.untilize);
static_assert(resolved<untilize_op, bf16_3, rows_3, plain>.plan.pack.untilize_chunk == 0);
static_assert(resolved<untilize_op, bf16_3, rows_3, plain>.plan.pack.dst_row_bytes == 96 * 2);
static_assert(resolved<untilize_op, bf16_6, rows_6of12, plain>.plan.pack.dst_row_bytes == 384 * 2);
static_assert(resolved<untilize_op, bf16_6, rows_6of12, plain>.plan.work.tile_cols == 6);
static_assert(accepted<untilize_op, bf16_6, rows_6of12, plain> == !fp32_dest); // 6 tiles: a 16-bit Dest section only
// Fast plan: Float16_b, width >= 2, whatever the Dest mode.
static_assert(resolved<untilize_op, bf16_6, rows_6, fast>.plan.pack.untilize_chunk == untilize_fast_chunk);
static_assert(accepted<untilize_op, bf16_13, rows_13, fast>);
static_assert(resolved<untilize_op, bf16_3, rows_3, fast>.plan.pack.untilize_chunk == untilize_fast_chunk);
// Float32: never fast; straight to Dest with a 32-bit Dest, through SrcA (Tf32) otherwise.
static_assert(resolved<untilize_op, fp32_1, rows_f1, fast>.plan.pack.untilize_chunk == 0);
static_assert(resolved<untilize_op, fp32_1, rows_f1, fast>.plan.math.straight_to_dest == fp32_dest);
// Wrong layouts and formats.
static_assert(!accepted<untilize_op, bf16_3, bf16_3, plain>);  // dst must be row-major
static_assert(!accepted<untilize_op, rows_3, rows_3, plain>);  // src must be tiled
static_assert(!accepted<untilize_op, tiles_6, rows_3, plain>); // tile grids differ

// pack<{.untilize}>: Dest -> rows.
constexpr pack_modifiers unt = {.untilize = true};
static_assert(accepted<pack_op, d_4, rows_4, unt>);
static_assert(resolved<pack_op, d_4, rows_4, unt>.plan.pack.dst_row_bytes == 128 * 2);
static_assert(!accepted<pack_op, d_4, l1_spec<32, 128, DataFormat::Float16_b>, unt>); // tiled dst
static_assert(!accepted<pack_op, d_4, rows_4, pack_modifiers {}>);                    // rows without .untilize
static_assert(!accepted<pack_op, d_4, rows_4, pack_modifiers {.l1_acc = Toggle::On, .untilize = true}>);

} // namespace
