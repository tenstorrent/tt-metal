// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of transpose_dest's Resolver rules (resolver/transpose_dest.h) and its per-thread parameters.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/transpose_dest_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/transpose_dest.h"

namespace
{

using namespace llk;

constexpr const Spec& d1     = dst_spec<32, 32, kernel_dest_format>;
constexpr const Spec& d4     = dst_spec<32, 128, kernel_dest_format>;
constexpr const Spec& in_l1  = l1_spec<32, 32, kernel_dest_format>;
constexpr const Spec& d_fp16 = dst_spec<32, 32, DataFormat::Float16>;
constexpr transpose_modifiers none {};

// One tile or several, each transposed; no unpack stream; math transposes faces; the result is d itself.
static_assert(accepted<transpose_dest_op, d1, d1, none>);
static_assert(accepted<transpose_dest_op, d4, d4, none>);
static_assert(resolved<transpose_dest_op, d4, d4, none>.plan.in0.to == Where::None);
static_assert(resolved<transpose_dest_op, d4, d4, none>.plan.in1.to == Where::None);
static_assert(resolved<transpose_dest_op, d4, d4, none>.plan.walk.tiles_per_run == 4);
static_assert(resolved<transpose_dest_op, d4, d4, none>.plan.math.transpose_faces);
static_assert(resolved<transpose_dest_op, d4, d4, none>.config.result.format == d4.format);
static_assert(resolved<transpose_dest_op, d4, d4, none>.config.in0.where == Where::Dest);

// Not from L1; not Float16.
static_assert(!accepted_parts<transpose_dest_op, in_l1, in_l1, none>.storage);
static_assert(!accepted_parts<transpose_dest_op, d_fp16, d_fp16, none>.formats);

#if LLK2_DEST_FP32
static_assert(kernel_dest_format == DataFormat::Float32);
static_assert(resolved<transpose_dest_op, d1, d1, none>.plan.math.dest_fp32);
static_assert(!accepted_parts<transpose_dest_op, dst_spec<32, 32, DataFormat::Float16_b>, dst_spec<32, 32, DataFormat::Float16_b>, none>.dest_mode);
#else
static_assert(!resolved<transpose_dest_op, d1, d1, none>.plan.math.dest_fp32);
static_assert(!accepted_parts<transpose_dest_op, dst_spec<32, 32, DataFormat::Float32>, dst_spec<32, 32, DataFormat::Float32>, none>.dest_mode);
#endif

} // namespace
