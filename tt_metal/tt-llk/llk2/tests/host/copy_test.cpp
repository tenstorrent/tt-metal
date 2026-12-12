// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of copy's Resolver rules (resolver/copy.h) and its per-thread parameters, all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/copy_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/copy.h"

namespace
{

using namespace llk;

constexpr const Spec& bf16_in   = l1_spec<32, 128, DataFormat::Float16_b>;
constexpr const Spec& fp32_in   = l1_spec<32, 128, DataFormat::Float32>;
constexpr const Spec& u16_in    = l1_spec<32, 128, DataFormat::UInt16>;
constexpr const Spec& int32_in  = l1_spec<32, 128, DataFormat::Int32>;
constexpr const Spec& acc       = dst_spec<32, 128, kernel_dest_format>;
constexpr const Spec& wide      = l1_spec<64, 256, DataFormat::Float16_b>;
constexpr const Spec& window    = spec_object<narrowed(narrowed(wide, TileX, 2), TileY, 2)>; // 2x2 of a 2x8 grid
constexpr copy_modifiers plain  = {};
constexpr copy_modifiers transp = {.transpose = true};
constexpr copy_modifiers row    = {.bcast = Broadcast::Row};
constexpr copy_modifiers col    = {.bcast = Broadcast::Col};
constexpr copy_modifiers scalar = {.bcast = Broadcast::Scalar};
constexpr copy_modifiers both   = {.transpose = true, .bcast = Broadcast::Row};
constexpr copy_modifiers xcol   = {.bcast = Broadcast::Col, .exact_col = true};
constexpr copy_modifiers xrow   = {.bcast = Broadcast::Row, .exact_col = true};

// Plain copy: SrcA, one run over every tile.
static_assert(accepted<copy_op, bf16_in, acc, plain>);
static_assert(resolved<copy_op, bf16_in, acc, plain>.plan.in0.to == Where::SrcA);
static_assert(resolved<copy_op, bf16_in, acc, plain>.plan.walk.tiles_per_run == 4);
static_assert(resolved<copy_op, bf16_in, acc, plain>.config.math_fidelity == 0);

// Transpose: SrcA, within-face transpose and the face swap on the unpacker; math is the plain move.
static_assert(accepted<copy_op, bf16_in, acc, transp>);
static_assert(resolved<copy_op, bf16_in, acc, transp>.plan.in0.transpose_faces);
static_assert(resolved<copy_op, bf16_in, acc, transp>.plan.in0.swap_faces);
static_assert(!resolved<copy_op, bf16_in, acc, transp>.plan.math.transpose_faces);
static_assert(resolved<copy_op, fp32_in, acc, transp>.plan.in0.to == Where::SrcA); // never straight

// Broadcast: SrcB, the broadcast on the stream and in math; never straight.
static_assert(accepted<copy_op, bf16_in, acc, row>);
static_assert(resolved<copy_op, bf16_in, acc, row>.plan.in0.to == Where::SrcB);
static_assert(resolved<copy_op, bf16_in, acc, row>.plan.in0.broadcast == Broadcast::Row);
static_assert(resolved<copy_op, bf16_in, acc, col>.plan.math.broadcast == Broadcast::Col);
static_assert(resolved<copy_op, fp32_in, acc, scalar>.plan.in0.to == Where::SrcB);
static_assert(!resolved<copy_op, bf16_in, acc, col>.plan.math.exact_col_bcast); // default Col: ELWADD

// exact_col (1.0's exact_col_bcast, MOVB2D): Col only, 16-bit Dest only.
static_assert(!accepted_parts<copy_op, bf16_in, acc, xrow>.modifiers);

#if LLK2_DEST_FP32
static_assert(resolved<copy_op, fp32_in, acc, plain>.plan.in0.to == Where::Dest);
static_assert(resolved<copy_op, fp32_in, acc, copy_modifiers {.straight = false}>.plan.in0.writes == DataFormat::Tf32);
static_assert(resolved<copy_op, fp32_in, acc, col>.plan.in0.writes == DataFormat::Tf32);
static_assert(resolved<copy_op, bf16_in, acc, transp>.config.result.format == DataFormat::Float32);
static_assert(!accepted_parts<copy_op, u16_in, acc, transp>.dest_mode); // UInt16 needs a 16-bit Dest
static_assert(!accepted_parts<copy_op, bf16_in, acc, xcol>.dest_mode);  // exact_col needs a 16-bit Dest
static_assert(accepted_parts<copy_op, bf16_in, acc, xcol>.modifiers);
#else
static_assert(accepted<copy_op, bf16_in, acc, xcol>);
static_assert(resolved<copy_op, bf16_in, acc, xcol>.plan.math.exact_col_bcast);
static_assert(resolved<copy_op, bf16_in, acc, xcol>.plan.math.broadcast == Broadcast::Col);
static_assert(resolved<copy_op, bf16_in, acc, xcol>.plan.in0.to == Where::SrcB);
static_assert(resolved<copy_op, fp32_in, acc, plain>.plan.in0.to == Where::SrcA);
static_assert(resolved<copy_op, fp32_in, acc, plain>.plan.in0.writes == DataFormat::Float16_b);
// UInt16 stays UInt16 in Dest, plain or transposed.
static_assert(accepted<copy_op, u16_in, dst_spec<32, 128, DataFormat::UInt16>, transp>);
static_assert(resolved<copy_op, u16_in, acc, transp>.config.result.format == DataFormat::UInt16);
static_assert(resolved<copy_op, u16_in, acc, transp>.plan.in0.writes == DataFormat::UInt16);
#endif

// Rejections name their part.
static_assert(!accepted_parts<copy_op, bf16_in, acc, both>.modifiers);
static_assert(!accepted_parts<copy_op, u16_in, acc, row>.formats);
static_assert(!accepted_parts<copy_op, int32_in, acc, plain>.formats);
static_assert(!accepted_parts<copy_op, window, acc, plain>.layout);
static_assert(!accepted_parts<copy_op, acc, acc, plain>.storage);
static_assert(!accepted_parts<copy_op, runtime_cols<bf16_in>, acc, plain>.runtime);

} // namespace

int main()
{
    return 0;
}
