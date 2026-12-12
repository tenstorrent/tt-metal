// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of the base's Resolver rules (datacopy and pack), all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/resolver_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks.

#include "resolver/datacopy.h"
#include "resolver/pack.h"

namespace
{

using namespace llk;

constexpr const Spec& bf16_in  = l1_spec<32, 128, DataFormat::Float16_b>;
constexpr const Spec& fp32_in  = l1_spec<32, 128, DataFormat::Float32>;
constexpr const Spec& bfp8_in  = l1_spec<32, 128, DataFormat::Bfp8_b>;
constexpr const Spec& int32_in = l1_spec<32, 128, DataFormat::Int32>;
constexpr const Spec& acc16    = dst_spec<32, 128, DataFormat::Float16_b>;
constexpr const Spec& acc32    = dst_spec<32, 128, DataFormat::Float32>;

constexpr datacopy_modifiers straight {true};
[[maybe_unused]] constexpr datacopy_modifiers via_srca {false};

// pack_in_format: 1.0's rules (tt-metal get_single_pack_src_format, bfp8_pack_precise off).
static_assert(pack_in_format(DataFormat::Float32, DataFormat::Bfp8_b, true) == DataFormat::Bfp8_b);
static_assert(pack_in_format(DataFormat::Float16_b, DataFormat::Bfp8_b, false) == DataFormat::Bfp8_b); // spec: Float16_b
static_assert(pack_in_format(DataFormat::Float16_b, DataFormat::Bfp4, false) == DataFormat::Bfp8);
static_assert(pack_in_format(DataFormat::Float32, DataFormat::Float16, true) == DataFormat::Float16_b);
static_assert(pack_in_format(DataFormat::Float16_b, DataFormat::Float32, false) == DataFormat::Float16_b);
static_assert(pack_in_format(DataFormat::Float32, DataFormat::Float32, true) == DataFormat::Float32);

// Src register formats: Float32 is Tf32 with a 32-bit Dest, Float16_b with a 16-bit one.
static_assert(src_register_format(DataFormat::Float32, true) == DataFormat::Tf32);
static_assert(src_register_format(DataFormat::Float32, false) == DataFormat::Float16_b);
static_assert(src_register_format(DataFormat::Bfp8_b, false) == DataFormat::Bfp8_b);

#if LLK2_DEST_FP32
// 32-bit Dest: Float32 goes straight to Dest unless .straight is off.
static_assert(accepted<datacopy_op, fp32_in, acc32, straight>);
static_assert(resolved<datacopy_op, fp32_in, acc32, straight>.plan.math.straight_to_dest);
static_assert(resolved<datacopy_op, fp32_in, acc32, straight>.plan.in0.to == Where::Dest);
static_assert(!resolved<datacopy_op, fp32_in, acc32, via_srca>.plan.math.straight_to_dest);
static_assert(resolved<datacopy_op, fp32_in, acc32, via_srca>.plan.in0.writes == DataFormat::Tf32);
static_assert(resolved<datacopy_op, bf16_in, acc32, straight>.config.result.format == DataFormat::Float32);
static_assert(accepted<pack_op, acc32, fp32_in, pack_modifiers {}>);
static_assert(resolved<pack_op, acc32, bfp8_in, pack_modifiers {}>.plan.pack.in_format == DataFormat::Bfp8_b);
#else
// 16-bit Dest: no straight copy; a 32-bit Dest tensor is rejected by pack's Dest-mode part.
static_assert(!resolved<datacopy_op, fp32_in, acc16, straight>.plan.math.straight_to_dest);
static_assert(resolved<datacopy_op, fp32_in, acc16, straight>.config.result.format == DataFormat::Float16_b);
static_assert(!accepted_parts<pack_op, acc32, fp32_in, pack_modifiers {}>.dest_mode);
static_assert(resolved<pack_op, acc16, fp32_in, pack_modifiers {}>.plan.pack.in_format == DataFormat::Float16_b);
#endif

// Rejections name their part.
static_assert(!accepted_parts<datacopy_op, int32_in, acc32, straight>.formats);
static_assert(!accepted_parts<pack_op, bf16_in, bf16_in, pack_modifiers {}>.storage);
static_assert(!accepted_parts<pack_op, acc16, l1_spec<64, 128, DataFormat::Float16_b>, pack_modifiers {}>.shapes);
static_assert(!accepted_parts<pack_op, acc16, bfp8_in, pack_modifiers {.l1_acc = Toggle::On}>.formats); // L1 acc: float outputs only
static_assert(!accepted_parts<pack_op, acc16, bf16_in, pack_modifiers {.untilize = true}>.layout);      // .untilize writes a row-major dst

// Work and plan of a pack: 1 x 4 tiles, relu and L1 accumulation carried through.
constexpr pack_modifiers relu_acc {.relu = Relu::Zero, .l1_acc = Toggle::Runtime};
static_assert(resolved<pack_op, acc16, bf16_in, relu_acc>.work.tile_rows == 1);
static_assert(resolved<pack_op, acc16, bf16_in, relu_acc>.work.tile_cols == 4);
static_assert(resolved<pack_op, acc16, bf16_in, relu_acc>.plan.pack.relu == Relu::Zero);
static_assert(resolved<pack_op, acc16, bf16_in, relu_acc>.plan.pack.l1_acc == Toggle::Runtime);
static_assert(resolved<pack_op, acc16, bf16_in, relu_acc>.plan.pack.dst_row_step == 4);
static_assert(resolved<pack_op, acc16, bf16_in, relu_acc>.plan.pack.src_tile_rows == 64);
static_assert(resolved<pack_op, acc16, bf16_in, relu_acc>.config.result.thread == Thread::Pack);

// A window of a wider output: tile rows keep the parent's step.
constexpr const Spec& wide_out = l1_spec<64, 256, DataFormat::Float16_b>;
constexpr const Spec& acc_2x2  = dst_spec<64, 64, DataFormat::Float16_b>;
constexpr const Spec& window   = spec_object<narrowed(narrowed(wide_out, TileX, 2), TileY, 2)>;
static_assert(accepted<pack_op, acc_2x2, window, pack_modifiers {}>);
static_assert(resolved<pack_op, acc_2x2, window, pack_modifiers {}>.plan.pack.dst_row_step == 8);

} // namespace

int main()
{
    return 0;
}
