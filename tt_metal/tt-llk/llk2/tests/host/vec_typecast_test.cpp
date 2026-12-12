// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of vec_typecast's Resolver rules (resolver/vec_typecast.h), all at compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/vec_typecast_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/vec_typecast.h"

namespace
{

using namespace llk;

constexpr typecast_modifiers to_fp32 {DataFormat::Float32, Thread::Math};
constexpr typecast_modifiers to_u8 {DataFormat::UInt8, Thread::Math};
constexpr const Spec& bf16 = dst_spec<32, 128, DataFormat::Float16_b>;

#if LLK2_DEST_FP32

constexpr typecast_modifiers to_bf16 {DataFormat::Float16_b, Thread::Math};
constexpr typecast_modifiers to_bf16_pack {DataFormat::Float16_b, Thread::Pack};
constexpr typecast_modifiers to_bf16_unpack {DataFormat::Float16_b, Thread::Unpack};
constexpr typecast_modifiers to_int32 {DataFormat::Int32, Thread::Math};
constexpr typecast_modifiers to_bfp8 {DataFormat::Bfp8_b, Thread::Math};
constexpr typecast_modifiers to_none {};

constexpr const Spec& fp32     = dst_spec<32, 128, DataFormat::Float32>;
constexpr const Spec& u16      = dst_spec<32, 128, DataFormat::UInt16>;
constexpr const Spec& one_tile = tile_spec<fp32>;
constexpr const Spec& l1       = l1_spec<32, 128, DataFormat::Float32>;
constexpr const Spec& wide     = dst_spec<64, 128, DataFormat::Float32>;
constexpr const Spec& window   = spec_object<narrowed(wide, TileX, 2)>;
constexpr const Spec& rt_rows  = runtime_rows<dst_spec<64, 32, DataFormat::Float32>>;

// The traced pairs, on a block and on one tile.
static_assert(accepted<vec_typecast_op, fp32, fp32, to_bf16>);
static_assert(accepted<vec_typecast_op, fp32, fp32, to_fp32>);
static_assert(accepted<vec_typecast_op, bf16, bf16, to_fp32>);
static_assert(accepted<vec_typecast_op, fp32, fp32, to_u8>);
static_assert(accepted<vec_typecast_op, one_tile, one_tile, to_bf16>);
static_assert(accepted<vec_typecast_op, fp32, fp32, to_bf16_pack>);
static_assert(accepted<vec_typecast_op, rt_rows, rt_rows, to_u8>);

// The conversion as data: SFPU work only where the words change.
static_assert(resolved<vec_typecast_op, fp32, fp32, to_bf16>.plan.math.vec == VecFunction::TypecastFp16b);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_u8>.plan.math.vec == VecFunction::TypecastUInt8);
static_assert(resolved<vec_typecast_op, bf16, bf16, to_u8>.plan.math.vec == VecFunction::TypecastUInt8);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_fp32>.plan.math.vec == VecFunction::None);
static_assert(resolved<vec_typecast_op, bf16, bf16, to_fp32>.plan.math.vec == VecFunction::None);
static_assert(resolved<vec_typecast_op, bf16, bf16, to_bf16>.plan.math.vec == VecFunction::None);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_bf16>.plan.math.vec_region == VecRegion::All);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_bf16>.plan.math.dest_fp32);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_bf16>.plan.walk.steps == 0);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_bf16>.plan.in0.to == Where::None);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_bf16>.config.math_fidelity == 0);

// The result: the operand re-typed, nothing else.
static_assert(same(resolved<vec_typecast_op, fp32, fp32, to_bf16>.config.result, with_format(fp32, DataFormat::Float16_b)));
static_assert(resolved<vec_typecast_op, fp32, fp32, to_u8>.config.result.format == DataFormat::UInt8);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_u8>.plan.math.format == DataFormat::UInt8);
static_assert(resolved<vec_typecast_op, fp32, fp32, to_u8>.work.tile_cols == 4);

// Refused: other storage, layouts, formats, threads.
static_assert(!accepted_parts<vec_typecast_op, l1, l1, to_bf16>.storage);
static_assert(!accepted_parts<vec_typecast_op, window, window, to_bf16>.layout);
static_assert(!accepted_parts<vec_typecast_op, u16, u16, to_bf16>.formats);
static_assert(!accepted_parts<vec_typecast_op, fp32, fp32, to_int32>.formats);
static_assert(!accepted_parts<vec_typecast_op, fp32, fp32, to_bfp8>.formats);
static_assert(!accepted_parts<vec_typecast_op, fp32, fp32, to_none>.formats);
static_assert(!accepted_parts<vec_typecast_op, fp32, fp32, to_bf16_unpack>.modifiers);

#else

// A 16-bit Dest: 1.0's typecast pairs of this item need fp32_dest_acc_en.
static_assert(!accepted_parts<vec_typecast_op, bf16, bf16, to_fp32>.dest_mode);
static_assert(!accepted_parts<vec_typecast_op, bf16, bf16, to_u8>.dest_mode);
static_assert(accepted_parts<vec_typecast_op, bf16, bf16, to_u8>.formats);

#endif

} // namespace
