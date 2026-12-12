// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of tilize's Resolver rules (resolver/tilize.h) and of pack reading its Dest layouts, all at
// compile time.
// Usage: g++ -std=c++20 -Iinc/common -Iinc/blackhole -fsyntax-only tests/host/tilize_test.cpp   (from llk2/)
//        add -DLLK2_DEST_FP32=1 for the 32-bit Dest checks. Run by tools/llk2_regen/llk2_host_tests.sh.

#include "resolver/tilize.h"

#include "resolver/pack.h"

namespace
{

using namespace llk;

constexpr const Spec& bf16_rows4 = l1_rows_spec<32, 128, DataFormat::Float16_b>;
constexpr const Spec& bf16_rows1 = l1_rows_spec<32, 32, DataFormat::Float16_b>;
constexpr const Spec& bf16_rows6 = l1_rows_spec<32, 192, DataFormat::Float16_b>;
constexpr const Spec& fp32_rows4 = l1_rows_spec<32, 128, DataFormat::Float32>;
constexpr const Spec& u16_rows4  = l1_rows_spec<32, 128, DataFormat::UInt16>;
constexpr const Spec& bf16_tiles = l1_spec<32, 128, DataFormat::Float16_b>;
constexpr const Spec& acc4       = dst_spec<32, 128, kernel_dest_format>;
constexpr const Spec& out4       = l1_spec<32, 128, DataFormat::Float16_b>;
constexpr const Spec& chunk2     = spec_object<narrowed(bf16_rows6, Cols, 2)>; // a 2-tile view of a 6-tile row
constexpr tilize_modifiers plain = {};
constexpr tilize_modifiers exact = {.exact = true};

// bf16: the fast plan (strided Dest, always bf16 in Dest) unless .exact; one tile is always exact.
static_assert(accepted<tilize_op, bf16_rows4, acc4, plain>);
static_assert(resolved<tilize_op, bf16_rows4, acc4, plain>.config.result.layout == Layout::DestStrided);
static_assert(resolved<tilize_op, bf16_rows4, acc4, plain>.config.result.format == DataFormat::Float16_b);
static_assert(resolved<tilize_op, bf16_rows4, acc4, exact>.config.result.layout == Layout::DestRowPairs);
static_assert(resolved<tilize_op, bf16_rows1, acc4, plain>.config.result.layout == Layout::DestRowPairs);
static_assert(resolved<tilize_op, bf16_rows4, acc4, plain>.plan.in0.layout == Layout::RowMajor);
static_assert(resolved<tilize_op, bf16_rows4, acc4, plain>.plan.in0.row_datums == 128);
static_assert(accepted<tilize_op, chunk2, acc4, plain>);
static_assert(resolved<tilize_op, chunk2, acc4, plain>.plan.in0.row_datums == 192); // the parent row's stride
static_assert(!accepted_parts<tilize_op, bf16_rows6, acc4, plain>.shapes);          // fast: at most 4 tiles
static_assert(accepted<tilize_op, bf16_rows6, acc4, exact>);

#if LLK2_DEST_FP32
// Float32 with a 32-bit Dest goes straight to Dest (1.0 UnpackToDestFp32); bf16 exact widens in Dest.
static_assert(resolved<tilize_op, fp32_rows4, acc4, plain>.plan.in0.to == Where::Dest);
static_assert(resolved<tilize_op, fp32_rows4, acc4, plain>.config.result.format == DataFormat::Float32);
static_assert(resolved<tilize_op, bf16_rows4, acc4, exact>.config.result.format == DataFormat::Float32);
static_assert(!accepted_parts<tilize_op, u16_rows4, acc4, plain>.dest_mode); // UInt16 needs a 16-bit Dest
#else
static_assert(!accepted_parts<tilize_op, fp32_rows4, acc4, plain>.formats); // Float32 needs a 32-bit Dest
static_assert(accepted<tilize_op, u16_rows4, acc4, plain>);
static_assert(resolved<tilize_op, u16_rows4, acc4, plain>.config.result.format == DataFormat::UInt16);
#endif

// Pack reads both tilize layouts; the strided one as bf16 even with a 32-bit Dest.
constexpr Spec strided   = resolved<tilize_op, bf16_rows4, acc4, plain>.config.result;
constexpr Spec row_pairs = resolved<tilize_op, bf16_rows4, acc4, exact>.config.result;
static_assert(accepted<pack_op, spec_object<strided>, out4, pack_modifiers {}>);
static_assert(accepted<pack_op, spec_object<row_pairs>, out4, pack_modifiers {}>);
static_assert(resolved<pack_op, spec_object<strided>, out4, pack_modifiers {}>.plan.pack.src_layout == Layout::DestStrided);
static_assert(!resolved<pack_op, spec_object<strided>, out4, pack_modifiers {}>.plan.pack.dest_fp32);

// Rejections name their part.
static_assert(!accepted_parts<tilize_op, bf16_tiles, acc4, plain>.layout);
static_assert(!accepted_parts<tilize_op, acc4, acc4, plain>.storage);

} // namespace

int main()
{
    return 0;
}
