// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of the arch-independent rules: specs, views, run-time sizes, owners, the two extensions.
// Build: tools/llk2_regen/llk2_host_tests.sh (clang++-20 and g++ -std=c++20, and the device compiler -fsyntax-only).

#include "tensor/tensor.h"

using namespace llk;

// Sizes and strides of the spec's examples.
constexpr const Spec& s64x96 = l1_spec<64, 96, DataFormat::Float16_b>;
static_assert(equal(s64x96.shape.sizes, Extents {2, 3, 2, 2, 16, 16}));
static_assert(equal(s64x96.shape.strides, Extents {3072, 1024, 512, 256, 16, 1}));
static_assert(equal(dst_spec<64, 96, DataFormat::Float16_b>.shape.strides, Extents {3072, 1024, 512, 256, 16, 1}));
constexpr const Spec& tiny = l1_spec<4, 32, DataFormat::Float16_b>;
static_assert(equal(tiny.shape.sizes, Extents {1, 1, 1, 2, 4, 16}));
static_assert(equal(tiny.shape.strides, Extents {128, 128, 128, 64, 16, 1}));
static_assert(equal(dst_spec<4, 32, DataFormat::Float16_b>.shape.strides, Extents {256, 256, 256, 128, 16, 1}));
static_assert(dest_rows(dst_spec<64, 96, DataFormat::Float16_b>) == 384);

// Tile bytes.
static_assert(tile_bytes(DataFormat::Float32, 1024) == 4096);
static_assert(tile_bytes(DataFormat::Float16_b, 1024) == 2048);
static_assert(tile_bytes(DataFormat::Bfp8_b, 1024) == 1088);
static_assert(tile_bytes(DataFormat::Bfp4_b, 1024) == 576);
static_assert(tile_bytes(DataFormat::Bfp2_b, 1024) == 320);

// Equal specs are one object; re-owning twice is once.
static_assert(&l1_spec<32, 32, DataFormat::Float32> == &spec_object<make_spec<32, 32, DataFormat::Float32, 32, 32>(Storage::L1)>);
static_assert(&owned_by<owned_by<s64x96, Thread::Unpack, Exu::Unpacker>, Thread::Unpack, Exu::Unpacker> == &owned_by<s64x96, Thread::Unpack, Exu::Unpacker>);

// Views of a 3 x 8 tile grid.
constexpr const Spec& s3x8 = l1_spec<96, 256, DataFormat::Float16_b>;
constexpr Tensor<s3x8> t3x8(0x1000);
constexpr auto c3 = cols<3>(t3x8, 2);
constexpr auto r2 = rows<2>(t3x8, 1);
static_assert(c3.address == 0x1000 + 2 * 2048);
static_assert(r2.address == 0x1000 + 1 * 8 * 2048);
static_assert(!is_contiguous(c3.spec) && has_dense_tile_rows(c3.spec) && tile_row_step(c3.spec) == 8);
static_assert(is_contiguous(r2.spec) && tile_row_step(r2.spec) == 8);
static_assert(is_contiguous(row(t3x8, 2).spec) && row(t3x8, 2).address == 0x1000 + 16 * 2048);
static_assert(&cols<3>(row(t3x8, 0), 0).spec == &l1_spec<32, 96, DataFormat::Float16_b>); // one tile row: contiguous
static_assert(tile(t3x8, 9).address == 0x1000 + 9 * 2048);
static_assert(narrow<Cols, 8, 0>(t3x8).address == 0x1000);

// Run-time sizes.
constexpr auto up_to = cols_up_to<4>(t3x8, 1, 3);
static_assert(is_runtime_size(up_to.spec, Cols) && up_to.spec.shape.sizes[Cols] == 4 && up_to.count == 3);
static_assert(size_of(up_to, Cols) == 3 && size_of(up_to, Rows) == 3);
static_assert(is_runtime_size(runtime_cols<s3x8>, Cols));
constexpr Tensor<dst_spec<32, 128, DataFormat::Float16_b>> acc(0);
static_assert(with_count<Cols>(acc, 2).count == 2);
static_assert(sizeof(Tensor<s3x8>) == 4 && sizeof(up_to) == 8);

// Owners.
constexpr auto owned = as_owned<Thread::Math, Exu::Fpu>(acc);
static_assert(owned.spec.thread == Thread::Math && owned.address == 0 && same_except_owner(owned.spec, acc.spec));

// Extension: Dest views at a row offset (64 rows per 32 x 32 tile).
constexpr Tensor<dst_spec<32, 96, DataFormat::Float32>> abc(512);
static_assert(tile(abc, 2).address == 512 + 128);
static_assert(cols<2>(abc, 1).address == 512 + 64 && tile(abc, 1).spec.storage == Storage::Dest);

// Extension: row-major L1 spec, 64 rows of 96 Float16_b datums.
constexpr const Spec& rm = l1_rows_spec<64, 96, DataFormat::Float16_b>;
static_assert(rm.layout == Layout::RowMajor && equal(rm.shape.sizes, Extents {2, 3, 2, 2, 16, 16}));
static_assert(equal(rm.shape.strides, Extents {32 * 96, 32, 16 * 96, 16, 96, 1}) && is_contiguous(rm));
constexpr Tensor<rm> rmt(0x2000);
static_assert(row(rmt, 1).address == 0x2000 + 32 * 96 * 2 && is_contiguous(row(rmt, 1).spec));
static_assert(cols<1>(rmt, 2).address == 0x2000 + 2 * 32 * 2 && !is_contiguous(cols<1>(rmt, 2).spec));

int main()
{
    return 0;
}
