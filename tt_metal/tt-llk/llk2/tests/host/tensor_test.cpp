// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-INFRA-TENSOR (CONTRACT.md §2): the normative numbers and type rules of tensor/tensor.h (T#types, T#shape,
// T#build, T#views, T#runtime, T#owner, T#helpers). Compiling is the test.

#include "tensor/tensor.h"

#include <cstdint>
#include <type_traits>

using namespace llk;

namespace
{

// tile_bytes (T#helpers table)
static_assert(tile_bytes(DataFormat::Float32, default_tile_datums) == 4096);
static_assert(tile_bytes(DataFormat::Float16_b, default_tile_datums) == 2048);
static_assert(tile_bytes(DataFormat::Bfp8_b, default_tile_datums) == 1088);
static_assert(tile_bytes(DataFormat::Bfp4_b, default_tile_datums) == 576);
static_assert(tile_bytes(DataFormat::Bfp2_b, default_tile_datums) == 320);
static_assert(datum_bits(DataFormat::Float32) == 32 && datum_bits(DataFormat::Float16_b) == 16 && datum_bits(DataFormat::Bfp8_b) == 8);
static_assert(is_bfp(DataFormat::Bfp8_b) && !is_bfp(DataFormat::Float16_b));

// rank 6, outermost first; strides in datums (T#shape: 64 x 96 -> 3072, 1024, 512, 256, 16, 1)
static_assert(tensor_rank == 6);
inline constexpr const auto& s64x96 = l1_spec<64, 96, DataFormat::Float16_b>;
static_assert(s64x96.shape.sizes[TileY] == 2 && s64x96.shape.sizes[TileX] == 3);
static_assert(
    s64x96.shape.strides[TileY] == 3072 && s64x96.shape.strides[TileX] == 1024 && s64x96.shape.strides[FaceY] == 512 && s64x96.shape.strides[FaceX] == 256 &&
    s64x96.shape.strides[DatumY] == 16 && s64x96.shape.strides[DatumX] == 1);
static_assert(tile_count(s64x96.shape) == 6 && has_default_tiles(s64x96.shape) && is_contiguous(s64x96.shape));
static_assert(s64x96.storage == Storage::L1 && s64x96.thread == Thread::None && s64x96.exu == Exu::None, "owner at birth: nobody");

// Dest strides equal L1's for 32x32 tiles; dest_rows
inline constexpr const auto& d64x96 = dst_spec<64, 96, DataFormat::Float16_b>;
static_assert(d64x96.storage == Storage::Dest);
static_assert(equal(d64x96.shape.strides, s64x96.shape.strides));
static_assert(dest_rows(d64x96) == 6 * 64, "6 tiles of 64 Dest rows");

// one object per spec value: equal specs are one type
static_assert(&l1_spec<64, 96, DataFormat::Float16_b> == &s64x96);
inline constexpr const auto& owned = owned_by<s64x96, Thread::Unpack, Exu::Unpacker>;
static_assert(&owned_by<owned, Thread::Unpack, Exu::Unpacker> == &owned, "re-owning twice is once");
static_assert(owned.thread == Thread::Unpack && owned.exu == Exu::Unpacker && same_except_owner(owned, s64x96));

// a Tensor with neither run-time size nor release is one address
static_assert(sizeof(Tensor<s64x96>) == 4);
using T0 = decltype(l1_tensor<64, 96, DataFormat::Float16_b>(0));
static_assert(std::is_same_v<T0, Tensor<s64x96>>);
static_assert(
    std::is_same_v<decltype(as_owned<Thread::Math, Exu::Fpu>(as_owned<Thread::Math, Exu::Fpu>(T0(0)))), decltype(as_owned<Thread::Math, Exu::Fpu>(T0(0)))>);

// run-time sizes: the spec holds the bound and a mark
inline constexpr const auto& rc = runtime_cols<l1_spec<32, 8 * 32, DataFormat::Float16_b>>;
static_assert(is_runtime_size(rc, TileX) && !is_runtime_size(rc, TileY) && has_runtime_size(rc) && rc.shape.sizes[TileX] == 8);
static_assert(sizeof(Tensor<rc>) > 4, "a run-time size is held by the Tensor");

// views: L1 only, length in the type, parent's format and owner, NoRelease
inline constexpr const auto& wide = l1_spec<96, 512, DataFormat::Float16_b>; // [3, 16]
inline constexpr const auto& win  = narrowed_spec<wide, Cols, 4>;
static_assert(win.shape.sizes[TileX] == 4 && win.shape.sizes[TileY] == 3 && win.format == wide.format);
static_assert(!is_contiguous(win.shape) && has_dense_tile_rows(win.shape), "a window has dense tile rows, is not contiguous");
static_assert(tile_row_step(win.shape) == 16, "a window's row step is the parent's width in tiles");

// row-major L1 tensors (D-01)
inline constexpr const auto& rm = l1_row_major_spec<64, 128, DataFormat::Float16_b>;
static_assert(is_row_major(rm.shape) && !is_row_major(l1_spec<64, 128, DataFormat::Float16_b>.shape));
static_assert(rm.shape.strides[DatumX] == 1 && rm.shape.strides[DatumY] == 128, "row-major: a datum row is the full width");

} // namespace

// R-047: a view's address is the parent's plus start * tiles_per_element * tile_bytes
static_assert(cols<4>(l1_tensor<96, 512, DataFormat::Float16_b>(0x10000), 2).address == 0x10000 + 2 * 2048);
static_assert(row(l1_tensor<96, 512, DataFormat::Float16_b>(0x10000), 1).address == 0x10000 + 16 * 2048);
static_assert(tile(row(l1_tensor<96, 512, DataFormat::Float16_b>(0x10000), 1), 3).address == 0x10000 + 19 * 2048);
