// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Blackhole 2.0 operand legality. Quasar has the same predicates (same names) in its own llk_formats.h, so the
// arch-agnostic compute headers (api/compute/experimental/2_0/*.h) check one predicate per rule. Rules that only
// restrict Quasar are static_asserts in Quasar's per-op LLK files instead. Constexpr only: included on every TRISC.

#include <cstdint>

#include "api/compute/experimental/2_0/internal/llk_descriptor.h"

namespace ckernel {
namespace experimental {

// Src path (unpack to SrcA): SrcA is 19 bits wide, so a 32-bit register format (Float32 at fp32 Dest, Int32,
// UInt32) cannot take it.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_src_path_format() {
    return !is_unpack_to_dest<F, is_fp32_dest_acc_en>();
}

// Direct path (unpack straight into Dest): the LLK unpacks to Dest only for a 32-bit register format.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_direct_path_format() {
    return is_unpack_to_dest<F, is_fp32_dest_acc_en>();
}

// Tile shapes the datapath handles for format F: sub-32-row (partial-height) block-float tiles produce garbage.
template <DataFormat F, TensorShape S>
constexpr bool llk_tile_supported() {
    return !(is_block_float_format(F) && is_partial_height(S));
}

// A block of `ntiles` Dest tiles fits one Dest section.
template <bool is_fp32_dest_acc_en, std::uint32_t ntiles>
constexpr bool llk_block_fits_dest() {
    return ntiles <= get_dest_max_tiles<DST_SYNC_MODE, is_fp32_dest_acc_en, DstTileShape::Tile32x32>();
}

// Matmul in0 / in1 tile-shape pair and output block the LLK supports.
template <TensorShape S0, TensorShape S1, std::uint32_t ct_dim, std::uint32_t rt_dim, std::uint32_t kt_dim>
constexpr bool llk_matmul_supported() {
    return true;
}

}  // namespace experimental
}  // namespace ckernel
