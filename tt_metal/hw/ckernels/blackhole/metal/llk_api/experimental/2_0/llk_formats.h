// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Blackhole 2.0 operand legality. Quasar has the same predicates (same names) in its own llk_formats.h, so the
// arch-agnostic compute headers (api/compute/experimental/2_0/*.h) check one predicate per rule. Constexpr only:
// included on every TRISC.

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

// Kernel input / pack output formats: any format the host format tables accept.
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_input_format() {
    return true;
}
template <DataFormat F, bool is_fp32_dest_acc_en>
constexpr bool llk_pack_format() {
    return true;
}

// Dest mode: an op may pass its own is_fp32_dest_acc_en.
template <bool is_fp32_dest_acc_en>
constexpr bool llk_dest_mode_supported() {
    return true;
}

// A block of `ntiles` Dest tiles: not checked at compile time on Blackhole.
template <bool is_fp32_dest_acc_en, std::uint32_t ntiles>
constexpr bool llk_block_fits_dest() {
    return true;
}

}  // namespace experimental
}  // namespace ckernel
