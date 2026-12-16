// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "experimental/2_0/llk_formats.h"  // per-arch operand legality (llk_*_format)

#ifdef TRISC_PACK
#include "experimental/2_0/llk_pack_tile.h"
#include "llk_pack_common_api.h"  // llk_pack_reconfig_l1_acc
#endif

namespace ckernel {
namespace experimental {

// Packer ReLU applied by pack_init's packer config: None, or Zero (max(x, 0)). Zero is Quasar only.
enum class Relu : std::uint8_t { None, Zero };

namespace detail {
// Output operand checks shared by pack_init / pack_tile / pack_block.
template <bool is_fp32_dest_acc_en, DataFormat Format, TensorShape Shape>
constexpr void pack_check() {
    static_assert(
        llk_pack_format<Format, is_fp32_dest_acc_en>(),
        "pack: unsupported output format (Quasar: Float16_b, or Float32 at a 32-bit Dest).");
    static_assert(is_legal_tile_shape(Shape), "pack: illegal output tile shape.");
    static_assert(
        llk_tile_supported<Format, Shape>(),
        "pack: sub-32-row (partial-height) block-float tiles are not supported on the BH compute datapath; "
        "use a full 32-row tile.");
    static_assert(llk_dest_mode_supported<is_fp32_dest_acc_en>(), "pack: Dest mode is kernel-wide (DST_ACCUM_MODE)");
}
}  // namespace detail

// clang-format off
/**
 * Id-free pack init. Takes an output LLKOperand (L1 format + geometry as NTTPs); the DST register format is derived
 * inside the LLK from the L1 format. Sub-32-row (partial-height) block-float tiles are not supported (compile-time
 * rejected).
 *
 * Quasar: pack TRISC programs the Pack0 buffer descriptor at out's base, the packer input format (Float32 with a
 * 32-bit Dest), the packer ReLU `relu`, L1 accumulation off, and the one-tile pack MOP. out's base is the DFB ring
 * base, so one init serves every back() of the ring. Re-init when another op ran in between (Quasar rule) and before
 * packing to a different output: pack uses one fixed buffer descriptor, so the last pack_init picks the output base.
 * No uninit. Float16_b, or Float32 at a 32-bit Dest. Blackhole: relu must be None.
 *
 * | Param Type | Name                | Description                                       | Type        | Valid Range        | Required |
 * |------------|---------------------|---------------------------------------------------|-------------|--------------------|----------|
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode                         | bool        | DST_ACCUM_MODE (Quasar) | False    |
 * | Template   | relu                | Packer ReLU                                       | Relu        | None, Zero (Quasar) | False    |
 * | Template   | Format / Shape      | Output L1 format + geometry (deduced)             | DataFormat/TensorShape | Quasar: Float16_b, Float32 (32-bit Dest) | True |
 * | Function   | out                 | Output operand (e.g. DataflowBuffer::back)        | LLKOperand  | N/A                | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, Relu relu = Relu::None, DataFormat Format, TensorShape Shape>
ALWI void pack_init(LLKOperand<Format, Shape> out) {
    detail::pack_check<is_fp32_dest_acc_en, Format, Shape>();
    PACK(
        (llk_pack_init < LLKOperand<Format, Shape>::descriptor,
         is_fp32_dest_acc_en,
         PackMode::Default,
         false /*zero_output*/,
         false /*skip_addrmod_config*/,
         false /*skip_packer_strides*/,
         relu == Relu::Zero > (1 /*num_tiles*/, out.l1_address)));
}

// clang-format off
/**
 * Id-free pack. Copies one tile from DST to output tile `itile` of `out`. Formats and geometry were programmed at
 * pack_init. Blackhole: the pack address is `tile_address(out, itile)` (out.l1_address is the buffer base); uses
 * out-of-order (absolute) addressing and does not auto-advance an internal fifo pointer like legacy pack_tile does.
 * Quasar: L1 tile out.entry_idx + itile * out.stride_tiles, relative to the pack_init's base.
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | is_fp32_dest_acc_en | fp32 dest-accumulate mode                          | bool        |         | False |
 * | Template | Format    | Output buffer L1 data format (deduced from LLKOperand) | DataFormat  |         | True |
 * | Template | Shape     | Output tile geometry (deduced from LLKOperand)         | TensorShape |         | True |
 * | Function | out       | The output L1 operand (its base = the pack_init's)     | LLKOperand  |         | True |
 * | Function | itile     | Index of the output tile within `out`, relative to its base | uint32_t | N/A   | True |
 * | Function | ifrom_dst | Tile index in the DST register                         | uint32_t   | Must be less than the acquired size of DST REG | True |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE, DataFormat Format, TensorShape Shape>
ALWI void pack_tile(LLKOperand<Format, Shape> out, std::uint32_t itile, std::uint32_t ifrom_dst) {
    detail::pack_check<is_fp32_dest_acc_en, Format, Shape>();
    // out_of_order_output=true: pack to the absolute address (no fifo_wr_tile_ptr bump).
    PACK((llk_pack<
          LLKOperand<Format, Shape>::descriptor,
          is_fp32_dest_acc_en,
          /*out_of_order_output=*/true,
          PackMode::Default>(ifrom_dst, detail::tile_address(out, itile))));
}

// clang-format off
/**
 * Id-free block pack of a ct_dim x rt_dim block (loop form of pack_tile): DST[ifrom_dst + i] -> output tile
 * start_out_tile + i, i < ct_dim * rt_dim. Quasar: the block must fit one Dest section (static_assert). No tails: the
 * block divides the full dim, so every block op covers the same tile count.
 *
 * | Param Type | Name                | Description                                  | Type       | Valid Range | Required |
 * |------------|---------------------|----------------------------------------------|------------|-------------|----------|
 * | Template   | ct_dim / rt_dim     | Block columns / rows (tiles)                 | uint32_t   | ct_dim * rt_dim <= acquired DST size | True |
 * | Template   | is_fp32_dest_acc_en | fp32 dest-accumulate mode                    | bool       |             | False    |
 * | Function   | out                 | Output operand                               | LLKOperand | N/A         | True     |
 * | Function   | ifrom_dst           | First DST tile                               | uint32_t   | N/A         | True     |
 * | Function   | start_out_tile      | First output tile within out                 | uint32_t   | N/A         | False    |
 */
// clang-format on
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    DataFormat Format,
    TensorShape Shape>
ALWI void pack_block(LLKOperand<Format, Shape> out, std::uint32_t ifrom_dst, std::uint32_t start_out_tile = 0) {
    static_assert(llk_block_fits_dest<is_fp32_dest_acc_en, ct_dim * rt_dim>(), "pack_block: block exceeds Dest");
    for (std::uint32_t i = 0; i < ct_dim * rt_dim; ++i) {
        experimental::pack_tile<is_fp32_dest_acc_en>(out, start_out_tile + i, ifrom_dst + i);
    }
}

// clang-format off
/**
 * Packer L1 accumulation on/off: the one runtime reconfig of the 2.0 API (pack_init turns it off on Quasar). In a
 * loop over N partial results the first pack overwrites and packs 1..N-1 accumulate, so it toggles mid-op.
 *
 * | Param Type | Name   | Description                               | Type | Valid Range | Required |
 * |------------|--------|-------------------------------------------|------|-------------|----------|
 * | Function   | enable | true: packs add into L1; false: overwrite | bool | N/A         | True     |
 */
// clang-format on
ALWI void pack_reconfig_l1_acc(bool enable) { PACK((llk_pack_reconfig_l1_acc(enable))); }

}  // namespace experimental
}  // namespace ckernel
