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

// Packer ReLU a pack / untilize init programs, the modes of the legacy ReluConfig: None; Zero: max(x, 0); MinThreshold:
// x <= t ? 0 : x; MaxThreshold: min(max(x, 0), t). The threshold t is the init's relu_threshold: the 16-bit pattern of
// the packer's float format, as legacy ReluConfig::min_threshold / max_threshold take it (Float16_b: 0x40c0 = 6.0, the
// ReLU6 clamp). The legacy pack_relu_config is sticky state beside the inits; here every pack / untilize init programs
// the ReLU of its op, on both architectures.
enum class Relu : std::uint8_t { None, Zero, MinThreshold, MaxThreshold };

namespace detail {
// The packed ReLU config the LLK inits take (ReluConfig::from_packed: mode in the low bits, threshold in the high
// half).
template <Relu relu, std::uint32_t relu_threshold>
constexpr std::uint32_t relu_config() {
    static_assert(relu_threshold < (1u << 16), "relu_threshold: a 16-bit float pattern.");
    static_assert(
        relu_threshold == 0 || relu == Relu::MinThreshold || relu == Relu::MaxThreshold,
        "relu_threshold applies to Relu::MinThreshold / MaxThreshold only.");
    return static_cast<std::uint32_t>(relu) | (relu_threshold << 16);
}

// Output operand checks shared by pack_init / pack_tile / pack_block.
template <DataFormat Format, TensorShape Shape>
constexpr void pack_check() {
    static_assert(is_legal_tile_shape(Shape), "pack: illegal output tile shape.");
    static_assert(
        llk_tile_supported<Format, Shape>(),
        "pack: sub-32-row (partial-height) block-float tiles are not supported on the BH compute datapath; "
        "use a full 32-row tile.");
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
 * No uninit. Float16_b, an MX format, or Float32 at a 32-bit Dest. Restores the pass-through packer edge mask if a reduce_init
 * programmed one. Blackhole: programs the packer ReLU `relu` (the legacy pack_relu_config(ReluConfig::zero() / none())
 * before the pack), so the ReLU of an earlier init never carries into this one.
 *
 * | Param Type | Name                | Description                                       | Type        | Valid Range        | Required |
 * |------------|---------------------|---------------------------------------------------|-------------|--------------------|----------|
 * | Template   | relu                | Packer ReLU                                       | Relu        | None, Zero, MinThreshold, MaxThreshold | False |
 * | Template   | relu_threshold      | Threshold of the threshold modes (16-bit float pattern) | uint32_t | 0 unless a threshold mode | False |
 * | Template   | Format / Shape      | Output L1 format + geometry (deduced)             | DataFormat/TensorShape | Quasar: Float16_b, MX, Float32 (32-bit Dest) | True |
 * | Function   | out                 | Output operand (e.g. DataflowBuffer::back)        | LLKOperand  | N/A                | True     |
 */
// clang-format on
template <Relu relu = Relu::None, std::uint32_t relu_threshold = 0, DataFormat Format, TensorShape Shape>
ALWI void pack_init(LLKOperand<Format, Shape> out) {
    detail::pack_check<Format, Shape>();
    PACK((llk_pack_init<
          LLKOperand<Format, Shape>::descriptor,
          DST_ACCUM_MODE,
          PackMode::Default,
          false /*zero_output*/,
          false /*skip_addrmod_config*/,
          false /*skip_packer_strides*/,
          detail::relu_config<relu, relu_threshold>()>(1 /*num_tiles*/, out.l1_address)));
}

// clang-format off
/**
 * Id-free pack. Copies one tile from DST to output tile `itile` of `out`. Formats and geometry were programmed at
 * pack_init. Blackhole: the pack address is `tile_address(out, itile)` (out.l1_address is the buffer base); uses
 * out-of-order (absolute) addressing and does not auto-advance an internal fifo pointer like legacy pack_tile does.
 * Quasar: L1 tile out.entry_idx + itile * out.stride_tiles, relative to the pack_init's base, so `out` must be based
 * where the last pack_init programmed: re-init before packing to another buffer (an LLK-assert build checks this).
 *
 * | Param Type | Name | Description | Type | Valid Range | Required |
 * |------------|------|-------------|------|-------------|----------|
 * | Template | Format    | Output buffer L1 data format (deduced from LLKOperand) | DataFormat  |         | True |
 * | Template | Shape     | Output tile geometry (deduced from LLKOperand)         | TensorShape |         | True |
 * | Function | out       | The output L1 operand (its base = the pack_init's)     | LLKOperand  |         | True |
 * | Function | itile     | Index of the output tile within `out`, relative to its base | uint32_t | N/A   | True |
 * | Function | ifrom_dst | Tile index in the DST register                         | uint32_t   | Must be less than the acquired size of DST REG | True |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
ALWI void pack_tile(LLKOperand<Format, Shape> out, std::uint32_t itile, std::uint32_t ifrom_dst) {
    detail::pack_check<Format, Shape>();
    LLK_CHECK_INIT_BASE(PACK, PACK0, out);
    // out_of_order_output=true: pack to the absolute address (no fifo_wr_tile_ptr bump).
    PACK((llk_pack<
          LLKOperand<Format, Shape>::descriptor,
          DST_ACCUM_MODE,
          /*out_of_order_output=*/true,
          PackMode::Default>(ifrom_dst, detail::tile_address(out, itile))));
}

// clang-format off
/**
 * Id-free block pack of a ct_dim x rt_dim block (loop form of pack_tile): DST[ifrom_dst + i] -> output tile
 * start_out_tile + i, i < ct_dim * rt_dim. Quasar: the block must fit one Dest section (static_assert). No tails: the
 * block divides the full dim, so every block op covers the same tile count.
 * Quasar: a block form needs adjacent tiles (stride_tiles == 1, asserted), also for one tile: on a STRIDED side shared
 * by several threads loop the tile form over the tiles of each reserve, or bind the side BLOCKED.
 *
 * | Param Type | Name                | Description                                  | Type       | Valid Range | Required |
 * |------------|---------------------|----------------------------------------------|------------|-------------|----------|
 * | Template   | ct_dim / rt_dim     | Block columns / rows (tiles)                 | uint32_t   | ct_dim * rt_dim <= acquired DST size | True |
 * | Function   | out                 | Output operand                               | LLKOperand | N/A         | True     |
 * | Function   | ifrom_dst           | First DST tile                               | uint32_t   | N/A         | True     |
 * | Function   | start_out_tile      | First output tile within out                 | uint32_t   | N/A         | False    |
 */
// clang-format on
template <std::uint32_t ct_dim, std::uint32_t rt_dim, DataFormat Format, TensorShape Shape>
ALWI void pack_block(LLKOperand<Format, Shape> out, std::uint32_t ifrom_dst, std::uint32_t start_out_tile = 0) {
    static_assert(llk_block_fits_dest<DST_ACCUM_MODE, ct_dim * rt_dim>(), "pack_block: block exceeds Dest");
    LLK_ASSERT(detail::contiguous(out), "pack_block: contiguous out only");
    for (std::uint32_t i = 0; i < ct_dim * rt_dim; ++i) {
        experimental::pack_tile(out, start_out_tile + i, ifrom_dst + i);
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

// clang-format off
/**
 * No-op pack: a packer op that writes nothing to L1 and leaves Dest as it is. Use it between reserve_back and
 * push_back on a buffer that is not packed, e.g. to publish tiles another view of the same L1 was packed into:
 * Quasar needs a packer op between every reserve and push (TEN-4746). Not needed when a real pack of the buffer
 * already ran in between. No init of its own, but on Quasar some pack init (compute_kernel_hw_startup counts) must
 * have run. Blackhole: emits nothing.
 *
 * | Param Type | Name | Description                                                 | Type       | Valid Range | Required |
 * |------------|------|-------------------------------------------------------------|------------|-------------|----------|
 * | Function   | op   | The reserved buffer (e.g. DataflowBuffer::back); not written | LLKOperand | N/A         | True     |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
ALWI void pack_nop(LLKOperand<Format, Shape> op) {
    PACK((llk_pack_nop(op.l1_address)));
}

}  // namespace experimental
}  // namespace ckernel
