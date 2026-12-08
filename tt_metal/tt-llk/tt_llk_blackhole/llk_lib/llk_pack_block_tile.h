// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The per-tile pack of a CB output, llk_pack_block's fallback; the includer provides DST_SYNC_MODE and pack_dst_format.

#include <cstdint>

#include "llk_pack.h"
#include "sanitizer/api.h"

// The block forms write the destination by bytes under full DEST sync only: under half sync the earlier pack start costs
// the unpackers L1 bank grants in latency-bound kernels.
template <PackMode pack_mode>
inline constexpr bool llk_pack_rmw_tile = DST_SYNC_MODE == DstSync::SyncFull && pack_mode == PackMode::Default;

// main's per-tile pack writes the destination with the WRCFG form under both syncs.
// The byte-wise per-tile form (the tests run it through _llk_pack_'s rmw_dest) measured slower than this one on sort and conv1d and
// faster on max pool with indices; production keeps this form until a condition separates them.
template <bool is_fp32_dest_acc_en, PackMode pack_mode>
inline constexpr bool llk_pack_rmw_per_tile = false;

template <std::uint32_t dep>
constexpr DstSync llk_pack_sync_of()
{
    return DST_SYNC_MODE;
}

namespace ckernel::packer
{
template <>
struct llk_pack_pre_format_api<1>
{
    static constexpr bool of(const int cb)
    {
        return llk_pack_pre_format(pack_dst_format[cb]);
    }
};
} // namespace ckernel::packer
// Unified cores, shared by the CB-id API below and the LLKOperand API (experimental/). They take
// already-resolved scalar formats/geometry + the runtime write address; the per-source prologue
// (resolving these from a CB id, or from an MemDescriptor) lives in the callers.
template <
    PackMode pack_mode       = PackMode::Default,
    bool zero_output         = false,
    bool skip_addrmod_config = false,
    bool skip_packer_strides = false,
    std::uint32_t live       = 0>
inline void llk_pack_init_impl(
    const std::uint32_t pack_src_reg_format,
    const std::uint32_t face_r_dim,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const std::uint32_t num_tiles,
    const bool is_input_8bit_format)
{
    // Blackhole's MOP does not take the format at all; set_packer_strides is its only consumer here and
    // reconfig_packer_data_format re-derives that, so a format reconfig between init and execute is legal
    // and must not read as drift.
    SAN_HOOK(init<OperationPack>(
        StateDiscard<std::uint32_t>(pack_src_reg_format),
        StateVal<Operand<Exu::Pack>::FaceHeight>(face_r_dim),
        StateVal<Operand<Exu::Pack>::TileWidth>(tile_c_dim),
        StateVal<Operand<Exu::Pack>::NumFaces>(num_faces),
        StateDiscard<bool>(is_input_8bit_format),
        StateVal<OperationPack::NumTiles>(num_tiles)));

    _llk_pack_init_<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, false, live>(
        pack_src_reg_format, face_r_dim, tile_c_dim, num_faces, num_tiles, is_input_8bit_format);
}

// llk_pack_pre_dst_write runs for this kernel's per-tile packs only where llk_pack_rmw_per_tile holds; it is false: main's destination write.
template <bool is_fp32_dest_acc_en, PackMode pack_mode>
constexpr bool llk_pack_pre_on()
{
    return !is_fp32_dest_acc_en && llk_pack_rmw_per_tile<is_fp32_dest_acc_en, pack_mode> &&
           ckernel::packer::llk_pack_pre_dst_sync<llk_pack_sync_of<static_cast<std::uint32_t>(pack_mode)>()>();
}

// A block pack that writes its destination itself sets the next prediction: the tile after its last, or 0.
template <bool is_fp32_dest_acc_en>
inline void llk_pack_pre_set(const std::uint32_t next)
{
    if constexpr (llk_pack_pre_on<is_fp32_dest_acc_en, PackMode::Default>())
    {
        ckernel::packer::pack_pre_next = next;
    }
}

// size: a kernel bound by the kernel config buffer (LLK_SIZE_MODE) takes main's destination write.
template <bool is_fp32_dest_acc_en, PackMode pack_mode = PackMode::Default, bool w_invalidate = true, bool size = false>
inline void llk_pack_impl(std::uint32_t tile_index, std::uint32_t pack_tile_addr)
{
    _llk_pack_<DST_SYNC_MODE, is_fp32_dest_acc_en, pack_mode, false, llk_pack_rmw_per_tile<is_fp32_dest_acc_en, pack_mode> && !size, w_invalidate>(
        tile_index, pack_tile_addr);
}

template <bool is_fp32_dest_acc_en, PackMode pack_mode, bool w_invalidate = true, bool size = false>
inline void llk_pack_tile_of_output(std::uint32_t tile_index, std::uint32_t pack_tile_addr, [[maybe_unused]] const std::uint8_t output_id)
{
    // The kernel's one output (llk_pack_one_output): its next tile follows this one, and a half-sync release writes it ahead
    // (llk_pack_pre_dst_write).
    if constexpr (llk_pack_pre_on<is_fp32_dest_acc_en, pack_mode>() && !size)
    {
        const std::uint32_t pre        = ckernel::packer::pack_pre_next;
        ckernel::packer::pack_pre_next = pack_tile_addr + get_local_cb_interface(output_id).fifo_page_size;
        if (tile_index == 0 && pre == (pack_tile_addr | ckernel::packer::LLK_PACK_PRE_WRITTEN))
        {
            ckernel::ckernel_template::run();
            return;
        }
    }
    llk_pack_impl<is_fp32_dest_acc_en, pack_mode, w_invalidate, size>(tile_index, pack_tile_addr);
}
