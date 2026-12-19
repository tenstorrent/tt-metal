// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The per-tile pack of a CB output, llk_pack_block's fallback; the includer provides DST_SYNC_MODE and pack_dst_format.

#include <cstdint>

#include "llk_pack.h"
#include "sanitizer/api.h"

// Some CB of the kernel unpacks to DEST (LLK_UNPACK_TO_DEST_ANY of the JIT or the test shim); without it, assume one does.
#if defined(LLK_UNPACK_TO_DEST_ANY)
inline constexpr bool llk_pack_u2d = LLK_UNPACK_TO_DEST_ANY != 0;
#else
inline constexpr bool llk_pack_u2d = true;
#endif

namespace ckernel::packer
{
template <>
inline constexpr bool pack_reconfig_u2d<DstSync::SyncHalf> = llk_pack_u2d;
template <>
inline constexpr bool pack_strides_u2d<PackMode::Default> = llk_pack_u2d;
} // namespace ckernel::packer

// The block forms write the destination by bytes under full DEST sync only: under half sync the earlier pack start costs
// the unpackers L1 bank grants in latency-bound kernels.
template <PackMode pack_mode>
inline constexpr bool llk_pack_rmw_tile = DST_SYNC_MODE == DstSync::SyncFull && pack_mode == PackMode::Default;

// The per-tile pack writes the destination with the WRCFG form under both syncs.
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

// llk_pack_init_live for this kernel: CBs of different widths keep the full init at half sync with fp32 DEST and an unpack to
// DEST, the contention class, and a kernel bound by the kernel config buffer (pack_size_mode) keeps it. dep: a template argument
// of the caller.
template <auto dep, bool is_fp32_dest_acc_en, DstSync sync = DST_SYNC_MODE>
constexpr bool llk_pack_init_live_kernel()
{
    return !ckernel::packer::pack_size_mode<sync> && ckernel::packer::llk_pack_init_live<dep, sync>(pack_src_format, pack_dst_format) &&
           (ckernel::packer::llk_pack_width_single(pack_src_format, pack_dst_format) ||
            !(is_fp32_dest_acc_en && sync == DstSync::SyncHalf && ckernel::packer::pack_reconfig_u2d<sync>));
}

// The compute API's default init of an output (metal llk_pack_init, the tt-llk pack API shim). counted: the call passed a
// tile count, so it may write a MOP other than hw_configure's one-tile MOP (pack_mop_dirty); a kernel whose inits pass neither a
// count above one, zero output nor another pack mode never writes the flag, which then folds.
template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool counted, bool is_fp32_dest_acc_en, bool absent_geom = false>
__attribute__((always_inline)) inline void llk_pack_init_of_output_inl(
    const std::uint32_t output_id, const std::uint32_t num_tiles, const bool is_input_8bit_format, const std::uint32_t geom_id = 0)
{
    // absent_geom: an absent output, the format of output_id and the tile geometry of geom_id.
    const std::uint32_t g          = absent_geom ? geom_id : output_id;
    const std::uint32_t face_r_dim = pack_tile_face_r_dim[g];
    const std::uint32_t tile_c_dim = pack_tile_c_dim[g];
    const std::uint32_t num_faces  = pack_tile_num_faces[g];
    LLK_ASSERT(counted || num_tiles == 1, "an uncounted init packs one tile");
    if constexpr (zero_output || pack_mode != PackMode::Default)
    {
        ckernel::packer::pack_mop_dirty = true;
    }
    else if constexpr (counted)
    {
        if (num_tiles != 1)
        {
            ckernel::packer::pack_mop_dirty = true;
        }
    }
    if constexpr (pack_mode == PackMode::Default && llk_pack_init_live_kernel<pack_mode, is_fp32_dest_acc_en>())
    {
        if (!LLK_PACK_OTHER_PROGRAM_ACTIVE())
        {
            constexpr std::uint32_t live =
                ckernel::packer::LLK_PACK_INIT_LIVE |
                (ckernel::packer::llk_pack_mop_live<pack_mode, DST_SYNC_MODE>(pack_src_format, pack_dst_format, pack_tile_face_r_dim, pack_tile_num_faces)
                     ? ckernel::packer::LLK_PACK_INIT_LIVE_MOP
                     : 0) |
                (ckernel::packer::llk_pack_width_single(pack_src_format, pack_dst_format) ? 0 : ckernel::packer::LLK_PACK_INIT_LIVE_WIDTHS);
            llk_pack_init_impl<pack_mode, zero_output, true /*skip_addrmod_config*/, skip_packer_strides, live>(
                pack_src_format[output_id], face_r_dim, tile_c_dim, num_faces, num_tiles, is_input_8bit_format);
            return;
        }
    }
    llk_pack_init_impl<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides>(
        pack_src_format[output_id], face_r_dim, tile_c_dim, num_faces, num_tiles, is_input_8bit_format);
}

// One out-of-line unit, for a kernel bound by the kernel config buffer; the compute API inlines the _inl form otherwise.
template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool counted, bool is_fp32_dest_acc_en>
inline void llk_pack_init_of_output(const std::uint32_t output_id, const std::uint32_t num_tiles, const bool is_input_8bit_format)
{
    llk_pack_init_of_output_inl<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, counted, is_fp32_dest_acc_en>(
        output_id, num_tiles, is_input_8bit_format);
}

// After the compute API's hw_configure: where the kernel's default inits keep its program, its address modes, X counter and,
// with llk_pack_mop_live, one-tile MOP.
template <bool is_fp32_dest_acc_en>
inline void llk_pack_hw_configure_live(const std::uint32_t face_r_dim, const std::uint32_t tile_c_dim, const std::uint32_t num_faces)
{
    if constexpr (llk_pack_init_live_kernel<is_fp32_dest_acc_en, is_fp32_dest_acc_en>())
    {
        if (!LLK_PACK_OTHER_PROGRAM_ACTIVE())
        {
            _llk_pack_configure_addrmod_<PackMode::Default>();
            if constexpr (ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(
                              pack_src_format, pack_dst_format, pack_tile_face_r_dim, pack_tile_num_faces))
            {
                _llk_pack_mop_config_<PackMode::Default, false /*zero_output*/>(face_r_dim, tile_c_dim, num_faces, 1 /*num_tiles*/);
            }
            TTI_SETADCXX(p_setadc::PAC, FACE_C_DIM - 1, 0x0);
        }
    }
}

// llk_pack_pre_dst_write runs for this kernel's per-tile packs only where llk_pack_rmw_per_tile holds; it is false: the
// destination write of the plain per-tile pack.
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

// size: a kernel bound by the kernel config buffer (LLK_SIZE_MODE) takes the destination write of the plain per-tile
// pack.
template <bool is_fp32_dest_acc_en, PackMode pack_mode = PackMode::Default, bool w_invalidate = true, bool size = false>
inline void llk_pack_impl(std::uint32_t tile_index, std::uint32_t pack_tile_addr)
{
    // A specialization of llk_pack_rmw_per_tile that turns the byte-wise form on for a kernel also asserts the Z invariant of _llk_pack_'s skip_z_reset for it.
    constexpr bool rmw = llk_pack_rmw_per_tile<is_fp32_dest_acc_en, pack_mode> && !size;
    _llk_pack_<DST_SYNC_MODE, is_fp32_dest_acc_en, pack_mode, false, rmw, w_invalidate, rmw>(tile_index, pack_tile_addr);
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
