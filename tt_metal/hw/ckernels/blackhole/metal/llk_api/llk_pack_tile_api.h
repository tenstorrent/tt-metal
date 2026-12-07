// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_matmul_forms.h"
#include "llk_pack_common_api.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK PACK
 *************************************************************************/

/**
 * @brief No-op pack-side ordering primitive; present only for API parity with Quasar.
 *
 * WH/BH have no pack-side WAIT/PUSH ordering requirement, so this has no functional role in a kernel. It
 * exists only so the shared compute-API dummy_pack() resolves on every architecture; on Quasar the same
 * call is a required TEN-4746 drain primitive (see that arch's llk_pack_tile_api.h).
 *
 * @param pack_output  The output dataflow buffer identifier (unused).
 */
inline void llk_pack_dummy([[maybe_unused]] const std::uint32_t pack_output) {}

#include "llk_pack_block_tile.h"

// counted: the call passed a tile count (llk_pack_init_of_output).
// absent_geom: an absent output (llk_pack_init_body_absent_output): the format of output_id, the tile geometry of geom_id (the absent
// output itself, read at run time so the init keeps sharing the out-of-line MOP config).
template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool counted, bool absent_geom = false>
__attribute__((always_inline)) inline void llk_pack_init_body_of_output_inl(
    const std::uint32_t output_id, const std::uint32_t num_tiles, const std::uint32_t input_operand, const std::uint32_t geom_id = 0) {
    if constexpr (!skip_addrmod_config) {
        LLK_ASSERT_BLOCK(are_packers_configured_correctly(pack_src_format[output_id], pack_dst_format[output_id]));
    }

    // For pack with tilize enabled, check if the original input format is 8-bit.
    // 8-bit datums (Int8, UInt8, Fp8_e4m3, Lf8) do not require the tilize workaround on Blackhole.
    bool is_input_8bit_format = false;
    if constexpr (pack_mode == PackMode::Tilize) {
        is_input_8bit_format = IS_8BIT_FORMAT(static_cast<std::uint32_t>(unpack_src_format[input_operand]));
    }
    if constexpr (LLK_SIZE_MODE && !absent_geom) {
        llk_pack_init_of_output<
            pack_mode,
            zero_output,
            skip_addrmod_config,
            skip_packer_strides,
            counted,
            DST_ACCUM_MODE>(output_id, num_tiles, is_input_8bit_format);
    } else {
        llk_pack_init_of_output_inl<
            pack_mode,
            zero_output,
            skip_addrmod_config,
            skip_packer_strides,
            counted,
            DST_ACCUM_MODE,
            absent_geom>(output_id, num_tiles, is_input_8bit_format, geom_id);
    }
}

// A kernel bound by the kernel config buffer (LLK_SIZE_MODE) keeps the default init as one out-of-line unit.
template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool counted>
inline void llk_pack_init_body_of_output_sized(
    const std::uint32_t output_id, const std::uint32_t num_tiles, const std::uint32_t input_operand) {
    llk_pack_init_body_of_output_inl<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, counted>(
        output_id, num_tiles, input_operand);
}

template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool counted>
__attribute__((always_inline)) inline void llk_pack_init_body_of_output(
    const std::uint32_t output_id, const std::uint32_t num_tiles, const std::uint32_t input_operand) {
    if constexpr (LLK_SIZE_MODE) {
        llk_pack_init_body_of_output_sized<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, counted>(
            output_id, num_tiles, input_operand);
    } else {
        llk_pack_init_body_of_output_inl<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, counted>(
            output_id, num_tiles, input_operand);
    }
}

template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool counted>
__attribute__((noinline, cold)) void llk_pack_init_body_absent_output(
    const std::uint32_t geom_id, const std::uint32_t num_tiles, const std::uint32_t input_operand) {
    if constexpr (llk_pack_first_valid_output() >= 0) {
        llk_pack_init_body_of_output_inl<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, counted, true>(
            llk_pack_first_valid_output(), num_tiles, input_operand, geom_id);
    }
}

template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool counted>
__attribute__((always_inline)) inline void llk_pack_init_body(
    const std::uint32_t pack_output, const std::uint32_t num_tiles, const std::uint32_t input_operand) {
    // TODO (https://github.com/tenstorrent/tt-metal/issues/18948): Revisit for narrow_tile
    const std::uint32_t output_id = get_output_id(pack_output);
    // Formats reach the packer only through the strides; an absent output takes the first valid output's format and the default tile's dims.
    if constexpr (!skip_packer_strides) {
        if (llk_pack_output_absent(output_id)) {
            llk_pack_init_body_absent_output<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, counted>(
                output_id, num_tiles, input_operand);
            return;
        }
    }
    llk_pack_init_body_of_output<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, counted>(
        output_id, num_tiles, input_operand);
}

template <
    PackMode pack_mode = PackMode::Default,
    bool zero_output = false,
    bool skip_addrmod_config = false,
    bool skip_packer_strides = false>
inline void llk_pack_init(
    const std::uint32_t pack_output, const std::uint32_t num_tiles, const std::uint32_t input_operand) {
    llk_pack_init_body<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, true /*counted*/>(
        pack_output, num_tiles, input_operand);
}

// input_operand is only consumed by the Blackhole tilize workaround. Keep the common non-tilize API
// architecture-agnostic without giving the input CB id a default value.
template <
    PackMode pack_mode = PackMode::Default,
    bool zero_output = false,
    bool skip_addrmod_config = false,
    bool skip_packer_strides = false>
inline void llk_pack_init(const std::uint32_t pack_output, const std::uint32_t num_tiles) {
    static_assert(pack_mode != PackMode::Tilize, "PackMode::Tilize requires an explicit input_operand");
    if constexpr (LLK_SIZE_MODE) {
        llk_pack_init<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides>(
            pack_output, num_tiles, 0 /* input_operand unused outside PackMode::Tilize */);
    } else {
        llk_pack_init_body<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, true /*counted*/>(
            pack_output, num_tiles, 0 /* input_operand unused outside PackMode::Tilize */);
    }
}

// One tile: never marks the MOP dirty (that is what lets pack_mop_dirty fold); the counted form with num_tiles != 1 marks it.
template <
    PackMode pack_mode = PackMode::Default,
    bool zero_output = false,
    bool skip_addrmod_config = false,
    bool skip_packer_strides = false>
__attribute__((always_inline)) inline void llk_pack_init(const std::uint32_t pack_output) {
    static_assert(pack_mode != PackMode::Tilize, "PackMode::Tilize requires an explicit input_operand");
    if constexpr (LLK_SIZE_MODE) {
        llk_pack_init<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides>(pack_output, 1 /*num_tiles*/);
    } else {
        llk_pack_init_body<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, false /*counted*/>(
            pack_output, 1 /*num_tiles*/, 0 /* input_operand unused outside PackMode::Tilize */);
    }
}

template <bool is_fp32_dest_acc_en, bool out_of_order_output = false, PackMode pack_mode = PackMode::Default>
inline void llk_pack(std::uint32_t tile_index, std::uint32_t output, std::uint32_t output_tile_index = 0) {
    std::uint8_t output_id = get_output_id(output);

    static_assert(
        !((pack_mode == PackMode::Untilize) && out_of_order_output), "untilize out of order packing is not supported!");

    std::uint32_t pack_tile_addr =
        get_output_tile_address<out_of_order_output, pack_mode>(output_id, output_tile_index);

    LLK_ASSERT_BLOCK(are_packers_configured_correctly(pack_src_format[output_id], pack_dst_format[output_id]));

    LLK_ASSERT(
        (tile_index < get_pack_dest_max_tiles<DST_SYNC_MODE>()),
        "Dst tile exceeds packer destination capacity for the configured W-stride.");

    SAN_HOOK(execute<OperationPack>(
        StateVal<Operand<Exu::Pack>::DestWidth32>(is_fp32_dest_acc_en),
        StateVal<Operand<Exu::Pack>::InputFormat>(pack_src_format[output_id]),
        StateVal<Operand<Exu::Pack>::OutputFormat>(pack_dst_format[output_id]),
        StateVal<Operand<Exu::Pack>::FaceHeight>(get_output_face_r_dim(output_id)),
        StateVal<Operand<Exu::Pack>::TileWidth>(get_output_tile_c_dim(output_id)),
        StateVal<Operand<Exu::Pack>::NumFaces>(get_output_num_faces(output_id)),
        StateDiscard<std::uint32_t>(tile_index),
        StateDiscard<std::uint32_t>(output_tile_index)));

    // joint_sdpa, packing a block of 8+ reserved tiles (its k512 QK row): main's word-wise destination write with its Z reset.
    if constexpr (ckernel::packer::llk_pack_sdpa_joint<static_cast<int>(pack_mode) * 0 + 1>() && !LLK_SIZE_MODE) {
        if (ckernel::packer::pack_sdpa_reserve >= ckernel::packer::LLK_PACK_SDPA_LONG_PUSH_TILES) {
            llk_pack_tile_of_output<is_fp32_dest_acc_en, pack_mode, true, true>(tile_index, pack_tile_addr, output_id);
            return;
        }
    }
    llk_pack_tile_of_output<is_fp32_dest_acc_en, pack_mode, true, LLK_SIZE_MODE>(tile_index, pack_tile_addr, output_id);
}

template <bool is_fp32_dest_acc_en, bool out_of_order_output = false, PackMode pack_mode = PackMode::Default>
inline void llk_matmul_pack(
    std::uint32_t start_tile_index, std::uint32_t output, std::uint32_t ntiles, std::uint32_t output_tile_index = 0) {
    std::uint8_t output_id = get_output_id(output);

    static_assert(
        !((pack_mode == PackMode::Untilize) && out_of_order_output), "untilize out of order packing is not supported!");
    LLK_ASSERT_BLOCK(are_packers_configured_correctly(pack_src_format[output_id], pack_dst_format[output_id]));
    LLK_ASSERT(
        ((start_tile_index + ntiles - 1) < get_pack_dest_max_tiles<DST_SYNC_MODE>()),
        "Dst tile exceeds packer destination capacity for the configured W-stride.");

    SAN_HOOK(execute<OperationPack>(
        StateVal<Operand<Exu::Pack>::DestWidth32>(is_fp32_dest_acc_en),
        StateVal<Operand<Exu::Pack>::InputFormat>(pack_src_format[output_id]),
        StateVal<Operand<Exu::Pack>::OutputFormat>(pack_dst_format[output_id]),
        StateVal<Operand<Exu::Pack>::FaceHeight>(get_output_face_r_dim(output_id)),
        StateVal<Operand<Exu::Pack>::TileWidth>(get_output_tile_c_dim(output_id)),
        StateVal<Operand<Exu::Pack>::NumFaces>(get_output_num_faces(output_id)),
        StateDiscard<std::uint32_t>(start_tile_index),
        StateDiscard<std::uint32_t>(ntiles),
        StateDiscard<std::uint32_t>(output_tile_index)));

    for (std::uint32_t tile_index = start_tile_index; tile_index < start_tile_index + ntiles; tile_index++) {
        std::uint32_t pack_tile_addr =
            get_output_tile_address<out_of_order_output, pack_mode>(output_id, output_tile_index);

        llk_pack_tile_of_output<is_fp32_dest_acc_en, pack_mode, true, LLK_SIZE_MODE>(tile_index, pack_tile_addr, output_id);
    }
}

#include "llk_pack_block.h"
