// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sanitizer/api.h"
#include "internal/circular_buffer_interface.h"
#include "ckernel.h"
#include "ckernel_globals.h"
#include "llk_assert.h"
#include "llk_fp32_dest_acc.h"
#include "llk_outputs.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "llk_io_pack.h"
#include "llk_kernel_flags.h"
#include "llk_pack_block_tile.h"
#include "llk_copy_kernel.h"

namespace ckernel::packer {
template <>
struct llk_pack_copy_api<1> {
    static constexpr bool value = LLK_COPY_KERNEL;
};
}  // namespace ckernel::packer

namespace ckernel::packer {
template <>
inline constexpr bool pack_size_mode<DST_SYNC_MODE> = LLK_SIZE_MODE;
template <>
inline constexpr bool pack_reconfig_nc<0> = !LLK_SIZE_MODE && llk_pack_all_out32(pack_dst_format);
}  // namespace ckernel::packer

/*************************************************************************
 * LLK PACK COMMON
 *************************************************************************/

// Back at the kernel's own mode: a reconfigure at the other mode wrote that mode's exponent threshold, and where every pack CB shares one
// threshold the skip masks drop the write, so the stale word would stay. Write the shared one again.
// late_eval only makes the body dependent (it is never set): the threshold reads the fast tilize and untilize link tags, which the kernel
// headers included after this one specialize, so its evaluation has to wait until instantiation.
template <int late_eval = 0>
inline void llk_pack_restore_shared_threshold(bool enable) {
    constexpr ckernel::packer::llk_pack_threshold_t shared =
        ckernel::packer::llk_pack_shared_threshold<static_cast<bool>(static_cast<int>(DST_ACCUM_MODE) + late_eval * 0), DST_SYNC_MODE>(
            pack_src_format, pack_dst_format);
    if constexpr (shared.shared) {
        if (enable == static_cast<bool>(DST_ACCUM_MODE)) {
            ckernel::packer::reconfigure_exp_threshold_word(shared.bits);
        }
    }
}

/**
 * Pack-thread half of a mid-kernel FP32 dest-acc reconfiguration.
 *
 * Drains the packer FIFO, waits for MATH to program dest-acc CFG (including PCK_DEST_RD_CTRL),
 * then STALLWAITs.
 *
 * @note Must be called together with llk_unpack_wait_fp32_dest_acc and llk_math_set_fp32_dest_acc.
 */
inline void llk_pack_wait_fp32_dest_acc(bool enable) {
    SAN_HOOK(unsupported());
    _llk_set_fp32_dest_acc_<ThreadId::PackThreadId>(enable);
    llk_pack_restore_shared_threshold(enable);
}

constexpr int llk_pack_first_valid_output() {
    for (std::uint32_t i = 0; i < sizeof(pack_dst_format); i++) {
        if (pack_src_format[i] != static_cast<std::uint8_t>(DataFormat::Invalid) &&
            pack_dst_format[i] != static_cast<std::uint8_t>(DataFormat::Invalid)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

constexpr std::uint32_t LLK_PACK_MAX_OUTPUTS = 64;

constexpr std::uint64_t llk_pack_absent_output_mask() {
    static_assert(sizeof(pack_dst_format) <= LLK_PACK_MAX_OUTPUTS, "one mask bit per pack output");
    std::uint64_t mask = 0;
    if (llk_pack_first_valid_output() >= 0) {
        for (std::uint32_t i = 0; i < sizeof(pack_dst_format); i++) {
            if (pack_src_format[i] == static_cast<std::uint8_t>(DataFormat::Invalid) ||
                pack_dst_format[i] == static_cast<std::uint8_t>(DataFormat::Invalid)) {
                mask |= std::uint64_t{1} << i;
            }
        }
    }
    return mask;
}

// An output with no CB on this core (hw_startup's default CB 0) takes the pack format of the first pack output and the default tile
// geometry: the skipping reconfigures and live inits take what hw_configure / pack init wrote as every pack output's configuration.
__attribute__((always_inline)) inline bool llk_pack_output_absent(const std::uint32_t output_id) {
    constexpr std::uint64_t absent = llk_pack_absent_output_mask();
    return ((absent >> output_id) & 1) != 0;
}
template <bool is_fp32_dest_acc_en>
// geom_id: the output whose tile geometry is configured; an absent output takes the format of output_id and its own (default) geometry.
inline void llk_pack_hw_configure_of_output(const std::uint32_t output_id, const std::uint32_t geom_id) {
    const std::uint32_t face_r_dim = get_output_face_r_dim(geom_id);
    const std::uint32_t tile_c_dim = get_output_tile_c_dim(geom_id);
    const std::uint32_t num_faces = get_output_num_faces(geom_id);
    const bool partial_face = get_output_partial_face(geom_id);

    const std::uint32_t tile_size = get_local_cb_interface(output_id).fifo_page_size;

    SAN_HOOK(configure(
        StateVal<Operand<Exu::Pack>::DestWidth32>(is_fp32_dest_acc_en),
        StateVal<Operand<Exu::Pack>::InputFormat>(pack_src_format[output_id]),
        StateVal<Operand<Exu::Pack>::OutputFormat>(pack_dst_format[output_id]),
        StateVal<Operand<Exu::Pack>::FaceHeight>(face_r_dim),
        StateVal<Operand<Exu::Pack>::TileWidth>(tile_c_dim),
        StateVal<Operand<Exu::Pack>::NumFaces>(num_faces),
        StateVal<Operand<Exu::Pack>::PartialFace>(partial_face),
        StateDiscard<std::uint32_t>(tile_size)));
    _llk_pack_hw_configure_<is_fp32_dest_acc_en, PackMode::Default, LLK_SIZE_MODE>(
        pack_src_format[output_id],
        pack_dst_format[output_id],
        tile_size,
        face_r_dim,
        tile_c_dim,
        num_faces,
        partial_face,
        0 /*relu_config*/);
    // The default init decides with DST_ACCUM_MODE (llk_pack_init_of_output), so hw_configure does too.
    llk_pack_hw_configure_live<DST_ACCUM_MODE>();
}

// Out of line, so kernels whose outputs are all present keep their inlining and register choices.
template <bool is_fp32_dest_acc_en>
__attribute__((noinline, cold)) void llk_pack_hw_configure_absent_output(const std::uint32_t geom_id) {
    if constexpr (llk_pack_first_valid_output() >= 0) {
        llk_pack_hw_configure_of_output<is_fp32_dest_acc_en>(llk_pack_first_valid_output(), geom_id);
    }
}

/**
 * Configure the packer hardware for the given output operand.
 *
 * Face geometry (face_r_dim, num_faces), tile column dimension, partial-face flag and tile
 * size are derived from the output CB metadata associated with the operand id. Relu is left
 * disabled here.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @param  pack_output         Output circular buffer / operand index.
 * @note For an absent output (either pack format Invalid; hw_startup's default CB 0 on a core without it) the format,
 * strides and tile size are those of llk_pack_first_valid_output(): the lowest index CB with valid pack formats, which
 * can be an input CB. The tile geometry stays the default tile's. The pair (pack_src_format, pack_dst_format) of such a
 * CB is the one the JIT derives from that CB's data format, by the function it uses for an output of that format (the
 * equalization of the unpack and pack destination arrays only fills the Invalid side).
 */
template <bool is_fp32_dest_acc_en>
__attribute__((always_inline)) inline void llk_pack_hw_configure(std::uint32_t pack_output) {
    const std::uint32_t output_id = get_output_id(pack_output);
    if (llk_pack_output_absent(output_id)) {
        llk_pack_hw_configure_absent_output<is_fp32_dest_acc_en>(output_id);
        return;
    }
    llk_pack_hw_configure_of_output<is_fp32_dest_acc_en>(output_id, output_id);
}

/**
 * Compute the L1 write address for a packer output tile.
 *
 * For out-of-order output, the address is derived from the explicit tile index. For in-order
 * output, the running fifo write-tile pointer is used and then advanced by one page. Only
 * PackMode::Default and PackMode::Untilize are accepted; pack-untilize must use the dedicated
 * llk_pack_untilize APIs.
 *
 * @tparam out_of_order_output When true, address by output_tile_index; otherwise use the running fifo pointer.
 * @tparam pack_addr_mode      Packer addressing mode (Default or Untilize).
 * @param  output_id           Resolved output operand id.
 * @param  output_tile_index   Tile index within the output (used only for out-of-order output).
 * @return L1 write address for the requested output tile.
 */
template <bool out_of_order_output, PackMode pack_addr_mode = PackMode::Default>
inline std::uint32_t get_output_tile_address(std::uint8_t output_id, std::uint32_t output_tile_index) {
    static_assert(
        pack_addr_mode == PackMode::Default || pack_addr_mode == PackMode::Untilize,
        "Pack tile address helper supports PackMode::Default and PackMode::Untilize only");
    std::uint32_t pack_tile_addr;
    if constexpr (out_of_order_output) {
        pack_tile_addr = get_local_cb_interface(output_id).fifo_wr_ptr +
                         (std::uint32_t)(get_local_cb_interface(output_id).fifo_page_size) * output_tile_index - 1;
    } else {
        if constexpr (pack_addr_mode == PackMode::Untilize) {
            static_assert(pack_addr_mode != PackMode::Untilize, "Use llk_pack_untilize APIs for pack-untilize.");
            // TODO: uplift this option from BBE
        } else {
            pack_tile_addr =
                get_local_cb_interface(output_id).fifo_wr_ptr + get_local_cb_interface(output_id).fifo_wr_tile_ptr - 1;
            get_local_cb_interface(output_id).fifo_wr_tile_ptr += get_local_cb_interface(output_id).fifo_page_size;
        }
    }
    return pack_tile_addr;
}

/**
 * Block the packer until the math thread signals that the destination register is ready to pack.
 */
inline void llk_packer_wait_for_math_done() { _llk_packer_wait_for_math_done_(); }

/**
 * Signal that the packer has finished its current destination-register section, releasing it
 * back to the math thread.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 */
template <bool is_fp32_dest_acc_en>
inline void llk_pack_dest_section_done() {
    _llk_pack_dest_section_done_<DST_SYNC_MODE, is_fp32_dest_acc_en>();
}

/**
 * Initialize the packer destination-offset registers for the given pack mode.
 *
 * @tparam pack_mode   Packer program mode (Default or Untilize; Tilize is not used on this path).
 * @tparam diagonal    Diagonal packing flag (unused on Blackhole).
 * @param  pack_output Output circular buffer / operand index.
 */
template <PackMode pack_mode = PackMode::Default, bool diagonal = false>
inline void llk_init_packer_dest_offset_registers([[maybe_unused]] const std::uint32_t pack_output) {
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Untilize,
        "Blackhole llk_init_packer_dest_offset_registers: PackMode::Tilize is not used on this path");
    (void)diagonal;
    _llk_init_packer_dest_offset_registers_<DST_SYNC_MODE>();
}

/**
 * Initialize the packer destination register for the given pack mode.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam pack_mode           Packer program mode (Default or Untilize; Tilize is not used on this path).
 * @param  pack_output         Output circular buffer / operand index.
 */
template <bool is_fp32_dest_acc_en, PackMode pack_mode = PackMode::Default>
inline void llk_pack_dest_init([[maybe_unused]] const std::uint32_t pack_output) {
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Untilize,
        "Blackhole llk_pack_dest_init: PackMode::Tilize is not used on this path");
    _llk_pack_dest_init_<DST_SYNC_MODE, is_fp32_dest_acc_en>();
}

// The skip masks (llk_pack_reconfig_skip*) assume hw_configure's values stay in every field that is the same for all pack CBs. That holds only
// where the call's is_fp32_dest_acc_en is the one hw_configure used (the run time FP32 DEST switch writes only some of those fields) and
// no hw cleanup or 2.0 descriptor writer ran (they configure fixed formats): elsewhere the call takes mask 0, the full reconfigure.
template <bool is_fp32_dest_acc_en>
constexpr bool llk_pack_mask_ok() {
    return ckernel::packer::llk_pack_mask_ok_at<is_fp32_dest_acc_en, static_cast<bool>(DST_ACCUM_MODE)>();
}

// gate: false waits for the unpacker (STALLWAIT STALL_PACK, UNPACK0) before the reconfigure, true skips that wait.
template <bool is_fp32_dest_acc_en, bool gate, bool inl = false>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format_body_inl(const std::uint32_t new_output) {
    const std::uint32_t output_id = get_output_id(new_output);
    const std::uint32_t tile_c_dim = get_output_tile_c_dim(output_id);
    const std::uint32_t num_faces = get_output_num_faces(output_id);

    SAN_HOOK(reconfigure(
        StateVal<Operand<Exu::Pack>::DestWidth32>(is_fp32_dest_acc_en),
        StateVal<Operand<Exu::Pack>::InputFormat>(pack_src_format[output_id]),
        StateVal<Operand<Exu::Pack>::OutputFormat>(pack_dst_format[output_id]),
        StateVal<Operand<Exu::Pack>::TileWidth>(tile_c_dim),
        StateVal<Operand<Exu::Pack>::NumFaces>(num_faces),
        StateVal<Operand<Exu::Pack>::PartialFace>(false),
        StateDiscard<std::uint32_t>(get_local_cb_interface(output_id).fifo_page_size)));
    LLK_ASSERT_FP32_DEST_ACC_EN_MATCHES(is_fp32_dest_acc_en);
    if constexpr (!gate) {
        TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::UNPACK0);
    }
    {
        constexpr std::uint32_t skip = llk_pack_mask_ok<is_fp32_dest_acc_en>() ? ckernel::packer::
            llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
                pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face) : 0;
        _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en, skip, inl, LLK_SIZE_MODE>(
            pack_src_format[output_id],
            pack_dst_format[output_id],
            get_local_cb_interface(output_id).fifo_page_size,
            tile_c_dim,
            num_faces,
            false /* partial_face */);
    }
}

// A kernel bound by the kernel config buffer (LLK_SIZE_MODE) calls the body through this function, which is not always_inline, so the
// compiler can keep it as one out-of-line unit instead of repeating it at every call site.
template <bool is_fp32_dest_acc_en, bool gate, bool inl = false>
inline void llk_pack_reconfig_data_format_body_sized(const std::uint32_t new_output) {
    llk_pack_reconfig_data_format_body_inl<is_fp32_dest_acc_en, gate, inl>(new_output);
}

template <bool is_fp32_dest_acc_en, bool gate, bool inl = false>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format_body(const std::uint32_t new_output) {
    if constexpr (LLK_SIZE_MODE) {
        llk_pack_reconfig_data_format_body_sized<is_fp32_dest_acc_en, gate, inl>(new_output);
    } else {
        llk_pack_reconfig_data_format_body_inl<is_fp32_dest_acc_en, gate, inl>(new_output);
    }
}

template <bool is_fp32_dest_acc_en>
inline void llk_pack_reconfig_data_format_sized(const std::uint32_t new_output) {
    llk_pack_reconfig_data_format_body<is_fp32_dest_acc_en, true>(new_output);
}

/**
 * Reconfigure the packer for a new output operand's data format.
 *
 * Face geometry (face_r_dim, num_faces), tile column dimension and tile size are derived from
 * the new output's CB metadata.
 *
 * Dispatches to the reconfigure body (the sized one under LLK_SIZE_MODE).
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @param  new_output          New output circular buffer / operand index to configure for.
 */
template <bool is_fp32_dest_acc_en>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format(const std::uint32_t new_output) {
    if constexpr (LLK_SIZE_MODE) {
        llk_pack_reconfig_data_format_sized<is_fp32_dest_acc_en>(new_output);
    } else {
        llk_pack_reconfig_data_format_body<is_fp32_dest_acc_en, true>(new_output);
    }
}

/**
 * Conditionally reconfigure the packer when switching output operands: only reprograms the data
 * format when the new output's destination format differs from the old one and neither is Invalid.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @param  old_output          Currently configured output operand index.
 * @param  new_output          New output operand index to switch to.
 */
// TODO NC: Clean up as the part of tt-metal#34499
template <bool is_fp32_dest_acc_en>
inline void llk_pack_reconfig_data_format(const std::uint32_t old_output, const std::uint32_t new_output) {
    std::uint32_t old_output_id = get_output_id(old_output);
    std::uint32_t new_output_id = get_output_id(new_output);

    if ((pack_dst_format[old_output_id] != pack_dst_format[new_output_id]) &&
        (pack_dst_format[old_output_id] != (uint)DataFormat::Invalid) &&
        (pack_dst_format[new_output_id] != (uint)DataFormat::Invalid)) {
        llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(new_output);
    }
#ifdef ENABLE_LLK_ASSERT
    else if (pack_dst_format[new_output_id] != (uint)DataFormat::Invalid) {
        // Skipped for the same pack format: the block pack flags follow the output now current, not the one reconfigured last.
        LLK_ASSERT_BLOCK(
            ckernel::packer::llk_assert_pack_block_faces4 =
                get_output_num_faces(new_output_id) == 4 && get_output_face_r_dim(new_output_id) == FACE_R_DIM);
        LLK_ASSERT_BLOCK(ckernel::packer::llk_assert_pack_block_no_bfp = !IS_BFP_FORMAT(pack_dst_format[new_output_id]));
    }
#endif
}

/**
 * Program the packer relu configuration register.
 *
 * @param relu_config Relu mode/threshold configuration.
 */
TT_ALWAYS_INLINE void llk_pack_relu_config(const ckernel::ReluConfig& relu_config) {
    SAN_HOOK(unsupported());
    _llk_pack_relu_config_(relu_config);
}

/**
 * Enable or disable packer L1 accumulation.
 *
 * @param enable Non-zero to enable L1 accumulation, zero to disable.
 */
inline void llk_pack_reconfig_l1_acc(const std::uint32_t enable) {
    // Not hybrid_routed_expert: its pack thread (Os) is smaller with the flag stores.
    constexpr bool size =
        LLK_SIZE_MODE && ::ckernel::llk_configured_cbs(unpack_src_format) < ::ckernel::llk_size_mode_min_cbs;
    _llk_pack_reconfig_l1_acc_<size>(enable);
}
