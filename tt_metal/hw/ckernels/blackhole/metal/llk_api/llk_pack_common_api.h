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
template <>
struct llk_pack_in32_api<1> {
    static constexpr bool value = llk_pack_out32(unpack_src_format[0]) || llk_pack_out32(unpack_src_format[1]);
};
template <>
struct llk_pack_out32_api<1> {
    static constexpr bool value = llk_pack_out32_kind(pack_dst_format) == 1;
};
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
    ckernel::packer::llk_pack_live_forget();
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
    llk_pack_hw_configure_live<DST_ACCUM_MODE>(face_r_dim, tile_c_dim, num_faces);
}

// Out of line, so kernels whose outputs are all present keep mm2's inlining and register choices.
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
 * @note For an absent output (either pack format Invalid; hw_startup's default CB 0 on a core without it) the format and strides are
 *       those of llk_pack_first_valid_output(): the lowest index CB with valid pack formats, which can be an input CB. The tile
 *       geometry stays the default tile's. The pair (pack_src_format, pack_dst_format) of such a CB is the one the JIT derives from
 *       that CB's data format, by the function it uses for an output of that format (the equalization of the unpack and pack
 *       destination arrays only fills the Invalid side); main's hw_configure of an absent CB 0 passed Invalid for both formats, which
 *       the conversion assert of configure_pack (builds with asserts) rejects as well.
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
// no hw cleanup or 2.0 descriptor writer ran (they configure fixed formats): elsewhere the call takes mask 0, main's full reconfigure.
template <bool is_fp32_dest_acc_en>
constexpr bool llk_pack_mask_ok() {
    return ckernel::packer::llk_pack_mask_ok_at<is_fp32_dest_acc_en, static_cast<bool>(DST_ACCUM_MODE)>();
}

// Where the immediate reconfigure is allowed and no SKIP_ALL applies: it gates the one-tile wait form and the joint_sdpa
// full-reconfigure branch; any other run-time output keeps the masked reconfigure.
template <bool is_fp32_dest_acc_en, bool gate = true>
constexpr bool llk_pack_reconfig_table_ok() {
    constexpr ckernel::packer::llk_pack_reconfig_imm_t imm =
        ckernel::packer::llk_pack_reconfig_imm<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
            pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
    constexpr bool skip_all =
        (ckernel::packer::llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
             pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face) &
         ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL) != 0;
    constexpr ckernel::packer::llk_pack_reconfig_profiles_t prof =
        ckernel::packer::llk_pack_reconfig_profiles(pack_src_format, pack_dst_format, pack_tile_num_faces);
    return !LLK_SIZE_MODE && llk_pack_mask_ok<is_fp32_dest_acc_en>() && imm.ok && !skip_all && prof.n >= 1 &&
           prof.n <= ckernel::packer::LLK_PACK_RECONFIG_MAX_PROFILES;
}

template <bool is_fp32_dest_acc_en, std::uint32_t k, bool gate = true>
__attribute__((always_inline)) inline bool llk_pack_reconfig_table_case(
    const std::uint32_t src, const std::uint32_t dst, const std::uint32_t faces) {
    constexpr ckernel::packer::llk_pack_reconfig_profiles_t prof =
        ckernel::packer::llk_pack_reconfig_profiles(pack_src_format, pack_dst_format, pack_tile_num_faces);
    if constexpr (k >= prof.n) {
        return false;
    } else {
        if (src == prof.src[k] && dst == prof.dst[k] && faces == prof.faces[k]) {
            constexpr ckernel::packer::llk_pack_reconfig_imm_t imm = ckernel::packer::
                llk_pack_reconfig_imm<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
                    pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
            ckernel::packer::reconfig_packer_data_format_imm_and_state<
                is_fp32_dest_acc_en,
                imm.strides_full,
                imm.format,
                imm.section,
                imm.lf8,
                imm.threshold,
                imm.dstacc,
                imm.ystride,
                imm.zwstride,
                prof.src[k],
                prof.dst[k],
                prof.faces[k]>();
            return true;
        }
        return llk_pack_reconfig_table_case<is_fp32_dest_acc_en, k + 1, gate>(src, dst, faces);
    }
}

// The one-tile wait form's reconfigure: the output's (input, output, face count) picks its profile's immediates;
// a kernel without a one-tile block drops it with its branch.
template <bool is_fp32_dest_acc_en>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format_table_inl(const std::uint32_t output_id) {
    if (!llk_pack_reconfig_table_case<is_fp32_dest_acc_en, /*k=*/0, /*gate=*/false>(
            pack_src_format[output_id], pack_dst_format[output_id], pack_tile_num_faces[output_id])) {
        constexpr std::uint32_t skip = ckernel::packer::
            llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), false>(
                pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
        _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en, skip, /*inl=*/true>(
            pack_src_format[output_id],
            pack_dst_format[output_id],
            get_local_cb_interface(output_id).fifo_page_size,
            get_output_tile_c_dim(output_id),
            get_output_num_faces(output_id),
            false /* partial_face */);
    }
}

// gate: the u2d reconfigure gate (llk_pack_reconfig_u2d_half); without it the pack waits for the unpacker instead.
// inl: no out-of-line copy (the one-tile wait form, which a kernel without a one-tile block drops with its branch).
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
    // Mask 0 (where llk_pack_mask_ok is false) is main's full reconfigure.
    constexpr std::uint32_t skip = llk_pack_mask_ok<is_fp32_dest_acc_en>() ? ckernel::packer::
        llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
            pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face) : 0;
    // joint_sdpa (the one-tile wait form only; any other call makes the same call below): the full reconfigure, whose GPR writes
    // overlap the packer drain, without the mask CB or after a push of LLK_PACK_SDPA_LONG_PUSH_TILES or more tiles; otherwise as any
    // other output.
    if constexpr (
        llk_pack_reconfig_table_ok<is_fp32_dest_acc_en, gate>() && ckernel::packer::llk_pack_sdpa_joint<gate * 0 + 1>() && inl) {
        if (ckernel::packer::llk_pack_sdpa_joint_unmasked<gate * 0 + 1>() || ckernel::packer::pack_sdpa_long_push) {
            _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en, skip, inl, LLK_SIZE_MODE>(
                pack_src_format[output_id],
                pack_dst_format[output_id],
                get_local_cb_interface(output_id).fifo_page_size,
                tile_c_dim,
                num_faces,
                false /* partial_face */);
            return;
        }
    }
    if constexpr (llk_pack_reconfig_table_ok<is_fp32_dest_acc_en, gate>() && inl) {
        llk_pack_reconfig_data_format_table_inl<is_fp32_dest_acc_en>(output_id);
    } else {
        _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en, skip, inl, LLK_SIZE_MODE>(
            pack_src_format[output_id],
            pack_dst_format[output_id],
            get_local_cb_interface(output_id).fifo_page_size,
            tile_c_dim,
            num_faces,
            false /* partial_face */);
    }
}

// A kernel bound by the kernel config buffer (LLK_SIZE_MODE) keeps the body as one out-of-line unit.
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

// A constant-output reconfigure to the output whose configuration is live writes nothing (pack_live_output); not in size mode,
// nor at half sync where its writes keep the pack off the unpackers' L1 grants (the u2d gate, unpack-bound matmul). A run-time
// output keeps the full reconfigure: its compare, on every real switch, spills registers in the switching loop.
template <bool is_fp32_dest_acc_en>
constexpr bool llk_pack_live_skip() {
    constexpr bool skip_all =
        (ckernel::packer::llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), true>(
             pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face) &
         ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL) != 0;
    return !LLK_SIZE_MODE && llk_pack_mask_ok<is_fp32_dest_acc_en>() && !skip_all &&
           !ckernel::packer::llk_pack_reconfig_u2d_half<is_fp32_dest_acc_en, DST_SYNC_MODE>() &&
           !(DST_SYNC_MODE == DstSync::SyncHalf &&
             ckernel::packer::llk_pack_late_start<static_cast<std::uint32_t>(is_fp32_dest_acc_en)>(is_fp32_dest_acc_en));
}

// The kernel's reconfigures (reconfig_data_format.h marks, 256 + the output, 256 + 0xFF for a run-time one) all name outputs
// of one pack format: on a real switch between formats the skip's compare and store cost the loop more than it saves.
template <std::uint32_t dep, int... n>
constexpr bool llk_pack_live_one_format_of(std::integer_sequence<int, n...>) {
    constexpr bool m[] = {ckernel::packer::llk_pack_out_marked<ckernel::packer::LLK_PACK_MARK_BASE + n, dep>(0)...};
    if (ckernel::packer::llk_pack_out_marked<ckernel::packer::LLK_PACK_MARK_BASE + ckernel::packer::LLK_PACK_MARK_RUNTIME, dep>(0)) {
        return false;
    }
    // Tilize and untilize inits forget the live output right after their helpers' reconfigure, so the compare mostly
    // folds away and only the forget stores stay.
    constexpr DstSync sync = static_cast<DstSync>(static_cast<std::uint32_t>(DST_SYNC_MODE) + dep * 0);
    constexpr int tag = static_cast<int>(dep * 0);
    if (ckernel::packer::pack_fast_tilize_linked<sync> || ckernel::packer::pack_fast_untilize_linked<sync> ||
        ckernel::packer::pack_strides_writer<tag + ckernel::packer::LLK_PACK_TAG_UNTILIZE> ||
        ckernel::packer::pack_strides_writer<tag + ckernel::packer::LLK_PACK_TAG_TILIZE>) {
        return false;
    }
    int f = -1;
    for (int i = 0; i < static_cast<int>(sizeof...(n)); i++) {
        if (m[i]) {
            if (f >= 0 && pack_dst_format[i] != f) {
                return false;
            }
            f = pack_dst_format[i];
        }
    }
    return true;
}
// The live-output byte of an output: 1 + the first output whose pack configuration (formats and tile geometry) it shares, so
// a reconfigure between outputs that differ only in their CB writes nothing.
template <std::uint32_t o>
constexpr std::uint8_t llk_pack_live_class() {
    for (std::uint32_t i = 0; i < o; i++) {
        if (pack_src_format[i] == pack_src_format[o] && pack_dst_format[i] == pack_dst_format[o] &&
            pack_tile_num_faces[i] == pack_tile_num_faces[o] && pack_partial_face[i] == pack_partial_face[o] &&
            pack_tile_face_r_dim[i] == pack_tile_face_r_dim[o] && pack_narrow_tile[i] == pack_narrow_tile[o] &&
            pack_tile_r_dim[i] == pack_tile_r_dim[o] && pack_tile_c_dim[i] == pack_tile_c_dim[o]) {
            return static_cast<std::uint8_t>(i + 1);
        }
    }
    return static_cast<std::uint8_t>(o + 1);
}

template <std::uint32_t dep>
constexpr bool llk_pack_live_one_format() {
    return llk_pack_live_one_format_of<dep>(std::make_integer_sequence<int, sizeof(pack_dst_format)>{});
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
    if constexpr (ckernel::packer::llk_pack_reconfig_u2d_half<is_fp32_dest_acc_en, DST_SYNC_MODE>()) {
        // A 32-bit output keeps the gated full reconfigure, where a wait for the unpacker costs its longer packs; after
        // a one-tile block it waits instead.
        constexpr int kind = ckernel::packer::llk_pack_out32_kind(pack_dst_format);
        if constexpr (kind == 0) {
            llk_pack_reconfig_data_format_body<is_fp32_dest_acc_en, /*gate=*/false>(new_output);
            return;
        } else if constexpr (kind == 2) {
            if (!ckernel::packer::llk_pack_out32(pack_dst_format[get_output_id(new_output)])) {
                llk_pack_reconfig_data_format_body<is_fp32_dest_acc_en, /*gate=*/false>(new_output);
                return;
            }
        }
        if (ckernel::packer::pack_short_block) {
            llk_pack_reconfig_data_format_body<is_fp32_dest_acc_en, /*gate=*/false, /*inl=*/true>(new_output);
            return;
        }
    }
    llk_pack_reconfig_data_format_body<is_fp32_dest_acc_en, /*gate=*/true>(new_output);
}

/**
 * The body of llk_pack_reconfig_data_format_ct for one gate setting.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam new_output          New output circular buffer / operand index to configure for.
 * @tparam gate                The u2d reconfigure gate (llk_pack_reconfig_u2d_half); without it the pack waits for the unpacker instead.
 * @tparam inl                 No out-of-line copy of the reconfigure.
 * @tparam wait                Wait for the unpacker before the writes (STALLWAIT); defaults to where there is no gate.
 */
template <bool is_fp32_dest_acc_en, std::uint32_t new_output, bool gate, bool inl = false, bool wait = !gate>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format_ct_gate() {
    constexpr ckernel::packer::llk_pack_reconfig_imm_t imm =
        ckernel::packer::llk_pack_reconfig_imm<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
            pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
    // get_output_id is the identity.
    constexpr std::uint32_t output_id = new_output;
    // A SKIP_ALL kernel keeps the no-op reconfigure.
    constexpr bool skip_all =
        (ckernel::packer::llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), gate>(
             pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face) &
         ckernel::packer::LLK_PACK_RECONFIG_SKIP_ALL) != 0;
    if constexpr (
        !llk_pack_mask_ok<is_fp32_dest_acc_en>() || !imm.ok || skip_all || output_id >= sizeof(pack_dst_format) ||
        pack_src_format[output_id] == static_cast<unsigned char>(DataFormat::Invalid) ||
        pack_dst_format[output_id] == static_cast<unsigned char>(DataFormat::Invalid)) {
        llk_pack_reconfig_data_format_body<is_fp32_dest_acc_en, gate, inl>(new_output);
    } else {
        SAN_HOOK(reconfigure(
            StateVal<Operand<Exu::Pack>::DestWidth32>(is_fp32_dest_acc_en),
            StateVal<Operand<Exu::Pack>::InputFormat>(pack_src_format[output_id]),
            StateVal<Operand<Exu::Pack>::OutputFormat>(pack_dst_format[output_id]),
            StateVal<Operand<Exu::Pack>::TileWidth>(get_output_tile_c_dim(output_id)),
            StateVal<Operand<Exu::Pack>::NumFaces>(get_output_num_faces(output_id)),
            StateVal<Operand<Exu::Pack>::PartialFace>(false),
            StateDiscard<std::uint32_t>(get_local_cb_interface(output_id).fifo_page_size)));
        LLK_ASSERT_FP32_DEST_ACC_EN_MATCHES(is_fp32_dest_acc_en);
        if constexpr (wait) {
            TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::UNPACK0);
        }
        ckernel::packer::reconfig_packer_data_format_imm_and_state<
            is_fp32_dest_acc_en,
            imm.strides_full,
            imm.format,
            imm.section,
            imm.lf8,
            imm.threshold,
            imm.dstacc,
            imm.ystride,
            imm.zwstride,
            pack_src_format[output_id],
            pack_dst_format[output_id],
            pack_tile_num_faces[output_id]>();
    }
}

/**
 * llk_pack_reconfig_data_format for an output known at compile time (pack_reconfig_data_format's constant call sites):
 * where the kernel allows it (llk_pack_reconfig_imm), only the config bits its pack formats change, as immediates.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam new_output          New output circular buffer / operand index to configure for.
 */
template <bool is_fp32_dest_acc_en, std::uint32_t new_output>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format_ct() {
    if constexpr (!LLK_SIZE_MODE && ckernel::packer::llk_pack_sdpa_joint<new_output * 0 + 1>()) {
        if (ckernel::packer::llk_pack_sdpa_joint_unmasked<new_output * 0 + 1>() || ckernel::packer::pack_sdpa_long_push) {
            llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(new_output);
            return;
        }
    }
    if constexpr (LLK_SIZE_MODE) {
        llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(new_output);
    } else if constexpr (
        ckernel::packer::llk_pack_reconfig_u2d_half<is_fp32_dest_acc_en, DST_SYNC_MODE>() &&
        new_output < sizeof(pack_dst_format)) {
        if constexpr (ckernel::packer::llk_pack_out32(pack_dst_format[new_output])) {
            if (ckernel::packer::pack_short_block) {
                llk_pack_reconfig_data_format_ct_gate<is_fp32_dest_acc_en, new_output, /*gate=*/false, /*inl=*/true>();
            } else {
                llk_pack_reconfig_data_format_ct_gate<is_fp32_dest_acc_en, new_output, /*gate=*/true>();
            }
        } else {
            llk_pack_reconfig_data_format_ct_gate<is_fp32_dest_acc_en, new_output, /*gate=*/false>();
        }
    } else if constexpr (llk_pack_live_skip<is_fp32_dest_acc_en>() && llk_pack_live_one_format<new_output>()) {
        constexpr std::uint8_t live = llk_pack_live_class<new_output>();
        if (ckernel::packer::pack_live_output != live) {
            llk_pack_reconfig_data_format_ct_gate<is_fp32_dest_acc_en, new_output, /*gate=*/true>();
            ckernel::packer::pack_live_output = live;
        }
        // A skipped repeat writes nothing; the block pack flags still describe the output now current.
        LLK_ASSERT_BLOCK(
            ckernel::packer::llk_assert_pack_block_faces4 =
                get_output_num_faces(new_output) == 4 && get_output_face_r_dim(new_output) == FACE_R_DIM);
        LLK_ASSERT_BLOCK(ckernel::packer::llk_assert_pack_block_no_bfp = !IS_BFP_FORMAT(pack_dst_format[new_output]));
    } else {
        llk_pack_reconfig_data_format_ct_gate<is_fp32_dest_acc_en, new_output, /*gate=*/true>();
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
 * llk_pack_reconfig_data_format(old_output, new_output) for a new output known at compile time: the same output-format
 * check, then llk_pack_reconfig_data_format_ct. The first form takes old_output at run time, the second at compile time.
 */
template <bool is_fp32_dest_acc_en, std::uint32_t new_output>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format_ct2(const std::uint32_t old_output) {
    if constexpr (new_output >= sizeof(pack_dst_format)) {
        llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(old_output, new_output);
    } else if constexpr (pack_dst_format[new_output] != static_cast<unsigned char>(DataFormat::Invalid)) {
        const std::uint32_t old_output_id = get_output_id(old_output);
        if ((pack_dst_format[old_output_id] != pack_dst_format[new_output]) &&
            (pack_dst_format[old_output_id] != (uint)DataFormat::Invalid)) {
            llk_pack_reconfig_data_format_ct<is_fp32_dest_acc_en, new_output>();
        }
    }
}

template <bool is_fp32_dest_acc_en, std::uint32_t old_output, std::uint32_t new_output>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format_ct2() {
    if constexpr (old_output >= sizeof(pack_dst_format) || new_output >= sizeof(pack_dst_format)) {
        llk_pack_reconfig_data_format<is_fp32_dest_acc_en>(old_output, new_output);
    } else if constexpr (
        (pack_dst_format[old_output] != pack_dst_format[new_output]) &&
        (pack_dst_format[old_output] != static_cast<unsigned char>(DataFormat::Invalid)) &&
        (pack_dst_format[new_output] != static_cast<unsigned char>(DataFormat::Invalid))) {
        llk_pack_reconfig_data_format_ct<is_fp32_dest_acc_en, new_output>();
    }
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
