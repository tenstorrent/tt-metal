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
template <>
struct llk_pack_in0_only32<1> {
    static constexpr bool value = DST_ACCUM_MODE && llk_pack_out32(unpack_src_format[0]) &&
                                  unpack_src_format[1] != static_cast<std::uint8_t>(DataFormat::Invalid) && !llk_pack_out32(unpack_src_format[1]);
};
template <>
inline constexpr bool pack_release_after_push<DstSync::SyncHalf> = true;
}  // namespace ckernel::packer

/*************************************************************************
 * LLK PACK COMMON
 *************************************************************************/

// Back at the kernel's own mode: a reconfigure at the other mode wrote that mode's exponent threshold and dest_rd_ctrl
// bits (Read_int8, Round_10b_mant), and the run-time switch itself writes only Read_32b_data. Where every pack CB
// shares one threshold the skip masks drop its write, and where the whole reconfigure is a no-op
// (llk_pack_reconfig_skip_all) so is dest_rd_ctrl's: the stale words would stay. Write the shared ones again. late_eval
// only makes the body dependent (it is never set): both words read the fast tilize and untilize link tags, which the
// kernel headers included after this one specialize, so their evaluation has to wait until instantiation.
template <int late_eval = 0>
inline void llk_pack_restore_kernel_mode_config(bool enable) {
    constexpr bool kernel_mode = static_cast<bool>(static_cast<int>(DST_ACCUM_MODE) + late_eval * 0);
    constexpr ckernel::packer::llk_pack_threshold_t shared_threshold =
        ckernel::packer::llk_pack_shared_threshold<kernel_mode, DST_SYNC_MODE>(pack_src_format, pack_dst_format);
    constexpr ckernel::packer::llk_pack_dest_rd_ctrl_t shared_dest_rd_ctrl =
        ckernel::packer::llk_pack_shared_dest_rd_ctrl<kernel_mode, DST_SYNC_MODE>(
            pack_src_format, pack_dst_format, pack_tile_num_faces, pack_partial_face);
    if (enable == static_cast<bool>(DST_ACCUM_MODE)) {
        if constexpr (shared_threshold.shared) {
            ckernel::packer::reconfigure_exp_threshold_word(shared_threshold.bits);
        }
        if constexpr (shared_dest_rd_ctrl.shared) {
            ckernel::packer::reconfigure_dest_rd_ctrl_word(shared_dest_rd_ctrl.bits);
        }
    }
}

/**
 * Pack-thread half of a mid-kernel FP32 dest-acc reconfiguration.
 *
 * Drains the packer FIFO, waits for MATH to program dest-acc CFG (including PCK_DEST_RD_CTRL),
 * then STALLWAITs. Back at the kernel's own FP32 DEST mode (DST_ACCUM_MODE) it then writes again what a reconfigure at
 * the other mode changed and no reconfigure of this kernel writes any more: the exponent threshold where every pack CB
 * shares one, and PCK_DEST_RD_CTRL where the kernel's pack reconfigure is a no-op (every pack output has one format
 * pair and face count). It also forgets the live pack output, so the next constant-output reconfigure writes.
 *
 * @param enable True to enable FP32 dest accumulation, false to disable.
 * @note Must be called together with llk_unpack_wait_fp32_dest_acc and llk_math_set_fp32_dest_acc.
 */
inline void llk_pack_wait_fp32_dest_acc(bool enable) {
    SAN_HOOK(unsupported());
    _llk_set_fp32_dest_acc_<ThreadId::PackThreadId>(enable);
    llk_pack_restore_kernel_mode_config(enable);
    ckernel::packer::llk_pack_live_forget();
}

/**
 * Forget the live pack output: the next constant-output reconfigure writes its configuration again. Call it after code that writes
 * pack config fields by hand (pack_reconfig_forget_live). The LLK's function, named here as the other architectures' llk_api names theirs
 * (a using-declaration, not a second function: llk_pack.h already makes ckernel::packer visible at global scope).
 */
using ckernel::packer::llk_pack_live_forget;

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
 * @tparam order               Release form of _llk_pack_dest_section_done_ (ReleaseOrder); Default is the full sequence.
 */
template <bool is_fp32_dest_acc_en, ReleaseOrder order = ReleaseOrder::Default>
inline void llk_pack_dest_section_done() {
    if constexpr (order == ReleaseOrder::Default) {
        // the two-argument form, which a kernel may wrap.
        _llk_pack_dest_section_done_<DST_SYNC_MODE, is_fp32_dest_acc_en>();
    } else {
        _llk_pack_dest_section_done_ext_<DST_SYNC_MODE, is_fp32_dest_acc_en, true, order>();
    }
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

// Where the immediate reconfigure is allowed and no SKIP_ALL applies: it gates the one-tile wait form and the joint_sdpa
// full-reconfigure branch; any other run-time output keeps the masked reconfigure.
template <bool is_fp32_dest_acc_en, bool gate = true>
constexpr bool llk_pack_reconfig_table_ok() {
    return ckernel::packer::llk_pack_reconfig_table_ok<
        is_fp32_dest_acc_en,
        DST_SYNC_MODE,
        gate,
        llk_pack_mask_ok<is_fp32_dest_acc_en>(),
        static_cast<bool>(LLK_SIZE_MODE),
        pack_src_format,
        pack_dst_format,
        pack_tile_num_faces,
        pack_partial_face>();
}

template <bool is_fp32_dest_acc_en, std::uint32_t k, bool gate = true>
__attribute__((always_inline)) inline bool llk_pack_reconfig_table_case(
    const std::uint32_t src, const std::uint32_t dst, const std::uint32_t faces) {
    return ckernel::packer::llk_pack_reconfig_table_case<
        is_fp32_dest_acc_en,
        DST_SYNC_MODE,
        gate,
        k,
        pack_src_format,
        pack_dst_format,
        pack_tile_num_faces,
        pack_partial_face>(src, dst, faces);
}

// The one-tile wait form's reconfigure: the output's (input, output, face count) picks its profile's immediates;
// a kernel without a one-tile block drops it with its branch.
template <bool is_fp32_dest_acc_en>
__attribute__((always_inline)) inline void llk_pack_reconfig_data_format_table_inl(const std::uint32_t output_id) {
    if (!llk_pack_reconfig_table_case<is_fp32_dest_acc_en, /*k=*/0, /*gate=*/false>(
            pack_src_format[output_id], pack_dst_format[output_id], pack_tile_num_faces[output_id])) {
        constexpr std::uint32_t skip = ckernel::packer::
            llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), /*gate=*/false>(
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
    // Where llk_pack_mask_ok is false the mask is 0: the full reconfigure.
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

// A constant-output reconfigure to the output whose configuration is live writes nothing (pack_live_output); not in size mode,
// nor at half sync where its writes keep the pack off the unpackers' L1 grants (the u2d gate, unpack-bound matmul). A run-time
// output keeps the full reconfigure: its compare, on every real switch, spills registers in the switching loop.
template <bool is_fp32_dest_acc_en>
constexpr bool llk_pack_live_skip() {
    constexpr bool skip_all =
        (ckernel::packer::
             llk_pack_reconfig_skip_all<is_fp32_dest_acc_en, DST_SYNC_MODE, sizeof(pack_dst_format), /*gate=*/true>(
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
 * Dispatches to the reconfigure body (the sized one under LLK_SIZE_MODE), in one of three forms:
 *  - the gated form (gate = true): under half sync, fp32 DEST and an unpack to DEST (llk_pack_reconfig_u2d_half) the
 * skip mask is 0, the full reconfigure, which keeps the pack from starting into the other half's unpack; elsewhere the
 * reconfigure with the kernel's skip mask;
 *  - the ungated form (gate = false): the skip mask applies and STALLWAIT(PACK, UNPACK0) precedes the writes. Under
 * u2d-half it takes a kernel with no 32-bit pack output (out32 kind 0) and, in a kernel with both kinds (kind 2), an
 * output that is not 32 bit;
 *  - the one-tile inline form: the ungated form with no out-of-line copy, taken under u2d-half by a 32-bit output after
 * a one-tile block (pack_short_block), where it waits for the unpacker inline. The body writes only the config fields
 * the kernel's pack formats change; where every pack output has one format pair and face count
 * (llk_pack_reconfig_skip_all) it writes no config and drains nothing, and only sets the block pack flags of the
 * asserts (the ungated forms still issue their STALLWAIT).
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

// The block pack flags (llk_assert_pack_block_faces4 and _no_bfp, read by _llk_pack_block_'s assert) describe the
// output now current. A reconfigure skipped for the same pack format writes nothing, so the skipping call sets them:
// they would keep the output reconfigured last. Without ENABLE_LLK_ASSERT the stores are never evaluated.
__attribute__((always_inline)) inline void llk_pack_assert_block_flags_of_output(const std::uint32_t output_id) {
    LLK_ASSERT_BLOCK(
        ckernel::packer::llk_assert_pack_block_faces4 =
            get_output_num_faces(output_id) == 4 && get_output_face_r_dim(output_id) == FACE_R_DIM);
    LLK_ASSERT_BLOCK(ckernel::packer::llk_assert_pack_block_no_bfp = !IS_BFP_FORMAT(pack_dst_format[output_id]));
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
        } else {
            // A skipped repeat keeps the live output, but the reduce mask writer changes the pack_reads_per_xy_plane counter without
            // clearing it: the write path asserts the counter is 1, so the skipped repeat does too (debug builds only).
            LLK_ASSERT(
                ckernel::packer::is_pack_reads_per_xy_plane(1),
                "pack_reads_per_xy_plane must be 1; clear the reduce mask before reconfiguring.");
        }
        // A skipped repeat writes nothing; the block pack flags still describe the output now current.
        llk_pack_assert_block_flags_of_output(new_output);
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
        llk_pack_assert_block_flags_of_output(new_output_id);
    }
#endif
}

/**
 * llk_pack_reconfig_data_format(old_output, new_output) for a new output known at compile time: the same output-format
 * check, then llk_pack_reconfig_data_format_ct. The first form takes old_output at run time, the second at compile
 * time. A call whose outputs have the same pack format reconfigures nothing and sets the block pack flags of the
 * asserts for new_output.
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
        } else {
            // Skipped for the same pack format: the block pack flags follow the output now current.
            llk_pack_assert_block_flags_of_output(new_output);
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
    } else if constexpr (pack_dst_format[new_output] != static_cast<unsigned char>(DataFormat::Invalid)) {
        // Skipped for the same pack format: the block pack flags follow the output now current.
        llk_pack_assert_block_flags_of_output(new_output);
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
