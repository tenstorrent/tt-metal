// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK: the kernel-wide hw_configure (same names and signatures as Blackhole's
// experimental/2_0/llk_hw_configure.h), plus the per-thread glue every Quasar 2.0 per-op LLK file uses: the
// TEN-4746 guard note and the per-op ALU formats.
//
// Unpack and pack init functions are noinline (one copy per descriptor set; pack firmware is tight). Math inits are
// plain inline: on the math thread a noinline call blocks constant folding and costs more than it saves.
// Init functions program ALL state their op reads: buffer descriptor (fixed id per TDMA engine, ckernel_buf_desc.h),
// register formats, MOP. So no reconfig and no uninit: on Quasar every op is re-initialised before it runs anyway.
// Exec functions take the L1 tile index relative to the base their init programmed (detail::tile_address).

#include <cstdint>

#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "experimental/2_0/llk_formats.h"

#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_interface.h"
#include "ckernel_buf_desc.h"
#include "llk_compute_api_claim.h"
#include "llk_tdma_guard.h"
#endif
#ifdef TRISC_UNPACK
#include "llk_unpack_common.h"
#endif
#ifdef TRISC_MATH
#include "llk_math_common.h"
#include "llk_sfpu_common.h"
#endif
#ifdef TRISC_PACK
#include "llk_pack.h"
#include "llk_pack_common.h"
#endif

namespace ckernel {
namespace experimental {
namespace llk_detail {

#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
// TDMA engines with a fixed buffer-descriptor id (ckernel_buf_desc.h): one guard base each.
enum TdmaEngine : std::uint32_t { UNP0 = 0, UNP1 = 1, PACK0 = 2 };

#if defined(ENABLE_LLK_ASSERT_ONLY) || defined(ENABLE_LLK_ASSERT)
// Base each engine's last init programmed, kept in TRISC local memory (debug only).
inline thread_local std::uint32_t tdma_bd_base[3];
#endif

/** @brief Record the buffer-descriptor base an init programmed on `engine` (debug only). */
template <TdmaEngine engine>
inline void tdma_guard_set_base([[maybe_unused]] const std::uint32_t bd_base) {
#if defined(ENABLE_LLK_ASSERT_ONLY) || defined(ENABLE_LLK_ASSERT)
    tdma_bd_base[engine] = bd_base;
#endif
}

/**
 * @brief Check that an op's operand is based where the engine's last init programmed its buffer descriptor (debug
 * only). Quasar addresses L1 relative to that base, so an op on another buffer without a re-init would silently read
 * or write the init's buffer.
 */
template <TdmaEngine engine>
inline void tdma_guard_check_base([[maybe_unused]] const std::uint32_t bd_base) {
#if defined(ENABLE_LLK_ASSERT_ONLY) || defined(ENABLE_LLK_ASSERT)
    LLK_ASSERT(
        tdma_bd_base[engine] == bd_base,
        "operand's buffer differs from the one its init programmed; re-init before switching buffers");
#endif
}

/**
 * @brief TEN-4746 guard for id-free ops (debug only): a TDMA disarms every waited/reserved DFB of this thread whose
 * ring holds `bd_base`. The guard arms per DFB id in the wait/reserve and
 * checks it in the pop/push; an id-free op knows only its descriptor, and a DFB's descriptor is based inside its
 * ring: at the ring base (tc_slots[0], what front() / back() name) or at one entry (get_read_ptr() /
 * get_write_ptr(), for an entry front() / back() cannot name). So the address range of this thread's tile-counter
 * slots is the key that joins the two.
 * The range ends at the smaller of two ends, both at or past the real ring end: the last slot's end, and the whole
 * ring (num_entries entries) counted from this thread's first slot. On a ring with a BLOCKED side every slot's size is
 * the whole ring, so the last slot's end alone runs past the ring by that slot's offset, into the next buffer. What is
 * left is at most the offset of this thread's first slot from the start of the ring's memory (zero for the thread
 * that owns the ring's first slot): the thread is not told where that memory starts.
 * Also claims the kernel for the 2.0 API (llk_compute_api_claim.h).
 */
inline void tdma_guard_note_base([[maybe_unused]] const std::uint32_t bd_base) {
    LLK_COMPUTE_API_CLAIM(2_0, legacy);  // every 2.0 unpack / pack op passes here; emits no code
#if defined(ENABLE_LLK_ASSERT_ONLY) || defined(ENABLE_LLK_ASSERT)
    std::uint32_t armed = llk_tdma_guard::armed_mask();
    for (std::uint32_t dfb = 0; armed != 0; ++dfb, armed >>= 1) {
        if (armed & 1) {
            const auto& intf = get_local_dfb_interface(dfb);
            const auto& last = intf.tc_slots[intf.num_tcs_to_rr - 1];
            const std::uint32_t slots_end = last.base_addr + last.ring_size;
            const std::uint32_t ring_end =
                dfb_ring_base_addr(intf) + static_cast<std::uint32_t>(intf.num_entries) * intf.entry_size;
            if (bd_base >= intf.tc_slots[0].base_addr && bd_base < (slots_end < ring_end ? slots_end : ring_end)) {
                llk_tdma_guard::note_tdma(dfb);
            }
        }
    }
#endif
}

/** @brief tdma_guard_note_base at the base `engine`'s last init programmed. */
template <TdmaEngine engine>
inline void tdma_guard_note() {
#if defined(ENABLE_LLK_ASSERT_ONLY) || defined(ENABLE_LLK_ASSERT)
    tdma_guard_note_base(tdma_bd_base[engine]);
#else
    tdma_guard_note_base(0);
#endif
}
#endif

#ifdef TRISC_MATH
/**
 * @brief Per-op ALU formats, from the op init's operand formats: the format part of _llk_math_srcAB_hw_configure_.
 * Its kernel-wide part (TTSync enables, implied SrcA/SrcB format disables) ran once in llk_math_hw_configure.
 */
template <bool EN_32BIT_DEST>
inline void math_alu_formats(const DataFormat srca, const DataFormat srcb) {
    _configure_alu_cfg_<AluCfgType::DEFAULT, EN_32BIT_DEST>(srca, srcb);
}
#endif

#ifdef TRISC_PACK
/** @brief Pack0 edge-mask state, kept in pack-thread local memory: Default = pass-through, Reduce = reduce mask. */
enum class PackerMode : std::uint8_t { Default, Reduce };
inline thread_local PackerMode packer_mode = PackerMode::Default;

/** @brief Restores the pass-through Pack0 edge mask if a reduce init programmed the reduce mask. */
inline void pack_mode_reset() {
    if (packer_mode == PackerMode::Reduce) {
        _llk_pack_reduce_mask_clear_();
        packer_mode = PackerMode::Default;
    }
}
#endif

}  // namespace llk_detail
}  // namespace experimental
}  // namespace ckernel

#ifdef TRISC_UNPACK
/** @brief Kernel-wide unpack setup: SrcA/SrcB register formats and the unpack-to-dest bank offset reset. */
template <
    bool is_fp32_dest_acc_en,
    ckernel::experimental::LLKMemDescriptor DESC_A,
    ckernel::experimental::LLKMemDescriptor DESC_B>
inline void llk_unpack_hw_configure() {
    static_assert(
        ckernel::experimental::llk_input_format<DESC_A.format, is_fp32_dest_acc_en>() &&
            ckernel::experimental::llk_input_format<DESC_B.format, is_fp32_dest_acc_en>(),
        "compute_kernel_hw_startup (Quasar): unsupported input format; see llk_input_format in "
        "experimental/2_0/llk_formats.h.");
    LLK_COMPUTE_API_CLAIM(2_0, legacy);
    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
        ckernel::experimental::llk_detail::src_format(DESC_A.format, is_fp32_dest_acc_en),
        ckernel::experimental::llk_detail::src_format(DESC_B.format, is_fp32_dest_acc_en));
    _llk_unpack_dest_init_();
}
#endif

#ifdef TRISC_MATH
/** @brief Kernel-wide MATH/PACK Dest semaphores (as the legacy llk_math_pack_sync_init). */
template <bool is_fp32_dest_acc_en>
inline void llk_math_pack_sync_init() {
    _llk_math_pack_sync_init_<DST_SYNC_MODE>();
}

/**
 * @brief Kernel-wide math setup: Dest mode (16/32-bit), ALU formats and the SFPU's 32-bit Dest mode
 * (llk_sfpu_hw_configure, as the legacy startup).
 */
template <
    bool is_fp32_dest_acc_en,
    ckernel::experimental::LLKMemDescriptor DESC_A,
    ckernel::experimental::LLKMemDescriptor DESC_B>
inline void llk_math_hw_configure() {
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(
        ckernel::experimental::llk_detail::src_format(DESC_A.format, is_fp32_dest_acc_en),
        ckernel::experimental::llk_detail::src_format(DESC_B.format, is_fp32_dest_acc_en));
    _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();
}
#endif

#ifdef TRISC_PACK
/**
 * @brief Kernel-wide pack setup: packer input format and Dest bank 0 (llk_pack_dest_init). Buffer descriptors are not
 * programmed here: every op init programs its own.
 */
template <bool is_fp32_dest_acc_en, ckernel::experimental::LLKMemDescriptor OUT_DESC>
inline void llk_pack_hw_configure() {
    static_assert(
        ckernel::experimental::llk_pack_format<OUT_DESC.format, is_fp32_dest_acc_en>(),
        "compute_kernel_hw_startup (Quasar): unsupported output format (Float16_b, MX, or Float32 at a 32-bit "
        "Dest).");
    LLK_COMPUTE_API_CLAIM(2_0, legacy);
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(
        ckernel::experimental::llk_detail::pack_src_format<OUT_DESC, is_fp32_dest_acc_en>(),
        ckernel::ReluConfig::none());
    _llk_pack_dest_init_<p_pacr::PACK0, DST_SYNC_MODE>();
    _llk_pack_reduce_mask_clear_();
}
#endif
