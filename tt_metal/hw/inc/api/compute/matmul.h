// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>
#include "api/compute/common.h"
#include "api/compute/sentinel/compute_kernel_sentinel.h"
#include "api/compute/matmul_fe_mark.h"
#ifdef ARCH_BLACKHOLE
#include "llk_kernel_flags.h"
#include "llk_math_matmul_phases.h"
#include "llk_matmul_forms.h"
#endif
#include "llk_assert.h"
#include "sanitizer/api.h"
#include "api/compute/matmul_named_args.h"
#ifdef TRISC_MATH
#include "llk_math_matmul_api.h"
#endif
#ifdef TRISC_UNPACK
#include "llk_unpack_AB_matmul_api.h"
#ifdef ARCH_BLACKHOLE
#include "llk_unpack_AB_matmul_main.h"
#endif
#include "llk_unpack_common_api.h"
#endif
PACK_MATMUL_API(1)
// defines the default throttle level for matmul kernels (default 0)
#ifndef MM_THROTTLE
#define MM_THROTTLE 0
#endif
namespace ckernel {

// reuse_dir of matmul_block_init and matmul_block when the kernel names none: on Blackhole the direction matmul_api_reuse_dir picks
constexpr std::uint32_t MATMUL_REUSE_DIR_AUTO = 0xFF;
// unpack_auto_ttsync of matmul_block_init and matmul_block when the kernel names none: Auto TTSync off (the value of Blackhole's
// LLK_UNPACK_AUTO_TTSYNC_OFF, which only the unpack TRISC of a Blackhole kernel sees: every kernel that includes this header sees this one)
constexpr std::uint32_t MATMUL_UNPACK_AUTO_TTSYNC_OFF = 0;
#if defined(ARCH_BLACKHOLE) && defined(TRISC_UNPACK)
static_assert(MATMUL_UNPACK_AUTO_TTSYNC_OFF == LLK_UNPACK_AUTO_TTSYNC_OFF, "the default of unpack_auto_ttsync is Auto TTSync off");
#endif
// a cb id, ct, rt or kt that is not a compile-time value (the macros spell it MATMUL_ARG_RUNTIME)
constexpr std::uint32_t MATMUL_ARG_RUNTIME = 0xFF;
// the front end's probe of the longest and shortest k it tries when kt is not given
constexpr std::uint32_t MATMUL_FE_PROBE_MAX_K = 64;
constexpr std::uint32_t MATMUL_FE_PROBE_MIN_K = 2;
// the shortest k of a keyed form (fkey)
constexpr std::uint32_t MATMUL_FE_FKEY_MIN_K = 5;
// the narrowest ct of a transposed one-row Bfp in1 block that takes the runtime tile form
constexpr std::uint32_t MATMUL_FE_BFP_TRANSPOSE_MIN_CT = 8;

#ifdef ARCH_BLACKHOLE
// Whether the caller's block is one of the cells llk_matmul_forms.h keeps on main's form (block keys given): an opt-in
// (row_mop, unpack_auto_ttsync) on such a block runs main's default.
template <
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t block_kt,
    DataFormat in0,
    DataFormat in1,
    DataFormat out_format>
constexpr bool llk_matmul_main_cell() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (
        block_rt != 0 && block_ct != 0 && block_kt != 0 && in0 != DataFormat::Invalid && in1 != DataFormat::Invalid) {
#ifdef PACKER_L1_ACC
        constexpr bool l1_acc = true;
#else
        constexpr bool l1_acc = false;
#endif
        return matmul_grid_main_form(
            MATH_FIDELITY,
            DST_SYNC_MODE == DstSync::SyncHalf,
            DST_ACCUM_MODE,
            in1,
            in0,
            out_format,
            block_rt,
            block_ct,
            block_kt,
            MM_THROTTLE,
            l1_acc);
    }
#endif
    return false;
}

// The fidelity whose phases a matmul runs for operand formats known at compile time (matmul_phase_fidelity); the requested
// one when they are Invalid, mixed, or the output and DEST width are a cell that measured slower with the phases dropped.
// Only the math calls take it; the unpack and math forms stay keyed on the requested fidelity (MATH_FIDELITY).
template <DataFormat in0_format, DataFormat in1_format, DataFormat out_format>
constexpr MathFidelity matmul_elided_fidelity() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    // an unknown output of a kernel without 32-bit CBs is not Float32, which is all the keep rule asks
    constexpr DataFormat keep_out =
        out_format == DataFormat::Invalid && llk_matmul_kernel_no_32bit_cb() ? DataFormat::Float16_b : out_format;
    constexpr MathFidelity elided =
        matmul_phase_fidelity<MATH_FIDELITY, in0_format, in1_format, keep_out, DST_ACCUM_MODE, MM_THROTTLE, true>();
    // a high-fidelity kernel keeps high-fidelity math forms: this floor is a workaround. With it removed, a HiFi2 request of Bfp4_b x Bfp4_b in bmm with
    // reload hung on a card (HiFi3 and HiFi4 without it: no result), while main's LoFi form and a LoFi request through these forms complete; no test runs it
    return (elided == MathFidelity::LoFi && MATH_FIDELITY != MathFidelity::LoFi) ? MathFidelity::HiFi2 : elided;
#else
    return MathFidelity::LoFi;  // the pack thread does not read the fidelity; the guard keeps it out of the pack code
#endif
}

// True when the kernel's unpack formats hold a 32-bit one and one that unpacks twice as fast (matmul_format_streams_fast): only such a
// kernel can hold in1 where main holds in0 (or the reverse), so the others fold to main's code.
template <bool throttled>
constexpr bool llk_matmul_kernel_mixes_32bit() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    bool wide = false, fast = false;
    for (const std::uint8_t f : unpack_src_format) {
        wide = wide || matmul_format_is_32bit(static_cast<DataFormat>(f));
        fast = fast || matmul_format_streams_fast(static_cast<DataFormat>(f), throttled);
    }
    return wide && fast;
#else
    return false;
#endif
}

// True when a CB of the kernel unpacks from a block-float format
constexpr bool llk_matmul_kernel_has_bfp_cb() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    for (std::uint32_t cb = 0; cb < sizeof(unpack_src_format); cb++) {
        if (unpack_src_format[cb] != static_cast<std::uint8_t>(DataFormat::Invalid) && IS_BFP_FORMAT(unpack_src_format[cb])) {
            return true;
        }
    }
#endif
    return false;
}

// True when every CB of the kernel with a format holds whole 32x32 tiles of four faces (the two-row schemes need them)
constexpr bool llk_matmul_kernel_full_tiles() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    for (std::uint32_t cb = 0; cb < sizeof(unpack_src_format); cb++) {
        if (unpack_src_format[cb] != static_cast<std::uint8_t>(DataFormat::Invalid) &&
            (unpack_tile_r_dim[cb] != 32 || unpack_tile_c_dim[cb] != 32 || unpack_tile_num_faces[cb] != 4 ||
             unpack_partial_face[cb] != 0)) {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

// The reuse direction a matmul call runs: the direction the caller names, and for MATMUL_REUSE_DIR_AUTO 0, main's direction (in0 held when
// ct_dim >= rt_dim). The other template parameters are the key of the call's cell and are not read.
template <
    std::uint32_t reuse_dir,
    DataFormat in0,
    DataFormat in1,
    DataFormat out_format,
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t kt_per_section,
    bool row_mop,
    std::uint32_t unpack_auto_ttsync,
    std::uint32_t stream_z>
constexpr std::uint32_t matmul_api_reuse_dir() {
    if constexpr (reuse_dir != MATMUL_REUSE_DIR_AUTO) {
        return reuse_dir;
    } else {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
        constexpr bool half_f32 =
            DST_SYNC_MODE == DstSync::SyncHalf && (out_format == DataFormat::Float32 || out_format == DataFormat::Invalid);
        if constexpr (MATH_FIDELITY != MathFidelity::LoFi) {
            return 0;
        } else if constexpr (in0 != DataFormat::Invalid && in1 != DataFormat::Invalid && block_rt != 0 && block_ct != 0) {
            constexpr bool two_row_off = MM_THROTTLE != 0 || !llk_matmul_kernel_full_tiles() || (half_f32 && kt_per_section <= 1);
            return matmul_reuse_dir(MATH_FIDELITY, in0, in1, block_ct, block_rt, half_f32, two_row_off, MM_THROTTLE != 0);
        } else if constexpr (row_mop || unpack_auto_ttsync != 0 || stream_z != 0 || kt_per_section != 0) {
            return 0;
        } else if constexpr (DST_SYNC_MODE == DstSync::SyncHalf) {
            // half sync: the run-time direction where a 32-bit operand sits beside a fast one (matmul_kernel_lofi_mix)
            return !LLK_SIZE_MODE && out_format != DataFormat::Float32 && matmul_kernel_lofi_mix(unpack_src_format, MM_THROTTLE != 0) ? 3
                                                                                                                    : 0;
        } else {
            return llk_matmul_kernel_mixes_32bit<MM_THROTTLE != 0>() ? 3 : 0;
        }
#else
        return 0;
#endif
    }
}

// Whether a LoFi call of these cbs may hold either operand (matmul_operands_reorder of their formats)
ALWI bool matmul_api_operands_reorder(const std::uint32_t in0_cb_id, const std::uint32_t in1_cb_id) {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    return matmul_operands_reorder(
        static_cast<DataFormat>(unpack_src_format[get_operand_id(in0_cb_id)]),
        static_cast<DataFormat>(unpack_src_format[get_operand_id(in1_cb_id)]),
        MM_THROTTLE != 0);
#else
    return false;
#endif
}

#endif

#ifdef ARCH_BLACKHOLE
// defines the FW-controlled throttle level for block matmul kernels on Blackhole
#define MM_THROTTLE_MAX 5
// 4-byte word at MEM_L1_ARC_FW_SCRATCH written by FW - even means no throttle, odd means throttle
volatile tt_l1_ptr std::uint32_t* throttle_ptr =
    reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(MEM_L1_ARC_FW_SCRATCH);
// tracks the state of the currently programmed matmul MOP (0: default throttle level, 1: max throttle level)
static std::uint32_t throttled_mop_status = 0;

// clang-format off
/**
 * Performs matmul block operation with dynamic throttling.
 * This function is only available on Blackhole architecture and implements
 * firmware-controlled dynamic throttling for block matmul operations.
 * The throttle level is controlled by firmware via MEM_L1_ARC_FW_SCRATCH.
 *
 * Template parameter row_mop: run the unthrottled matmul as the row MOP (see matmul_block_init); the throttled
 * MOP ignores it.
 *
 * Return value: None
 *
 * | Argument       | Description                                                             | Type     | Valid Range                                    | Required |
 * |----------------|-------------------------------------------------------------------------|----------|------------------------------------------------|----------|
 * | in0_cb_id      | The identifier of the first input circular buffer (CB)                  | uint32_t | 0 to 31                                        | True     |
 * | in1_cb_id      | The identifier of the second input circular buffer (CB)                 | uint32_t | 0 to 31                                        | True     |
 * | idst           | The index of the tile in DST REG to which the result C will be written. | uint32_t | Must be less than the acquired size of DST REG | True     |
 * | transpose      | The transpose flag for performing transpose operation on tiles in B.    | bool     | Must be true or false                          | True     |
 * | ct_dim         | The column dimension for the output block.                              | uint32_t | Must be equal to block B column dimension      | True     |
 * | rt_dim         | The row dimension for the output block.                                 | uint32_t | Must be equal to block A row dimension         | True     |
 * | k_steps        | Consecutive inner-dimension steps accumulated into the same output block | uint32_t | >= 1                                          | False    |
 */
// clang-format on
template <
    bool row_mop = false,
    bool tile_mop = true,
    int in1_order = 0,
    DataFormat in0_format = DataFormat::Invalid,
    DataFormat in1_format = DataFormat::Invalid,
    DataFormat out_format = DataFormat::Invalid,
    std::uint32_t reuse_dir = 0,
    bool row_end_fold = false,
    bool half_end_fold = false,
    std::uint32_t key_ct = 0,
    std::uint32_t key_rt = 0>
ALWI void matmul_block_math_dynamic_throttle(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t k_steps = 1) {
    LLK_SAN_FUNCTION();
    MATH((matmul_phase_class_check(in0_cb_id, in1_cb_id)));
#ifndef ARCH_QUASAR
    // the held operand of a reuse_dir 3 call is the one the init kept on this thread (matmul_runtime_reuse_a); a call cannot name another
    constexpr std::uint32_t held_a = matmul_held_a_init;
    // Dynamic throttling is only available on Blackhole architecture
    // Check firmware-controlled throttle enable flag (even = no throttle, odd = throttle)
    volatile std::uint32_t mm_throttle_en = *(throttle_ptr) % 2;
    if (mm_throttle_en) {
        if (throttled_mop_status != 1) {
            MATH((llk_math_matmul_init_switch<matmul_elided_fidelity<in0_format, in1_format, out_format>(), MM_THROTTLE_MAX, /*row_mop=*/false, /*tile_mop=*/true, in1_order, reuse_dir, /*row_end_fold=*/false, /*half_end_fold=*/false, key_ct, key_rt>(
                in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, matmul_call_reuse_a<reuse_dir>(ct_dim, rt_dim, held_a))));
            throttled_mop_status = 1;
        }
        // the LLK runs one K step per call
        for (std::uint32_t k = 0; k < k_steps; k++) {
            MATH((llk_math_matmul<
                  matmul_elided_fidelity<in0_format, in1_format, out_format>(),
                  MM_THROTTLE_MAX,
                  /*row_mop=*/false,
                  4 /*num_faces*/,
                  /*tile_mop=*/true,
                  reuse_dir>(idst, ct_dim, rt_dim, held_a)));
        }
    } else {
        if (throttled_mop_status != 0) {
            MATH((llk_math_matmul_init_switch<matmul_elided_fidelity<in0_format, in1_format, out_format>(), MM_THROTTLE, row_mop, tile_mop, in1_order, reuse_dir, row_end_fold, half_end_fold, key_ct, key_rt>(
                in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, matmul_call_reuse_a<reuse_dir>(ct_dim, rt_dim, held_a))));
            if constexpr (
                matmul_kernel_phase_elidable() && MM_THROTTLE == 0 &&
                is_high_fidelity(matmul_elided_fidelity<in0_format, in1_format, out_format>())) {
                MATH((matmul_cb_phases(
                    to_underlying(matmul_elided_fidelity<in0_format, in1_format, out_format>()),
                    in0_cb_id,
                    in1_cb_id,
                    ct_dim,
                    rt_dim)));
            }
            throttled_mop_status = 0;
        }
        for (std::uint32_t k = 0; k < k_steps; k++) {
            MATH((llk_math_matmul<
                  matmul_elided_fidelity<in0_format, in1_format, out_format>(),
                  MM_THROTTLE,
                  row_mop,
                  4 /*num_faces*/,
                  tile_mop,
                  reuse_dir,
                  row_end_fold>(idst, ct_dim, rt_dim, held_a)));
        }
    }
#endif
}
#endif

#ifdef ARCH_BLACKHOLE
// HiFi3 half sync without a Bfp8_b CB, and with a 32-bit DEST also a 32-bit CB: in a kernel whose plain calls all have
// a run-time block (minimal_matmul) the ttsync unpack reads slower; with a
// constant block (bmm) it is faster
constexpr bool matmul_fe_hifi3_wide() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    bool wide = false, bfp8 = false;
    for (const std::uint8_t f : unpack_src_format) {
        wide = wide || matmul_format_is_32bit(static_cast<DataFormat>(f));
        bfp8 = bfp8 || f == to_underlying(DataFormat::Bfp8_b);
    }
    return MATH_FIDELITY == MathFidelity::HiFi3 && DST_SYNC_MODE == DstSync::SyncHalf && (!DST_ACCUM_MODE || wide) && !bfp8;
#else
    return false;
#endif
}

// Half sync, no named block args: a kernel whose every call is a constant one-tile block of kt 1 polls; matmul_decode
// makes 32 of them per DEST section and read slower under the ttsync unpack. D defers the read to the end of the unit.
template <typename D>
constexpr bool matmul_fe_one_tile_kt1_cut() {
#if defined(UCK_CHLKC_UNPACK)
    return DST_SYNC_MODE == DstSync::SyncHalf && !llk_unpack_AB_matmul_named_1x1_long_k() &&
           matmul_fe_mark::is_used_d<17, D>(0) && !matmul_fe_mark::is_used_d<18, D>(0);
#else
    return false;
#endif
}

#ifdef TRISC_MATH
}  // namespace ckernel
#include "llk_math_matmul_main_rm.h"
namespace ckernel {
#endif

// A block arg the kernel names at compile time (minimal_matmul: subblock_h, subblock_w, K_block_tiles), else 0
constexpr std::uint32_t matmul_fe_named_block_arg(const char* name) {
#ifdef KERNEL_COMPILE_TIME_ARG_MAP
    for (const auto& [arg_name, arg_value] : named_args_map) {
        if (arg_name == std::string_view(name)) {
            return arg_value;
        }
    }
#endif
    return 0;
}

// HiFi3, 32-bit DEST, a Float32 in0 over a Bfp8_b in1 and a named subblock of two or more rows and columns: the tile
// MOP and the polling unpack
constexpr bool matmul_fe_hifi3_f32_bfp8_block() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    return MATH_FIDELITY == MathFidelity::HiFi3 && DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf &&
           unpack_src_format[0] == to_underlying(DataFormat::Float32) &&
           unpack_src_format[1] == to_underlying(DataFormat::Bfp8_b) && matmul_fe_named_block_arg("subblock_h") >= 2 &&
           matmul_fe_named_block_arg("subblock_w") >= 2;
#else
    return false;
#endif
}

// The cut of the TRISC wrapper's ttsync enable. D makes the probes dependent, so the read happens where the template is
// instantiated (the end of the unit), where tag 8 of a call inside a function template exists: the same point and the
// same marks as matmul_fe_unpack_ttsync.
template <typename D>
constexpr bool matmul_fe_ttsync_cut() {
    return (matmul_fe_hifi3_wide() && !matmul_fe_mark::is_used_d<8, D>(0)) || matmul_fe_one_tile_kt1_cut<D>() ||
           matmul_fe_hifi3_f32_bfp8_block();
}

#ifdef TRISC_MATH
// A compile-time arg the kernel names (minimal_matmul: M_block_tiles, M_blocks_per_core), else 0
#ifdef KERNEL_COMPILE_TIME_ARG_MAP
constexpr std::uint32_t matmul_fe_named_arg(const std::string_view name) {
    for (const auto& [arg_name, arg_value] : named_args_map) {
        if (arg_name == name) {
            return arg_value;
        }
    }
    return 0;
}
#else
// A kernel without named compile-time args names none
constexpr std::uint32_t matmul_fe_named_arg(const char*) { return 0; }
#endif

// HiFi2 row forms need M block 4 (M block 2 lands the compute's L1 bursts under the
// reader's NoC writes) and no fused addcmul or swiglu epilogue on the math thread
constexpr std::uint32_t matmul_fe_named_m_block() { return matmul_fe_named_arg("M_block_tiles"); }
// HiFi3 with a 32-bit DEST below M block 4: the tile MOP for a one-tile-wide subblock of two or more rows and for a
// wider one of 16-bit operands; a wider bfp8 one
// keeps the row form, and so does a one-tile subblock
constexpr bool matmul_fe_hifi3_short_m_tile_mop() {
    if constexpr (MATH_FIDELITY != MathFidelity::HiFi3 || !DST_ACCUM_MODE) {
        return false;
    } else {
        constexpr std::uint32_t w = matmul_fe_named_block_arg("subblock_w"), h = matmul_fe_named_block_arg("subblock_h");
        return w != 0 && !(w == 1 && h == 1) && (w == 1 || !llk_matmul_kernel_has_bfp_cb());
    }
}

#endif

// The selectors the keyed front end reads: the forms key, the row MOP, unhoist and ttsync cells, the reuse direction and the tile MOP form
// The forms key of a kernel's matmul block: 0, main's form, where the block (block_rt, block_ct, block_kt: optional keys of the caller) is one of the cells
// llk_matmul_forms.h keeps on main's form; the caller's k steps per DEST section otherwise.
template <std::uint32_t kt_per_section, std::uint32_t block_rt, std::uint32_t block_ct, std::uint32_t block_kt, DataFormat in0, DataFormat in1, DataFormat out_format, int throttle_level>
constexpr std::uint32_t llk_matmul_form_key() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (block_rt != 0 && block_ct != 0 && block_kt != 0 && in0 != DataFormat::Invalid && in1 != DataFormat::Invalid) {
#ifdef PACKER_L1_ACC
        constexpr bool l1_acc = true;
#else
        constexpr bool l1_acc = false;
#endif
        return matmul_form_k<
            MATH_FIDELITY,
            DST_SYNC_MODE == DstSync::SyncHalf ? 0 : 1,
            DST_ACCUM_MODE,
            kt_per_section,
            block_kt,
            in0,
            in1,
            out_format,
            block_ct,
            block_rt,
            throttle_level,
            l1_acc>();
    } else {
        return kt_per_section;
    }
#else
    return kt_per_section;  // the pack thread does not read the forms key; the guard keeps it out of the pack code
#endif
}

// The forced form (llk_matmul_forms.h matmul_row_mop_form) that replaces the row MOP a caller opts into for its block, 0 where the row MOP stays or the block keys are not given.
template <bool row_mop, std::uint32_t kt_per_section, std::uint32_t block_rt, std::uint32_t block_ct, std::uint32_t block_kt, DataFormat in0, DataFormat in1, DataFormat out_format>
constexpr char llk_matmul_row_mop_form() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (row_mop && block_rt != 0 && block_ct != 0 && block_kt != 0 && in0 != DataFormat::Invalid && in1 != DataFormat::Invalid) {
        return matmul_row_mop_form<MATH_FIDELITY, DST_ACCUM_MODE, in0, in1, out_format, DST_SYNC_MODE == DstSync::SyncHalf ? 0 : 1, block_rt, block_ct, block_kt, kt_per_section>();
    }
#endif
    return 0;
}

// A block (keys given) that unpacks per row (llk_matmul_forms.h matmul_unhoist_cell)
template <
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t block_kt,
    DataFormat in0,
    DataFormat in1,
    DataFormat out_format>
constexpr bool llk_matmul_unhoist_cell() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (
        block_rt != 0 && block_ct != 0 && block_kt != 0 && in0 != DataFormat::Invalid && in1 != DataFormat::Invalid) {
        return matmul_unhoist_cell(
            MATH_FIDELITY,
            DST_SYNC_MODE == DstSync::SyncHalf,
            DST_ACCUM_MODE,
            in1,
            in0,
            out_format,
            block_rt,
            block_ct,
            block_kt);
    }
#endif
    return false;
}

// A block that keeps its tile MOP though the caller opts into the row MOP (llk_matmul_forms.h matmul_row_mop_off).
template <
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t block_kt,
    DataFormat in0,
    DataFormat in1,
    DataFormat out_format>
constexpr bool llk_matmul_row_mop_off() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (block_rt != 0 && block_ct != 0 && block_kt != 0 && in1 != DataFormat::Invalid) {
        return matmul_row_mop_off(
            MATH_FIDELITY,
            DST_SYNC_MODE == DstSync::SyncHalf,
            DST_ACCUM_MODE,
            in1,
            in0,
            out_format,
            block_rt,
            block_ct,
            block_kt,
            MM_THROTTLE);
    }
#endif
    return false;
}

// Whether a call of this kernel can pick the ttsync rows on its cell (matmul_fe_cell_mark, value 3 or 4): only where
// the class rule (llk_unpack_AB_matmul_kernel_ttsync) polls, since a class that serves takes them anyway, and not in a
// kernel bound by the kernel config buffer (LLK_SIZE_MODE), whose calls keep the polling unpack, so its init orders
// nothing for ttsync rows. A constexpr of the kernel's fidelity, sync mode and CB formats, so it reads the same
// wherever the compiler instantiates the init.
constexpr bool llk_matmul_kernel_cell_picks_possible() {
#if defined(UCK_CHLKC_UNPACK)
    return !LLK_SIZE_MODE && llk_unpack_AB_matmul_kernel_ttsync_allowed() &&
           !matmul_kernel_ttsync(MATH_FIDELITY, DST_SYNC_MODE == DstSync::SyncFull, DST_ACCUM_MODE, unpack_src_format);
#else
    return false;
#endif
}

// The unpack_auto_ttsync the unpack calls run: the caller's, except on a block (keys given) that is a main form cell or
// where the ttsync unpack measured slower than the default unpack (matmul_unpack_ttsync_cell). Decided at compile time,
// so the unpack code of every other block is unchanged.
template <
    std::uint32_t unpack_auto_ttsync,
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t block_kt,
    DataFormat in0,
    DataFormat in1,
    DataFormat out_format>
constexpr std::uint32_t llk_matmul_unpack_ttsync() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    // LoFi class rule: the ttsync unpack gains on one-tile blocks (the poll binds) and loses where a call unpacks two
    // or more tiles of a row (its config writes then sit on the busy unpack thread); a block the front end cannot see
    // keeps the poll. A cell pick (3) stands
    if constexpr (
        MATH_FIDELITY == MathFidelity::LoFi && unpack_auto_ttsync == 1 && !(block_rt == 1 && block_ct == 1) &&
        !llk_unpack_AB_matmul_named_1x1_long_k()) {
        return 0;
    }
    if constexpr (
        unpack_auto_ttsync != 0 && block_rt != 0 && block_ct != 0 && block_kt != 0 && in0 != DataFormat::Invalid &&
        in1 != DataFormat::Invalid) {
        if (llk_matmul_main_cell<block_rt, block_ct, block_kt, in0, in1, out_format>()) {
            return 0;
        }
        return matmul_unpack_ttsync_cell(
                   MATH_FIDELITY,
                   DST_SYNC_MODE == DstSync::SyncHalf,
                   DST_ACCUM_MODE,
                   in1,
                   in0,
                   out_format,
                   block_rt,
                   block_ct,
                   block_kt)
                   ? unpack_auto_ttsync
                   : 0;
    }
#endif
    return unpack_auto_ttsync;
}

// reuse_dir 3: the direction matmul_reuse_dir picks for the operand formats of the CBs and the block
ALWI std::uint32_t matmul_api_runtime_dir(
    const std::uint32_t in0_cb_id, const std::uint32_t in1_cb_id, const std::uint32_t ct_dim, const std::uint32_t rt_dim) {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    // decided by the formats alone where they cannot reorder
    if (!matmul_api_operands_reorder(in0_cb_id, in1_cb_id)) {
        return 0;
    }
    return matmul_reuse_dir(
        MathFidelity::LoFi,
        static_cast<DataFormat>(unpack_src_format[get_operand_id(in0_cb_id)]),
        static_cast<DataFormat>(unpack_src_format[get_operand_id(in1_cb_id)]),
        ct_dim,
        rt_dim,
        false,
        true,
        MM_THROTTLE != 0);
#else
    return 0;
#endif
}

// Hoisted unpack rows for the run-time calls. A kernel that names its subblock height (minimal_matmul) hoists only where
// that measured faster: not for the one-row calls of a 1xN subblock, a 2x1
// subblock only at LoFi, and not at LoFi with a 32-bit DEST over a block-float CB, K and M
// blocks below 3 and 8 and no bias epilogue.
constexpr bool matmul_fe_unkeyed_hoist() {
#if !defined(UCK_CHLKC_UNPACK)
    return true;
#else
    constexpr std::uint32_t sh = matmul_fe_named_block_arg("subblock_h");
    constexpr std::uint32_t sw = matmul_fe_named_block_arg("subblock_w");
    constexpr bool bfp = llk_matmul_kernel_has_bfp_cb();
    if constexpr (sh == 0 || (sh == 1 && sw == 1)) {
        // a one-tile-wide subblock of 16-bit operands keeps the per-row offsets
        return sw != 1 || bfp;
    } else if constexpr (sh == 1) {
        return false;
    } else if constexpr (sw == 1) {
        return bfp && MATH_FIDELITY == MathFidelity::LoFi;
    } else {
#ifdef FUSE_BIAS
        constexpr bool bias = true;
#else
        constexpr bool bias = false;
#endif
        return !(bfp && MATH_FIDELITY == MathFidelity::LoFi && DST_ACCUM_MODE && matmul_fe_named_block_arg("K_block_tiles") < 3 &&
                 matmul_fe_named_block_arg("M_block_tiles") < 8 && !bias);
    }
#endif
}

}  // namespace ckernel
#if defined(ARCH_BLACKHOLE) && defined(UCK_CHLKC_UNPACK) && defined(LLK_UNPACK_AB_MATMUL_TTSYNC_RESTORE)
// Whether the kernel runs the ttsync matmul unpack. Function templates over D: a mark a kernel sets inside a function
// template (a matmul call in a template body) exists only when that template is instantiated, at the end of the unit,
// so the probes are read there (is_used_d), as the unpack side does.
template <typename D>
constexpr bool unpack_matmul_ttsync_wanted() {
    return (llk_unpack_AB_matmul_kernel_ttsync() && ckernel::matmul_fe_mark::is_used_d<0, D>(0) &&
            !ckernel::matmul_fe_ttsync_cut<D>()) ||
           ckernel::matmul_fe_mark::is_used_d<5, D>(0) ||
           // a matmul_block_init or matmul_block with explicit template arguments sets no plain mark; one whose unpack runs ttsync rows
           // sets this one, so the kernel enables Auto TTSync for it
           ckernel::matmul_fe_mark::is_used_d<ckernel::matmul_fe_mark::tag_unpack_ttsync_rows, D>(0);
}
template <typename D>
[[gnu::always_inline]] inline void unpack_matmul_ttsync_enable() {
    // once per kernel that names a plain matmul_block_init, so a matmul re-init costs nothing for it
    if constexpr (unpack_matmul_ttsync_wanted<D>()) {
        _llk_unpack_AB_matmul_ttsync_enable_();
    }
}
template <typename D>
[[gnu::always_inline]] inline void unpack_matmul_ttsync_restore() {
    // the next kernel on the core starts with Auto TTSync off and the default MOP and REPLAY declarations
    if constexpr (unpack_matmul_ttsync_wanted<D>()) {
        _llk_unpack_AB_matmul_ttsync_restore_();
    }
}
// the hooks trisck.cc calls around run_kernel(): Auto TTSync is enabled before the kernel and restored after it
#define LLK_KERNEL_ENTER() unpack_matmul_ttsync_enable<std::integral_constant<int, 0>>()
#define LLK_KERNEL_EXIT() unpack_matmul_ttsync_restore<std::integral_constant<int, 0>>()
#endif
namespace ckernel {

#ifdef TRISC_MATH
// llk_math_matmul_tile_mop, and the row form at HiFi2 half sync with a 32-bit DEST in a kernel with a constant block
// (matmul_hifi2_half_wide); the matmul_fe_hifi3_wide class keeps the row form
template <bool row_mop_on, std::uint32_t kt_key, DataFormat form_out>
constexpr bool matmul_fe_tile_mop() {
    using K = std::integral_constant<std::uint32_t, kt_key>;
    if constexpr (!row_mop_on && kt_key == 0 && matmul_fe_hifi3_f32_bfp8_block()) {
        return true;
    } else if constexpr (
        !row_mop_on && kt_key == 0 &&
        matmul_hifi2_half_wide(
            MATH_FIDELITY, DST_SYNC_MODE == DstSync::SyncHalf, DST_ACCUM_MODE, llk_math_matmul_kernel_has_32bit_cb()) &&
        matmul_fe_mark::is_used_d<8, K>(0) && !matmul_fe_mark::is_used_d<15, K>(0)) {
        return false;
    } else if constexpr (
        !row_mop_on && kt_key == 0 && MATH_FIDELITY == MathFidelity::LoFi && matmul_fe_mark::is_used_d<8, K>(0) &&
        !matmul_fe_mark::is_used_d<13, K>(0) && !matmul_fe_mark::is_used_d<15, K>(0) &&
        (DST_SYNC_MODE == DstSync::SyncHalf ? !matmul_kernel_lofi_mix(unpack_src_format, MM_THROTTLE != 0)
                                            : !llk_matmul_kernel_mixes_32bit<MM_THROTTLE != 0>())) {
        // LoFi: the row form in a kernel with a constant block and no constant one-tile or kt-1 block, whose call it
        // slows (bmm's reload init passes its constant block through a helper's parameters, so tag 7 does not tell a
        // run-time-block kernel). Operands that can be held either way keep the tile MOP: their calls of run-time dims
        // stay on direction 3, while an init of constant dims folds it and would program the row MOP, which those calls
        // would run once per tile. At full sync any CB decides, as for the direction: a call may take a run-time cb.
        return false;
    } else if constexpr (
        !row_mop_on && kt_key == 0 && (MATH_FIDELITY == MathFidelity::HiFi2 || matmul_fe_hifi3_short_m_tile_mop()) &&
        matmul_fe_named_m_block() != 0 && matmul_fe_named_m_block() < 4) {
        return true;
    } else {
        return llk_math_matmul_tile_mop<row_mop_on, kt_key, form_out>();
    }
}
#endif

// the part of matmul_fe_main_math that depends on the template arguments alone, so every TRISC evaluates it: a plain
// call that takes none of the matmul forms. The math TRISC additionally reads the marks of the kernel
// (matmul_fe_main_math); the marks exist on that TRISC only. The keyed unpack entry points take their lever parameters
// (Auto TTSync, stream Z step, hoist, unhoist) as template arguments, so the unpack of a call never depends on the
// marks; a kernel may still name Auto TTSync with main's math (bmm's metal2 kernel does).
// matmul_fe_main_keys_take_main_unpack below keeps the levers a block cell sets (the stream Z step and the per-row
// unhoist) off wherever the keys are main's, and matmul_block_init_llk and matmul_block_llk static_assert it.
template <std::uint32_t llk_dir, bool row_mop_on, std::uint32_t kt_key, DataFormat form_out, int in1_order, bool row_end_fold, DataFormat in0_format,
          DataFormat in1_format, DataFormat out_format, std::uint32_t block_rt, std::uint32_t block_ct>
constexpr bool matmul_fe_main_keys() {
    return llk_dir == 0 && !row_mop_on && kt_key == 0 && form_out == DataFormat::Invalid && in1_order == 0 && !row_end_fold &&
           in0_format == DataFormat::Invalid && in1_format == DataFormat::Invalid && out_format == DataFormat::Invalid && block_rt == 0 &&
           block_ct == 0;
}

// Every TRISC takes the keyed unpack whatever the math TRISC reads from the marks. Where the keys are main's (matmul_fe_main_keys, equal on every
// TRISC) the levers that a block cell sets, the stream Z step and the per-row unhoist, are off, so a call that runs main's math never meets an
// unpack of a cell. Not asserted: hoisting, which only moves the unpack's own address writes and is chosen per kernel, and Auto TTSync, which
// is main's lever (bmm's metal2 kernel names it with main's math). The math LLK reads none of the four levers.
template <std::uint32_t llk_dir, bool row_mop_on, std::uint32_t kt_key, DataFormat form_out, int in1_order, bool row_end_fold, DataFormat in0_format,
          DataFormat in1_format, DataFormat out_format, std::uint32_t block_rt, std::uint32_t block_ct, std::uint32_t block_kt, std::uint32_t stream_z>
constexpr bool matmul_fe_main_keys_take_main_unpack() {
    return !matmul_fe_main_keys<llk_dir, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct>() ||
           (stream_z == 0 && !llk_matmul_unhoist_cell<block_rt, block_ct, block_kt, in0_format, in1_format, out_format>());
}

#ifdef TRISC_MATH
// a plain call that takes none of the matmul forms in a kernel with no constant block (minimal_matmul's default cells), and every
// plain call in a kernel bound by the kernel config buffer: main's math code, so the kernel's math TRISC is main's
template <std::uint32_t llk_dir, bool row_mop_on, std::uint32_t kt_key, DataFormat form_out, int in1_order, bool row_end_fold, DataFormat in0_format,
          DataFormat in1_format, DataFormat out_format, std::uint32_t block_rt, std::uint32_t block_ct>
constexpr bool matmul_fe_main_math() {
    return matmul_fe_main_keys<llk_dir, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct>() &&
           (LLK_SIZE_MODE || (matmul_fe_tile_mop<false, 0, DataFormat::Invalid>() &&
                              !matmul_fe_mark::is_used_d<8, std::integral_constant<std::uint32_t, block_rt + kt_key>>(0)));
}
#endif

#ifdef TRISC_MATH
// Whether the last init of a plain matmul that may take the row form programmed it (matmul_fe_rowform_min_kt); written and read only under LLK asserts.
inline bool matmul_fe_init_row_form = false;

// The smallest kt_dim from which a plain call that runs main's math because the front end sees no constant block takes
// the row form (0: never), outside size mode: LoFi half sync from kt 3 (kt <= 2 loses to the row path's per-call
// cost), and never in a kernel whose plain calls can take direction 3 (matmul_kernel_lofi_mix: those run the tile executor).
// The init and the calls receive the same kt_dim.
template <std::uint32_t llk_dir, bool row_mop_on, std::uint32_t kt_key>
constexpr std::uint32_t matmul_fe_rowform_min_kt() {
    if constexpr (
        llk_dir != 0 || row_mop_on || kt_key != 0 || DST_SYNC_MODE != DstSync::SyncHalf || LLK_SIZE_MODE ||
        matmul_fe_mark::is_used_d<8, std::integral_constant<std::uint32_t, kt_key>>(0) ||
        matmul_kernel_lofi_mix(unpack_src_format, MM_THROTTLE != 0)) {
        return 0;
    } else if constexpr (MATH_FIDELITY == MathFidelity::LoFi) {
        return 3;
    } else {
        return 0;
    }
}
#endif

// The Auto TTSync mode the last matmul init gave the unpack thread. The init orders the unpack config stores once for the ttsync rows
// (STALLWAIT in _llk_unpack_AB_matmul_init_), so a call that takes them needs an init that was given a non-zero mode; matmul_block_llk asserts it.
// Only written through LLK_ASSERT_BLOCK and read inside LLK_ASSERT: without ENABLE_LLK_ASSERT it is declared and never defined, so any other use
// fails to link.
#ifdef ENABLE_LLK_ASSERT
inline std::uint32_t matmul_unpack_init_ttsync = 0;
#else
extern std::uint32_t matmul_unpack_init_ttsync;
#endif

// The unpack and math inits of matmul_block_init for the reuse direction the LLK runs
template <
    std::uint32_t llk_dir,
    std::uint32_t unpack_ttsync,
    std::uint32_t stream_z,
    bool row_mop_on,
    std::uint32_t kt_key,
    DataFormat form_out,
    int in1_order,
    bool row_end_fold,
    DataFormat in0_format,
    DataFormat in1_format,
    DataFormat out_format,
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t block_kt>
ALWI void matmul_block_init_llk(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const matmul_held_a_arg<llk_dir> held_a = {}) {
    static_assert(
        matmul_fe_main_keys_take_main_unpack<llk_dir, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt, stream_z>(),
        "matmul_block_init: a call with main's keys takes the stream Z step or the unhoisted unpack of a block cell");
    UNPACK((llk_unpack_AB_matmul_init<unpack_ttsync, stream_z, llk_dir>(
        in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim, held_a)));
#if defined(UCK_CHLKC_UNPACK)
    LLK_ASSERT_BLOCK(matmul_unpack_init_ttsync = unpack_ttsync);
#endif
#ifdef TRISC_MATH
    if constexpr (matmul_fe_main_math<llk_dir, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct>()) {
        if constexpr (matmul_fe_rowform_min_kt<llk_dir, row_mop_on, kt_key>() != 0) {
            if (kt_dim >= matmul_fe_rowform_min_kt<llk_dir, row_mop_on, kt_key>()) {
                llk_math_matmul_init<
                    matmul_elided_fidelity<in0_format, in1_format, out_format>(),
                    MM_THROTTLE,
                    /*row_mop=*/false,
                    /*tile_mop=*/false,
                    /*in1_order=*/in1_order,
                    /*reuse_dir=*/0,
                    /*row_end_fold=*/row_end_fold,
                    /*half_end_fold=*/llk_math_matmul_half_end_fold<false, matmul_elided_fidelity<in0_format, in1_format, out_format>(), kt_key, out_format, in0_format, in1_format, block_rt, block_ct, block_kt>(),
                    /*key_ct=*/block_ct,
                    /*key_rt=*/block_rt,
                    /*inline_rows=*/true>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim);
                LLK_ASSERT_BLOCK(matmul_fe_init_row_form = true);
                return;
            }
            // main's init leaves the row form's DEST stride tracker alone: a call after a row init must not take the row path
            matmul_rows_dest_stride = 0;
            LLK_ASSERT_BLOCK(matmul_fe_init_row_form = false);
        }
        mm_main_rm::llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, /*row_mop=*/false>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim);
        return;
    }
#endif
    MATH((llk_math_matmul_init<
          matmul_elided_fidelity<in0_format, in1_format, out_format>(),
          MM_THROTTLE,
          /*row_mop=*/row_mop_on,
          /*tile_mop=*/llk_dir != 0 || matmul_fe_tile_mop<row_mop_on, kt_key, form_out>(),
          /*in1_order=*/in1_order,
          /*reuse_dir=*/llk_dir,
          /*row_end_fold=*/row_end_fold,
          /*half_end_fold=*/llk_math_matmul_half_end_fold<row_mop_on, matmul_elided_fidelity<in0_format, in1_format, out_format>(), kt_key, out_format, in0_format, in1_format, block_rt, block_ct, block_kt>(),
          /*key_ct=*/block_ct,
          /*key_rt=*/block_rt>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, held_a)));
}

// The direction of a block whose cbs are not compile-time constants, one decision for the init and the calls: 0 where the operand formats are template
// arguments, cannot reorder and the sync mode is full, 3 (the direction computed at run time from the cbs) otherwise. A function of the template
// arguments alone, so no TRISC and no call site can differ from another. At half sync the calls keep direction 3: folding it there slowed bmm
// fp32 x bf16 LoFi blocks.
template <DataFormat in0_format, DataFormat in1_format>
constexpr bool matmul_fe_runtime_dir_is_0() {
    return DST_SYNC_MODE == DstSync::SyncFull && in0_format != DataFormat::Invalid && in1_format != DataFormat::Invalid &&
           !matmul_operands_reorder(in0_format, in1_format, MM_THROTTLE != 0);
}

// reuse_dir 3 at the init: gives the held operand to the unpack and math inits, which keep it for the calls; where matmul_fe_runtime_dir_is_0 holds the init runs as
// direction 0, else the direction is computed at run time
template <
    std::uint32_t unpack_ttsync,
    std::uint32_t stream_z,
    bool row_mop_on,
    std::uint32_t kt_key,
    DataFormat form_out,
    int in1_order,
    bool row_end_fold,
    DataFormat in0_format,
    DataFormat in1_format,
    DataFormat out_format,
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t block_kt>
ALWI void matmul_block_init_llk_runtime(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim) {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    const std::uint32_t d = matmul_api_runtime_dir(in0_cb_id, in1_cb_id, ct_dim, rt_dim);
    if constexpr (matmul_fe_runtime_dir_is_0<in0_format, in1_format>()) {
        // a folded init runs direction 0, which keeps no operand: the thread's calls read the one d names
        matmul_init_held_a<3>(d == 0 ? ct_dim >= rt_dim : d == 1);
        matmul_block_init_llk<0, unpack_ttsync, stream_z, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        matmul_block_init_llk<3, unpack_ttsync, stream_z, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim, d == 0 ? ct_dim >= rt_dim : d == 1);
    }
#endif
}

// The unpack and math calls of matmul_block for the reuse direction the LLK runs
template <
    std::uint32_t llk_dir,
    std::uint32_t unpack_ttsync,
    std::uint32_t stream_z,
    bool row_mop_on,
    std::uint32_t kt_key,
    DataFormat form_out,
    int in1_order,
    bool row_end_fold,
    DataFormat in0_format,
    DataFormat in1_format,
    DataFormat out_format,
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t block_kt>
ALWI void matmul_block_llk(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t in0_tile_index,
    const std::uint32_t in1_tile_index,
    const std::uint32_t idst,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim) {
    static_assert(
        matmul_fe_main_keys_take_main_unpack<llk_dir, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt, stream_z>(),
        "matmul_block: a call with main's keys takes the stream Z step or the unhoisted unpack of a block cell");
#if defined(UCK_CHLKC_UNPACK)
    LLK_ASSERT(
        unpack_ttsync == 0 || matmul_unpack_init_ttsync != 0,
        "matmul_block takes the ttsync unpack rows but the last matmul init was given no Auto TTSync mode, so it did not order the unpack config stores");
#endif
    constexpr bool one_tile_key = block_rt == 1 && block_ct == 1;
    UNPACK((llk_unpack_AB_matmul<
            unpack_ttsync,
            kt_key,
            form_out,
            stream_z,
            llk_dir,
            matmul_fe_unkeyed_hoist(),
            one_tile_key,
            llk_matmul_unhoist_cell<block_rt, block_ct, block_kt, in0_format, in1_format, out_format>()>(
        in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
#ifdef TRISC_MATH
    if constexpr (matmul_fe_main_math<llk_dir, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct>()) {
        if constexpr (matmul_fe_rowform_min_kt<llk_dir, row_mop_on, kt_key>() != 0) {
            LLK_ASSERT(
                matmul_fe_init_row_form == (kt_dim >= matmul_fe_rowform_min_kt<llk_dir, row_mop_on, kt_key>()),
                "matmul: kt_dim of the call is on the other side of the row form threshold than the init's");
            if (kt_dim >= matmul_fe_rowform_min_kt<llk_dir, row_mop_on, kt_key>()) {
                matmul_block_math_dynamic_throttle<
                    /*row_mop=*/false,
                    /*tile_mop=*/false,
                    /*in1_order=*/in1_order,
                    in0_format,
                    in1_format,
                    out_format,
                    /*reuse_dir=*/0,
                    /*row_end_fold=*/row_end_fold,
                    /*half_end_fold=*/llk_math_matmul_half_end_fold<false, matmul_elided_fidelity<in0_format, in1_format, out_format>(), kt_key, out_format, in0_format, in1_format, block_rt, block_ct, block_kt>(),
                    /*key_ct=*/block_ct,
                    /*key_rt=*/block_rt>(in0_cb_id, in1_cb_id, idst, transpose, ct_dim, rt_dim, 1 /*k_steps*/);
                return;
            }
        }
        mm_main_rm::matmul_block_math_dynamic_throttle</*row_mop=*/false>(in0_cb_id, in1_cb_id, idst, transpose, ct_dim, rt_dim);
        return;
    }
#endif
    // Dynamic throttling is only available on Blackhole architecture
    MATH((matmul_block_math_dynamic_throttle<
          /*row_mop=*/row_mop_on,
          /*tile_mop=*/llk_dir != 0 || matmul_fe_tile_mop<row_mop_on, kt_key, form_out>(),
          /*in1_order=*/in1_order,
          in0_format,
          in1_format,
          out_format,
          /*reuse_dir=*/llk_dir,
          /*row_end_fold=*/row_end_fold,
          /*half_end_fold=*/llk_math_matmul_half_end_fold<row_mop_on, matmul_elided_fidelity<in0_format, in1_format, out_format>(), kt_key, out_format, in0_format, in1_format, block_rt, block_ct, block_kt>(),
          /*key_ct=*/block_ct,
          /*key_rt=*/block_rt>(in0_cb_id, in1_cb_id, idst, transpose, ct_dim, rt_dim, 1 /*k_steps*/)));
}

// reuse_dir 3 at a call: the held operand the init kept; where matmul_fe_runtime_dir_is_0 holds the call runs direction 0, else
// direction 3 with the held operand the init kept (matmul_runtime_reuse_a)
template <
    std::uint32_t unpack_ttsync,
    std::uint32_t stream_z,
    bool row_mop_on,
    std::uint32_t kt_key,
    DataFormat form_out,
    int in1_order,
    bool row_end_fold,
    DataFormat in0_format,
    DataFormat in1_format,
    DataFormat out_format,
    std::uint32_t block_rt,
    std::uint32_t block_ct,
    std::uint32_t block_kt>
ALWI void matmul_block_llk_runtime(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t in0_tile_index,
    const std::uint32_t in1_tile_index,
    const std::uint32_t idst,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim) {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (matmul_fe_runtime_dir_is_0<in0_format, in1_format>()) {
        // direction 0 whatever the block, as the init of these cbs runs it (the same constexpr decides both)
        matmul_block_llk<0, unpack_ttsync, stream_z, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, idst, transpose, ct_dim, rt_dim, kt_dim);
        return;
    }
    // the held operand the init kept (a narrowed call must not flip it)
    matmul_block_llk<3, unpack_ttsync, stream_z, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, idst, transpose, ct_dim, rt_dim, kt_dim);
#endif
}
#endif

// clang-format off
/**
 * Short init for matmul_tiles. Configures the unpacker and math engine to matmul mode.
 *
 * Must be called before matmul_tiles. The one-time HW configuration must already have been
 * performed via compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out) at the start of MAIN.
 * Matmul maps in0 -> SrcB and in1 -> SrcA (the reverse of other ops), which is why
 * compute_kernel_hw_startup must use SrcOrder::Reverse.
 *
 * NOTE (known gap, #46769): if a preceding op left SrcA/SrcB with asymmetric tile sizes (i.e. different
 * data formats per source) and the following matmul uses the same formats, matmul_init cannot fix the
 * per-source tile sizes on its own. It does not re-program the tile descriptor, and a reconfig_data_format
 * is inappropriate when the data formats did not change. No current kernel hits this; tracked in #46769.
 *
 * Template parameters in0_format, in1_format and out_format (Blackhole, ignored elsewhere): the operand and output formats known at
 * compile time (Invalid: unknown), which pick the fidelity whose phases the math runs; the defaults keep the requested fidelity.
 *
 * Return value: None
 *
 * | Argument       | Description                                                   | Type     | Valid Range                                       | Required |
 * |----------------|---------------------------------------------------------------|----------|---------------------------------------------------|----------|
 * | in0_cb_id      | The identifier of the first input circular buffer (CB)        | uint32_t | 0 to 31                                           | True     |
 * | in1_cb_id      | The identifier of the second input circular buffer (CB)       | uint32_t | 0 to 31                                           | True     |
 * | transpose      | The transpose flag for performing transpose operation on B    | uint32_t | Any positive value will indicate transpose is set | False    |
 */
// clang-format on
template <
    DataFormat in0_format = DataFormat::Invalid,
    DataFormat in1_format = DataFormat::Invalid,
    DataFormat out_format = DataFormat::Invalid>
ALWI void matmul_init(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    const std::uint32_t transpose = 0,
    std::uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#ifndef ARCH_QUASAR
#ifdef ARCH_BLACKHOLE
    // LLK_SIZE_MODE_GDN: main's math, as the forms put chunk_gdn_prep over the kernel config buffer
    if constexpr (LLK_SIZE_MODE_GDN) {
        MATH((mm_main_rm::llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, false>(in0_cb_id, in1_cb_id, transpose)));
    } else {
        MATH((llk_math_matmul_init<matmul_elided_fidelity<in0_format, in1_format, out_format>(), MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose)));
    }
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose)));
#else
    MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose)));
#endif
    PACK_MATH_CONTEXT(true /*matmul*/);
#else
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose)));
    MATH((llk_math_matmul_init<MATH_FIDELITY>(in0_cb_id, in1_cb_id)));
#endif
}

// clang-format off
/**
 * (Quasar) Undo the automatic MxFp4 -> MxFp4_2x_B src-format selection applied by matmul_init.
 *
 * Base Quasar (8-row): matmul_init overrides an MxFp4 operand's unpacker OUT_DATA_FORMAT to the 2x-packed MxFp4_2x_B,
 * diverging from the op-agnostic unpack_dst_format[] table. That override PERSISTS: the non-matmul unpack inits do
 * not reprogram OUT_DATA_FORMAT, and reconfig_data_format is silently skipped for a same-format operand. There is one
 * exception, in a kernel that unpacks to a 32-bit DEST. In such a kernel, each init that unpacks an operand into SrcB
 * sets unpacker 1 to that operand's format, and so do copy_init, pack_untilize_init and transpose_init of an operand
 * that takes the SrcA route. Unpacker 0 still needs mm_uninit. The ALU src formats need no undo: every FPU math init
 * programs its own. So a kernel that feeds the SAME MxFp4 buffer to matmul and then to a non-matmul op
 * (datacopy/SFPU/eltwise) MUST call mm_uninit(in0, in1) after the matmuls and before the next op, or that op will
 * keep unpacking the buffer as MxFp4_2x_B and produce garbage.
 * 4-row variant: it has no MxFp4_2x formats, so matmul_init keeps an MxFp4 operand on the table format (Float16_b),
 * there is nothing to undo, and mm_uninit compiles to an empty body. Calling it there is harmless, so the call can
 * stay in kernels that build for both variants.
 * A no-op on non-MxFp4 operands and on non-Quasar architectures.
 *
 * Known limit: the 4-row MxFp4 matmul has only been compiled; it has not run on the emulator or on hardware.
 * A transposed MxFp4 operand is rejected by an LLK_ASSERT on both variants.
 *
 * | Argument  | Description                                            | Type     | Valid Range | Required |
 * |-----------|--------------------------------------------------------|----------|-------------|----------|
 * | in0_cb_id | First input CB used in the matmul (same as matmul_init)| uint32_t | 0 to 31     | True     |
 * | in1_cb_id | Second input CB used in the matmul                     | uint32_t | 0 to 31     | True     |
 */
// clang-format on
ALWI void mm_uninit(std::uint32_t in0_cb_id, std::uint32_t in1_cb_id) {
#ifdef ARCH_QUASAR
    UNPACK((llk_unpack_AB_matmul_uninit(in0_cb_id, in1_cb_id)));
#endif
}

// clang-format off
/**
 * Performs tile-sized matrix multiplication *C=A\*B* between the tiles in two
 * specified input CBs and accumulates the result to DST (DST += C). The DST register buffer
 * must be in acquired state via *acquire_dst* call. This call is blocking and
 * is only available on the compute engine.
 *
 * Template parameters in0_format, in1_format and out_format: as at matmul_init.
 *
 * Return value: None
 *
 * | Argument       | Description                                                             | Type     | Valid Range                                    | Required |
 * |----------------|-------------------------------------------------------------------------|----------|------------------------------------------------|----------|
 * | in0_cb_id      | The identifier of the first input circular buffer (CB)                  | uint32_t | 0 to 31                                        | True     |
 * | in1_cb_id      | The identifier of the second input circular buffer (CB)                 | uint32_t | 0 to 31                                        | True     |
 * | in0_tile_index | The index of the tile A from the first input CB                         | uint32_t | Must be less than the size of the CB           | True     |
 * | in1_tile_index | The index of the tile B from the second input CB                        | uint32_t | Must be less than the size of the CB           | True     |
 * | idst           | The index of the tile in DST REG to which the result C will be written. | uint32_t | Must be less than the acquired size of DST REG | True     |
 */
// clang-format on
template <
    DataFormat in0_format = DataFormat::Invalid,
    DataFormat in1_format = DataFormat::Invalid,
    DataFormat out_format = DataFormat::Invalid>
ALWI void matmul_tiles(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst) {
    LLK_SAN_FUNCTION();
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index)));
#ifndef ARCH_QUASAR
#ifdef ARCH_BLACKHOLE
    if constexpr (LLK_SIZE_MODE_GDN) {
        MATH((mm_main_rm::llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(idst)));
    } else {
        MATH((llk_math_matmul<matmul_elided_fidelity<in0_format, in1_format, out_format>(), MM_THROTTLE>(idst)));
    }
#else
    MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(idst)));
#endif
#else
    MATH((llk_math_matmul_tile(idst)));
#endif
}

#ifdef ARCH_BLACKHOLE
// main's row MOP and K steps: a kernel that opts in (matmul_block_init / matmul_block / matmul_block_k with
// row_mop) runs main's code for them, its math from the mm_main_rm copy of main's LLK
template <bool row_mop = true>
ALWI void matmul_block_init_main_row_mop(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    const std::uint32_t transpose,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim,
    std::uint32_t call_line) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((mm_main_rm::llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, row_mop>(
        in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
    MATH((throttled_mop_status = 0));
    PACK_MATH_CONTEXT(true /*matmul*/);
}

template <bool row_mop = true>
ALWI void matmul_block_main_row_mop(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim,
    std::uint32_t k_steps,
    std::uint32_t in1_k_stride,
    std::uint32_t in0_k_stride,
    std::uint32_t call_line) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
    UNPACK(({
        for (std::uint32_t k = 0; k < k_steps; k++) {
            llk_unpack_AB_matmul(
                in0_cb_id,
                in1_cb_id,
                in0_tile_index + k * in0_k_stride,
                in1_tile_index + k * in1_k_stride,
                ct_dim,
                rt_dim,
                kt_dim);
        }
    }));
    MATH((mm_main_rm::matmul_block_math_dynamic_throttle<row_mop>(
        in0_cb_id, in1_cb_id, idst, transpose, ct_dim, rt_dim, k_steps)));
}
#endif

// clang-format off
/**
 * Short init for matmul_block. Configures the unpacker and math engine to matmul mode.
 *
 * Must be called before matmul_block. The one-time HW configuration must already have been
 * performed via compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out) at the start of MAIN.
 * Matmul maps in0 -> SrcB and in1 -> SrcA (the reverse of other ops), which is why
 * compute_kernel_hw_startup must use SrcOrder::Reverse.
 *
 * NOTE (known gap, #46769): if a preceding op left SrcA/SrcB with asymmetric tile sizes (i.e. different
 * data formats per source) and the following matmul uses the same formats, matmul_block_init cannot fix
 * the per-source tile sizes on its own. It does not re-program the tile descriptor, and a
 * reconfig_data_format is inappropriate when the data formats did not change. No current kernel hits this;
 * tracked in #46769.
 *
 * Template parameter row_mop (default false; Blackhole only, a build error elsewhere): one math MOP per reuse row, the same value in
 * matmul_block. Full 32x32 in0/in1 tiles only; every matmul_block / matmul_block_k after this init must pass the same row_mop, ct_dim and
 * rt_dim. It sets the math ADDR_MOD_3 and 5; matmul_block writes ADDR_MOD_6 for the call and restores the SFPU invariants (ADDR_MOD_6 dest += 2,
 * ADDR_MOD_7 {0,0,0}) before it returns, so SFPU ops may run between this init and matmul_block.
 *
 * Template parameter unpack_auto_ttsync (ignored outside Blackhole): row base addresses under Auto TTSync instead of polling
 * for a free context, the same value in matmul_block. The plain matmul_block_init and matmul_block macros decide it per kernel and per cell and
 * leave marks; from those marks the compute API enables Auto TTSync before the kernel runs and restores it after the kernel (LLK_KERNEL_ENTER and
 * LLK_KERNEL_EXIT, which trisck.cc calls around run_kernel()). A call with explicit template arguments (matmul_block_init<...>) leaves no plain
 * mark; a non-zero value there sets the mark of the ttsync rows, which enables Auto TTSync for the kernel as well. Nothing turns Auto TTSync off on
 * _uninit_ or before a non-matmul unpack of the same kernel: those unpacks run with its holds (TRACK_GPR and TRACK_TENSIX_INSTRUCTIONS) until
 * the kernel ends. The value 2 of the LLK is not available through the compute API.
 *
 * Template parameters kt_per_section and out_format (ignored outside Blackhole): the matmul_block calls per DEST section
 * and the packed output format, which pick the unpack and math forms (matmul_default_form); 0 and Invalid keep the
 * forms main runs. The same values in matmul_block.
 *
 * On Blackhole the phase count of a HiFi3 or HiFi4 kernel follows the cbs of the init: a matmul_block call with cbs of another
 * format class needs a new init.
 *
 * Template parameters in1_order, in0_format, in1_format, reuse_dir, stream_z, row_end_fold, block_rt, block_ct, block_kt and
 * form_out_key (Blackhole forms, ignored elsewhere; the defaults keep main's behavior): the DEST row order of in1 32x16 tiles, the operand
 * formats and the output format that keys the forms when out_format is Invalid (Invalid: unknown), the held operand direction
 * (MATMUL_REUSE_DIR_AUTO lets matmul_api_reuse_dir pick it), the dense in1 unpack stream, the row end fold and the block's rt, ct and kt
 * (0: unknown). The same values in matmul_block.
 *
 * Return value: None
 *
 * | Argument  | Description                                                | Type     | Valid Range                                                                                    | Required |
 * |-----------|------------------------------------------------------------|----------|------------------------------------------------------------------------------------------------|----------|
 * | in0_cb_id | The identifier of the first input circular buffer (CB)     | uint32_t | 0 to 31                                                                                        | True     |
 * | in1_cb_id | The identifier of the second input circular buffer (CB)    | uint32_t | 0 to 31                                                                                        | True     |
 * | transpose | The transpose flag for performing transpose operation on B | uint32_t | Any positive value will indicate transpose is set                                              | False    |
 * | ct_dim    | The column dimension for the output block.                 | uint32_t | Must be equal to block B column dimension; 1 to 8 in half-sync mode, 1 to 16 in full-sync mode | False    |
 * | rt_dim    | The row dimension for the output block.                    | uint32_t | Must be equal to block A row dimension; 1 to 8 in half-sync mode, 1 to 16 in full-sync mode    | False    |
 * | kt_dim    | The inner dimension.                                       | uint32_t | Must be equal to block A column dimension                                                      | False    |
 */
// clang-format on
template <
    bool row_mop = false,
    std::uint32_t unpack_auto_ttsync = MATMUL_UNPACK_AUTO_TTSYNC_OFF,
    std::uint32_t kt_per_section = 0,
    DataFormat out_format = DataFormat::Invalid,
    int in1_order = 0,
    DataFormat in0_format = DataFormat::Invalid,
    DataFormat in1_format = DataFormat::Invalid,
    std::uint32_t reuse_dir = MATMUL_REUSE_DIR_AUTO,
    bool row_end_fold = false,
    std::uint32_t stream_z = 0,
    std::uint32_t block_rt = 0,
    std::uint32_t block_ct = 0,
    std::uint32_t block_kt = 0,
    DataFormat form_out_key = DataFormat::Invalid>
ALWI void matmul_block_init(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    const std::uint32_t transpose = 0,
    std::uint32_t ct_dim = 1,
    std::uint32_t rt_dim = 1,
    std::uint32_t kt_dim = 1,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    if constexpr (row_mop) {
        matmul_block_init_main_row_mop(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim, call_line);
        return;
    }
    constexpr std::uint32_t dir = matmul_api_reuse_dir<
        reuse_dir,
        in0_format,
        in1_format,
        out_format,
        block_rt,
        block_ct,
        kt_per_section,
        row_mop,
        unpack_auto_ttsync,
        stream_z>();
    // a held operand other than main's runs main's tile form and per-row unpack with the default stream
    constexpr bool keyed = dir == 0 || dir == 3;
    constexpr std::uint32_t kt_key =
        keyed ? llk_matmul_form_key<kt_per_section, block_rt, block_ct, block_kt, in0_format, in1_format, out_format, MM_THROTTLE>() : 0;
    constexpr char row_mop_form =
        keyed ? llk_matmul_row_mop_form<row_mop, kt_per_section, block_rt, block_ct, block_kt, in0_format, in1_format, out_format>() : 0;
    constexpr bool row_mop_on =
        keyed && row_mop && row_mop_form == 0 &&
        !llk_matmul_main_cell<block_rt, block_ct, block_kt, in0_format, in1_format, out_format>() &&
        !llk_matmul_row_mop_off<block_rt, block_ct, block_kt, in0_format, in1_format, out_format>();
    constexpr std::uint32_t unpack_ttsync =
        keyed ? llk_matmul_unpack_ttsync<unpack_auto_ttsync, block_rt, block_ct, block_kt, in0_format, in1_format, out_format>() : 0;
    // The Auto TTSync value the init gives the unpack. A block the cell rule cuts to the polling unpack still takes what a call whose block the
    // front end cannot see (a run-time width or height) runs: that call is never cut, so the kernel's calls may take the ttsync rows after this
    // init. In a kernel whose class rule polls, a call of constant block keys may also pick the ttsync rows on its cell (value 3,
    // matmul_fe_cell_mark); the init cannot read the marks of calls the compiler instantiates after it, so every such kernel's init takes 3.
    // The init orders the unpack config stores once for those rows (_llk_unpack_AB_matmul_init_), which they rely on; a keyed call that polls
    // after it is unaffected. Only constexpr facts of the init's own arguments and of the kernel decide, never a mark set by a call.
    constexpr std::uint32_t unpack_ttsync_unseen =
        llk_matmul_unpack_ttsync<unpack_auto_ttsync, 0, 0, 0, DataFormat::Invalid, DataFormat::Invalid, DataFormat::Invalid>();
    constexpr std::uint32_t unpack_ttsync_init =
        (keyed && dir == 0 && unpack_ttsync == 0)
            ? (unpack_ttsync_unseen != 0 ? unpack_ttsync_unseen : (llk_matmul_kernel_cell_picks_possible() ? 3 : 0))
            : unpack_ttsync;
    constexpr std::uint32_t stream_z_on = keyed ? stream_z : 0;
    constexpr DataFormat form_out = row_mop_form != 0 ? matmul_forced_form_key(row_mop_form)
                                    : keyed ? (out_format != DataFormat::Invalid ? out_format : form_out_key)
                                            : DataFormat::Invalid;
#if defined(UCK_CHLKC_UNPACK)
    if constexpr (unpack_ttsync != 0) {
        (void)sizeof(matmul_fe_mark::set<matmul_fe_mark::tag_unpack_ttsync_rows + 0 * unpack_ttsync>);
    }
#endif
#endif
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#ifndef ARCH_QUASAR
#ifdef ARCH_BLACKHOLE
    if constexpr (dir == 3) {
        matmul_block_init_llk_runtime<unpack_ttsync, stream_z_on, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        matmul_block_init_llk<dir, unpack_ttsync_init, stream_z_on, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim);
    }
    // Dynamic throttling is only available on Blackhole architecture
    MATH((throttled_mop_status = 0));
#else
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, row_mop>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
#endif
    PACK_MATH_CONTEXT(true /*matmul*/);
#else
    static_assert(!row_mop, "The matmul row MOP is only implemented for Blackhole");
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init<MATH_FIDELITY>(in0_cb_id, in1_cb_id, ct_dim, rt_dim)));
#endif
}

// clang-format off
/**
 * Performs block-sized matrix multiplication *C=A\*B* between the blocks in two
 * different input CBs and accumulates the result to DST (DST += C). The DST register buffer
 * must be in acquired state via *acquire_dst* call. This call is blocking and
 * is only available on the compute engine.
 *
 * A block is a rectangle of tiles: A is rt_dim x kt_dim tiles, B is kt_dim x ct_dim tiles, and the
 * output C is rt_dim x ct_dim tiles. So a block is just ct_dim * rt_dim output tiles produced in one
 * call (with kt_dim tiles along the shared inner dimension). The output must fit in DST, so the block
 * size is limited by DST size and sync mode (see matmul_block_init for the valid ct_dim/rt_dim ranges).
 * A call may use smaller ct_dim and rt_dim than matmul_block_init but not flip ct_dim >= rt_dim, which fixes the held
 * operand; row_mop, unpack_auto_ttsync and in1_order must be the values matmul_block_init was called with. With row_mop the tiles are
 * full 32x32 and ct_dim and rt_dim must be those of matmul_block_init. The other template parameters are the ones of matmul_block_init, with
 * the same values.
 * On Blackhole the phase count of a HiFi3 or HiFi4 kernel follows the cbs of the matmul_block_init before it: a call with cbs of
 * another format class needs a new init.
 *
 * Return value: None
 *
 * | Argument       | Description                                                             | Type     | Valid Range                                    | Required |
 * |----------------|-------------------------------------------------------------------------|----------|------------------------------------------------|----------|
 * | in0_cb_id      | The identifier of the first input circular buffer (CB)                  | uint32_t | 0 to 31                                        | True     |
 * | in1_cb_id      | The identifier of the second input circular buffer (CB)                 | uint32_t | 0 to 31                                        | True     |
 * | in0_tile_index | The index of the tile in block A from the first input CB                | uint32_t | Must be less than the size of the CB           | True     |
 * | in1_tile_index | The index of the tile in block B from the second input CB               | uint32_t | Must be less than the size of the CB           | True     |
 * | idst           | The index of the tile in DST REG to which the result C will be written. | uint32_t | Must be less than the acquired size of DST REG | True     |
 * | transpose      | The transpose flag for performing transpose operation on tiles in B.    | bool     | Must be true or false                          | True     |
 * | ct_dim         | The column dimension for the output block.                              | uint32_t | Must be equal to block B column dimension      | True     |
 * | rt_dim         | The row dimension for the output block.                                 | uint32_t | Must be equal to block A row dimension         | True     |
 * | kt_dim         | The inner dimension.                                                    | uint32_t | Must be equal to block A column dimension      | True     |
 */
// clang-format on
template <
    bool row_mop = false,
    std::uint32_t unpack_auto_ttsync = MATMUL_UNPACK_AUTO_TTSYNC_OFF,
    std::uint32_t kt_per_section = 0,
    DataFormat out_format = DataFormat::Invalid,
    int in1_order = 0,
    DataFormat in0_format = DataFormat::Invalid,
    DataFormat in1_format = DataFormat::Invalid,
    std::uint32_t reuse_dir = MATMUL_REUSE_DIR_AUTO,
    bool row_end_fold = false,
    std::uint32_t stream_z = 0,
    std::uint32_t block_rt = 0,
    std::uint32_t block_ct = 0,
    std::uint32_t block_kt = 0,
    DataFormat form_out_key = DataFormat::Invalid>
ALWI void matmul_block(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    if constexpr (row_mop) {
        matmul_block_main_row_mop(
            in0_cb_id,
            in1_cb_id,
            in0_tile_index,
            in1_tile_index,
            idst,
            transpose,
            ct_dim,
            rt_dim,
            kt_dim,
            1 /*k_steps*/,
            0 /*in1_k_stride*/,
            1 /*in0_k_stride*/,
            call_line);
        return;
    }
    constexpr std::uint32_t dir = matmul_api_reuse_dir<
        reuse_dir,
        in0_format,
        in1_format,
        out_format,
        block_rt,
        block_ct,
        kt_per_section,
        row_mop,
        unpack_auto_ttsync,
        stream_z>();
    // a held operand other than main's runs main's tile form and per-row unpack with the default stream
    constexpr bool keyed = dir == 0 || dir == 3;
    constexpr std::uint32_t kt_key =
        keyed ? llk_matmul_form_key<kt_per_section, block_rt, block_ct, block_kt, in0_format, in1_format, out_format, MM_THROTTLE>() : 0;
    constexpr char row_mop_form =
        keyed ? llk_matmul_row_mop_form<row_mop, kt_per_section, block_rt, block_ct, block_kt, in0_format, in1_format, out_format>() : 0;
    constexpr bool row_mop_on =
        keyed && row_mop && row_mop_form == 0 &&
        !llk_matmul_main_cell<block_rt, block_ct, block_kt, in0_format, in1_format, out_format>() &&
        !llk_matmul_row_mop_off<block_rt, block_ct, block_kt, in0_format, in1_format, out_format>();
    constexpr std::uint32_t unpack_ttsync =
        keyed ? llk_matmul_unpack_ttsync<unpack_auto_ttsync, block_rt, block_ct, block_kt, in0_format, in1_format, out_format>() : 0;
    constexpr std::uint32_t stream_z_on = keyed ? stream_z : 0;
    constexpr DataFormat form_out = row_mop_form != 0 ? matmul_forced_form_key(row_mop_form)
                                    : keyed ? (out_format != DataFormat::Invalid ? out_format : form_out_key)
                                            : DataFormat::Invalid;
#if defined(UCK_CHLKC_UNPACK)
    if constexpr (unpack_ttsync != 0) {
        (void)sizeof(matmul_fe_mark::set<matmul_fe_mark::tag_unpack_ttsync_rows + 0 * unpack_ttsync>);
    }
#endif
#endif
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#ifndef ARCH_QUASAR
#ifdef ARCH_BLACKHOLE
    if constexpr (dir == 3) {
        matmul_block_llk_runtime<unpack_ttsync, stream_z_on, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, idst, transpose, ct_dim, rt_dim, kt_dim);
    } else {
        matmul_block_llk<dir, unpack_ttsync, stream_z_on, row_mop_on, kt_key, form_out, in1_order, row_end_fold, in0_format, in1_format, out_format, block_rt, block_ct, block_kt>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, idst, transpose, ct_dim, rt_dim, kt_dim);
    }
#else
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE, row_mop>(idst, ct_dim, rt_dim)));
#endif
#else
    static_assert(!row_mop, "The matmul row MOP is only implemented for Blackhole");
    LLK_ASSERT(idst == 0, "non-default idst not supported on Quasar");
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_block(ct_dim, rt_dim)));
#endif
}

// clang-format off
/**
 * Runs k_steps consecutive matmul_block calls into the same output block: step k multiplies the in0 tiles at
 * in0_tile_index + k by the in1 tiles at in1_tile_index + k * in1_k_stride and accumulates into DST at idst, so
 *
 *   matmul_block_k(in0, in1, i0, i1, idst, transpose, ct, rt, kt, k_steps, in1_k_stride)
 *
 * gives the same result, bit for bit, as
 *
 *   for (k = 0; k < k_steps; k++) matmul_block(in0, in1, i0 + k, i1 + k * in1_k_stride, idst, transpose, ct, rt, kt);
 *
 * which is the inner-dimension loop of a block matmul whose in0 block is row-major with kt_dim tiles per row and
 * whose in1 block is row-major with in1_k_stride tiles per row. Without row_mop (Blackhole) it runs those k_steps
 * matmul_block calls, one unpack and one math call each, with the forms the init selected; with row_mop the unpacker
 * unpacks the k_steps in0/in1 sets and the math thread runs them in one LLK call; with a single reuse row (rt_dim == 1, or
 * ct_dim == 1) it writes the DEST offset once for all steps and runs one MOP per step with nothing between the runs.
 *
 * Template parameter row_mop: as at matmul_block_init (default false).
 *
 * On Blackhole a call without template arguments is a macro that runs each step through the matmul_block macro, so the steps
 * carry the front-end key of the matmul_block_init macro before them; matmul_block_k<row_mop>(...) keeps the default keys and
 * pairs with an init that passes the same template arguments.
 *
 * Return value: None
 *
 * | Argument       | Description                                                             | Type     | Valid Range                                    | Required |
 * |----------------|-------------------------------------------------------------------------|----------|------------------------------------------------|----------|
 * | in0_cb_id      | The identifier of the first input circular buffer (CB)                  | uint32_t | 0 to 31                                        | True     |
 * | in1_cb_id      | The identifier of the second input circular buffer (CB)                 | uint32_t | 0 to 31                                        | True     |
 * | in0_tile_index | The index of the first step's tile in block A                           | uint32_t | Must be less than the size of the CB           | True     |
 * | in1_tile_index | The index of the first step's tile in block B                           | uint32_t | Must be less than the size of the CB           | True     |
 * | idst           | The index of the tile in DST REG to which the result C will be written. | uint32_t | Must be less than the acquired size of DST REG | True     |
 * | transpose      | The transpose flag for performing transpose operation on tiles in B.    | bool     | Must be true or false                          | True     |
 * | ct_dim         | The column dimension for the output block.                              | uint32_t | Must be equal to block B column dimension      | True     |
 * | rt_dim         | The row dimension for the output block.                                 | uint32_t | Must be equal to block A row dimension         | True     |
 * | kt_dim         | The inner dimension of block A (its row stride in tiles).               | uint32_t | Must be equal to block A column dimension      | True     |
 * | k_steps        | The number of inner-dimension steps to accumulate.                      | uint32_t | >= 1                                           | True     |
 * | in1_k_stride   | The tile stride between consecutive inner-dimension rows of block B.    | uint32_t | Any                                            | True     |
 * | in0_k_stride   | The tile stride between consecutive inner-dimension cols of block A.    | uint32_t | Any (default 1)                                | False    |
 */
// clang-format on
template <bool row_mop = false>
ALWI void matmul_block_k(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim,
    std::uint32_t k_steps,
    std::uint32_t in1_k_stride,
    std::uint32_t in0_k_stride = 1,
    std::uint32_t call_line = __builtin_LINE()) {
#if defined(ARCH_BLACKHOLE)
    if constexpr (row_mop) {
        matmul_block_main_row_mop(
            in0_cb_id,
            in1_cb_id,
            in0_tile_index,
            in1_tile_index,
            idst,
            transpose,
            ct_dim,
            rt_dim,
            kt_dim,
            k_steps,
            in1_k_stride,
            in0_k_stride,
            call_line);
    } else {
        // the plain init ran this layer's form: its block, one step at a time
        for (std::uint32_t k = 0; k < k_steps; k++) {
            matmul_block<false>(
                in0_cb_id,
                in1_cb_id,
                in0_tile_index + k * in0_k_stride,
                in1_tile_index + k * in1_k_stride,
                idst,
                transpose,
                ct_dim,
                rt_dim,
                kt_dim,
                call_line);
        }
    }
#elif !defined(ARCH_QUASAR)
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
    UNPACK(({
        for (std::uint32_t k = 0; k < k_steps; k++) {
            llk_unpack_AB_matmul(
                in0_cb_id,
                in1_cb_id,
                in0_tile_index + k * in0_k_stride,
                in1_tile_index + k * in1_k_stride,
                ct_dim,
                rt_dim,
                kt_dim);
        }
    }));
    MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE, row_mop>(idst, ct_dim, rt_dim, k_steps)));
#else
    // Quasar's block matmul has no K steps: the matmul_block loop
    for (std::uint32_t k = 0; k < k_steps; k++) {
        matmul_block<row_mop>(
            in0_cb_id,
            in1_cb_id,
            in0_tile_index + k * in0_k_stride,
            in1_tile_index + k * in1_k_stride,
            idst,
            transpose,
            ct_dim,
            rt_dim,
            kt_dim,
            call_line);
    }
#endif
}

#ifdef ARCH_BLACKHOLE
// A plain call goes through the macros at the end of this file with the cb ids that are constant where it is written;
// each choice is an if constexpr at instantiation, so a call it does not apply to keeps its instantiation.

// a block dim by value (MATMUL_FE_SHAPE)
constexpr std::uint32_t matmul_fe_dim(const std::uint32_t dim) { return dim; }

// a cb id as a template argument; 0xFF for an argument that is not one
template <typename T>
constexpr std::uint32_t matmul_fe_cb(const T& cb) {
    if constexpr (std::is_convertible_v<T, std::uint32_t>) {
        return static_cast<std::uint32_t>(cb);
    } else {
        return MATMUL_ARG_RUNTIME;
    }
}

// The format of equal Bfp8_b or Bfp4_b operands whose dropped fidelity phases add exactly 0 (matmul_phase_fidelity,
// with the output of matmul_elided_fidelity); Invalid where the call keeps the requested fidelity or a cb id is not a
// constant
template <std::uint32_t in0_cb, std::uint32_t in1_cb>
constexpr DataFormat matmul_fe_phase_format() {
#if defined(UCK_CHLKC_MATH)
    if constexpr (in0_cb < sizeof(unpack_src_format) && in1_cb < sizeof(unpack_src_format)) {
        constexpr auto f = static_cast<DataFormat>(unpack_src_format[in0_cb]);
        if constexpr (
            f == static_cast<DataFormat>(unpack_src_format[in1_cb]) &&
            (f == DataFormat::Bfp8_b || f == DataFormat::Bfp4_b) &&
            matmul_elided_fidelity<f, f, DataFormat::Invalid>() != MATH_FIDELITY) {
            return f;
        }
    }
#endif
    return DataFormat::Invalid;
}

// the block keys of the init (key_ct, key_rt: the end fold at full sync, no bias write) where ct and rt are constant; in size
// mode none, so every call shares main's init instead of one instantiation per keyed block
template <std::uint32_t ct, std::uint32_t rt>
constexpr std::uint32_t matmul_fe_key(const std::uint32_t dim) {
    return (ct != MATMUL_ARG_RUNTIME && rt != MATMUL_ARG_RUNTIME && !LLK_SIZE_MODE) ? dim : 0;
}

// Whether a plain call of constant cbs and block (ct, rt, kt) runs the ttsync unpack in a kernel whose class rule polls
// (llk_matmul_forms.h matmul_kernel_ttsync_block); a run-time key (0xFF) keeps the class rule. Not in a kernel bound by
// the kernel config buffer (LLK_SIZE_MODE): its calls keep the polling unpack, as its inits order nothing for ttsync
// rows (llk_matmul_kernel_cell_picks_possible).
template <std::uint32_t in0_cb, std::uint32_t in1_cb, std::uint32_t ct, std::uint32_t rt, std::uint32_t kt>
constexpr bool matmul_fe_ttsync_cell() {
#if defined(UCK_CHLKC_UNPACK)
    if constexpr (
        !LLK_SIZE_MODE && llk_unpack_AB_matmul_kernel_ttsync_allowed() && in0_cb < sizeof(unpack_src_format) &&
        in1_cb < sizeof(unpack_src_format) && ct != MATMUL_ARG_RUNTIME && rt != MATMUL_ARG_RUNTIME && kt != MATMUL_ARG_RUNTIME) {
#ifdef PACKER_L1_ACC
        constexpr bool l1_acc = true;
#else
        constexpr bool l1_acc = false;
#endif
        return matmul_kernel_ttsync_block(
            MATH_FIDELITY,
            DST_SYNC_MODE == DstSync::SyncFull,
            DST_ACCUM_MODE,
            unpack_src_format,
            static_cast<DataFormat>(unpack_src_format[in0_cb]),
            static_cast<DataFormat>(unpack_src_format[in1_cb]),
            rt,
            ct,
            kt,
            MM_THROTTLE,
            l1_acc);
    }
#endif
    return false;
}

// matmul_fe_ttsync_cell of a one-tile block for a kt given as an argument (constant cbs)
template <std::uint32_t in0_cb, std::uint32_t in1_cb>
constexpr bool matmul_fe_ttsync_cell_k(const std::uint32_t kt) {
#if defined(UCK_CHLKC_UNPACK)
    if constexpr (in0_cb < sizeof(unpack_src_format) && in1_cb < sizeof(unpack_src_format)) {
#ifdef PACKER_L1_ACC
        constexpr bool l1_acc = true;
#else
        constexpr bool l1_acc = false;
#endif
        return matmul_kernel_ttsync_block(
            MATH_FIDELITY,
            DST_SYNC_MODE == DstSync::SyncFull,
            DST_ACCUM_MODE,
            unpack_src_format,
            static_cast<DataFormat>(unpack_src_format[in0_cb]),
            static_cast<DataFormat>(unpack_src_format[in1_cb]),
            1,
            1,
            kt,
            MM_THROTTLE,
            l1_acc);
    }
#endif
    return false;
}

// A call of constant cbs and run-time ct or rt: the least kt from which a one-tile block of every kt up to 64 (or of
// the constant kt) is a ttsync cell (matmul_fe_ttsync_cell), so the call can pick the ttsync unpack on such a block at
// run time; 0 for none. Not in a kernel bound by the kernel config buffer (both unpack bodies), nor where the polling
// call holds its operand by run time (reuse_dir 3, which the ttsync call does not run).
template <std::uint32_t in0_cb, std::uint32_t in1_cb, std::uint32_t kt>
constexpr std::uint32_t matmul_fe_rt_ttsync_kt() {
#if defined(UCK_CHLKC_UNPACK)
    if constexpr (
        !LLK_SIZE_MODE && llk_unpack_AB_matmul_kernel_ttsync_allowed() && in0_cb < sizeof(unpack_src_format) &&
        in1_cb < sizeof(unpack_src_format) &&
        (MATH_FIDELITY != MathFidelity::LoFi ||
         (DST_SYNC_MODE == DstSync::SyncHalf ? !matmul_kernel_lofi_mix(unpack_src_format, MM_THROTTLE != 0)
                                             : !llk_matmul_kernel_mixes_32bit<MM_THROTTLE != 0>()))) {
        if constexpr (kt != MATMUL_ARG_RUNTIME) {
            return matmul_fe_ttsync_cell<in0_cb, in1_cb, 1, 1, kt>() ? kt : 0;
        } else {
            std::uint32_t least = 0;
            for (std::uint32_t k = MATMUL_FE_PROBE_MAX_K; k >= MATMUL_FE_PROBE_MIN_K; k--) {
                if (!matmul_fe_ttsync_cell_k<in0_cb, in1_cb>(k)) {
                    break;
                }
                least = k;
            }
            return least;
        }
    }
#endif
    return 0;
}

// MATMUL_FE_CELL_MARK's value: 3 and tag 5 where the call's cell runs the ttsync unpack, 4 and tag 5 where a call of
// run-time ct or rt may run it on a one-tile block (matmul_fe_rt_ttsync_kt), else 1 (tag 6, unread)
template <std::uint32_t in0_cb, std::uint32_t in1_cb, std::uint32_t ct, std::uint32_t rt, std::uint32_t kt, bool ok>
struct matmul_fe_cell_mark {
    static constexpr bool cell = ok && matmul_fe_ttsync_cell<in0_cb, in1_cb, ct, rt, kt>();
    static constexpr bool rt_cell = ok && !cell && (ct == MATMUL_ARG_RUNTIME || rt == MATMUL_ARG_RUNTIME) &&
                                    matmul_fe_rt_ttsync_kt<in0_cb, in1_cb, kt>() != 0;
    static constexpr std::size_t value =
        sizeof(matmul_fe_mark::set < (cell || rt_cell) ? 5 : 6 >) + (cell ? 2 : (rt_cell ? 3 : 0));
};

// Whether a plain call of constant cbs 0 and 1 and a constant block keeps main's section end (llk_matmul_forms.h
// matmul_main_section_end); cb 2 is the output of the production bmm kernels
template <std::uint32_t in0_cb, std::uint32_t in1_cb, std::uint32_t ct, std::uint32_t rt, std::uint32_t kt>
constexpr bool matmul_fe_main_section_end() {
#if defined(UCK_CHLKC_MATH)
    if constexpr (
        in0_cb == 0 && in1_cb == 1 && sizeof(unpack_dst_format) > 2 && ct != MATMUL_ARG_RUNTIME &&
        rt != MATMUL_ARG_RUNTIME && kt != MATMUL_ARG_RUNTIME) {
#ifdef PACKER_L1_ACC
        constexpr bool l1_acc = true;
#else
        constexpr bool l1_acc = false;
#endif
        return matmul_main_section_end(
            MATH_FIDELITY,
            DST_SYNC_MODE == DstSync::SyncHalf,
            DST_ACCUM_MODE,
            static_cast<DataFormat>(unpack_src_format[in1_cb]),
            static_cast<DataFormat>(unpack_src_format[in0_cb]),
            static_cast<DataFormat>(unpack_dst_format[2]),
            rt,
            ct,
            kt,
            MM_THROTTLE,
            l1_acc);
    }
#endif
    return false;
}

// MATMUL_FE_SECTION_END's value: 0, completing tag 21 where the call keeps main's section end (22 unread)
template <std::uint32_t in0_cb, std::uint32_t in1_cb, std::uint32_t ct, std::uint32_t rt, std::uint32_t kt>
struct matmul_fe_section_end_mark {
    static constexpr std::size_t value =
        0 * sizeof(matmul_fe_mark::set < matmul_fe_main_section_end<in0_cb, in1_cb, ct, rt, kt>() ? 21 : 22 >);
};

// the unpack_auto_ttsync of a plain call: the kernel's class rule (MATMUL_FE_MARK 1 or 2, one value per kernel, and tag 8 read at the
// end of the unit), or 3 where the call's cell runs the ttsync unpack in a polling class (MATMUL_FE_CELL_MARK)
template <std::size_t mark>
constexpr std::uint32_t matmul_fe_unpack_ttsync() {
#if defined(UCK_CHLKC_UNPACK)
    constexpr bool runtime_cut =
        (matmul_fe_hifi3_wide() && !matmul_fe_mark::is_used_d<8, std::integral_constant<std::size_t, mark>>(0)) ||
        matmul_fe_hifi3_f32_bfp8_block();
    return mark == 3 ? 3
                     : ((mark == 1 && llk_unpack_AB_matmul_kernel_ttsync() && !runtime_cut &&
                         !matmul_fe_one_tile_kt1_cut<std::integral_constant<std::size_t, mark>>())
                            ? 1
                            : 0);
#else
    return 0;
#endif
}

// Whether an init can key the forms (MATMUL_FE_KDEC's want): run-time ct or rt, constant cbs and kt, and a forms key (llk_matmul_forms.h
// matmul_fe_form_out over the kernel's CB formats). kt is a function argument: no class is instantiated per kt value
template <std::uint32_t in0_cb, std::uint32_t in1_cb, std::uint32_t ct, std::uint32_t rt>
constexpr bool matmul_fe_keyable(const std::uint32_t kt) {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (
        in0_cb < sizeof(unpack_src_format) && in1_cb < sizeof(unpack_src_format) &&
        (ct == MATMUL_ARG_RUNTIME || rt == MATMUL_ARG_RUNTIME)) {
        return kt != MATMUL_ARG_RUNTIME && matmul_fe_form_out(
                                               MATH_FIDELITY,
                                               DST_SYNC_MODE == DstSync::SyncFull,
                                               DST_ACCUM_MODE,
                                               kt,
                                               static_cast<DataFormat>(unpack_src_format[in0_cb]),
                                               static_cast<DataFormat>(unpack_src_format[in1_cb]),
                                               unpack_src_format,
                                               MM_THROTTLE) != DataFormat::Invalid;
    }
#endif
    return false;
}

// the keyed form: the forms table's class of 5 k steps or more into Float16_b (matmul_fe_form_out), for the init and every call
template <bool fkey>
constexpr std::uint32_t matmul_fe_kt_key() {
    return fkey ? MATMUL_FE_FKEY_MIN_K : 0;
}
template <bool fkey>
constexpr DataFormat matmul_fe_out_key() {
    return fkey ? DataFormat::Float16_b : DataFormat::Invalid;
}

// a call that names no cbs (the experimental 2_0 call, whose init is not a front-end init) never runs the keyed forms
template <bool fkey>
constexpr bool matmul_fe_unkeyed() {
    static_assert(!fkey, "a front-end init keyed the matmul forms of a kernel whose 2_0 calls cannot follow it");
    return false;
}

#if defined(UCK_CHLKC_MATH)
// The CBs of the kernel in a block-float format
template <bool = true>
constexpr std::uint64_t matmul_fe_bfp_cbs() {
    std::uint64_t cbs = 0;
    static_assert(sizeof(unpack_src_format) <= 64);
    for (std::uint32_t cb = 0; cb < sizeof(unpack_src_format); cb++) {
        if (unpack_src_format[cb] == to_underlying(DataFormat::Bfp8_b) || unpack_src_format[cb] == to_underlying(DataFormat::Bfp4_b)) {
            cbs |= std::uint64_t{1} << cb;
        }
    }
    return cbs;
}

// A call site with run-time cbs and block (sdpa's matmul_blocks): one row of eight or more tiles over a transposed block-float in1 (Q x K^T
// of a one-tile q chunk) reads slower in the run-time row form, so its init leaves main's tile MOP; calls follow the live form.
// A block of 8 tiles needs a 16-bit DEST at half sync; LoFi blocks keep the row form (not measured slower)
template <std::uint32_t in1_cb, std::uint32_t ct>
constexpr bool matmul_fe_runtime_tile_form_on() {
    return in1_cb == MATMUL_ARG_RUNTIME && ct == MATMUL_ARG_RUNTIME && matmul_fe_bfp_cbs() != 0 && MM_THROTTLE == 0 &&
           !LLK_SIZE_MODE && !(DST_SYNC_MODE == DstSync::SyncHalf && DST_ACCUM_MODE) &&
           MATH_FIDELITY != MathFidelity::LoFi;
}

ALWI bool matmul_fe_runtime_tile_block(
    const std::uint32_t in1_cb_id, const std::uint32_t transpose, const std::uint32_t ct_dim, const std::uint32_t rt_dim) {
    constexpr std::uint64_t bfp_cbs = matmul_fe_bfp_cbs();
    return transpose != 0 && rt_dim == 1 && ct_dim >= MATMUL_FE_BFP_TRANSPOSE_MIN_CT && ((bfp_cbs >> in1_cb_id) & 1);
}

// The phase count of a math init in a kernel that may drop fidelity phases (llk_math_matmul_phases.h), from its cbs' formats
template <std::uint32_t in0_cb, std::uint32_t in1_cb>
ALWI void matmul_fe_phase_init(
    const std::uint32_t in0_cb_id, const std::uint32_t in1_cb_id, const std::uint32_t ct_dim, const std::uint32_t rt_dim) {
    matmul_phase_class_set(0);
    if constexpr (matmul_kernel_phase_elidable() && MM_THROTTLE == 0) {
        if constexpr (in0_cb < sizeof(unpack_src_format) && in1_cb < sizeof(unpack_src_format)) {
            constexpr DataFormat f = matmul_fe_phase_format<in0_cb, in1_cb>();
            constexpr MathFidelity form = matmul_elided_fidelity<f, f, DataFormat::Invalid>();
            if constexpr (is_high_fidelity(form)) {
                constexpr auto in0 = static_cast<DataFormat>(unpack_src_format[in0_cb]);
                constexpr auto in1 = static_cast<DataFormat>(unpack_src_format[in1_cb]);
                constexpr std::uint32_t p = matmul_needed_phases(to_underlying(MATH_FIDELITY), in0, in1);
                matmul_phase_class_set(matmul_phase_class(in0, in1));
                if constexpr (p != to_underlying(form)) {
                    if constexpr (matmul_phases_one_tile_keep(matmul_is_block_float(in0), matmul_is_block_float(in1))) {
                        if (ct_dim != 1 || rt_dim != 1) {
                            matmul_set_mop_phases(p);
                        }
                    } else {
                        matmul_set_mop_phases(p);
                    }
                }
            }
        } else {
            // a run-time pair keeps the requested form (matmul_fe_phase_format), so it is high fidelity
            matmul_cb_phases(to_underlying(MATH_FIDELITY), in0_cb_id, in1_cb_id, ct_dim, rt_dim);
        }
    }
}
#endif

// True when a CB of the kernel holds Bfp8_b (a Bfp4_b mask CB does not count)
constexpr bool matmul_fe_kernel_has_bfp8_cb() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    for (const std::uint8_t f : unpack_src_format) {
        if (f == static_cast<std::uint8_t>(DataFormat::Bfp8_b)) {
            return true;
        }
    }
#endif
    return false;
}
// sdpa's matmul_blocks (run-time cbs in a kernel of 12 or more CBs: the attention kernels, not bmm) with no Bfp8_b CB
// at HiFi2, half sync and a 16-bit DEST: main's unpack and math; the matmul forms read slower there on p100a
// (joint sdpa k128 q32 bf16). Also any run-time-cb call in a kernel of 33 or more CBs (kda prepare_chunk_recurrence): the
// forms' code put that program over the kernel config buffer with the device profiler on.
template <std::uint32_t in0_cb, std::uint32_t in1_cb>
constexpr bool matmul_fe_main_runtime() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    constexpr std::uint32_t cbs = ::ckernel::llk_configured_cbs(unpack_src_format);
    return in0_cb == MATMUL_ARG_RUNTIME && in1_cb == MATMUL_ARG_RUNTIME && MM_THROTTLE == 0 && !LLK_SIZE_MODE &&
           (cbs >= 33 || (!matmul_fe_kernel_has_bfp8_cb() && MATH_FIDELITY == MathFidelity::HiFi2 &&
                          DST_SYNC_MODE == DstSync::SyncHalf && !DST_ACCUM_MODE && cbs >= 12));
#else
    return false;
#endif
}

// mark: MATMUL_FE_MARK() from the unpack and pack macros; fkey: the kernel's forms key decision (MATMUL_FE_KDEC)
template <std::uint32_t in0_cb, std::uint32_t in1_cb, std::uint32_t ct, std::uint32_t rt, std::size_t mark = 0, bool fkey = false>
ALWI void matmul_block_init_fe(
    const std::uint32_t call_line,
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    const std::uint32_t transpose = 0,
    std::uint32_t ct_dim = 1,
    std::uint32_t rt_dim = 1,
    std::uint32_t kt_dim = 1) {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (matmul_fe_main_runtime<in0_cb, in1_cb>()) {
        LLK_SAN_FUNCTION();
        state_configure(in1_cb_id, in0_cb_id, call_line);
        UNPACK((mm_main::llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
        MATH((mm_main_rm::llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, false>(
            in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
        MATH((throttled_mop_status = 0));
    } else
#endif
    {
        // a kernel bound by the kernel config buffer runs main's direction and math
        constexpr DataFormat f = LLK_SIZE_MODE ? DataFormat::Invalid : matmul_fe_phase_format<in0_cb, in1_cb>();
        constexpr std::uint32_t AUTO = LLK_SIZE_MODE ? 0 : MATMUL_REUSE_DIR_AUTO;
#if defined(UCK_CHLKC_MATH)
        if constexpr (matmul_fe_runtime_tile_form_on<in1_cb, ct>()) {
            // the tile MOP's init alone, not after the row form's
            if (matmul_fe_runtime_tile_block(in1_cb_id, transpose, ct_dim, rt_dim)) {
                LLK_SAN_FUNCTION();
                state_configure(in1_cb_id, in0_cb_id, call_line);
                llk_math_matmul_init<MATH_FIDELITY, 0 /*throttle*/, false /*row_mop*/, true /*tile_mop*/>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim);
                throttled_mop_status = 0;
                // the tile init also drops the fidelity phases the cbs' formats do not use
                matmul_fe_phase_init<in0_cb, in1_cb>(in0_cb_id, in1_cb_id, ct_dim, rt_dim);
                return;
            }
        }
#endif
        matmul_block_init<
            false /*row_mop*/,
            matmul_fe_unpack_ttsync<mark>() /*unpack_auto_ttsync*/,
            matmul_fe_kt_key<fkey>() /*kt_per_section*/,
            DataFormat::Invalid /*out_format*/,
            0 /*in1_order*/,
            f /*in0_format*/,
            f /*in1_format*/,
            AUTO /*reuse_dir*/,
            false /*row_end_fold*/,
            0 /*stream_z*/,
            matmul_fe_key<ct, rt>(rt) /*block_rt*/,
            matmul_fe_key<ct, rt>(ct) /*block_ct*/,
            0 /*block_kt*/,
            matmul_fe_out_key<fkey>() /*form_out_key*/>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim, call_line);
#if defined(UCK_CHLKC_MATH)
        // a kernel bound by the kernel config buffer keeps main's direction and math, so this folds away for it; the others drop the phases their
        // cbs' formats do not use
        matmul_fe_phase_init<in0_cb, in1_cb>(in0_cb_id, in1_cb_id, ct_dim, rt_dim);
#endif
    }
}

template <
    std::uint32_t in0_cb,
    std::uint32_t in1_cb,
    std::uint32_t ct,
    std::uint32_t rt,
    std::size_t mark = 0,
    bool fkey = false,
    std::uint32_t kt = MATMUL_ARG_RUNTIME>
ALWI void matmul_block_fe(
    const std::uint32_t call_line,
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim) {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    if constexpr (matmul_fe_main_runtime<in0_cb, in1_cb>()) {
        LLK_SAN_FUNCTION();
        state_configure(in1_cb_id, in0_cb_id, call_line);
        UNPACK((mm_main::llk_unpack_AB_matmul(
            in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
        MATH((mm_main_rm::matmul_block_math_dynamic_throttle<false>(in0_cb_id, in1_cb_id, idst, transpose, ct_dim, rt_dim)));
    } else
#endif
    {
        // a kernel bound by the kernel config buffer runs main's direction and math
        constexpr DataFormat f = LLK_SIZE_MODE ? DataFormat::Invalid : matmul_fe_phase_format<in0_cb, in1_cb>();
        constexpr std::uint32_t AUTO = LLK_SIZE_MODE ? 0 : MATMUL_REUSE_DIR_AUTO;
#if defined(UCK_CHLKC_UNPACK)
        if constexpr (mark == 4) {
            if (ct_dim == 1 && rt_dim == 1 && kt_dim >= matmul_fe_rt_ttsync_kt<in0_cb, in1_cb, kt>()) {
                matmul_block<
                    false /*row_mop*/,
                    3 /*unpack_auto_ttsync*/,
                    matmul_fe_kt_key<fkey>() /*kt_per_section*/,
                    DataFormat::Invalid /*out_format*/,
                    0 /*in1_order*/,
                    f /*in0_format*/,
                    f /*in1_format*/,
                    AUTO /*reuse_dir*/,
                    false /*row_end_fold*/,
                    0 /*stream_z*/,
                    matmul_fe_key<ct, rt>(rt) /*block_rt*/,
                    matmul_fe_key<ct, rt>(ct) /*block_ct*/,
                    0 /*block_kt*/,
                    matmul_fe_out_key<fkey>() /*form_out_key*/>(
                    in0_cb_id,
                    in1_cb_id,
                    in0_tile_index,
                    in1_tile_index,
                    idst,
                    transpose,
                    ct_dim,
                    rt_dim,
                    kt_dim,
                    call_line);
                return;
            }
        }
#endif
        matmul_block<
            false /*row_mop*/,
            matmul_fe_unpack_ttsync<mark>() /*unpack_auto_ttsync*/,
            matmul_fe_kt_key<fkey>() /*kt_per_section*/,
            DataFormat::Invalid /*out_format*/,
            0 /*in1_order*/,
            f /*in0_format*/,
            f /*in1_format*/,
            AUTO /*reuse_dir*/,
            false /*row_end_fold*/,
            0 /*stream_z*/,
            matmul_fe_key<ct, rt>(rt) /*block_rt*/,
            matmul_fe_key<ct, rt>(ct) /*block_ct*/,
            0 /*block_kt*/,
            matmul_fe_out_key<fkey>() /*form_out_key*/>(
            in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, idst, transpose, ct_dim, rt_dim, kt_dim, call_line);
    }
}

// Runs the K loop of a plain matmul_block_k call (the macros below): a call, so ckernel::matmul_block_k(...) stays
// valid
template <typename Loop>
ALWI void matmul_block_k_fe(const Loop loop) {
    loop();
}
#endif

}  // namespace ckernel

// Not in a kernel that includes the id-free (2.0) compute API (experimental/2_0/internal/no_call_site_macros.h).
#if defined(ARCH_BLACKHOLE) && !defined(CKERNEL_NO_CALL_SITE_MACROS)

// the cb ids, ct and rt of a plain call where they are constant expressions (pk-state's front-end dispatch); a call
// with template arguments is not a macro call
#define MATMUL_FE_C(x) (__builtin_constant_p(::ckernel::matmul_fe_cb(x)) ? ::ckernel::matmul_fe_cb(x) : ::ckernel::MATMUL_ARG_RUNTIME)
#define MATMUL_FE_NARG(...) MATMUL_FE_NARG_(__VA_ARGS__, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
#define MATMUL_FE_NARG_(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, N, ...) N
#define MATMUL_FE_CAT(a, b) MATMUL_FE_CAT_(a, b)
#define MATMUL_FE_CAT_(a, b) a##b
// ct and rt key only the math init; elsewhere naming them in the dispatch moved the register allocation of run-time
// dims
#if defined(UCK_CHLKC_MATH)
// every math init and call carries the kernel's forms key decision (MATMUL_FE_KDEC); an init of run-time ct or rt and constant kt may key it
#define matmul_block_init(...) MATMUL_FE_CAT(MATMUL_FE_INIT_, MATMUL_FE_NARG(__VA_ARGS__))(__VA_ARGS__)
#define MATMUL_FE_INIT_2(a, b) \
    matmul_block_init_fe<MATMUL_FE_C(a), MATMUL_FE_C(b), 1, 1, MATMUL_FE_SHAPE(1, 1), MATMUL_FE_KDEC(a, false)>(__builtin_LINE(), a, b)
#define MATMUL_FE_INIT_3(a, b, tr) \
    matmul_block_init_fe<MATMUL_FE_C(a), MATMUL_FE_C(b), 1, 1, MATMUL_FE_SHAPE(1, 1), MATMUL_FE_KDEC(a, false)>(__builtin_LINE(), a, b, tr)
#define MATMUL_FE_INIT_4(a, b, tr, ct)                                                                         \
    matmul_block_init_fe<MATMUL_FE_C(a), MATMUL_FE_C(b), MATMUL_FE_C(ct), 1, MATMUL_FE_SHAPE(ct, 1), MATMUL_FE_KDEC(a, false)>( \
        __builtin_LINE(), a, b, tr, ct)
#define MATMUL_FE_INIT_5(a, b, tr, ct, rt)                                                                              \
    matmul_block_init_fe<MATMUL_FE_C(a), MATMUL_FE_C(b), MATMUL_FE_C(ct), MATMUL_FE_C(rt), MATMUL_FE_SHAPE(ct, rt), MATMUL_FE_KDEC(a, false)>( \
        __builtin_LINE(), a, b, tr, ct, rt)
#define MATMUL_FE_INIT_6(a, b, tr, ct, rt, kt)                                                               \
    matmul_block_init_fe<                                                                                    \
        MATMUL_FE_C(a),                                                                                      \
        MATMUL_FE_C(b),                                                                                      \
        MATMUL_FE_C(ct),                                                                                     \
        MATMUL_FE_C(rt),                                                                                     \
        MATMUL_FE_SHAPE(ct, rt) + MATMUL_FE_KT1(kt),                                                         \
        MATMUL_FE_KDEC(                                                                                      \
            a,                                                                                               \
            (::ckernel::matmul_fe_keyable<MATMUL_FE_C(a), MATMUL_FE_C(b), MATMUL_FE_C(ct), MATMUL_FE_C(rt)>( \
                MATMUL_FE_CK(kt))))>(__builtin_LINE(), a, b, tr, ct, rt, kt)
#define MATMUL_FE_INIT_7(a, b, tr, ct, rt, kt, line)                                                         \
    matmul_block_init_fe<                                                                                    \
        MATMUL_FE_C(a),                                                                                      \
        MATMUL_FE_C(b),                                                                                      \
        MATMUL_FE_C(ct),                                                                                     \
        MATMUL_FE_C(rt),                                                                                     \
        MATMUL_FE_SHAPE(ct, rt) + MATMUL_FE_KT1(kt),                                                         \
        MATMUL_FE_KDEC(                                                                                      \
            a,                                                                                               \
            (::ckernel::matmul_fe_keyable<MATMUL_FE_C(a), MATMUL_FE_C(b), MATMUL_FE_C(ct), MATMUL_FE_C(rt)>( \
                MATMUL_FE_CK(kt))))>(line, a, b, tr, ct, rt, kt)
#define matmul_block(...) MATMUL_FE_CAT(MATMUL_FE_BLOCK_, MATMUL_FE_NARG(__VA_ARGS__))(__VA_ARGS__)
#define MATMUL_FE_SECTION_END(a, b, ct, rt, kt) \
    ::ckernel::matmul_fe_section_end_mark<      \
        MATMUL_FE_C(a),                         \
        MATMUL_FE_C(b),                         \
        MATMUL_FE_C(ct),                        \
        MATMUL_FE_C(rt),                        \
        MATMUL_FE_CK(kt)>::value
#define MATMUL_FE_BLOCK_9(a, b, i0, i1, d, tr, ct, rt, kt)                                     \
    matmul_block_fe<                                                                           \
        MATMUL_FE_C(a),                                                                        \
        MATMUL_FE_C(b),                                                                        \
        MATMUL_FE_C(ct),                                                                       \
        MATMUL_FE_C(rt),                                                                       \
        MATMUL_FE_SHAPE(ct, rt) + MATMUL_FE_KT1(kt) + MATMUL_FE_SECTION_END(a, b, ct, rt, kt), \
        MATMUL_FE_KDEC(a, false)>(__builtin_LINE(), a, b, i0, i1, d, tr, ct, rt, kt)
#define MATMUL_FE_BLOCK_10(a, b, i0, i1, d, tr, ct, rt, kt, line)                              \
    matmul_block_fe<                                                                           \
        MATMUL_FE_C(a),                                                                        \
        MATMUL_FE_C(b),                                                                        \
        MATMUL_FE_C(ct),                                                                       \
        MATMUL_FE_C(rt),                                                                       \
        MATMUL_FE_SHAPE(ct, rt) + MATMUL_FE_KT1(kt) + MATMUL_FE_SECTION_END(a, b, ct, rt, kt), \
        MATMUL_FE_KDEC(a, false)>(line, a, b, i0, i1, d, tr, ct, rt, kt)
#else
// the unpack and pack macros: the class rule's mark and the shape mark, and on a call that names ct, rt and kt the cell mark; every
// init and call carries the kernel's forms key decision as the math macros do
#define matmul_block_init(...) MATMUL_FE_CAT(MATMUL_FE_UINIT_, MATMUL_FE_NARG(__VA_ARGS__))(__VA_ARGS__)
#define MATMUL_FE_UINIT(a, b, ct, rt) \
    matmul_block_init_fe<MATMUL_FE_C(a), MATMUL_FE_C(b), ::ckernel::MATMUL_ARG_RUNTIME, ::ckernel::MATMUL_ARG_RUNTIME, MATMUL_FE_MARK() + MATMUL_FE_SHAPE(ct, rt) + MATMUL_FE_PACK_SHAPE(ct, rt), \
                         MATMUL_FE_KDEC(a, false)>
#if defined(UCK_CHLKC_PACK)
// a dim that is a constant expression, 0xFF otherwise (by value, as MATMUL_FE_SHAPE)
#define MATMUL_FE_V(x)                                                                   \
    (__builtin_constant_p(::ckernel::matmul_fe_cb(::ckernel::matmul_fe_dim(x))) ? ::ckernel::matmul_fe_cb(::ckernel::matmul_fe_dim(x)) \
                                                                                 : ::ckernel::MATMUL_ARG_RUNTIME)
// 0, marking the init's block for the pack (cpack_common.h llk_pack_shape_set): 5 constant and not tall, 6 constant and tall,
// 7 (read by nothing) run time
#define MATMUL_FE_PACK_SHAPE(ct, rt)                                                                   \
    (0 * sizeof(::ckernel::packer::llk_pack_shape_set<                                                \
             (MATMUL_FE_V(ct) == ::ckernel::MATMUL_ARG_RUNTIME || MATMUL_FE_V(rt) == ::ckernel::MATMUL_ARG_RUNTIME) ? 7                                \
             : (MATMUL_FE_V(rt) >= 4 && MATMUL_FE_V(ct) <= 2)       ? 6                                \
                                                                    : 5>) +                            \
     0 * sizeof(::ckernel::packer::llk_pack_shape_set<(MATMUL_FE_V(rt) == 1u && MATMUL_FE_V(ct) >= 2u && MATMUL_FE_V(ct) != ::ckernel::MATMUL_ARG_RUNTIME) ? 9 : 10>))
// 0, marking a call with a constant kt of 1 for the pack (11)
#define MATMUL_FE_PACK_KT1(kt) \
    (0 * sizeof(::ckernel::packer::llk_pack_shape_set < (MATMUL_FE_CK(kt) == 1u) ? 11 : 12 >))
#else
#define MATMUL_FE_PACK_SHAPE(ct, rt) 0
#define MATMUL_FE_PACK_KT1(kt) 0
#endif
#define MATMUL_FE_UCELL(a, b, ct, rt, kt)                                                                      \
    matmul_block_init_fe<                                                                                      \
        MATMUL_FE_C(a),                                                                                        \
        MATMUL_FE_C(b),                                                                                        \
        0xFFu,                                                                                                 \
        0xFFu,                                                                                                 \
        MATMUL_FE_CELL_MARK(a, b, ct, rt, kt) + MATMUL_FE_SHAPE(ct, rt) + MATMUL_FE_PACK_SHAPE(ct, rt) +       \
            MATMUL_FE_PACK_KT1(kt),                                                                            \
        MATMUL_FE_KDEC(                                                                                        \
            a,                                                                                                 \
            (::ckernel::matmul_fe_keyable<MATMUL_FE_C(a), MATMUL_FE_C(b), MATMUL_FE_CK(ct), MATMUL_FE_CK(rt)>( \
                MATMUL_FE_CK(kt))))>
#define MATMUL_FE_UINIT_2(a, b) MATMUL_FE_UINIT(a, b, 1, 1)(__builtin_LINE(), a, b)
#define MATMUL_FE_UINIT_3(a, b, tr) MATMUL_FE_UINIT(a, b, 1, 1)(__builtin_LINE(), a, b, tr)
#define MATMUL_FE_UINIT_4(a, b, tr, ct) MATMUL_FE_UINIT(a, b, ct, 1)(__builtin_LINE(), a, b, tr, ct)
#define MATMUL_FE_UINIT_5(a, b, tr, ct, rt) MATMUL_FE_UINIT(a, b, ct, rt)(__builtin_LINE(), a, b, tr, ct, rt)
#define MATMUL_FE_UINIT_6(a, b, tr, ct, rt, kt) MATMUL_FE_UCELL(a, b, ct, rt, kt)(__builtin_LINE(), a, b, tr, ct, rt, kt)
#define MATMUL_FE_UINIT_7(a, b, tr, ct, rt, kt, line) MATMUL_FE_UCELL(a, b, ct, rt, kt)(line, a, b, tr, ct, rt, kt)
#define matmul_block(...) MATMUL_FE_CAT(MATMUL_FE_UBLOCK_, MATMUL_FE_NARG(__VA_ARGS__))(__VA_ARGS__)
#define MATMUL_FE_UBCELL(a, b, ct, rt, kt)                                                         \
    matmul_block_fe<                                                                               \
        MATMUL_FE_C(a),                                                                            \
        MATMUL_FE_C(b),                                                                            \
        ::ckernel::MATMUL_ARG_RUNTIME,                                                             \
        ::ckernel::MATMUL_ARG_RUNTIME,                                                             \
        MATMUL_FE_CELL_MARK(a, b, ct, rt, kt) + MATMUL_FE_SHAPE(ct, rt) + MATMUL_FE_PACK_KT1(kt) + \
            MATMUL_FE_ONE_TILE_KT1(ct, rt, kt),                                                    \
        MATMUL_FE_KDEC(a, false),                                                                  \
        MATMUL_FE_CK(kt)>
#define MATMUL_FE_UBLOCK_9(a, b, i0, i1, d, tr, ct, rt, kt) \
    MATMUL_FE_UBCELL(a, b, ct, rt, kt)(__builtin_LINE(), a, b, i0, i1, d, tr, ct, rt, kt)
#define MATMUL_FE_UBLOCK_10(a, b, i0, i1, d, tr, ct, rt, kt, line) \
    MATMUL_FE_UBCELL(a, b, ct, rt, kt)(line, a, b, i0, i1, d, tr, ct, rt, kt)
#endif
// A plain matmul_block_k call (no template arguments): its k_steps matmul_block calls through the matmul_block macro
// above, so each step carries the kernel's forms key decision and the call site's cell as the init does. A
// template-qualified call (matmul_block_k<row_mop>) is not a macro call and keeps the default keys. Each form expands
// to a call of matmul_block_k_fe, so a ckernel:: qualified plain call builds too. k_steps, the two tile indices and the
// stride are evaluated once, as the function's arguments were; the cb ids and the block dims key the cell and stay as
// written.
#define MATMUL_FE_NARG13(...) MATMUL_FE_NARG13_(__VA_ARGS__, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
#define MATMUL_FE_NARG13_(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, N, ...) N
#define matmul_block_k(...) MATMUL_FE_CAT(MATMUL_FE_BLOCK_K_, MATMUL_FE_NARG13(__VA_ARGS__))(__VA_ARGS__)
#define MATMUL_FE_BLOCK_K_11(a, b, i0, i1, d, tr, ct, rt, kt, k_steps, stride)                                         \
    matmul_block_k_fe([&]() __attribute__((always_inline)) {                                                           \
        const std::uint32_t matmul_fe_n = (k_steps), matmul_fe_i0 = (i0), matmul_fe_i1 = (i1), matmul_fe_s = (stride); \
        for (std::uint32_t matmul_fe_k = 0; matmul_fe_k < matmul_fe_n; matmul_fe_k++) {                                \
            matmul_block(                                                                                              \
                a, b, matmul_fe_i0 + matmul_fe_k, matmul_fe_i1 + matmul_fe_k * matmul_fe_s, d, tr, ct, rt, kt);        \
        }                                                                                                              \
    })
// The twelfth argument is in0_k_stride (the tile stride between the in0 tiles of consecutive K steps), the thirteenth the call line,
// as in the function's parameter order.
#define MATMUL_FE_BLOCK_K_12(a, b, i0, i1, d, tr, ct, rt, kt, k_steps, stride, in0_stride)                             \
    matmul_block_k_fe([&]() __attribute__((always_inline)) {                                                           \
        const std::uint32_t matmul_fe_n = (k_steps), matmul_fe_i0 = (i0), matmul_fe_i1 = (i1), matmul_fe_s = (stride), \
                            matmul_fe_s0 = (in0_stride);                                                               \
        for (std::uint32_t matmul_fe_k = 0; matmul_fe_k < matmul_fe_n; matmul_fe_k++) {                                \
            matmul_block(                                                                                              \
                a,                                                                                                     \
                b,                                                                                                     \
                matmul_fe_i0 + matmul_fe_k * matmul_fe_s0,                                                             \
                matmul_fe_i1 + matmul_fe_k * matmul_fe_s,                                                              \
                d,                                                                                                     \
                tr,                                                                                                    \
                ct,                                                                                                    \
                rt,                                                                                                    \
                kt);                                                                                                   \
        }                                                                                                              \
    })
#define MATMUL_FE_BLOCK_K_13(a, b, i0, i1, d, tr, ct, rt, kt, k_steps, stride, in0_stride, line)                       \
    matmul_block_k_fe([&]() __attribute__((always_inline)) {                                                           \
        const std::uint32_t matmul_fe_n = (k_steps), matmul_fe_i0 = (i0), matmul_fe_i1 = (i1), matmul_fe_s = (stride), \
                            matmul_fe_s0 = (in0_stride);                                                               \
        for (std::uint32_t matmul_fe_k = 0; matmul_fe_k < matmul_fe_n; matmul_fe_k++) {                                \
            matmul_block(                                                                                              \
                a,                                                                                                     \
                b,                                                                                                     \
                matmul_fe_i0 + matmul_fe_k * matmul_fe_s0,                                                             \
                matmul_fe_i1 + matmul_fe_k * matmul_fe_s,                                                              \
                d,                                                                                                     \
                tr,                                                                                                    \
                ct,                                                                                                    \
                rt,                                                                                                    \
                kt,                                                                                                    \
                line);                                                                                                 \
        }                                                                                                              \
    })
#endif
