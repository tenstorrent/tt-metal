// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common.h"
#ifdef TRISC_MATH
#include "experimental/llk_math_matmul_custom_api.h"
#endif
#ifdef TRISC_UNPACK
#include "llk_unpack_AB_matmul_api.h"
#ifdef ARCH_BLACKHOLE
#include "llk_unpack_AB_matmul_main.h"
#endif
#endif
PACK_MATMUL_API(3)

// defines the default throttle level for no-mop matmul kernels (default 0)
#ifndef MM_THROTTLE
#define MM_THROTTLE 0
#endif

namespace ckernel {

// The unpack of the no-MOP matmul calls below on Blackhole is main's (mm_main) or the matmul LLK's. The caller picks it with the main_unpack
// template argument of mm_no_mop_init_short, matmul_block_no_mop, mm_no_mop_reinit_short and their fidelity variants: false (the default) is the
// matmul LLK's unpack, true is main's, for a call site where main's read faster. The init and the calls of one matmul take the same value.
// Other architectures have one unpack and ignore the argument.

#ifdef TRISC_UNPACK
template <MathFidelity math_fidelity, bool main_unpack>
ALWI void mm_no_mop_unpack_init(
    uint32_t in0_cb_id, uint32_t in1_cb_id, const bool transpose, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
#ifdef ARCH_BLACKHOLE
    if constexpr (main_unpack) {
        mm_main::llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim);
        return;
    }
#endif
    llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim);
}

template <MathFidelity math_fidelity, bool main_unpack>
ALWI void mm_no_mop_unpack(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    uint32_t in0_tile_index,
    uint32_t in1_tile_index,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
#ifdef ARCH_BLACKHOLE
    if constexpr (main_unpack) {
        mm_main::llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim);
        return;
    }
    // per row: behind the no-MOP math the hoisted row loop reads slower than main
    // the unpack levers are not wired in this change: this is main's call
    llk_unpack_AB_matmul<
        LLK_UNPACK_AUTO_TTSYNC_OFF /*auto_ttsync*/,
        0 /*kt_per_section*/,
        DataFormat::Invalid /*out_format*/,
        0 /*stream_z*/,
        0 /*reuse_dir*/,
        true /*unkeyed_hoist*/,
        false /*one_tile_key*/,
        true /*unhoist*/>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim);
#else
    llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim);
#endif
}
#endif

/**
 * Set the distance, in tiles, between streamed columns of matmul's second input.
 * Use after matmul init/reinit, with ct_dim >= rt_dim and no in1 kernel broadcast.
 * Does not change tile geometry or the starting tile index of a matmul call.
 * The tile-size times stride must fit the 16-bit unpacker address-step register.
 * Restore with stride_tiles=1 before another operation uses the unpacker.
 */
ALWI void matmul_set_in1_column_stride(uint32_t in1_cb_id, uint32_t stride_tiles) {
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(in1_cb_id, stride_tiles)));
}

// clang-format off
/**
 * Short initialization for the no-MOP matmul block operation. Configures only the unpacker and math
 * engine, without touching hardware configuration or pack. Safe to call at any point mid-kernel.
 * On Wormhole, the current no-MOP implementation is intentionally scoped to the SDPA full-tile,
 * throttle-0 path.
 *
 * Return value: None
 *
 * | Argument  | Description                                                   | Type     | Valid Range                                      | Required |
 * |-----------|---------------------------------------------------------------|----------|--------------------------------------------------|----------|
 * | in0_cb_id | The identifier of the first input circular buffer (CB)        | uint32_t | 0 to 31                                          | True     |
 * | in1_cb_id | The identifier of the second input circular buffer (CB)       | uint32_t | 0 to 31                                          | True     |
 * | transpose | The transpose flag for performing transpose operation on B    | bool     | Must be true or false                            | False    |
 * | ct_dim    | The number of columns of the output matrix in tiles           | uint32_t | 1 to 2^32-1                                      | False    |
 * | rt_dim    | The number of rows of the output matrix in tiles              | uint32_t | 1 to 2^32-1                                      | False    |
 * | kt_dim    | The inner dim of the input matrices in tiles                  | uint32_t | 1 to 2^32-1                                      | False    |
 */
// clang-format on
template <bool main_unpack = false>
ALWI void mm_no_mop_init_short(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    const bool transpose = false,
    uint32_t ct_dim = 1,
    uint32_t rt_dim = 1,
    uint32_t kt_dim = 1) {
    UNPACK((mm_no_mop_unpack_init<MATH_FIDELITY, main_unpack>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init_no_mop<MATH_FIDELITY, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
    PACK_MATH_CONTEXT(true /*matmul*/);
}

// clang-format off
/**
 * Performs a block-sized matrix multiplication C=A*B using direct replay buffer execution instead of
 * a MOP. Accumulates the result into DST (DST += C). The DST register buffer must be in acquired
 * state via acquire_dst call. This call is blocking and is only available on the compute engine.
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
template <bool main_unpack = false>
ALWI void matmul_block_no_mop(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    uint32_t in0_tile_index,
    uint32_t in1_tile_index,
    uint32_t idst,
    const bool transpose,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
#ifdef ARCH_BLACKHOLE
    // Blackhole picks the unpack with main_unpack; the math call is the one of the other architectures below.
    UNPACK((
        mm_no_mop_unpack<MATH_FIDELITY, main_unpack>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_no_mop<MATH_FIDELITY, MM_THROTTLE>(in0_cb_id, in1_cb_id, idst, ct_dim, rt_dim)));
#else
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
    // Pass the operand cb ids so the math execute replays the geometry-correct length (16x32 tiny tiles use a
    // shorter replay than full 32x32 tiles). Quasar derives it from the tile shapes when they are compile-time
    // constants and otherwise uses the window llk_math_matmul_init_no_mop recorded.
    MATH((llk_math_matmul_no_mop<MATH_FIDELITY, MM_THROTTLE>(in0_cb_id, in1_cb_id, idst, ct_dim, rt_dim)));
#endif
}

// clang-format off
/**
 * Lightweight no-MOP matmul reinit for steady-state loops where tile formats/dim assumptions
 * are unchanged. Reprograms unpack matmul setup and restores math addrmods without full init.
 * On Wormhole, this reinit path is only intended for the SDPA full-tile, throttle-0 use case.
 *
 * Return value: None
 */
// clang-format on
template <bool main_unpack = false>
ALWI void mm_no_mop_reinit_short(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    const bool transpose = false,
    uint32_t ct_dim = 1,
    uint32_t rt_dim = 1,
    uint32_t kt_dim = 1) {
    PACK_MATH_CONTEXT(true /*matmul*/);
    UNPACK((mm_no_mop_unpack_init<MATH_FIDELITY, main_unpack>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    // Both arches now re-derive operand tile geometry in reinit so 16x32 tiny-tile addrmods are
    // restored (previously the Blackhole branch dropped the cb ids and reset to full-32x32 addrmods).
    MATH((llk_math_matmul_reinit_no_mop<MATH_FIDELITY, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
}

// Fidelity-explicit variants of the three calls above, for a kernel that runs a matmul at a fidelity other than
// MATH_FIDELITY. The replay image depends on the fidelity, so switching needs the full init.
template <MathFidelity math_fidelity, bool main_unpack = false>
ALWI void mm_no_mop_init_short_fidelity(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    const bool transpose = false,
    uint32_t ct_dim = 1,
    uint32_t rt_dim = 1,
    uint32_t kt_dim = 1) {
    UNPACK((mm_no_mop_unpack_init<math_fidelity, main_unpack>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init_no_mop<math_fidelity, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
    PACK_MATH_CONTEXT(true /*matmul*/);
}

template <MathFidelity math_fidelity, bool main_unpack = false>
ALWI void matmul_block_no_mop_fidelity(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    uint32_t in0_tile_index,
    uint32_t in1_tile_index,
    uint32_t idst,
    const bool transpose,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    UNPACK((
        mm_no_mop_unpack<math_fidelity, main_unpack>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_no_mop<math_fidelity, MM_THROTTLE>(in0_cb_id, in1_cb_id, idst, ct_dim, rt_dim)));
}

template <MathFidelity math_fidelity, bool main_unpack = false>
ALWI void mm_no_mop_reinit_short_fidelity(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    const bool transpose = false,
    uint32_t ct_dim = 1,
    uint32_t rt_dim = 1,
    uint32_t kt_dim = 1) {
    PACK_MATH_CONTEXT(true /*matmul*/);
    UNPACK((mm_no_mop_unpack_init<math_fidelity, main_unpack>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_reinit_no_mop<math_fidelity, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
}

}  // namespace ckernel
