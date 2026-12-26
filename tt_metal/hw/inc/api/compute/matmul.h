// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/sentinel/compute_kernel_sentinel.h"
#include "llk_assert.h"
#include "sanitizer/api.h"
#ifdef TRISC_MATH
#include "llk_math_matmul_api.h"
#endif
#ifdef TRISC_UNPACK
#include "llk_unpack_AB_matmul_api.h"
#include "llk_unpack_common_api.h"
#endif
// defines the default throttle level for matmul kernels (default 0)
#ifndef MM_THROTTLE
#define MM_THROTTLE 0
#endif
namespace ckernel {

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
template <bool row_mop = false>
ALWI void matmul_block_math_dynamic_throttle(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t k_steps = 1) {
    LLK_SAN_FUNCTION();
#ifndef ARCH_QUASAR
    // Dynamic throttling is only available on Blackhole architecture
    // Check firmware-controlled throttle enable flag (even = no throttle, odd = throttle)
    volatile std::uint32_t mm_throttle_en = *(throttle_ptr) % 2;
    if (mm_throttle_en) {
        if (throttled_mop_status != 1) {
            MATH((
                llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE_MAX>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
            throttled_mop_status = 1;
        }
        MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE_MAX>(idst, ct_dim, rt_dim, k_steps)));
    } else {
        if (throttled_mop_status != 0) {
            MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, row_mop>(
                in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
            throttled_mop_status = 0;
        }
        MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE, row_mop>(idst, ct_dim, rt_dim, k_steps)));
    }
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
 * Return value: None
 *
 * | Argument       | Description                                                   | Type     | Valid Range                                       | Required |
 * |----------------|---------------------------------------------------------------|----------|---------------------------------------------------|----------|
 * | in0_cb_id      | The identifier of the first input circular buffer (CB)        | uint32_t | 0 to 31                                           | True     |
 * | in1_cb_id      | The identifier of the second input circular buffer (CB)       | uint32_t | 0 to 31                                           | True     |
 * | transpose      | The transpose flag for performing transpose operation on B    | uint32_t | Any positive value will indicate transpose is set | False    |
 */
// clang-format on
ALWI void matmul_init(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    const std::uint32_t transpose = 0,
    std::uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#ifdef ARCH_BLACKHOLE
    MATH((llk_math_matmul_1x1_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose)));
    UNPACK((llk_unpack_AB_matmul_1x1_init(in0_cb_id, in1_cb_id, transpose)));
#elif !defined(ARCH_QUASAR)
    MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0_cb_id, in1_cb_id, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose)));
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
ALWI void matmul_tiles(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst) {
    LLK_SAN_FUNCTION();
#ifdef ARCH_BLACKHOLE
    UNPACK((llk_unpack_AB_matmul_1x1(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index)));
    MATH((llk_math_matmul_1x1<MATH_FIDELITY, MM_THROTTLE>(idst)));
#else
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index)));
#ifndef ARCH_QUASAR
    MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(idst)));
#else
    MATH((llk_math_matmul_tile(idst)));
#endif
#endif
}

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
 * Template parameter row_mop (default false; Blackhole only, a build error elsewhere): run each reuse row of the
 * output block as one math MOP instead of one MOP per tile. Bit-identical to the per-tile MOP (see
 * _llk_math_matmul_init_). Full 32x32 in0/in1 tiles only; every matmul_block / matmul_block_k after this init must
 * pass the same row_mop, ct_dim and rt_dim.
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
template <bool row_mop = false>
ALWI void matmul_block_init(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    const std::uint32_t transpose = 0,
    std::uint32_t ct_dim = 1,
    std::uint32_t rt_dim = 1,
    std::uint32_t kt_dim = 1,
    std::uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#ifndef ARCH_QUASAR
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, row_mop>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
#ifdef ARCH_BLACKHOLE
    // Dynamic throttling is only available on Blackhole architecture
    MATH((throttled_mop_status = 0));
#endif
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
 *
 * Template parameter row_mop: as at matmul_block_init (default false).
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
template <bool row_mop = false>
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
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#ifndef ARCH_QUASAR
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
#ifdef ARCH_BLACKHOLE
    // Dynamic throttling is only available on Blackhole architecture
    MATH((matmul_block_math_dynamic_throttle<row_mop>(in0_cb_id, in1_cb_id, idst, transpose, ct_dim, rt_dim)));
#else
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
 * whose in1 block is row-major with in1_k_stride tiles per row. The unpacker unpacks the k_steps in0/in1 sets and the
 * math thread runs them in one LLK call. With row_mop (Blackhole) and a single reuse row (rt_dim == 1, or
 * ct_dim == 1) it writes the DEST offset once for all steps and runs one MOP per step with nothing between the runs.
 *
 * Template parameter row_mop: as at matmul_block_init (default false).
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
#ifndef ARCH_QUASAR
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#ifdef ARCH_BLACKHOLE
    UNPACK((llk_unpack_AB_matmul_k(
        in0_cb_id,
        in1_cb_id,
        in0_tile_index,
        in1_tile_index,
        ct_dim,
        rt_dim,
        kt_dim,
        k_steps,
        in1_k_stride,
        in0_k_stride)));
    // Dynamic throttling is only available on Blackhole architecture
    MATH((matmul_block_math_dynamic_throttle<row_mop>(in0_cb_id, in1_cb_id, idst, transpose, ct_dim, rt_dim, k_steps)));
#else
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
#endif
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

#if defined(ARCH_BLACKHOLE) && defined(TRISC_MATH)
template <std::uint32_t ct_dim, std::uint32_t rt_dim, std::uint32_t kt_dim, bool row_mop = false, bool k_gt_1 = true>
ALWI void matmul_block_math_dynamic_throttle_static(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t k_steps = 1) {
    LLK_SAN_FUNCTION();
    constexpr ckernel::MatmulConfig unthrottled_cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = MATH_FIDELITY,
        .dst_sync = DST_SYNC_MODE,
        .throttle = MM_THROTTLE,
        .row_mop = row_mop,
        .k_gt_1 = k_gt_1,
        .runtime_transpose = true,
        .runtime_shapes = true,
    };
    constexpr ckernel::MatmulConfig throttled_cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = MATH_FIDELITY,
        .dst_sync = DST_SYNC_MODE,
        .throttle = MM_THROTTLE_MAX,
        .row_mop = false,
        .k_gt_1 = k_gt_1,
        .runtime_transpose = true,
        .runtime_shapes = true,
    };
    volatile std::uint32_t mm_throttle_en = *(throttle_ptr) % 2;
    if (mm_throttle_en) {
        if (throttled_mop_status != 1) {
            MATH((llk_math_matmul_block_init<throttled_cfg>(in0_cb_id, in1_cb_id, transpose)));
            throttled_mop_status = 1;
        }
        MATH((llk_math_matmul_block<throttled_cfg>(idst, k_steps)));
    } else {
        if (throttled_mop_status != 0) {
            MATH((llk_math_matmul_block_init<unthrottled_cfg>(in0_cb_id, in1_cb_id, transpose)));
            throttled_mop_status = 0;
        }
        MATH((llk_math_matmul_block<unthrottled_cfg>(idst, k_steps)));
    }
}
#endif

/**
 * Compile-time-geometry overload of matmul_block_init.
 * On Blackhole, resolves reuse_a, linear-Dest stepping, CFGSHIFTMASK, and 1x1 delegation at compile time.
 * On non-Blackhole architectures, forwards directly to the dynamic matmul_block_init.
 */
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool row_mop = false,
    bool k_gt_1 = true>
ALWI void matmul_block_init(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    const std::uint32_t transpose = 0,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    constexpr ckernel::MatmulConfig cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = MATH_FIDELITY,
        .dst_sync = DST_SYNC_MODE,
        .throttle = MM_THROTTLE,
        .row_mop = row_mop,
        .k_gt_1 = k_gt_1,
        .runtime_transpose = true,
        .runtime_shapes = true,
    };
    UNPACK((llk_unpack_AB_matmul_block_init<cfg>(in0_cb_id, in1_cb_id, transpose, runtime_kt_dim)));
    MATH((llk_math_matmul_block_init<cfg>(in0_cb_id, in1_cb_id, transpose)));
    MATH((throttled_mop_status = 0));
#endif
#else
    matmul_block_init<row_mop>(
        in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, (kt_dim != 0) ? kt_dim : runtime_kt_dim, call_line);
#endif
}

/**
 * Compile-time-geometry overload of matmul_block.
 * On Blackhole, uses the specialized MatmulConfig block primitives; on other architectures, forwards to matmul_block.
 */
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool row_mop = false,
    bool k_gt_1 = true>
ALWI void matmul_block(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    const std::uint32_t transpose = 0,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    constexpr ckernel::MatmulConfig cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = MATH_FIDELITY,
        .dst_sync = DST_SYNC_MODE,
        .throttle = MM_THROTTLE,
        .row_mop = row_mop,
        .k_gt_1 = k_gt_1,
        .runtime_transpose = true,
        .runtime_shapes = true,
    };
    UNPACK((llk_unpack_AB_matmul_block<cfg>(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, runtime_kt_dim)));
    MATH((matmul_block_math_dynamic_throttle_static<ct_dim, rt_dim, kt_dim, row_mop, k_gt_1>(
        in0_cb_id, in1_cb_id, idst, transpose, 1u)));
#endif
#else
    matmul_block<row_mop>(
        in0_cb_id,
        in1_cb_id,
        in0_tile_index,
        in1_tile_index,
        idst,
        transpose,
        ct_dim,
        rt_dim,
        (kt_dim != 0) ? kt_dim : runtime_kt_dim,
        call_line);
#endif
}

/**
 * Compile-time-geometry overload of matmul_block_k.
 * On Blackhole, fuses unpack across k_steps with hoisted CB/bank/TMP_LO setup and compile-time MatmulConfig math.
 * On other architectures, forwards directly to the dynamic matmul_block_k.
 */
template <
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 0,
    bool row_mop = false,
    bool k_gt_1 = true>
ALWI void matmul_block_k(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t in0_tile_index,
    std::uint32_t in1_tile_index,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t k_steps,
    std::uint32_t in1_k_stride,
    std::uint32_t in0_k_stride = 1,
    std::uint32_t runtime_kt_dim = kt_dim,
    std::uint32_t call_line = __builtin_LINE()) {
#ifdef ARCH_BLACKHOLE
    LLK_SAN_FUNCTION();
    state_configure(in1_cb_id, in0_cb_id, call_line);
#if defined(TRISC_UNPACK) || defined(TRISC_MATH)
    constexpr ckernel::MatmulConfig cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = MATH_FIDELITY,
        .dst_sync = DST_SYNC_MODE,
        .throttle = MM_THROTTLE,
        .row_mop = row_mop,
        .k_gt_1 = k_gt_1,
        .runtime_transpose = true,
        .runtime_shapes = true,
    };
    UNPACK((llk_unpack_AB_matmul_block_k<cfg>(
        in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, k_steps, in1_k_stride, in0_k_stride, runtime_kt_dim)));
    MATH((matmul_block_math_dynamic_throttle_static<ct_dim, rt_dim, kt_dim, row_mop, k_gt_1>(
        in0_cb_id, in1_cb_id, idst, transpose, k_steps)));
#endif
#else
    matmul_block_k<row_mop>(
        in0_cb_id,
        in1_cb_id,
        in0_tile_index,
        in1_tile_index,
        idst,
        transpose,
        ct_dim,
        rt_dim,
        (kt_dim != 0) ? kt_dim : runtime_kt_dim,
        k_steps,
        in1_k_stride,
        in0_k_stride,
        call_line);
#endif
}

}  // namespace ckernel
