// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common.h"
// Blackhole and Wormhole (the Wormhole port: no split accumulators, [32, 32] in1 only): the layout enum the templates
// take on every thread.
#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)
#include "experimental/llk_custom_mm_common.h"
#endif
// The custom_mm LLKs live in the Blackhole and Wormhole llk_api / llk_lib trees.
#if defined(TRISC_MATH) && (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE))
#include "experimental/llk_math_custom_mm_api.h"
#endif
#if defined(TRISC_UNPACK) && (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE))
#include "experimental/llk_unpack_AB_custom_mm_api.h"
#endif
#if defined(TRISC_PACK) && (defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE))
#include "experimental/llk_pack_custom_mm.h"
#endif
namespace ckernel {

#if defined(ARCH_BLACKHOLE) || defined(ARCH_WORMHOLE)

// clang-format off
/**
 * Full initialization for custom_mm_block operation. Must be called before custom_mm_block and only once at the beginning of the kernel.
 * For initializing custom_mm_block in the middle of the kernel, please use custom_mm_block_init_short.
 *
 * Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
 * in0 tile shape: [{1, 2, 4, 8}, 32]
 * in1 tile shape: [32, 32], or [32, 16] ([16, 32] with transpose) for an N = 16 * ct_dim output of [M, 16] tiles
 * rt_dim: 1
 * ct_dim: any integer from 1 to 34, as long as the output tiles fit in DEST (see CustomMmDestLayout)
 * kt_dim: any integer of 1 or more; above 255, the in0 CB page must be exactly the in0 tile's two faces
 * fidelity: LoFi only
 * throttle: not supported
 *
 * Return value: None
 *
 * | Argument         | Description                                                                               | Type               | Valid Range                                             | Required                |
 * |------------------|-------------------------------------------------------------------------------------------|--------------------|---------------------------------------------------------|-------------------------|
 * | transpose        | The transpose flag for performing transpose operation on in1                              | bool               | true/false                                              | False (default false)   |
 * | layout           | Where the output tiles sit in DEST, see CustomMmDestLayout; execute and uninit must match | CustomMmDestLayout | Default, DefaultSplitAcc, Dense, DenseSplitAcc, Compact | False (default Default) |
 * | fp32_dest_acc_en | Whether dest accumulates in fp32; defaults to the kernel's DST_ACCUM_MODE                 | bool               | true/false                                              | False                   |
 * | clear_src        | Whether to clear SrcB at init (saves power as only 1/8 FPU rows are used)                 | bool               | true/false                                              | False (default true)    |
 * | in0_cb_id        | The identifier of the first input circular buffer (CB)                                    | uint32_t           | 0 to 31                                                 | True                    |
 * | in1_cb_id        | The identifier of the second input circular buffer (CB)                                   | uint32_t           | 0 to 31                                                 | True                    |
 * | out_cb_id        | The identifier of the output circular buffer (CB)                                         | uint32_t           | 0 to 31                                                 | True                    |
 * | ct_dim           | The width of the output matrix in tiles                                                   | uint32_t           | 1 to 34                                                 | False (default 1)       |
 */
// clang-format on
template <
    bool transpose = false,
    CustomMmDestLayout layout = CustomMmDestLayout::Default,
    bool fp32_dest_acc_en = DST_ACCUM_MODE,
    bool clear_src = true>
ALWI void custom_mm_block_init(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t out_cb_id,
    const std::uint32_t ct_dim = 1) {
    // Intentionally swap in0 and in1 as operation specific hw_configures are deprecated
    UNPACK((llk_unpack_hw_configure<fp32_dest_acc_en>(in1_cb_id, in0_cb_id)));
    UNPACK((llk_unpack_AB_custom_mm_init<transpose, clear_src>(in0_cb_id, in1_cb_id, ct_dim)));

    MATH((llk_math_pack_sync_init<fp32_dest_acc_en>()));
    MATH((llk_math_hw_configure<fp32_dest_acc_en>(in0_cb_id, in1_cb_id)));
    MATH((llk_math_custom_mm_init<transpose, layout, clear_src>(in0_cb_id, in1_cb_id, ct_dim)));

    PACK((llk_pack_dest_init<fp32_dest_acc_en, PackMode::Default>(out_cb_id)));
    PACK((llk_pack_hw_configure<fp32_dest_acc_en>(out_cb_id)));
    PACK((llk_pack_init<PackMode::Default, false /* zero_output */>(out_cb_id)));
    PACK((_llk_pack_custom_mm_init_<layout>(pack_src_format[get_output_id(out_cb_id)])));
}

// clang-format off
/**
 * Short initialization for custom_mm_block operation. Must be called before custom_mm_block and is safe to call at any point in the kernel.
 * For initializing custom_mm_block at the beginning of the kernel, please use custom_mm_block_init.
 *
 * Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
 * in0 tile shape: [{1, 2, 4, 8}, 32]
 * in1 tile shape: [32, 32], or [32, 16] ([16, 32] with transpose) for an N = 16 * ct_dim output of [M, 16] tiles
 * rt_dim: 1
 * ct_dim: any integer from 1 to 34, as long as the output tiles fit in DEST (see CustomMmDestLayout)
 * kt_dim: any integer of 1 or more; above 255, the in0 CB page must be exactly the in0 tile's two faces
 * fidelity: LoFi only
 * throttle: not supported
 *
 * Return value: None
 *
 * | Argument  | Description                                                                                                     | Type               | Valid Range                                             | Required                |
 * |-----------|-----------------------------------------------------------------------------------------------------------------|--------------------|---------------------------------------------------------|-------------------------|
 * | transpose | The transpose flag for performing transpose operation on in1                                                    | bool               | true/false                                              | False (default false)   |
 * | layout    | Where the output tiles sit in DEST, see CustomMmDestLayout; execute and uninit must match                       | CustomMmDestLayout | Default, DefaultSplitAcc, Dense, DenseSplitAcc, Compact | False (default Default) |
 * | clear_src | Whether to clear SrcB at init (saves power as only 1/8 FPU rows are used)                                       | bool               | true/false                                              | False (default true)    |
 * | in0_cb_id | The identifier of the first input circular buffer (CB)                                                          | uint32_t           | 0 to 31                                                 | True                    |
 * | in1_cb_id | The identifier of the second input circular buffer (CB)                                                         | uint32_t           | 0 to 31                                                 | True                    |
 * | out_cb_id | The identifier of the output circular buffer (CB)                                                               | uint32_t           | 0 to 31                                                 | True                    |
 * | ct_dim    | The width of the output matrix in tiles                                                                         | uint32_t           | 1 to 34                                                 | False (default 1)       |
 */
// clang-format on
template <bool transpose = false, CustomMmDestLayout layout = CustomMmDestLayout::Default, bool clear_src = true>
ALWI void custom_mm_block_init_short(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t out_cb_id,
    const std::uint32_t ct_dim = 1) {
    UNPACK((llk_unpack_AB_custom_mm_init<transpose, clear_src>(in0_cb_id, in1_cb_id, ct_dim)));

    MATH((llk_math_custom_mm_init<transpose, layout, clear_src>(in0_cb_id, in1_cb_id, ct_dim)));

    PACK((_llk_pack_custom_mm_init_<layout>(pack_src_format[get_output_id(out_cb_id)])));
}

// clang-format off
/**
 * Performs block-sized matrix multiplication *C=A\*B* between the blocks in two
 * different input CBs and writes the result to DST. The DST register buffer
 * must be in acquired state via *acquire_dst* call. This call is blocking and
 * is only available on the compute engine.
 *
 * Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
 * in0 tile shape: [{1, 2, 4, 8}, 32]
 * in1 tile shape: [32, 32], or [32, 16] ([16, 32] with transpose) for an N = 16 * ct_dim output of [M, 16] tiles
 * rt_dim: 1
 * ct_dim: any integer from 1 to 34, as long as the output tiles fit in DEST (see CustomMmDestLayout)
 * kt_dim: any integer of 1 or more; above 255, the in0 CB page must be exactly the in0 tile's two faces
 * fidelity: LoFi only
 * throttle: not supported
 *
 * Return value: None
 *
 * | Argument        | Description                                                                                                     | Type               | Valid Range                                             | Required                |
 * |-----------------|-----------------------------------------------------------------------------------------------------------------|--------------------|---------------------------------------------------------|-------------------------|
 * | layout          | Must match the init; dst_index counts its custom_mm_tile_rows                                                   | CustomMmDestLayout | Default, DefaultSplitAcc, Dense, DenseSplitAcc, Compact | False (default Default) |
 * | finalize        | Whether to merge the split accumulation partials at the end of this call; defaults to true for SplitAcc layouts | bool               | true/false; true needs a SplitAcc layout                | False                   |
 * | read_transposed | Whether to read in1 tiles in transposed order (read ct tiles with a stride of kt, then move over a single tile) | bool               | true/false                                              | False (default false)   |
 * | in0_cb_id       | The identifier of the first input circular buffer (CB)                                                          | uint32_t           | 0 to 31                                                 | True                    |
 * | in1_cb_id       | The identifier of the second input circular buffer (CB)                                                         | uint32_t           | 0 to 31                                                 | True                    |
 * | in0_tile_index  | The index of the tile in block A from the first input CB                                                        | uint32_t           | Must be less than the size of the CB                    | True                    |
 * | in1_tile_index  | The index of the tile in block B from the second input CB                                                       | uint32_t           | Must be less than the size of the CB                    | True                    |
 * | dst_index       | The first DST output tile, in tiles of the layout's custom_mm_tile_rows (64, 32 or 16 rows)                     | uint32_t           | Output tiles must fit the acquired DST REG              | True                    |
 * | kt_dim          | The inner dimension in tiles                                                                                    | uint32_t           | Any integer of 1 or more                                | True                    |
 * | ct_dim          | The width of the output matrix in tiles                                                                         | uint32_t           | 1 to 34                                                 | False (default 1)       |
 */
// clang-format on
template <
    CustomMmDestLayout layout = CustomMmDestLayout::Default,
    bool finalize = custom_mm_split_acc(layout),
    bool read_transposed = false>
ALWI void custom_mm_block(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t in0_tile_index,
    const std::uint32_t in1_tile_index,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1) {
    UNPACK((llk_unpack_AB_custom_mm<read_transposed>(
        in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, kt_dim, ct_dim)));
    MATH((llk_math_custom_mm<layout, finalize>(in0_cb_id, in1_cb_id, dst_index, kt_dim, ct_dim)));
}

// clang-format off
/**
 * Performs unpack part of block-sized matrix multiplication *C=A\*B* between the blocks in two
 * different input CBs and writes the result to DST. The DST register buffer
 * must be in acquired state via *acquire_dst* call. This call is blocking and
 * is only available on the compute engine.
 *
 * Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
 * in0 tile shape: [{1, 2, 4, 8}, 32]
 * in1 tile shape: [32, 32], or [32, 16] ([16, 32] with transpose) for an N = 16 * ct_dim output of [M, 16] tiles
 * rt_dim: 1
 * ct_dim: any integer from 1 to 34, as long as the output tiles fit in DEST (see CustomMmDestLayout)
 * kt_dim: any integer of 1 or more; above 255, the in0 CB page must be exactly the in0 tile's two faces
 * fidelity: LoFi only
 * throttle: not supported
 *
 * Return value: None
 *
 * | Argument        | Description                                                                                                     | Type     | Valid Range                           | Required              |
 * |-----------------|-----------------------------------------------------------------------------------------------------------------|----------|---------------------------------------|-----------------------|
 * | read_transposed | Whether to read in1 tiles in transposed order (read ct tiles with a stride of kt, then move over a single tile) | bool     | true/false                            | False (default false) |
 * | in0_cb_id       | The identifier of the first input circular buffer (CB)                                                          | uint32_t | 0 to 31                               | True                  |
 * | in1_cb_id       | The identifier of the second input circular buffer (CB)                                                         | uint32_t | 0 to 31                               | True                  |
 * | in0_tile_index  | The index of the tile in block A from the first input CB                                                        | uint32_t | Must be less than the size of the CB  | True                  |
 * | in1_tile_index  | The index of the tile in block B from the second input CB                                                       | uint32_t | Must be less than the size of the CB  | True                  |
 * | kt_dim          | The inner dimension in tiles                                                                                    | uint32_t | Any integer of 1 or more              | True                  |
 * | ct_dim          | The width of the output matrix in tiles                                                                         | uint32_t | 1 to 34                               | False (default 1)     |
 */
// clang-format on
template <bool read_transposed = false>
ALWI void custom_mm_block_unpack(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t in0_tile_index,
    const std::uint32_t in1_tile_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1) {
    UNPACK((llk_unpack_AB_custom_mm<read_transposed>(
        in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, kt_dim, ct_dim)));
}

// clang-format off
/**
 * Performs math part of block-sized matrix multiplication *C=A\*B* between the blocks in two
 * different input CBs and writes the result to DST. The DST register buffer
 * must be in acquired state via *acquire_dst* call. This call is blocking and
 * is only available on the compute engine.
 *
 * Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
 * in0 tile shape: [{1, 2, 4, 8}, 32]
 * in1 tile shape: [32, 32], or [32, 16] ([16, 32] with transpose) for an N = 16 * ct_dim output of [M, 16] tiles
 * rt_dim: 1
 * ct_dim: any integer from 1 to 34, as long as the output tiles fit in DEST (see CustomMmDestLayout)
 * kt_dim: any integer of 1 or more; above 255, the in0 CB page must be exactly the in0 tile's two faces
 * fidelity: LoFi only
 * throttle: not supported
 *
 * Return value: None
 *
 * | Argument  | Description                                                                                                 | Type               | Valid Range                                             | Required                |
 * |-----------|-------------------------------------------------------------------------------------------------------------|--------------------|---------------------------------------------------------|-------------------------|
 * | layout    | Must match the init; dst_index counts its custom_mm_tile_rows                                               | CustomMmDestLayout | Default, DefaultSplitAcc, Dense, DenseSplitAcc, Compact | False (default Default) |
 * | finalize  | Whether to merge the split accumulation partials at the end of this call; defaults to true for SplitAcc layouts | bool               | true/false; true needs a SplitAcc layout                | False                   |
 * | in0_cb_id | The identifier of the first input circular buffer (CB)                                                      | uint32_t           | 0 to 31                                                 | True                    |
 * | in1_cb_id | The identifier of the second input circular buffer (CB)                                                     | uint32_t           | 0 to 31                                                 | True                    |
 * | dst_index | The first DST output tile, in tiles of the layout's custom_mm_tile_rows                                     | uint32_t           | Output tiles must fit the acquired DST REG              | True                    |
 * | kt_dim    | The inner dimension in tiles                                                                                | uint32_t           | Any integer of 1 or more                                | True                    |
 * | ct_dim    | The width of the output matrix in tiles                                                                     | uint32_t           | 1 to 34                                                 | False (default 1)       |
 */
// clang-format on
template <CustomMmDestLayout layout = CustomMmDestLayout::Default, bool finalize = custom_mm_split_acc(layout)>
ALWI void custom_mm_block_math(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1) {
    MATH((llk_math_custom_mm<layout, finalize>(in0_cb_id, in1_cb_id, dst_index, kt_dim, ct_dim)));
}

// clang-format off
/**
 * Uninitializes the custom_mm_block operation, must be called after the final custom_mm_block call in a sequence and before initializing another operation.
 *
 *
 * Return value: None
 *
 * | Argument  | Description                                             | Type               | Valid Range                                             | Required                |
 * |-----------|---------------------------------------------------------|--------------------|---------------------------------------------------------|-------------------------|
 * | layout    | Must match the init                                     | CustomMmDestLayout | Default, DefaultSplitAcc, Dense, DenseSplitAcc, Compact | False (default Default) |
 * | out_cb_id | The output circular buffer (CB) the init was given      | uint32_t           | 0 to 31                                                 | True                    |
 */
// clang-format on
template <CustomMmDestLayout layout = CustomMmDestLayout::Default>
ALWI void custom_mm_block_uninit(const std::uint32_t out_cb_id) {
    PACK((_llk_pack_custom_mm_uninit_<layout>(pack_src_format[get_output_id(out_cb_id)])));
}

#endif  // ARCH_BLACKHOLE || ARCH_WORMHOLE

#if defined(ARCH_WORMHOLE)

// clang-format off
/**
 * custom_mm_block for in1 stored as exponents-first runs: a run of block-float tiles laid out as all their exponents, then
 * all their mantissas, in [k][n] order. The unpacker then steps from tile to tile by itself. Call
 * custom_mm_block_exps_first_begin(run_tiles) after custom_mm_block_init_short, and custom_mm_block_exps_first_end()
 * before any other op unpacks to SrcA. in1 is [32, 32] bf4 / bf8 tiles without transpose; in0's CB page must be exactly
 * the in0 tile's two faces.
 *
 * | Argument       | Description                                                           | Type     | Valid Range       | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------|----------|
 * | run_tiles      | Tiles in a stored run                                                 | uint32_t | 1 to 64           | True     |
 * | in0_cb_id      | The identifier of the first input circular buffer (CB)                | uint32_t | 0 to 31           | True     |
 * | in1_cb_id      | The identifier of the second input CB, its read pointer a run's start | uint32_t | 0 to 31           | True     |
 * | in0_tile_index | The first in0 tile                                                    | uint32_t | Within the CB     | True     |
 * | dst_index      | The first DST output tile                                             | uint32_t | As custom_mm_block | True     |
 * | kt_dim, ct_dim | The block's inner dimension and output width, in tiles                | uint32_t | product <= run_tiles | True  |
 */
// clang-format on
ALWI void custom_mm_block_exps_first_begin(const std::uint32_t run_tiles) {
    UNPACK((llk_unpack_AB_custom_mm_set_run(run_tiles)));
}

ALWI void custom_mm_block_exps_first_end() { UNPACK((llk_unpack_AB_custom_mm_set_run(0))); }

template <CustomMmDestLayout layout = CustomMmDestLayout::Default, bool finalize = custom_mm_split_acc(layout)>
ALWI void custom_mm_block_exps_first(
    const std::uint32_t in0_cb_id,
    const std::uint32_t in1_cb_id,
    const std::uint32_t in0_tile_index,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim) {
    UNPACK((llk_unpack_AB_custom_mm_exps_first(in0_cb_id, in1_cb_id, in0_tile_index, kt_dim, ct_dim)));
    MATH((llk_math_custom_mm<layout, finalize>(in0_cb_id, in1_cb_id, dst_index, kt_dim, ct_dim)));
}

#endif  // ARCH_WORMHOLE

}  // namespace ckernel
