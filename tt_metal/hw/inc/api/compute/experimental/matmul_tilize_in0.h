// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/common.h"

#if defined(ARCH_QUASAR)
#ifdef TRISC_MATH
#include "llk_math_matmul_api.h"
#include "experimental/llk_math_matmul_reuse_api.h"
#endif
#ifdef TRISC_UNPACK
#include "experimental/llk_unpack_matmul_tilize_in0_api.h"
#endif

namespace ckernel {

/**
 * Experimental (Quasar): a matmul C += A * B whose first input A (in0) is ROW-MAJOR in L1. The unpacker tilizes each
 * tile of in0 into the matmul's source register as it loads it, so in0 needs no tilize pass through DEST and the packer
 * into a tiled buffer. The second input B (in1) is tiled, as for matmul_tiles.
 *
 * in0 positions are L1 offsets from the start of in0's buffer in rows one tile wide (32 datums): tile column c of a
 * row-major entry r tiles wide starts c rows after the entry, and the entry's next row of 32 datums is the init's row
 * pitch further on. The pitch is not tied to the entry's width, so a tile can start at any row of an entry, or be read
 * from entries whose rows are wider than the matmul's K. in1 positions are tile indices from the start of in1's buffer.
 * Positions that include a buffer's read cursor (mm_tilize_in0_front_row, mm_tilize_in0_next_row,
 * mm_tilize_in0_in1_front) are taken once and offset for each load.
 *
 * Two forms:
 *  - Block: mm_tilize_in0_block_init, then one mm_tilize_in0_block a K step: one in0 tile against ct_dim in1 tiles,
 *    as matmul_block with rt_dim = 1.
 *  - Single loads and products: mm_tilize_in0_init, then the unpack calls (mm_tilize_in0_unpack_in0, _unpack_in0_z,
 *    _unpack_in1) and the math call (mm_tilize_in0_math) of a walk over a block of accumulators. Each product releases
 *    only the source register(s) the next product reloads, so in a walk in which consecutive products share an operand
 *    each operand is loaded once for every two products, where matmul_tiles loads both operands for every product.
 *    The unpack calls run on the unpack thread only and the math call on the math thread only (they compile to nothing
 *    elsewhere): the kernel issues, in the same order, one load for every operand that changes and one product for
 *    every accumulator. Every product needs exactly one fresh tile in each register it released before it, and the
 *    first product of a walk needs both.
 *
 * Only 32x32 tiles. The unpacker data formats are not changed: configure them for in0 and in1 (e.g.
 * reconfig_data_format<SrcOrder::Reverse>(in0_cb, in1_cb)) before the init.
 *
 * This API is experimental and subject to change.
 */

/**
 * The source registers a product of mm_tilize_in0_math releases: in1's (SrcA), in0's (SrcB), or both.
 */
enum class MatmulRelease : std::uint32_t {
    In1 = 1,   // SrcA: the next product loads a new in1 tile and keeps the in0 tile
    In0 = 2,   // SrcB: the next product loads a new in0 tile and keeps the in1 tile
    Both = 3,  // the next product loads both
};

// clang-format off
/**
 * Initializes the block form: one in0 tile, tilized from row-major L1, against ct_dim in1 tiles a call.
 *
 * Return value: None
 *
 * | Argument        | Description                                                         | Type     | Valid Range | Required |
 * |-----------------|---------------------------------------------------------------------|----------|-------------|----------|
 * | in0_cb          | The identifier of the row-major in0 buffer                          | uint32_t | 0 to 31     | True     |
 * | in1_cb          | The identifier of the tiled in1 buffer                              | uint32_t | 0 to 31     | True     |
 * | row_pitch_faces | L1 distance between consecutive in0 rows, in 16-datum face rows     | uint32_t | 1 to 65535  | True     |
 * | ct_dim          | The in1 tiles of one call: the output block's width                 | uint32_t | 1 to 1023   | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_block_init(uint32_t in0_cb, uint32_t in1_cb, uint32_t row_pitch_faces, uint32_t ct_dim) {
    UNPACK((llk_unpack_matmul_tilize_in0_block_init(in0_cb, in1_cb, row_pitch_faces, ct_dim)));
    MATH((llk_math_matmul_init<MATH_FIDELITY>(in0_cb, in1_cb, ct_dim, 1 /*rt_dim*/)));
}

// clang-format off
/**
 * One K step of the block form: the in0 tile at in0_col of in0's front entry against in1 tiles in1_tile .. in1_tile +
 * ct_dim - 1 from in1's front, accumulated into DST tiles 0 .. ct_dim - 1. DST must be acquired.
 *
 * Return value: None
 *
 * | Argument | Description                                                                     | Type     | Valid Range                       | Required |
 * |----------|---------------------------------------------------------------------------------|----------|-----------------------------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer                                      | uint32_t | 0 to 31                           | True     |
 * | in1_cb   | The identifier of the tiled in1 buffer                                          | uint32_t | 0 to 31                           | True     |
 * | in0_col  | Position from in0's front entry, in rows one tile wide (tile column c: c)       | uint32_t | Within the entry                  | True     |
 * | in1_tile | First in1 tile from in1's front, scaled by in1's consumer stride                 | uint32_t | Within the waited tiles           | True     |
 * | ct_dim   | The ct_dim of mm_tilize_in0_block_init                                          | uint32_t | Equal to the init's               | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_block(uint32_t in0_cb, uint32_t in1_cb, uint32_t in0_col, uint32_t in1_tile, uint32_t ct_dim) {
    UNPACK((llk_unpack_matmul_tilize_in0_block(in0_cb, in1_cb, in0_col, in1_tile)));
    MATH((llk_math_matmul_block(ct_dim, 1 /*rt_dim*/)));
}

// clang-format off
/**
 * Initializes the single-load form: the unpackers for single loads (in0 tilized from row-major L1, in1 tiles) and a
 * one-tile matmul whose products release the source registers one at a time.
 *
 * Return value: None
 *
 * | Argument        | Description                                                                          | Type     | Valid Range | Required |
 * |-----------------|--------------------------------------------------------------------------------------|----------|-------------|----------|
 * | in0_cb          | The identifier of the row-major in0 buffer                                           | uint32_t | 0 to 31     | True     |
 * | in1_cb          | The identifier of the tiled in1 buffer                                               | uint32_t | 0 to 31     | True     |
 * | row_pitch_faces | L1 distance between consecutive in0 rows, in 16-datum face rows                      | uint32_t | 1 to 65535  | True     |
 * | z_stride_faces  | The step of mm_tilize_in0_unpack_in0_z, in 16-datum face rows; 0: the next tile column | uint32_t | 0 to 65535  | False    |
 */
// clang-format on
ALWI void mm_tilize_in0_init(uint32_t in0_cb, uint32_t in1_cb, uint32_t row_pitch_faces, uint32_t z_stride_faces = 0) {
    UNPACK((llk_unpack_matmul_tilize_in0_init(in0_cb, in1_cb, row_pitch_faces, z_stride_faces)));
    MATH((llk_math_matmul_reuse_init<MATH_FIDELITY>(in0_cb, in1_cb)));
}

// clang-format off
/**
 * Returns the L1 position of an entry of this thread's front op on in0 (the entries the last wait covered), in rows
 * one tile wide. Unpack thread only: returns 0 on the others.
 *
 * Return value: uint32_t
 *
 * | Argument | Description                                    | Type     | Valid Range                  | Required |
 * |----------|------------------------------------------------|----------|------------------------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer     | uint32_t | 0 to 31                      | True     |
 * | entry    | The entry of the front op                      | uint32_t | Below the op's entries       | False    |
 */
// clang-format on
ALWI uint32_t mm_tilize_in0_front_row(uint32_t in0_cb, uint32_t entry = 0) {
#ifdef TRISC_UNPACK
    return llk_unpack_matmul_tilize_in0_front_row(in0_cb, entry);
#else
    return 0;
#endif
}

// clang-format off
/**
 * Returns the L1 position of the first entry of this thread's next op on in0, in rows one tile wide: where popping the
 * front op of op_entries entries moves the read cursor, wrapping at the end of the buffer. Unpack thread only: returns
 * 0 on the others.
 *
 * Return value: uint32_t
 *
 * | Argument   | Description                                    | Type     | Valid Range | Required |
 * |------------|------------------------------------------------|----------|-------------|----------|
 * | in0_cb     | The identifier of the row-major in0 buffer     | uint32_t | 0 to 31     | True     |
 * | op_entries | The entries of the front op                    | uint32_t | 1 to 65535  | False    |
 */
// clang-format on
ALWI uint32_t mm_tilize_in0_next_row(uint32_t in0_cb, uint32_t op_entries = 1) {
#ifdef TRISC_UNPACK
    return llk_unpack_matmul_tilize_in0_next_row(in0_cb, op_entries);
#else
    return 0;
#endif
}

// clang-format off
/**
 * Returns the index of this thread's front tile on in1, as mm_tilize_in0_unpack_in1 takes it. Add tile *
 * get_consumer_stride_tiles() for the front's tile `tile`. Unpack thread only: returns 0 on the others.
 *
 * Return value: uint32_t
 *
 * | Argument | Description                                | Type     | Valid Range | Required |
 * |----------|--------------------------------------------|----------|-------------|----------|
 * | in1_cb   | The identifier of the tiled in1 buffer     | uint32_t | 0 to 31     | True     |
 */
// clang-format on
ALWI uint32_t mm_tilize_in0_in1_front(uint32_t in1_cb) {
#ifdef TRISC_UNPACK
    return llk_unpack_matmul_tilize_in0_in1_front(in1_cb);
#else
    return 0;
#endif
}

// clang-format off
/**
 * Loads the in0 tile at in0_row, tilized, for the next product. Unpack thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                | Type     | Valid Range            | Required |
 * |----------|----------------------------------------------------------------------------|----------|------------------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer                                 | uint32_t | 0 to 31                | True     |
 * | in0_row  | L1 position of the tile from the start of in0's buffer, in rows one tile wide | uint32_t | Within waited entries | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_unpack_in0(uint32_t in0_cb, uint32_t in0_row) {
    UNPACK((llk_unpack_matmul_tilize_in0_load_in0(in0_cb, in0_row)));
}

// clang-format off
/**
 * Sets the in0 position mm_tilize_in0_unpack_in0_z loads from, without a load: a walk down tiles z_stride_faces apart
 * (mm_tilize_in0_init) sets its start once and then loads one instruction a tile. Set it after the init, a
 * mm_tilize_in0_unpack_in0 or a rewinding mm_tilize_in0_unpack_in0_z. Unpack thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                   | Type     | Valid Range            | Required |
 * |----------|-------------------------------------------------------------------------------|----------|------------------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer                                    | uint32_t | 0 to 31                | True     |
 * | in0_row  | L1 position of the walk's first tile, in rows one tile wide                   | uint32_t | Within waited entries  | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_set_in0_row(uint32_t in0_cb, uint32_t in0_row) {
    UNPACK((llk_unpack_matmul_tilize_in0_set_in0_row(in0_cb, in0_row)));
}

// clang-format off
/**
 * Loads the in0 tile at the walk's current position, tilized, for the next product, then moves the position one Z
 * stride on (rewind = false) or back to the position set last (rewind = true). Unpack thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                          | Type     | Valid Range   | Required |
 * |----------|----------------------------------------------------------------------|----------|---------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer                           | uint32_t | 0 to 31       | True     |
 * | rewind   | Go back to the position set last instead of one Z stride on          | bool     | true or false | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_unpack_in0_z(uint32_t in0_cb, bool rewind) {
    UNPACK((llk_unpack_matmul_tilize_in0_load_in0_z(in0_cb, rewind)));
}

// clang-format off
/**
 * Loads the in1 tile at in1_tile for the next product. Unpack thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                 | Type     | Valid Range             | Required |
 * |----------|-----------------------------------------------------------------------------|----------|-------------------------|----------|
 * | in1_cb   | The identifier of the tiled in1 buffer                                      | uint32_t | 0 to 31                 | True     |
 * | in1_tile | Tile index from the start of in1's buffer (mm_tilize_in0_in1_front + offset) | uint32_t | Within the waited tiles | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_unpack_in1(uint32_t in1_cb, uint32_t in1_tile) {
    UNPACK((llk_unpack_matmul_tilize_in0_load_in1(in1_cb, in1_tile)));
}

// clang-format off
/**
 * Multiplies the loaded in0 and in1 tiles and accumulates the product into DST tile idst, then releases the source
 * register(s) the next product loads afresh. DST must be acquired. Math thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                       | Type          | Valid Range                                    | Required |
 * |----------|-------------------------------------------------------------------|---------------|------------------------------------------------|----------|
 * | idst     | The index of the tile in DST REG the product is added to          | uint32_t      | Must be less than the acquired size of DST REG | True     |
 * | release  | The source register(s) the next product reloads                   | MatmulRelease | In1, In0 or Both                               | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_math(uint32_t idst, MatmulRelease release) {
    MATH((llk_math_matmul_reuse_tile(idst, static_cast<std::uint32_t>(release))));
}

}  // namespace ckernel
#endif  // ARCH_QUASAR
