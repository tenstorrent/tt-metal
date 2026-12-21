// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/common.h"

#if defined(ARCH_QUASAR)
#ifdef TRISC_MATH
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
 * A kernel calls mm_tilize_in0_init, then the unpack calls (mm_tilize_in0_unpack_in0, mm_tilize_in0_unpack_in1) and the
 * math call (mm_tilize_in0_math) of a walk over a block of accumulators. Each product releases only the source
 * register(s) the next product reloads, so in a walk in which consecutive products share an operand each operand is
 * loaded once for every two products, where matmul_tiles loads both operands for every product. The unpack calls run on
 * the unpack thread only and the math call on the math thread only (they compile to nothing elsewhere): the kernel
 * issues, in the same order, one load for every operand that changes and one product for every accumulator. Every
 * product needs exactly one fresh tile in each register it released before it, and the first product of a walk needs
 * both. For example, a [1, ct] block of products is one mm_tilize_in0_unpack_in0 followed by ct pairs of an
 * mm_tilize_in0_unpack_in1 and an mm_tilize_in0_math releasing MatmulRelease::In1, the last one MatmulRelease::Both.
 *
 * mm_tilize_in0_math writes the DST address of its accumulator ahead of the product. Where a block's accumulators lie
 * in consecutive DST tiles in the order the walk takes them, mm_tilize_in0_math_next runs the products instead: each
 * goes into the tile that the one before it left the DST address at, so nothing is written between two products, and
 * the block's last one (`closes`) takes the address back to the block's first tile for the next K step. After
 * mm_tilize_in0_block_init a block is the first tiles of the DST section. After mm_tilize_in0_block_rel_init a block
 * starts at any DST tile, where mm_tilize_in0_block_at points the address. These calls are for a 16-bit DST: the two
 * set-ups are templates on the kernel's DST accumulation mode, so that a kernel with a 32-bit DST fails to compile
 * where it calls one. They take the DST address as compute_kernel_hw_startup and tile_regs_commit leave it, at the
 * section's first tile; mm_tilize_in0_math and mm_tilize_in0_bcast_row move it, so a kernel runs its products the one
 * way or the other.
 *
 * tile_regs_commit hands a DST section over and moves the DST section base to the other half of DST. A kernel that
 * calls mm_tilize_in0_block_at can leave the base where it is and point the address at each section's half itself:
 * mm_tilize_in0_block_commit hands a section over without moving the base, so nothing is stored between two sections.
 *
 * Two in1 tiles that the products of a K step take in turn, e.g. down the tile-rows of a block of two tile columns,
 * are loaded once each. The source register of in1 has two banks: a product that releases in1 (MatmulRelease::In1)
 * moves the math thread on to the other bank, which holds the other tile, and mm_tilize_in0_keep_in1 hands the
 * released bank back with the tile it still holds, for the product that takes that tile again. A hand-back unpacks
 * the first row of the tile's first face over itself where mm_tilize_in0_unpack_in1 would unpack the whole tile; it
 * waits for its release as a load does, so the unpack thread issues the hand-backs among its loads in the order of the
 * releases, after mm_tilize_in0_keep_in1_init.
 *
 * Only 32x32 tiles. The unpacker data formats are not changed: configure them for in0 and in1 (e.g.
 * reconfig_data_format<SrcOrder::Reverse>(in0_cb, in1_cb)) before the init.
 *
 * A block of accumulators can start from a broadcast row instead of zero, e.g. a bias: mm_tilize_in0_bcast_row copies
 * the first row of a tile of a third, tiled buffer down every row of DST tiles, exactly, before the products that add
 * onto them. It runs under the matmul's set-up: after mm_tilize_in0_bcast_row_init, once, a kernel brackets the
 * broadcasts of a block with mm_tilize_in0_bcast_row_begin and mm_tilize_in0_bcast_row_end and goes on with the
 * block's loads and products, with no init in between. unary_bcast<BroadcastType::ROW> gives the same DST tiles, one
 * load and one init of its own for every tile, and the matmul's init again after it. A kernel whose rows lie in a
 * region of L1 that no dataflow buffer describes loads them itself and calls, for the math thread's half, the forms of
 * mm_tilize_in0_bcast_row_init and mm_tilize_in0_bcast_row that name no buffer.
 *
 * A block of two tile columns whose accumulators lie in consecutive DST tiles (mm_tilize_in0_math_next) takes both
 * columns' rows from ONE load: mm_tilize_in0_bcast_rows loads the first rows of two tiles of the third buffer, and the
 * math thread copies either row down each DST tile of the block, in the tiles' order, one
 * mm_tilize_in0_bcast_rows_tile a tile, with no DST address written between two tiles. The copies stand between
 * mm_tilize_in0_bcast_rows_start and mm_tilize_in0_bcast_rows_done for a block at the DST section's first tiles, and
 * between mm_tilize_in0_bcast_rows_wait and mm_tilize_in0_bcast_rows_done_at for a block where mm_tilize_in0_block_at
 * pointed the DST address; either end leaves the address at the block's first tile, where its products start.
 * mm_tilize_in0_bcast_rows_init sets the copies up, in the place of the one-row broadcast's: a kernel uses one of the
 * two broadcasts. Given the buffers, as mm_tilize_in0_bcast_row_init takes them, it also gives the rows' buffer the
 * buffer descriptor that mm_tilize_in0_bcast_rows loads from. On the unpack thread mm_tilize_in0_bcast_row_end closes
 * the load, as it closes the one-row loads. The broadcast by two rows is for a 16-bit DST: its calls are templates on
 * the kernel's DST accumulation mode, as the block set-ups are.
 *
 * This API is experimental and subject to change.
 */

/**
 * The source registers a product of mm_tilize_in0_math or mm_tilize_in0_math_next releases: in1's (SrcA), in0's (SrcB),
 * or both.
 */
enum class MatmulRelease : std::uint32_t {
    In1 = 1,   // SrcA: the next product loads a new in1 tile and keeps the in0 tile
    In0 = 2,   // SrcB: the next product loads a new in0 tile and keeps the in1 tile
    Both = 3,  // the next product loads both
};

#ifdef TRISC_MATH
// mm_tilize_in0_math and mm_tilize_in0_math_next pass a MatmulRelease straight through as the clear mask, in
// p_setrwc's values, of the instruction that closes the product.
static_assert(static_cast<std::uint32_t>(MatmulRelease::In1) == p_setrwc::CLR_A, "MatmulRelease::In1 must be CLR_A");
static_assert(static_cast<std::uint32_t>(MatmulRelease::In0) == p_setrwc::CLR_B, "MatmulRelease::In0 must be CLR_B");
static_assert(
    static_cast<std::uint32_t>(MatmulRelease::Both) == p_setrwc::CLR_AB, "MatmulRelease::Both must be CLR_AB");
#endif

// clang-format off
/**
 * Initializes the unpackers for single loads (in0 tilized from row-major L1, in1 tiles) and a one-tile matmul whose
 * products release the source registers one at a time.
 *
 * Return value: None
 *
 * | Argument        | Description                                                     | Type     | Valid Range | Required |
 * |-----------------|-----------------------------------------------------------------|----------|-------------|----------|
 * | in0_cb          | The identifier of the row-major in0 buffer                      | uint32_t | 0 to 31     | True     |
 * | in1_cb          | The identifier of the tiled in1 buffer                          | uint32_t | 0 to 31     | True     |
 * | row_pitch_faces | L1 distance between consecutive in0 rows, in 16-datum face rows | uint32_t | 1 to 65535  | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_init(uint32_t in0_cb, uint32_t in1_cb, uint32_t row_pitch_faces) {
    UNPACK((llk_unpack_matmul_tilize_in0_init(in0_cb, in1_cb, row_pitch_faces)));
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
 * Clears the counters of in1's unpacker for the hand-backs of mm_tilize_in0_keep_in1, which take them clear. Call it
 * before the first hand-back of a walk, after mm_tilize_in0_init; the loads of mm_tilize_in0_unpack_in1 leave what it
 * clears as it is. Unpack thread only.
 *
 * Return value: None
 */
// clang-format on
ALWI void mm_tilize_in0_keep_in1_init() { UNPACK((llk_unpack_matmul_tilize_in0_rewrite_in1_init())); }

// clang-format off
/**
 * Hands the bank of in1's source register that the math thread released last back to it, with the in1 tile the bank
 * holds, for a product that takes that tile again: it unpacks the first row of the tile's first face over itself,
 * where mm_tilize_in0_unpack_in1 would unpack the whole tile. One hand-back follows every release of in1
 * (MatmulRelease::In1) whose tile a later product takes again, in the order of the releases, and the loads of the
 * next in1 tiles come behind the last of them: the unpacker's bank and the math thread's then stay in step. The tile
 * must still lie in in1's buffer where mm_tilize_in0_unpack_in1 loaded it from. Call mm_tilize_in0_keep_in1_init
 * first. Unpack thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                                        | Type     | Valid Range             | Required |
 * |----------|----------------------------------------------------------------------------------------------------|----------|-------------------------|----------|
 * | in1_cb   | The identifier of the tiled in1 buffer                                                             | uint32_t | 0 to 31                 | True     |
 * | in1_tile | Tile index from the start of in1's buffer of the tile the released bank holds, as it was loaded    | uint32_t | Within the waited tiles | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_keep_in1(uint32_t in1_cb, uint32_t in1_tile) {
    UNPACK((llk_unpack_matmul_tilize_in0_rewrite_in1(in1_cb, in1_tile)));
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

// clang-format off
/**
 * Sets the products of mm_tilize_in0_math_next up for blocks at the first tiles of the DST section: the last product
 * of a block takes the DST address back to the section's first tile. Call it once, after mm_tilize_in0_init. A 16-bit
 * DST only. Math thread only.
 *
 * Return value: None
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_block_init() {
    MATH((llk_math_matmul_reuse_block_init<is_fp32_dest_acc_en>()));
}

// clang-format off
/**
 * Sets the products of mm_tilize_in0_math_next up for blocks that start at any DST tile, where mm_tilize_in0_block_at
 * points the DST address: the last product of a block of block_tiles tiles takes the address back to the block's first
 * tile. Call it after mm_tilize_in0_init, in the place of mm_tilize_in0_block_init (a kernel sets up one of the two),
 * and again where the blocks' size changes: it waits for the products issued before it. A 16-bit DST only. Math thread
 * only.
 *
 * Return value: None
 *
 * | Argument    | Description              | Type     | Valid Range                       | Required |
 * |-------------|--------------------------|----------|-----------------------------------|----------|
 * | block_tiles | The DST tiles of a block | uint32_t | 1 to the acquired size of DST REG | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_block_rel_init(uint32_t block_tiles) {
    MATH((llk_math_matmul_reuse_block_rel_init<is_fp32_dest_acc_en>(block_tiles)));
}

// clang-format off
/**
 * Points the DST address at DST row dest_row: the first tile of the block that the next products of
 * mm_tilize_in0_math_next, or the next copies of mm_tilize_in0_bcast_rows_tile, run into. Call
 * mm_tilize_in0_block_rel_init first. Math thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                              | Type     | Valid Range                 | Required |
 * |----------|------------------------------------------------------------------------------------------|----------|-----------------------------|----------|
 * | dest_row | The DST row of the block's first tile, from the DST section's first row on: 64 rows a tile | uint32_t | 0 to 1023, a multiple of 64 | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_block_at(uint32_t dest_row) { MATH((llk_math_matmul_reuse_block_at(dest_row))); }

// clang-format off
/**
 * Hands the DST section of the kernel's blocks over to the pack thread, as tile_regs_commit does, and leaves the DST
 * section base where it is: for a kernel that points the DST address at its sections itself. The sections are the
 * halves of DST in turn, from the first (DstSync::SyncHalf), and the base stays at the first half: the dest_row of
 * mm_tilize_in0_block_at then counts from the start of DST, and a block of an odd section lies 512 rows on. Call it in
 * the place of tile_regs_commit; tile_regs_acquire, and tile_regs_wait and tile_regs_release on the pack thread, stay
 * as they are. It waits for the math thread's instructions issued before it, so the section's results are written when
 * the pack thread learns of them. Math thread only.
 *
 * Return value: None
 */
// clang-format on
ALWI void mm_tilize_in0_block_commit() { MATH((llk_math_matmul_reuse_block_commit())); }

// clang-format off
/**
 * Multiplies the loaded in0 and in1 tiles and accumulates the product into the DST tile the DST address stands at,
 * releases the source register(s) the next product loads afresh and moves the address on: to the next DST tile, or
 * with `closes` back to the block's first tile. DST must be acquired. Call mm_tilize_in0_init and one of
 * mm_tilize_in0_block_init and mm_tilize_in0_block_rel_init first. Math thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                 | Type          | Valid Range      | Required |
 * |----------|-----------------------------------------------------------------------------|---------------|------------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer, as passed to mm_tilize_in0_init | uint32_t      | 0 to 31          | True     |
 * | in1_cb   | The identifier of the tiled in1 buffer, as passed to mm_tilize_in0_init     | uint32_t      | 0 to 31          | True     |
 * | release  | The source register(s) the next product reloads                             | MatmulRelease | In1, In0 or Both | True     |
 * | closes   | The product is the last of its block; under mm_tilize_in0_block_rel_init, of a block of the tiles that call was given | bool | true or false | True |
 */
// clang-format on
ALWI void mm_tilize_in0_math_next(uint32_t in0_cb, uint32_t in1_cb, MatmulRelease release, bool closes) {
    MATH((llk_math_matmul_reuse_next_tile<MATH_FIDELITY>(in0_cb, in1_cb, static_cast<std::uint32_t>(release), closes)));
}

// clang-format off
/**
 * Initializes the row broadcast into DST that runs under the matmul's set-up (mm_tilize_in0_bcast_row). Call it once,
 * beside mm_tilize_in0_init; a later mm_tilize_in0_init leaves it as it is. It programs two address modifiers the
 * matmul does not use and leaves them so: another operation set up on the math thread afterwards must not rely on
 * their reset values. On the unpack thread it gives the buffer of the rows a buffer descriptor of its own beside
 * in0's, so the broadcasts and the products follow each other with no buffer set up again.
 *
 * Return value: None
 *
 * | Argument | Description                                                              | Type     | Valid Range | Required |
 * |----------|--------------------------------------------------------------------------|----------|-------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer                               | uint32_t | 0 to 31     | True     |
 * | in1_cb   | The identifier of the tiled in1 buffer                                   | uint32_t | 0 to 31     | True     |
 * | row_cb   | The identifier of the tiled buffer of the rows, in the data format of in0 and in1 | uint32_t | 0 to 31 | True |
 */
// clang-format on
ALWI void mm_tilize_in0_bcast_row_init(uint32_t in0_cb, uint32_t in1_cb, uint32_t row_cb) {
    UNPACK((llk_unpack_matmul_tilize_in0_bcast_row_init(row_cb)));
    MATH((llk_math_matmul_reuse_bcast_row_init(in0_cb, in1_cb, row_cb)));
}

// clang-format off
/**
 * Initializes the row broadcast on the math thread as mm_tilize_in0_bcast_row_init(in0_cb, in1_cb, row_cb) does,
 * without naming the buffers: for a kernel whose rows lie in a region of L1 that no dataflow buffer describes, and
 * which gives that region its buffer descriptor itself. It leaves out the check, made with LLK asserts on, that the
 * rows unpack to the register format of in0 and in1. Math thread only.
 *
 * Return value: None
 */
// clang-format on
ALWI void mm_tilize_in0_bcast_row_init() { MATH((llk_math_matmul_reuse_bcast_row_init())); }

// clang-format off
/**
 * Opens the mm_tilize_in0_bcast_row calls of a block, up to mm_tilize_in0_bcast_row_end. No in0 load in between.
 * Unpack thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                          | Type     | Valid Range | Required |
 * |----------|--------------------------------------------------------------------------------------|----------|-------------|----------|
 * | row_cb   | The identifier of the tiled buffer of the rows, as passed to mm_tilize_in0_bcast_row_init | uint32_t | 0 to 31 | True |
 */
// clang-format on
ALWI void mm_tilize_in0_bcast_row_begin(uint32_t row_cb) {
    UNPACK((llk_unpack_matmul_tilize_in0_bcast_row_begin(row_cb)));
}

// clang-format off
/**
 * Copies the first row of tile row_tile of row_cb down the 32 rows of num_dst DST tiles: idst, idst + idst_step, ...
 * The tile is loaded once for all of them. DST must be acquired, and the product before must have released both
 * source registers (MatmulRelease::Both), as the last product of a block does.
 *
 * Return value: None
 *
 * | Argument  | Description                                                    | Type     | Valid Range                                    | Required |
 * |-----------|----------------------------------------------------------------|----------|------------------------------------------------|----------|
 * | row_cb    | The identifier of the tiled buffer of the rows                 | uint32_t | 0 to 31                                        | True     |
 * | row_tile  | The index of the tile in row_cb, as unary_bcast takes it       | uint32_t | Within the waited tiles                        | True     |
 * | idst      | The index of the first tile in DST REG the row is copied into  | uint32_t | Must be less than the acquired size of DST REG | True     |
 * | idst_step | The distance between consecutive tiles in DST REG              | uint32_t | Every tile within the acquired size of DST REG | True     |
 * | num_dst   | The number of tiles in DST REG the row is copied into          | uint32_t | 1 to the acquired size of DST REG              | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_bcast_row(
    uint32_t row_cb, uint32_t row_tile, uint32_t idst, uint32_t idst_step, uint32_t num_dst) {
    UNPACK((llk_unpack_matmul_tilize_in0_load_bcast_row(row_cb, row_tile)));
    MATH((llk_math_matmul_reuse_bcast_row(idst, idst_step, num_dst)));
}

// clang-format off
/**
 * Copies the row that the source register holds down the 32 rows of num_dst DST tiles: idst, idst + idst_step, ...
 * These are the copies of mm_tilize_in0_bcast_row(row_cb, row_tile, idst, idst_step, num_dst) without its load: for a
 * kernel that loads the row itself, from a region of L1 that no dataflow buffer describes. DST must be acquired. Math
 * thread only.
 *
 * Return value: None
 *
 * | Argument  | Description                                                    | Type     | Valid Range                                    | Required |
 * |-----------|----------------------------------------------------------------|----------|------------------------------------------------|----------|
 * | idst      | The index of the first tile in DST REG the row is copied into  | uint32_t | Must be less than the acquired size of DST REG | True     |
 * | idst_step | The distance between consecutive tiles in DST REG              | uint32_t | Every tile within the acquired size of DST REG | True     |
 * | num_dst   | The number of tiles in DST REG the row is copied into          | uint32_t | 1 to the acquired size of DST REG              | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_bcast_row(uint32_t idst, uint32_t idst_step, uint32_t num_dst) {
    MATH((llk_math_matmul_reuse_bcast_row(idst, idst_step, num_dst)));
}

// clang-format off
/**
 * Closes the mm_tilize_in0_bcast_row calls of a block: in0's unpacker is as mm_tilize_in0_init left it for the in0
 * loads that follow. Unpack thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                | Type     | Valid Range | Required |
 * |----------|--------------------------------------------|----------|-------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer | uint32_t | 0 to 31     | True     |
 */
// clang-format on
ALWI void mm_tilize_in0_bcast_row_end(uint32_t in0_cb) { UNPACK((llk_unpack_matmul_tilize_in0_bcast_row_end(in0_cb))); }

// clang-format off
/**
 * Closes the row loads of a block as mm_tilize_in0_bcast_row_end(in0_cb) does, without naming in0's buffer: for a
 * kernel whose in0 is a region of L1 that no dataflow buffer describes. It leaves out the check, made with LLK asserts
 * on, that in0_cb is the buffer mm_tilize_in0_init set up. Unpack thread only.
 *
 * Return value: None
 */
// clang-format on
ALWI void mm_tilize_in0_bcast_row_end() { UNPACK((llk_unpack_matmul_tilize_in0_bcast_row_end())); }

// clang-format off
/**
 * Sets up the row broadcast by two rows into the DST tiles of a block (mm_tilize_in0_bcast_rows_tile): the copies of
 * each of the two rows that one load puts into the source register. Call it once, after mm_tilize_in0_init. It takes
 * the place of the one-row broadcast on the math thread, and comes after mm_tilize_in0_bcast_row_init where a kernel
 * calls both. This overload names no buffer: for a kernel whose rows lie in a region of L1 that no dataflow buffer
 * describes. A 16-bit DST only. Math thread only.
 *
 * Return value: None
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_bcast_rows_init() {
    MATH((llk_math_matmul_reuse_bcast_rows_init<is_fp32_dest_acc_en>()));
}

// clang-format off
/**
 * Sets up the row broadcast by two rows as mm_tilize_in0_bcast_rows_init() does, for rows that lie in a dataflow
 * buffer. On the unpack thread it gives the buffer of the rows a buffer descriptor of its own beside in0's, as
 * mm_tilize_in0_bcast_row_init does for the one-row loads: mm_tilize_in0_bcast_rows loads from it. Call it once,
 * after mm_tilize_in0_init. A 16-bit DST only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                       | Type     | Valid Range | Required |
 * |----------|-----------------------------------------------------------------------------------|----------|-------------|----------|
 * | in0_cb   | The identifier of the row-major in0 buffer                                        | uint32_t | 0 to 31     | True     |
 * | in1_cb   | The identifier of the tiled in1 buffer                                            | uint32_t | 0 to 31     | True     |
 * | row_cb   | The identifier of the tiled buffer of the rows, in the data format of in0 and in1 | uint32_t | 0 to 31     | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_bcast_rows_init(uint32_t in0_cb, uint32_t in1_cb, uint32_t row_cb) {
    UNPACK((llk_unpack_matmul_tilize_in0_bcast_row_init(row_cb)));
    MATH((llk_math_matmul_reuse_bcast_rows_init<is_fp32_dest_acc_en>(in0_cb, in1_cb, row_cb)));
}

// clang-format off
/**
 * Loads the first rows of two tiles of row_cb into the source register in one load, for the copies of
 * mm_tilize_in0_bcast_rows_tile: tile0's as the register's row 0, tile1's as its row 1. The product before must have
 * released both source registers (MatmulRelease::Both), as the last product of a block does. Call
 * mm_tilize_in0_bcast_rows_init with row_cb first, and mm_tilize_in0_bcast_row_end before the next in0 load. A 16-bit
 * DST only. Unpack thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                                | Type     | Valid Range             | Required |
 * |----------|--------------------------------------------------------------------------------------------|----------|-------------------------|----------|
 * | row_cb   | The identifier of the tiled buffer of the rows, as passed to mm_tilize_in0_bcast_rows_init | uint32_t | 0 to 31                 | True     |
 * | tile0    | The index of the tile in row_cb whose first row becomes row 0 of the load                  | uint32_t | Within the waited tiles | True     |
 * | tile1    | The index of the tile in row_cb whose first row becomes row 1 of the load                  | uint32_t | Within the waited tiles | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_bcast_rows(uint32_t row_cb, uint32_t tile0, uint32_t tile1) {
    UNPACK((llk_unpack_matmul_tilize_in0_load_bcast_rows<is_fp32_dest_acc_en>(row_cb, tile0, tile1)));
}

// clang-format off
/**
 * Starts the copies of a block at the first tiles of the DST section: waits for the rows of mm_tilize_in0_bcast_rows
 * in the source register and points the DST address at the section's first tile. One mm_tilize_in0_bcast_rows_tile
 * for each tile of the block follows, in the tiles' order, and mm_tilize_in0_bcast_rows_done. DST must be acquired.
 * Call mm_tilize_in0_bcast_rows_init first. A 16-bit DST only. Math thread only.
 *
 * Return value: None
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_bcast_rows_start() {
    MATH((llk_math_matmul_reuse_bcast_rows_start<is_fp32_dest_acc_en>()));
}

// clang-format off
/**
 * Copies one of the two rows in the source register down the 32 rows of the DST tile the DST address stands at,
 * exactly, and moves the address on to the next DST tile. Between mm_tilize_in0_bcast_rows_start and
 * mm_tilize_in0_bcast_rows_done, or mm_tilize_in0_bcast_rows_wait and mm_tilize_in0_bcast_rows_done_at. A 16-bit DST
 * only. Math thread only.
 *
 * Return value: None
 *
 * | Argument                | Description                                       | Type     | Valid Range | Required |
 * |-------------------------|---------------------------------------------------|----------|-------------|----------|
 * | ROW (template argument) | The row of the load: 0 for tile0's, 1 for tile1's | uint32_t | 0 or 1      | True     |
 */
// clang-format on
template <uint32_t ROW, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_bcast_rows_tile() {
    MATH((llk_math_matmul_reuse_bcast_rows_tile<ROW, is_fp32_dest_acc_en>()));
}

// clang-format off
/**
 * Starts the copies of a block where mm_tilize_in0_block_at pointed the DST address: waits for the rows of
 * mm_tilize_in0_bcast_rows in the source register, as mm_tilize_in0_bcast_rows_start does, and leaves the address
 * where it stands. One mm_tilize_in0_bcast_rows_tile for each tile of the block follows, in the tiles' order, and
 * mm_tilize_in0_bcast_rows_done_at. DST must be acquired. Call mm_tilize_in0_bcast_rows_init first. A 16-bit DST only.
 * Math thread only.
 *
 * Return value: None
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_bcast_rows_wait() {
    MATH((llk_math_matmul_reuse_bcast_rows_wait<is_fp32_dest_acc_en>()));
}

// clang-format off
/**
 * Ends the copies that mm_tilize_in0_bcast_rows_start opened: releases the rows' source register and takes the DST
 * address back to the DST section's first tile, where the block's products of mm_tilize_in0_math_next start. A 16-bit
 * DST only. Math thread only.
 *
 * Return value: None
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_bcast_rows_done() {
    MATH((llk_math_matmul_reuse_bcast_rows_done<is_fp32_dest_acc_en>()));
}

// clang-format off
/**
 * Ends the copies that mm_tilize_in0_bcast_rows_wait opened: releases the rows' source register and takes the DST
 * address back to DST row dest_row, the block's first tile, where its products of mm_tilize_in0_math_next start. A
 * 16-bit DST only. Math thread only.
 *
 * Return value: None
 *
 * | Argument | Description                                                                | Type     | Valid Range                 | Required |
 * |----------|----------------------------------------------------------------------------|----------|-----------------------------|----------|
 * | dest_row | The DST row of the block's first tile, as passed to mm_tilize_in0_block_at | uint32_t | 0 to 1023, a multiple of 64 | True     |
 */
// clang-format on
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
ALWI void mm_tilize_in0_bcast_rows_done_at(uint32_t dest_row) {
    MATH((llk_math_matmul_reuse_bcast_rows_done_at<is_fp32_dest_acc_en>(dest_row)));
}

}  // namespace ckernel
#endif  // ARCH_QUASAR
