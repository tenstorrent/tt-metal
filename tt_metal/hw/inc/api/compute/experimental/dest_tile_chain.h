// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"

#if defined(ARCH_QUASAR)
#if defined(TRISC_MATH) || defined(TRISC_ISOLATE_SFPU)
#include "experimental/llk_dest_tile_chain_api.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Experimental (Quasar): the DST tile chain, a hand-over of DST between the four threads of a compute kernel one tile
 * at a time. tile_regs_acquire, tile_regs_commit, tile_regs_wait and tile_regs_release hand a whole section of DST from
 * the math thread to the pack thread and back. With the chain the threads work on tiles of one section at the same
 * time: a tile goes from the math thread, which computes it, to the pack thread, from there to the SFPU thread
 * (TRISC3), which writes the tile's next start value into it, a row of an L1 region copied down the tile (e.g. a
 * bias), and from there back to the math thread.
 *
 * A SECTION is a half of DST, eight 32x32 tiles of the 16-bit DST. A PASS computes consecutive tiles of one section,
 * which the pack thread packs, and a kernel's passes take the two sections in turn: every thread knows a pass's
 * section by counting its passes. The calls name a tile by its index in the WHOLE of DST, 0 to 15: each thread's
 * set-up puts its place in DST at the register's start, and nothing moves it from one section to the other. Every
 * thread takes the tiles of a pass in the same order.
 *
 * The hand-overs are counts in three semaphores (llk_dest_tile_chain.h):
 *
 * | Unit       | One unit says                                           | Posted by   | Taken by    | Most units |
 * |------------|---------------------------------------------------------|-------------|-------------|------------|
 * | ACC_DONE   | a tile's last result is written: the packer may read it | Math thread | Pack thread | 15         |
 * | TILE_FREE  | the packer has read all of a tile: it may be written    | Pack thread | SFPU thread | 15         |
 * | HALF_READY | every tile of a pass has its start value                | SFPU thread | Math thread | 2          |
 *
 * A post beyond a semaphore's most units waits until a unit is taken, and a take waits for a unit. The units of one
 * semaphore are not told apart: the pack thread packs the tiles in the order the math thread hands them over, and the
 * SFPU thread takes a unit of TILE_FREE for every tile packed, in the order they are packed. Every unit posted is
 * taken, so that the semaphores hold no unit when the kernel ends.
 *
 * The calls of each thread, in its order:
 *
 * - Math thread: dest_tile_chain_math_init, once. For a pass: dest_tile_chain_acquire (not for the first pass, see
 *   below); the pass's products, with dest_tile_chain_tile_done for each tile that is handed over on its own; and
 *   after the pass's last product dest_tile_chain_commit, for the tiles that are not handed over yet.
 * - Pack thread: _llk_pack_dest_tiles_init_, once. For each tile of a pass _llk_pack_dest_tile_, which takes a unit
 *   where the tile has its own or is the first of those that share one, packs the tile and hands on the tile packed
 *   before it; and _llk_pack_dest_tiles_done_ to hand on a tile that no pack follows soon, e.g. the last one of a pass.
 * - SFPU thread: _llk_sfpu_bcast_rows_init_, once. For a pass: _llk_sfpu_bcast_rows_load_, where the pass starts
 *   from other rows than the pass before; dest_tile_chain_bcast_rows_start; dest_tile_chain_bcast_rows_tile for each
 *   tile of the pass; dest_tile_chain_bcast_rows_done; then dest_tile_chain_skip_tile for each tile that the
 *   section's pass before had and this pass has not. At the kernel's end dest_tile_chain_skip_tile for each tile of
 *   the two sections' last passes.
 * - Unpack thread: the loads of the products. The chain has no call on it.
 *
 * THE FIRST PASS of a kernel has no pass before it: nothing of its section is with the packer, and the SFPU thread
 * posts no unit for it. The math thread starts it without dest_tile_chain_acquire, from the cleared DST that a kernel
 * starts with or from start values that it writes itself. The SFPU thread's calls begin with the second pass, the
 * first one on the other section, whose tiles it writes with no unit to take (take_free false).
 *
 * The calls that work on a region of L1 by its address have no compute-API form, and a kernel calls the LLK functions
 * named above on their threads: the pack thread's three (llk_pack_dest_tiles.h), which pack into a region of L1 and
 * hand a tile on by a pack into a scratch row of L1, and the SFPU thread's set-up and load (llk_sfpu_bcast_rows.h),
 * which take the address and data format of the region that holds the rows and the places of the rows in it.
 *
 * START-UP. Each semaphore is set to no unit by the thread that posts it: ACC_DONE by dest_tile_chain_math_init,
 * TILE_FREE by _llk_pack_dest_tiles_init_, HALF_READY by _llk_sfpu_bcast_rows_init_. HALF_READY's semaphore is the
 * one of the tile_regs calls: a kernel hands DST over by the chain or by those calls, not by both at a time, and
 * compute_kernel_hw_startup sets that semaphore too, on the math thread. The math thread also clears DST when a
 * kernel starts. The SFPU thread must therefore neither post a unit nor write a tile before the math thread has run
 * its start-up. A kernel that calls compute_kernel_hw_startup sees to it with a loan of DST to the SFPU thread around
 * that thread's set-up: tile_regs_acquire and tile_regs_borrow<DstClient::MATH, DstClient::SFPU> ahead of
 * _llk_sfpu_bcast_rows_init_, tile_regs_return<DstClient::MATH, DstClient::SFPU> after it.
 *
 * A unit that a kernel leaves in HALF_READY stays in the semaphore of the tile_regs calls for the next kernel on the
 * core: there the pack thread takes it for a section that the math thread has handed over, or, where nothing takes
 * it, compute_kernel_hw_startup waits for it without end.
 *
 * Nothing clears DST between two passes, where tile_regs_release clears the section it hands back: a tile that is
 * computed again gets every row of it from its start value.
 *
 * Only 32x32 tiles and a 16-bit DST. The rows are Float16_b in L1 and are copied as they lie there.
 *
 * This API is experimental and subject to change.
 */
// clang-format on

/**
 * Sets the math thread up for the chain: ACC_DONE at no unit, and the thread's place in DST at the register's start,
 * where it stays (tile_regs_commit moves it to the other section; the chain's calls do not). Call it once, after
 * compute_kernel_hw_startup and ahead of the thread's first dest_tile_chain_tile_done or dest_tile_chain_commit. Math
 * thread only.
 *
 * Return value: None
 */
ALWI void dest_tile_chain_math_init() { MATH((llk_math_dest_tiles_init())); }

/**
 * Takes a pass's section once every tile of the pass has its start value: a unit of HALF_READY, which the SFPU thread
 * posts with dest_tile_chain_bcast_rows_done. The call returns at once; the math thread's FPU instructions issued
 * after it run once the unit is there. Call it ahead of the first product of every pass but the kernel's first, after
 * dest_tile_chain_commit for the pass before. Math thread only.
 *
 * NOTE: SFPU instructions that the math thread issues do not wait for the unit.
 *
 * Return value: None
 */
ALWI void dest_tile_chain_acquire() { MATH((llk_math_dest_tiles_start())); }

/**
 * Hands one tile of the pass to the pack thread, the next one in the pass's order: a unit of ACC_DONE, which says that
 * the tile's last result is written. The call is one instruction of the math thread and waits for nothing: issue it
 * after the product that follows the tile's last product. A pass's last tiles are handed over by
 * dest_tile_chain_commit instead. Math thread only.
 *
 * Return value: None
 */
ALWI void dest_tile_chain_tile_done() { MATH((llk_dest_tile_chain_post<ckernel::dest_tile_chain::ACC_DONE>())); }

/**
 * Hands the tiles of the pass that are not handed over yet to the pack thread, with one unit of ACC_DONE for all of
 * them: the pack thread takes the unit for the first of them and packs the others after it in their order, with no
 * unit (_llk_pack_dest_tile_ with take false). The unit is posted at once, so the first of these tiles must have had
 * its last product before the pass's last product: where a K step is one product a tile, in the tiles' order, they
 * are two tiles at least. Call it after the pass's last product and ahead of dest_tile_chain_acquire for the next
 * pass: the wait for the next section must not hold tiles that the packer can take. Math thread only.
 *
 * Return value: None
 */
ALWI void dest_tile_chain_commit() { MATH((llk_math_dest_tiles_post())); }

// clang-format off
/**
 * Points the SFPU thread at the tile that the next dest_tile_chain_bcast_rows_tile writes: the first tile of a pass.
 * Call it after _llk_sfpu_bcast_rows_init_. SFPU thread only.
 *
 * Return value: None
 *
 * | Argument  | Description                               | Type     | Valid Range | Required |
 * |-----------|-------------------------------------------|----------|-------------|----------|
 * | dest_tile | The index of the tile in the whole of DST | uint32_t | 0 to 15     | True     |
 */
// clang-format on
ALWI void dest_tile_chain_bcast_rows_start(uint32_t dest_tile) { SFPU((llk_sfpu_bcast_rows_start(dest_tile))); }

// clang-format off
/**
 * Copies one of the two rows of the last _llk_sfpu_bcast_rows_load_ down the 32 rows of the tile the SFPU thread
 * stands at, exactly, and moves on to the next tile: the tile's start value, onto which the pass's products add.
 * With take_free the copy first takes a unit of TILE_FREE, which the pack thread posts once the packer has read all of
 * the tile. Call it for each tile of a pass in the pass's order, between dest_tile_chain_bcast_rows_start and
 * dest_tile_chain_bcast_rows_done. SFPU thread only.
 *
 * Return value: None
 *
 * | Argument  | Description                                                       | Type     | Valid Range | Required |
 * |-----------|-------------------------------------------------------------------|----------|-------------|----------|
 * | row       | The row of the load to copy                                       | uint32_t | 0 to 1      | True     |
 * | take_free | The tile was packed since its last start value or is being packed | bool     | true, false | True     |
 */
// clang-format on
ALWI void dest_tile_chain_bcast_rows_tile(uint32_t row, bool take_free) {
    SFPU((llk_sfpu_bcast_rows_tile(row, take_free)));
}

/**
 * Says that every tile of a pass has its start value: a unit of HALF_READY, posted once the SFPU has written the
 * copies issued before the call. The math thread takes it with dest_tile_chain_acquire. Call it after the last
 * dest_tile_chain_bcast_rows_tile of a pass. SFPU thread only.
 *
 * Return value: None
 */
ALWI void dest_tile_chain_bcast_rows_done() { SFPU((llk_sfpu_bcast_rows_done())); }

/**
 * Takes the unit of TILE_FREE of a tile that was packed and gets no start value: a tile that a section's pass had and
 * its next pass has not, or a tile of a section's last pass. The units come in the order the tiles are packed: call it
 * after the dest_tile_chain_bcast_rows_tile calls that take the units of the tiles packed before this one. SFPU
 * thread only.
 *
 * Return value: None
 */
ALWI void dest_tile_chain_skip_tile() { SFPU((llk_sfpu_bcast_rows_skip_tile())); }

}  // namespace ckernel
#endif  // ARCH_QUASAR
