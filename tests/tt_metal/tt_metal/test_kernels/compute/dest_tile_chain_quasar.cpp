// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The experimental compute API dest_tile_chain.h on Quasar: DST handed from thread to thread a tile at a time.
//
// The kernel runs a pass over accumulators in DST for each entry of pass_tiles. Pass p's accumulators are
// pass_tiles[p] tiles of one section of DST (a half of the 16-bit DST) from the section's tile first_tile on, and the
// two sections take turns. Into each of them the math thread sums kt_dim products of an in0 tile (row-major in its
// buffer, tilized by the unpacker) and an in1 tile: product n, counted over the kernel, takes tile n mod in0_pool of
// in0 and tile n mod in1_pool of its K step's in1 tiles. It hands the pass's last shared_tiles tiles (all of them
// where the pass has fewer) to the pack thread with one unit (dest_tile_chain_commit) and each tile before them with
// a unit of its own (dest_tile_chain_tile_done). The pack thread packs a tile once it is handed over, into `out`, a
// pass's tiles in the reverse of their order in DST.
//
// The first pass starts without the chain, from the cleared DST that a kernel starts with. From the second pass on the
// SFPU thread copies a row of `rows` down every tile of the pass, each once the packer has read what the section's
// pass before left in it, and the math thread takes the section when all the pass's tiles have their rows
// (dest_tile_chain_acquire). Pass p's tiles start from the first rows of the tiles 2 (p - 1) and 2 (p - 1) + 1 of
// `rows`, modulo row_tiles, in the order first, second, second, first, ... of the tiles in DST. An output tile is
// therefore its start row in each of its rows (zero in the first pass) plus its products.
//
// The calls that work on a region of L1 by its address are LLK calls: the pack thread's side of the chain, on the
// entries of `out`, and the SFPU thread's set-up and loads, on the entries of `rows`, which that thread consumes.
// Each has a note that says what the compute API lacks. The products are a block's of matmul_tilize_in0.h: each runs
// into the tile the one before it left the DST address at, from the tile where the kernel points the address.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/dest_tile_chain.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#ifdef TRISC_PACK
#include "ckernel_buf_desc.h"
#include "experimental/llk_pack_dest_tiles.h"
#include "llk_tdma_guard.h"
#endif
#ifdef TRISC_ISOLATE_SFPU
#include "experimental/llk_sfpu_bcast_rows.h"
#endif

namespace {
// A section of the chain: a half of the 16-bit DST, in 32x32 tiles.
constexpr std::uint32_t TILE_DEST_ROWS = ckernel::trisc::NUM_FACES * ckernel::trisc::FACE_R_DIM;
constexpr std::uint32_t SECTION_TILES = ckernel::trisc::DEST_REGISTER_HALF_SIZE / TILE_DEST_ROWS;
constexpr std::uint32_t SECTIONS = 2;
// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch. An in0 tile is 32 such rows.
constexpr std::uint32_t FACE_ROWS_A_TILE_ROW = 2;
constexpr std::uint32_t IN0_TILE_ROWS = ckernel::trisc::TILE_R_DIM;
// A tile of `rows` as the SFPU thread reads it, in rows of 16 datums: its four faces', the first rows of its two top
// faces being the tile's first row.
constexpr std::uint32_t FACE_L1_ROWS = ckernel::trisc::FACE_R_DIM;
constexpr std::uint32_t TILE_L1_ROWS = ckernel::trisc::NUM_FACES * FACE_L1_ROWS;
// The unit in which a thread's buffer calls give an address in L1.
constexpr std::uint32_t L1_ADDRESS_BYTES = 16;

constexpr std::uint32_t sum(const std::uint32_t* values, std::uint32_t count) {
    std::uint32_t total = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        total += values[i];
    }
    return total;
}

// Whether each of the passes has two to `most` tiles.
constexpr bool tiles_fit(const std::uint32_t* tiles, std::uint32_t count, std::uint32_t most) {
    for (std::uint32_t i = 0; i < count; ++i) {
        if (tiles[i] < 2 || tiles[i] > most) {
            return false;
        }
    }
    return true;
}

// The row of the SFPU thread's load that the tile at place q of a pass starts from: first, second, second, first, ...
constexpr std::uint32_t start_row(std::uint32_t q) { return (q ^ (q >> 1)) & 1; }
}  // namespace

void kernel_main() {
    constexpr auto pass_tiles = get_arg(args::pass_tiles);  // the tiles of each pass
    constexpr std::uint32_t passes = pass_tiles.size();
    constexpr std::uint32_t kt = get_arg(args::kt_dim);
    constexpr std::uint32_t first_tile = get_arg(args::first_tile);
    constexpr std::uint32_t shared_tiles = get_arg(args::shared_tiles);
    constexpr std::uint32_t in0_pool = get_arg(args::in0_pool);
    constexpr std::uint32_t in1_pool = get_arg(args::in1_pool);
    constexpr std::uint32_t row_tiles = get_arg(args::row_tiles);
    static_assert(first_tile + 2 <= SECTION_TILES, "a pass's tiles lie in its section");
    static_assert(
        tiles_fit(pass_tiles.begin(), passes, SECTION_TILES - first_tile),
        "a pass has two tiles or more, in its section");
    // (the one unit of a pass's last tiles follows the pass's last product, which must not be their first one's last)
    static_assert(shared_tiles >= 2, "the tiles handed over with one unit are two at least");
    static_assert(!DST_ACCUM_MODE, "the chain's sections are the halves of a 16-bit DST");
    constexpr std::uint32_t out_tiles = sum(pass_tiles.begin(), passes);

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer rows(dfb::rows);
    DataflowBuffer out(dfb::out);
    const std::uint32_t s_in1 = in1.get_consumer_stride_tiles();

    // Matmul maps in0 to SrcB and in1 to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    mm_tilize_in0_init(dfb::in0, dfb::in1, FACE_ROWS_A_TILE_ROW);
    // The products run as blocks where the kernel points the DST address (mm_tilize_in0_block_at). The passes differ
    // in size, so no product closes a block: the kernel points the address back itself behind every K step.
    mm_tilize_in0_block_rel_init(SECTION_TILES);
    dest_tile_chain_math_init();

    // The pack thread: every output tile stays in `out` from here to its push, and the entry behind them, which is
    // never pushed, holds the scratch row of the chain's hand-on.
    // LLK direct: the chain's packs name a tile of an L1 region by its index, and no compute-API call points the
    // packer at a region (pack_tile takes a buffer's next entries).
    out.reserve_back(out_tiles + 1);
    PACK((ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::DEFAULT_TENSOR_SHAPE, out.get_write_ptr(), static_cast<std::uint32_t>(out.get_dataformat()))));
    PACK((_llk_pack_dest_tiles_init_<ckernel::p_pacr::PACK0>(
        out.get_dataformat(), out.get_write_ptr() + out_tiles * (out.get_entry_size() / L1_ADDRESS_BYTES))));

    // The SFPU thread sets itself up under a loan of DST from the math thread, which holds the SFPU thread's
    // instructions until the math thread has run its own up to here: it clears DST when a kernel starts, and
    // compute_kernel_hw_startup sets on it the semaphore of the chain's HALF_READY (that of the tile_regs calls),
    // which the set-up below sets again. A tile written or a unit posted ahead of either would be lost.
    // LLK direct: no compute-API call takes the address and data format of the region that holds the rows.
    rows.wait_front(row_tiles);
    tile_regs_acquire();
    tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
    SFPU((_llk_sfpu_bcast_rows_init_(rows.get_dataformat(), rows.get_read_ptr())));
    tile_regs_return<DstClient::MATH, DstClient::SFPU>();

    // Every input tile stays in its buffer for all the products.
    in0.wait_front(in0_pool);
    in1.wait_front(kt * in1_pool);
    const std::uint32_t in0_front = mm_tilize_in0_front_row(dfb::in0);
    const std::uint32_t in1_front = mm_tilize_in0_in1_front(dfb::in1);

    std::uint32_t product = 0;                    // the products before this one, over the kernel
    [[maybe_unused]] std::uint32_t out_tile = 0;  // the pass's first tile of `out` (pack thread)
    std::uint32_t packed[SECTIONS] = {0, 0};      // the tiles of each section's last pass
    for (std::uint32_t p = 0; p < passes; ++p) {
        const std::uint32_t tiles = pass_tiles[p];
        // The tiles handed over with a unit of their own: all but the pass's last shared_tiles.
        const std::uint32_t own = tiles > shared_tiles ? tiles - shared_tiles : 0;
        const std::uint32_t section = p % SECTIONS;
        const std::uint32_t dest_tile = section * SECTION_TILES + first_tile;

        // The SFPU thread: the pass's start values, each tile once the packer has read what the section's pass
        // before left in it. (The first pass starts without the chain.)
        if (p != 0) {
            const std::uint32_t row_tile_0 = (2 * (p - 1)) % row_tiles;
            const std::uint32_t row_tile_1 = (2 * (p - 1) + 1) % row_tiles;
            // LLK direct: no compute-API call loads rows of a region of L1 on this thread.
            SFPU((_llk_sfpu_bcast_rows_load_(
                row_tile_0 * TILE_L1_ROWS,
                row_tile_0 * TILE_L1_ROWS + FACE_L1_ROWS,
                row_tile_1 * TILE_L1_ROWS,
                row_tile_1 * TILE_L1_ROWS + FACE_L1_ROWS)));
            dest_tile_chain_bcast_rows_start(dest_tile);
            for (std::uint32_t q = 0; q < tiles; ++q) {
                dest_tile_chain_bcast_rows_tile(start_row(q), q < packed[section] /*take_free*/);
            }
            dest_tile_chain_bcast_rows_done();
            // The units of the tiles that the section's pass before had beyond this pass's.
            for (std::uint32_t q = tiles; q < packed[section]; ++q) {
                dest_tile_chain_skip_tile();
            }
        }
        packed[section] = tiles;

        // The math thread points the DST address at the pass's first tile, hands over what the pass before owes,
        // AHEAD of the wait for this pass's section, and takes the section.
        mm_tilize_in0_block_at(dest_tile * TILE_DEST_ROWS);
        if (p != 0) {
            dest_tile_chain_commit();
            dest_tile_chain_acquire();
        }
        for (std::uint32_t k = 0; k < kt; ++k) {
            for (std::uint32_t q = 0; q < tiles; ++q, ++product) {
                // Every product releases both source registers, so each takes a load of both.
                mm_tilize_in0_unpack_in1(dfb::in1, in1_front + (k * in1_pool + product % in1_pool) * s_in1);
                mm_tilize_in0_unpack_in0(dfb::in0, in0_front + (product % in0_pool) * IN0_TILE_ROWS);
                mm_tilize_in0_math_next(dfb::in0, dfb::in1, MatmulRelease::Both, false /*closes*/);
                // The unit of the tile before, where it has its own: after the product that follows its last one.
                if (k + 1 == kt && q != 0 && q <= own) {
                    dest_tile_chain_tile_done();
                }
            }
            // (no product closes a block: the DST address goes back to the pass's first tile here)
            if (k + 1 != kt) {
                mm_tilize_in0_block_at(dest_tile * TILE_DEST_ROWS);
            }
        }

        // The pack thread: a unit for each tile that has its own and for the first of the tiles behind them, which
        // share one. The pass's last tile is handed on by a pack into the scratch row.
        // LLK direct: the pack side of the chain packs into a region of L1 and hands on through a scratch row of L1.
        for (std::uint32_t q = 0; q < tiles; ++q) {
            PACK((_llk_pack_dest_tile_(
                dest_tile + q,
                out_tile + tiles - 1 - q,
                ckernel::DEFAULT_TENSOR_SHAPE,
                q != 0 /*free_previous*/,
                q <= own /*take*/)));
        }
        PACK((_llk_pack_dest_tiles_done_()));
        // (an LLK pack does not tell the buffer's check of a reserve, a pack and a push that it packed, as pack_tile
        // does)
        PACK((LLK_TDMA_GUARD_NOTE_TDMA(dfb::out)));
        out.push_back(tiles);
        out_tile += tiles;
    }
    // What the last pass owes, and the units of the two sections' last passes, whose tiles no start value follows.
    dest_tile_chain_commit();
    for (std::uint32_t q = 0; q < packed[0] + packed[1]; ++q) {
        dest_tile_chain_skip_tile();
    }

    in0.pop_front(in0_pool);
    in1.pop_front(kt * in1_pool);
    rows.pop_front(row_tiles);
}
