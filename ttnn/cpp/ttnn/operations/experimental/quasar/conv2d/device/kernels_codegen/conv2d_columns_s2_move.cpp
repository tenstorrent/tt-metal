// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime COLUMNS at stride 2 (conv2d_columns_s2.hpp): the mover of a core, one hart.
//
// THE BAND. The core's NEOs tilize their input tiles from the band of the core's part: one stick for each position of
// the part's tile-rows. The band comes down a CHAIN (`chain_block_sticks`; conv2d_columns_store.hpp): the hart fills
// it with columns::chain_band, block by block in the line's order. Where the core is the head of its line along the
// grid's row it reads a block's sticks from the holders' twins, as runs: the positions of an image row of the output
// that lie in the part read every second stick of an input row, which are consecutive sticks of the twin of the
// shard they lie in; a run is cut where the sticks leave a shard. Else it copies the block out of the band of the
// core before it in that line (`band_source`), once that core has told it whole; and it tells the core after it
// (`band_next`) the blocks it has whole itself.
//
// THE WAY HOME (a core that holds a shard of the output: `holder` names its tile-row). The NEOs of every core pack
// their part's output tiles into the core's staging, sweep by sweep, and count the sweeps they have packed
// (lanes::Signal::packed). The core of an output shard reads its tile-row's tiles from the stagings where they lie:
// the tile-row is a tile-row of one part, which a core of every column computes, so after each sweep the hart asks
// those cores for that count (columns::ask_until), once its own core's NEOs have counted the sweep (the other cores'
// sweeps end about then), and then reads the sweep's pair of tiles out of each staging into the shard, where it lies
// in this core's L1. The kernel ends when the reads are acknowledged. Reads, not writes by the cores that computed:
// what is on its way is then what the readers asked for.
//
// Nothing of this kernel lies in its zeroed or copied data: a launch pays for every byte of those before the first
// ask, and the band is what the engines wait for.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_columns_s2.hpp"

namespace {

// The part that computes tile-row `row` of the output.
constexpr uint32_t part_of(uint32_t row) {
    uint32_t part = 0;
    while (part + 1 < columns_s2::parts && row >= columns_s2::part_first(part + 1)) {
        ++part;
    }
    return part;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t turns = get_arg(args::band_turns);
    constexpr uint32_t grid_columns = get_arg(args::grid_columns);
    // The ids are a core's, and the runtime leaves a kernel those up to USER_TXN_ID_MAX. This hart's are the chain's
    // two, columns::kChainTrid0 and kChainTrid1, which a stream's harts leave (the core may inject its column or
    // pass the stream on): the band's reads carry them, and then the way home's, which begins when the band is
    // whole (columns::chain_band returns behind the last acknowledgement of both).
    constexpr uint32_t kAskTrid = columns::kChainTrid0;   // the asks of the way home
    constexpr uint32_t kHomeTrid = columns::kChainTrid1;  // the reads of the way home
    static_assert(kAskTrid != kHomeTrid, "a transaction id for each kind of read");
    // A chain's block of the band, in sticks, and the blocks of the largest part's band.
    constexpr uint32_t kChainBlock = get_arg(args::chain_block_sticks);
    static_assert(kChainBlock != 0, "the band comes down a chain");
    constexpr uint32_t kBandBlocks = columns::chain_blocks(columns_s2::most_rows * columns_s2::kTile, kChainBlock);
    constexpr uint32_t kTile = columns_s2::kTile;
    constexpr uint32_t tile_bytes = columns::tile_bytes;
    constexpr uint32_t out_w = columns_s2::out_w;
    constexpr uint32_t shard_sticks = columns_s2::shard_sticks;
    constexpr uint32_t kNoShard = ~0u;
    static_assert(get_arg(args::out_c_tiles) == grid_columns * columns_s2::column_tiles, "a column's tiles a column");
    static_assert(grid_columns <= columns::most_asks && grid_columns < 32, "an ask slot for each column's core");
    static_assert(kBandBlocks <= 0xFF, "a count of blocks in a byte");

    const uint32_t part = get_arg(args::part);
    const uint32_t nonce = get_arg(args::nonce);
    const uint32_t holder = get_arg(args::holder);  // the core's tile-row of the output, or kNoShard
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);
    const auto acc_store = TensorAccessor(tensor::store);

    // --- the band --- (columns::chain_band: the zeros, the blocks, the counts, band_ready)
    {
        const columns_s2::Range at = columns_s2::part_positions(part);
        const columns_s2::Range holders = columns_s2::part_holders(part);
        const columns::Band band{holders.first, holders.second, columns_s2::part_rows(part) * kTile};
        // A block is the band's sticks [lo, hi): the sticks of the part's positions lo and up. A head reads them as
        // runs of the twins: the positions of one image row of the output whose sticks lie in one shard. A core that
        // copies reads the block's sticks out of the band before it, which has a stick for every position.
        columns::chain_band<columns_s2::most_holders(), kBandBlocks>(
            store_tensor,
            acc_store,
            nonce,
            band,
            1,
            get_arg(args::band_source),
            get_arg(args::band_next),
            // (the line's first block of the band: `band_turn` of `turns` of the way round it)
            kBandBlocks * get_arg(args::band_turn) / turns,
            [&](uint32_t b, bool head, const auto& read) __attribute__((always_inline)) {
                const uint32_t lo = b * kChainBlock;
                if (lo >= band.sticks) {
                    return;
                }
                const uint32_t hi = lo + kChainBlock < band.sticks ? lo + kChainBlock : band.sticks;
                if (!head) {
                    read(0, 0, lo, hi - lo);
                    return;
                }
                const uint32_t end = at.first + hi < at.second ? at.first + hi : at.second;
                for (uint32_t p = at.first + lo; p < end;) {
                    const uint32_t row_end = (p / out_w + 1) * out_w;  // the end of the position's image row
                    const uint32_t stick = columns_s2::stick_of(p);
                    const uint32_t in = stick % shard_sticks;
                    const uint32_t there = (shard_sticks - in + 1) / 2;  // the row's sticks in the shard from it on
                    uint32_t n = (row_end < end ? row_end : end) - p;
                    n = n < there ? n : there;
                    read(stick / shard_sticks, in / 2, p - at.first, n);
                    p += n;
                }
            });
    }

    // --- the way home ---
    if (holder == kNoShard) {
        return;
    }
    // The tile-row's part, its place in that part's staging, and the cores that staged it: the part's core of every
    // column (the store's shards go row by row over the grid).
    const uint32_t home_part = part_of(holder);
    const uint32_t staged =
        columns::stage_tile + (holder - columns_s2::part_first(home_part)) * columns_s2::column_tiles;
    uint64_t stage_noc[grid_columns];
    for (uint32_t j = 0; j < grid_columns; ++j) {
        stage_noc[j] = acc_store.get_shard_noc_addr(home_part * grid_columns + j);
    }
    const uint32_t out = lanes::l1_address(LocalTensorAccessor<uint32_t>(tensor::output));
    volatile uint64_t* const own_packed = lanes::shared_doubleword(store + lanes::Signal::packed);
    for (uint32_t u = 0; u < columns_s2::sweeps; ++u) {
        // This core's own NEOs first, then the stagings' cores: every NEO's count of its packed sweeps. (Asking
        // sooner costs: the stagings' cores are the holders too, and every ask they answer stands in the queue of
        // band data that the late cores still wait for.)
        while (!lanes::all_packed(nonce, *own_packed, u + 1)) {
        }
        lanes::read_trid(kAskTrid);
        columns::ask_until<grid_columns>(
            store,
            stage_noc,
            grid_columns,
            lanes::Signal::packed,
            0,
            [&]() __attribute__((always_inline)) { return lanes::outstanding(kAskTrid); },
            [&](volatile uint64_t* answer) { return lanes::all_packed(nonce, answer[0], u + 1); });
        // The sweep's pair of tiles of every column: neighbours in the staging and in the shard.
        lanes::read_trid(kHomeTrid);
        for (uint32_t j = 0; j < grid_columns; ++j) {
            const uint32_t tile = u * columns_s2::sweep_tiles;
            lanes::read(
                stage_noc[j] + (staged + tile) * tile_bytes,
                out + (j * columns_s2::column_tiles + tile) * tile_bytes,
                columns_s2::sweep_tiles * tile_bytes);
        }
    }
    while (lanes::outstanding(kHomeTrid) != 0) {
    }
    lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
}
