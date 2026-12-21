// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES, the spread: the mover of a core that computes FOREIGN tile-rows, rows of other
// cores' shards (conv2d_lanes.hpp). One hart.
//
// IN. It reads the rows' input tiles from their homes' input shards into the store's foreign input, K-major: a turn
// of turn_tiles K tiles of every row, then the next turn, so the K tiles the engines need first come first. Every
// read is issued at once, the first turn's before anything else of the kernel; a row's reads carry a transaction id
// of their own, and a row's home answers them in the order they were asked, so the acknowledged reads of a row are
// its first turns. The hart stores the count of the turns that are whole for EVERY row in Signal::foreign_in: the
// engines unpack a turn's tiles only once that count has it, never on the strength of the bytes being there.
//
// OUT, group after group of the lanes (lanes::spread_groups: every group: the core's engines compute its foreign
// rows for each). When every NEO has counted a row's output tiles of a group as packed (Signal::packed: the count goes
// on from group to group), the hart writes them from the store's foreign output into the row's place of its home's
// output shard: of a whole row the group's tiles of both lanes, a part's tiles a packet; of a half row, of which this
// core computed one tile of every NEO's pair, the runs of those tiles, a run a packet. A row's packets go on a request
// channel of its own. Every row's first packet goes as soon as the row is packed, and the rows' next packets after
// those: a row's home takes its packets one after the other, so its second one waits there for nothing while other
// homes take theirs.
//
// The rows of a group go home while the lanes bring the next group: a home then takes them through its unicast inlet
// beside the lanes' multicast packets. The hart then keeps at most `move_stream_window` packets unacknowledged, and
// no more than it has rows: its packets are acknowledged in the order they went, so no home has two of them on their
// way. Only the rows of the lanes' last group travel when the lanes have ended (the NEOs that packed them have taken
// the lanes' last parts): at most `move_window` packets then.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"

namespace {

// Whether, in every spread group, the two lanes' tiles of each tile of a part are neighbours in a tile-row of the
// output: one run to write.
constexpr bool lanes_side_by_side() {
    for (uint32_t u = 0; u < lanes::spread_groups; ++u) {
        for (uint32_t j = 0; j < lanes::part_tiles; ++j) {
            if (lanes::channel_tile(1, u, j) != lanes::channel_tile(0, u, j) + 1) {
                return false;
            }
        }
    }
    return true;
}

// Whether the tiles of both lanes of every spread group are one run of a tile-row of the output that starts at the
// first lane's first tile: num_banks parts' tiles, each channel tile of the run once.
constexpr bool group_is_one_run() {
    constexpr uint32_t run = lanes::num_banks * lanes::part_tiles;
    static_assert(run <= 32, "a run's tiles are marked in a word");
    for (uint32_t u = 0; u < lanes::spread_groups; ++u) {
        const uint32_t first = lanes::channel_tile(0, u, 0);
        uint32_t seen = 0;
        for (uint32_t lane = 0; lane < lanes::num_banks; ++lane) {
            for (uint32_t j = 0; j < lanes::part_tiles; ++j) {
                const uint32_t n = lanes::channel_tile(lane, u, j);
                if (n < first || n >= first + run || first + run > lanes::out_row_tiles || (seen >> (n - first)) & 1) {
                    return false;
                }
                seen |= 1u << (n - first);
            }
        }
    }
    return true;
}

}  // namespace

void kernel_main() {
    static_assert(lanes::spread, "the mover is a kernel of the spread");
    constexpr uint32_t kRows = 3;  // the foreign rows the kernel has arguments for
    static_assert(lanes::foreign_rows == kRows, "an input page and an output page for each foreign row");
    // The ids are a core's, and the runtime leaves a kernel those up to USER_TXN_ID_MAX: this hart takes the ids
    // that a stream's harts leave (conv2d_lanes.hpp). Row j's reads carry kReadTrid + j. The writes home carry the
    // first row's id: the first of them is issued when every read is acknowledged, so the id counts the writes alone
    // from then on.
    constexpr uint32_t kReadTrid = 5;
    constexpr uint32_t kWriteTrid = kReadTrid;
    static_assert(lanes::free_trids(kReadTrid, kRows), "a transaction id of the hart's own for each row");
    constexpr uint32_t window = get_arg(args::move_window);
    constexpr uint32_t stream_window = get_arg(args::move_stream_window);
    static_assert(window >= 1 && stream_window >= 1, "at least one packet on its way");
    static_assert(NOC_UNICAST_WRITE_VC + kRows <= NOC_MULTICAST_WRITE_VC, "a request channel of its own for a row");
    constexpr uint32_t turns = lanes::in_row_tiles / lanes::turn_tiles;
    constexpr uint32_t turn_bytes = lanes::turn_tiles * lanes::tile_bytes;
    // A whole row's tiles of a group go home a part's tiles at a time; a half row's as the lanes' tiles of one tile
    // of each NEO pair.
    constexpr uint32_t pairs = lanes::part_tiles / lanes::pair_tiles;
    constexpr uint32_t group_tiles = lanes::num_banks * lanes::part_tiles;  // a group's tiles of both lanes
    static_assert(group_is_one_run(), "a group's tiles of both lanes are one run of a tile-row of the output");
    static_assert(lanes::part_tiles * lanes::tile_bytes <= NOC_OVERLAY_MAX_BYTES_IN_PACKET, "a part's tiles: a packet");
    static_assert(lanes_side_by_side(), "the lanes' tiles of a part's tile are one run of a tile-row of the output");

    // The first turn's reads first, with nothing ahead of them but what they need, and then the count of whole turns
    // with nothing ahead of it: the engines' first K tile waits for both. What the way home needs is set up after the
    // last turn is whole, the rows' places at home included: the first group's rows are packed long after.
    const uint32_t rows = get_arg(args::rows);  // the foreign rows of this core: 1 .. foreign_rows
    const uint32_t in_page[kRows] = {get_arg(args::in_page0), get_arg(args::in_page1), get_arg(args::in_page2)};
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);
    const auto acc_in = TensorAccessor(tensor::input);
    // Turn `turn` of every row: turn_tiles K tiles of each, a transaction id a row.
    auto issue = [&](uint32_t turn) __attribute__((always_inline)) {
        for (uint32_t j = 0; j < rows; ++j) {
            lanes::read_trid(kReadTrid + j);
            lanes::read(
                acc_in.get_noc_addr(in_page[j] + turn * lanes::turn_tiles),
                store + lanes::in_tile(j, turn * lanes::turn_tiles) * lanes::tile_bytes,
                turn_bytes);
        }
    };
    issue(0);

    const uint32_t nonce = get_arg(args::nonce);
    // The reads of row j that are not acknowledged yet. An id is a constant where the hart asks for its count: the
    // count of an id it must compute costs it far more.
    static_assert(kRows == 3, "a count by its own id for each row");
    auto outstanding_of = [](uint32_t j) __attribute__((always_inline)) {
        return j == 0   ? lanes::outstanding(kReadTrid)
               : j == 1 ? lanes::outstanding(kReadTrid + 1)
                        : lanes::outstanding(kReadTrid + 2);
    };

    // IN: every read at once, K-major, and the count of whole turns as the acknowledgements come. (A count the last
    // call left in the store carries that call's nonce: the engines read it as none.)
    volatile uint32_t* const have = lanes::shared_word(store + lanes::Signal::foreign_in);
    uint32_t issued = 1, whole = 0;  // turns issued (for every row), turns whole for every row
    while (whole < turns) {
        if (issued < turns) {
            issue(issued);
            ++issued;
        }
        uint32_t acked = issued;
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t row_acked = issued - outstanding_of(j);
            acked = row_acked < acked ? row_acked : acked;
        }
        if (acked != whole) {
            whole = acked;
            *have = lanes::count_word(nonce, whole);
        }
    }
    lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer

    // OUT: a row's tiles of a spread group once every NEO has packed its tiles of them. (Every turn of every row is
    // whole here, so no read is unacknowledged and kWriteTrid counts the writes alone.)
    const uint32_t half = get_arg(args::half);  // its one row is a half row
    const uint32_t out_page[kRows] = {get_arg(args::out_page0), get_arg(args::out_page1), get_arg(args::out_page2)};
    const auto acc_out = TensorAccessor(tensor::output);
    // A row's place at home: its tiles lie back to back in its home's shard.
    uint64_t home[kRows] = {};
    for (uint32_t j = 0; j < rows; ++j) {
        home[j] = acc_out.get_noc_addr(out_page[j]);
    }
    static_assert(lanes::Signal::packed % sizeof(uint64_t) == 0, "the NEOs' fields are one aligned doubleword");
    volatile uint64_t* const packed = lanes::shared_doubleword(store + lanes::Signal::packed);
    // One packet: `tiles` output tiles of a foreign row on request channel `vc`, from tile `from` of the store to
    // the NoC address `to`, once fewer than `most` packets of the hart are unacknowledged (`most` is a group's).
    // Runtime direct: Noc::async_write takes a channel only as an option of its own and no transaction id to count.
    uint32_t most = window;
    auto write = [&](uint32_t vc, uint32_t from, uint64_t to, uint32_t tiles) __attribute__((always_inline)) {
        while (lanes::outstanding(kWriteTrid) >= most) {
        }
        ncrisc_noc_fast_write<noc_mode, true>(
            noc_index,
            write_cmd_buf,
            store + from * lanes::tile_bytes,
            to,
            tiles * lanes::tile_bytes,
            vc,
            false,  // one core
            false,  // not linked
            1,
            true,
            false,  // acknowledged
            kWriteTrid);
    };
    // A row's packets of a group, and a packet's tiles: a whole row's parts, or a half row's runs.
    const uint32_t packets = half != 0 ? pairs : group_tiles / lanes::part_tiles;
    const uint32_t packet_tiles = half != 0 ? lanes::num_banks : lanes::part_tiles;
    for (uint32_t u = 0; u < lanes::spread_groups; ++u) {
        // The packets on their way: the lanes still stream while the rows of every group but their last one travel.
        most = u + 1 == lanes::stream_groups ? window : rows < stream_window ? rows : stream_window;
        for (uint32_t q = 0; q < packets; ++q) {
            // The first channel tile of the rows' packet q of the group.
            const uint32_t n = half != 0 ? lanes::channel_tile(0, u, q * lanes::pair_tiles + lanes::foreign_half_tile)
                                         : lanes::channel_tile(0, u, 0) + q * lanes::part_tiles;
            for (uint32_t j = 0; j < rows; ++j) {
                if (q == 0) {
                    // The NEOs count this core's `rows` foreign rows a group: row j of group u is their row
                    // u * rows + j (which their field holds: conv2d_lanes.hpp).
                    while (!lanes::all_packed(nonce, *packed, u * rows + j + 1)) {
                    }
                }
                write(NOC_UNICAST_WRITE_VC + j, lanes::out_tile(j, n), home[j] + n * lanes::tile_bytes, packet_tiles);
            }
        }
    }
    while (lanes::outstanding(kWriteTrid) != 0) {
    }
}
