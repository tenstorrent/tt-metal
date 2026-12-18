// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES at stride 2: a holder's gather hart. The core computes `rows` tile-rows of the output,
// `positions` positions; their sticks lie in the exports of the cores that hold them in the input (the sources, in the
// order of their shards). The hart reads the sticks of its positions into the core's band (conv2d_lanes_s2.hpp). Its
// arguments come a few to a word (conv2d_lanes_s2_gather_args.hpp).
//
// Where a position's stick lies: the next position's stick is 2 further in an image row and W + 2 further at its end
// (an odd row lies between; across images too: the images' heights are even), and a source's export row e is its
// shard's stick 2 e. So the positions of an image row that lie in one shard are consecutive export rows: a RUN, read
// in pieces of at most `gather_read_bytes`.
//
// What makes a read sound: nothing is read from a source before its cluster's READY word of this launch is seen here
// (the word is read over the NoC like the rows; the source's NEOs store it when their packs are written).
//
// In which order: tile-row after tile-row, which is the order the NEOs' first passes take them in. A UNIT is the
// tile-rows of one row group of the passes; the reads of at most `gather_window` units are in flight, a unit on a
// transaction id of its own.
//
// What the NEOs are told: when a unit's reads are all ACKNOWLEDGED, in the units' order, the hart stores the count of
// whole units in the PROGRESS word. Never a count of reads asked for, and nothing tests the bytes.
//
// What the hart does before the READY words are there: it asks for them before anything else, and works its first
// read of the band out while they are on their way. Once every source's word is seen that read goes at once.
//
// On which channel the rows come: on the runtime's response channel of read data. The holders' positions lie in
// cores further along the grid than themselves, so their reads' data cross the same links, and data of one response
// channel passes a link one packet at a time.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_s2.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes_s2_gather_args.hpp"

namespace {

// This hart's transaction ids. The ids are a core's: where the core also injects a stream its reader's reads carry 1
// and 4 and its senders' packets 2 and 3 (conv2d_lanes_read.cpp, conv2d_lanes_send.cpp), so the gather takes 5 for
// its reads of READY words and 6 and 7 for the units in flight.
constexpr uint32_t kReadyTrid = 5;
constexpr uint32_t kMostWindow = 2;
// The requests of the window's slot `slot` not yet acknowledged: an id is a constant wherever its count is asked for.
inline uint32_t outstanding_of(uint32_t slot) { return slot == 0 ? lanes::outstanding(6) : lanes::outstanding(7); }
inline uint32_t trid_of(uint32_t slot) { return slot == 0 ? 6 : 7; }

// One read of `bytes` (a packet at most) from the NoC address `src` into this core's L1 at `dst`. One copy of it
// serves the reads of the READY words and of the rows.
__attribute__((noinline)) void read_packet(uint64_t src, uint32_t dst, uint32_t bytes) { lanes::read(src, dst, bytes); }

// The core's sources as its hart knows them: where each one's export starts (a NoC address: source t's rows are read
// from there on), and which of them have not shown their READY word of this launch yet (`waiting`, a bit a source).
struct Sources {
    uint64_t rows_from[lanes_s2_gather::kMostSources];
    uint32_t count;
    uint32_t waiting;
};

// Asks source t for its cluster's READY line: it is read into the line this core keeps for that source.
inline __attribute__((always_inline)) void ask_ready(const Sources& sources, uint32_t store, uint32_t t) {
    read_packet(
        sources.rows_from[t] - lanes_s2::export_at + lanes_s2::Words::ready,
        store + lanes_s2::Words::ready_of(t),
        lanes_s2::Words::line);
}

// Whether every source's READY word of this launch has been seen here. What the reads on their way bring is looked
// at once they are acknowledged; a source without its word is asked again.
__attribute__((noinline)) bool all_ready(Sources& sources, uint32_t store, uint32_t nonce) {
    while (lanes::outstanding(kReadyTrid) != 0) {
    }
    for (uint32_t t = 0; t < sources.count; ++t) {
        if (sources.waiting & (1u << t)) {
            if (*lanes::shared_word(store + lanes_s2::Words::ready_of(t)) == lanes_s2::ready_word(nonce)) {
                sources.waiting &= ~(1u << t);
            } else {
                ask_ready(sources, store, t);
            }
        }
    }
    return sources.waiting == 0;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t window = get_arg(args::gather_window);
    static_assert(window >= 1 && window <= kMostWindow, "a transaction id a unit in flight");
    constexpr uint32_t read_rows = get_arg(args::gather_read_bytes) / lanes_s2::row_bytes;
    static_assert(read_rows >= 1, "a read is whole rows");
    static_assert(get_arg(args::gather_read_bytes) <= NOC_OVERLAY_MAX_BYTES_IN_PACKET, "a read is one packet");
    constexpr uint32_t pairs = lanes::part_tiles / lanes_s2::kPairTiles;
    constexpr uint32_t stream_neos = lanes::neos / lanes::streams;
    constexpr uint32_t turn_step = stream_neos / pairs;
    static_assert(lanes_s2_gather::kMostSources <= lanes_s2::kMostSources, "a line of the words' page a source");

    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);
    const lanes_s2_gather::Shape shape = lanes_s2_gather::shape_of(get_arg(args::shape));

    // The sources' READY words, asked for before anything else.
    Sources sources;
    sources.count = shape.sources;
    sources.waiting = (1u << shape.sources) - 1;
    lanes::read_trid(kReadyTrid);
    const auto meet = [&](uint32_t t, uint32_t pair) __attribute__((always_inline)) {
        const lanes_s2_gather::Source at = lanes_s2_gather::source_of(pair, t);
        sources.rows_from[t] = lanes::noc_address((at.x << 16) | at.y, store + lanes_s2::export_at);
        ask_ready(sources, store, t);
    };
    const uint32_t pair01 = get_arg(args::sources01);
    meet(0, pair01);
    if (shape.sources > 1) {
        meet(1, pair01);
    }
    if (shape.sources > 2) {
        const uint32_t pair23 = get_arg(args::sources23);
        meet(2, pair23);
        if (shape.sources > 3) {
            meet(3, pair23);
        }
    }

    const uint32_t nonce = get_arg(args::nonce);
    const lanes_s2_gather::Place place = lanes_s2_gather::place_of(get_arg(args::place));
    const uint32_t positions = place.positions;
    const lanes_s2::RowGroups groups =
        lanes_s2::row_groups(shape.rows, lanes::stream_groups, turn_step, lanes_s2::kMostRows);
    // The next position to ask for: its place among the core's, its column, and its stick as (which of the sources,
    // the stick counted from that source's shard's first).
    uint32_t next = 0;
    uint32_t ow = shape.ow;
    uint32_t stick = place.stick;
    uint32_t source = 0;

    // The units in their order: `asked` of them have all their reads asked for, `whole` of them acknowledged. What is
    // whole is said before the next read is asked for. The next read of the unit `asked` is worked out ahead of its
    // turn (`ahead`: `bytes` from `src` into `dst`; no bytes: the unit has no position left to ask for): the next
    // positions of the unit's tile-rows, to the end of their run at most. The first one waits, worked out, for the
    // sources' READY words.
    uint32_t asked = 0, whole = 0;
    bool started = false;  // the unit `asked` has its transaction id in the read buffer
    bool ready = false;    // every source's READY word has been seen: the band's reads may go
    bool ahead = false;
    uint64_t src = 0;
    uint32_t dst = 0, bytes = 0;
    while (whole < groups.count) {
        if (whole < asked && outstanding_of(whole % window) == 0) {
            ++whole;
            *lanes::shared_word(store + lanes_s2::Words::progress) = lanes_s2::progress_word(nonce, whole);
        } else if (asked < groups.count && asked - whole < window) {
            if (!ahead) {
                const uint32_t unit_end = (groups.first(asked) + groups.height(asked)) * lanes_s2::tile_rows;
                const uint32_t end = unit_end < positions ? unit_end : positions;
                bytes = 0;
                if (next < end) {
                    uint32_t n = lanes_s2::out_w - ow;                                   // to the image row's end
                    const uint32_t in_shard = (lanes_s2::shard_sticks - stick + 1) / 2;  // to the shard's end
                    n = n < in_shard ? n : in_shard;
                    n = n < end - next ? n : end - next;
                    n = n < read_rows ? n : read_rows;
                    src = sources.rows_from[source] + stick / 2 * lanes_s2::row_bytes;
                    dst = store + lanes_s2::band_at + next * lanes_s2::row_bytes;
                    bytes = n * lanes_s2::row_bytes;
                    next += n;
                    ow += n;
                    stick += 2 * n;
                    if (ow == lanes_s2::out_w) {
                        ow = 0;
                        stick += lanes_s2::in_w;
                    }
                    for (; stick >= lanes_s2::shard_sticks; stick -= lanes_s2::shard_sticks) {
                        ++source;
                    }
                }
                ahead = true;
            }
            if (bytes == 0) {
                ++asked;
                started = false;
                ahead = false;
            } else if (!ready) {
                ready = all_ready(sources, store, nonce);
            } else {
                if (!started) {
                    lanes::read_trid(trid_of(asked % window));
                    started = true;
                }
                read_packet(src, dst, bytes);
                ahead = false;
            }
        }
    }
    lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
}
