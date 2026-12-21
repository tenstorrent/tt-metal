// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d on COLUMN STREAMS (the host's conv2d_codegen_stream.hpp): what the kernels of a plan share beside
// the stream itself (conv2d_lanes.hpp): the regions of the store behind the stream's part, the words that say a
// holder's twin is written and a core's band is whole, and the gather of a band. A plan's own geometry (which input
// stick lies where in a band, which output tile where in the staging) is the plan's: conv2d_columns.hpp has the 3x3
// window's.
//
// THE STORE. The stream's store (the signal page and the slots) with these regions behind it, at the same place on
// every core, each as many tiles as the host says (compile-time arguments band_tiles, stage_tiles, twin_tiles):
//
//   tile band_tile    the BAND: sticks of stick_bytes (a tile-row of the input wide), row-major: what the core's
//                     engines tilize their input tiles from. Which input stick lies at which stick of the band is
//                     the plan's; a stick that no run of the gather writes is zero.
//   tile stage_tile   the STAGING: the core's output tiles as its NEOs pack them, in the plan's order.
//   tile twin_tile    the TWIN: the tile-rows of the input that the core holds (a HOLDER), kSticks sticks each,
//                     row-major. Holder h is the core of shard h of the store (and of the input).
//
// THE SIGNALS, beside the stream's own on the signal page. Each is a word that one thread stores and another reads,
// and carries the call's nonce (lanes::count_word), so that what an earlier call left there counts for nothing:
//
//   ready[t]      NEO t of a holder has written its sticks' tiles of the twin: its pack thread stores the word once
//                 the packer has run them (columns::twin_written). Every NEO of a holder stores its word, and the
//                 twin is not written again in the call. A mover of another core reads the four words with one NoC
//                 read, the ASK, into a slot of its own signal page.
//   band_ready    the core's band is whole: zeroed, every holder it reads from asked ready, every read of it
//                 acknowledged. The hart that gathers the band stores it (columns::gather); the core's unpack
//                 threads wait for it before their first input tile (columns::wait_band).
//
// AN ASK (columns::ask_until) is how a data-movement hart reads words that harts of other cores store: a NoC read of
// the 16 bytes into a slot of its own signal page, a look at them once the read is acknowledged, and the same again
// for every core whose words do not say yet what the hart waits for. It never looks at a word before the read that
// brought it is acknowledged.
//
// THE GATHER (columns::gather; one data-movement hart of the core, once a call). The hart asks every holder of the
// band, zeroes the band while the asks are on their way, asks again until every holder is ready, and then calls the
// plan's run generator, which names the band's RUNS: `sticks` consecutive sticks of one holder's twin, from its stick
// `in` on, that go to stick `at` of the band. A run is one NoC read. When all are acknowledged the hart stores
// band_ready. The generator must name only holders the gather was told of, keep a run inside one twin and inside the
// band's zeroed sticks, and never name a stick of the band twice: the order in which two reads land is not defined.
//
// THE CHAIN (columns::chain_band; a plan's choice). The cores of a grid row hold the same band. With a chain only
// some of them gather it from the holders, each the head of a line of cores along the row: every other core COPIES
// the band from the core before it in its line, as that core's copy of it becomes whole. A core answers its
// readers' reads one at a time, so every core of a line has one copier at most, and a head gathers for one line.
// The band goes down a line in BLOCKS: block b is the band's sticks [b * block_sticks, (b + 1) * block_sticks). A
// plan names a block's reads: at a head the runs of the holders' twins that fill the block's sticks (a run is cut
// at a block's end, so that a block's sticks are its own runs'); at a core that copies, the sticks of the same block
// of the band before it that those runs fill (every stick between them is zero in every band of the line: each core
// zeroes its own).
//
//   progress      the core's count of its band's whole blocks, lanes::count_word(nonce, c): the band's zero has run
//                 and every read of the first c blocks the line takes is acknowledged at this core. One hart stores
//                 it, the one that fills the band, block after block. A plan whose engines take the band in the
//                 blocks' order waits for the count of the blocks a load reads (columns::wait_blocks) instead of
//                 for the whole band.
//   told          the count of the core BEFORE this one in its line, as that core last told it: its band hart writes
//                 its progress line here over the NoC each time it counts a block, a posted write to this one core
//                 on one channel, so the counts arrive in the order they were sent. This core's band hart reads a
//                 block there only once the count it was told has it: it never copies a stick that the core before
//                 it has not whole. (A count is not asked for with a read: a core answers its reads one at a time,
//                 and the answer would stand behind the band's own data.)
//
// A block's reads carry one of two transaction ids in turn: a block is whole when its id has no request
// outstanding, and the next block of that id is asked for only then. So a core has two blocks on their way at most:
// what it has queued at the cores it reads from stays short (a head's requests stand in its holders' queues beside
// their chains' data).
//
// A LINE'S ORDER. The band region is cut into BANDS of band_blocks blocks each, which a line takes one after the
// other (a plan with one band has one). Within a band a line takes the blocks `stride` apart and round, from block
// `start` on: the k-th block it takes of a band is block (start + k * stride) % band_blocks (chain_block_at; the
// stride and the band's blocks have no common factor). The count is of the blocks in that order. Two things are
// bought with it. A holder answers one reader at a time and is the core of a line itself, whose copier it answers
// too: a head that takes a band's blocks in their own order reads one holder at a time, at what that holder's
// answers leave it; blocks a stride apart lie in different holders' twins, so the blocks a head has on their way
// are as many holders'. And the heads of a row's two lines read the same twins: they start half a band apart.

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"

namespace columns {

constexpr uint32_t kSticks = 32;                             // the sticks of a twin: the rows of a tile
constexpr uint32_t stick_tiles = get_arg(args::in_c_tiles);  // the tiles of a tile-row of the input
constexpr uint32_t neos = lanes::neos;
constexpr uint32_t tile_bytes = lanes::tile_bytes;
constexpr uint32_t row_bytes = tile_bytes / kSticks;  // a row of one tile: 32 values
constexpr uint32_t stick_bytes = stick_tiles * row_bytes;
static_assert(lanes::foreign_rows == 0, "the store has the stream's slots and these regions");

// The regions behind the stream's part of the store, in tiles from its start.
constexpr uint32_t band_tile = lanes::store_tiles;
constexpr uint32_t band_tiles = get_arg(args::band_tiles);
constexpr uint32_t stage_tile = band_tile + band_tiles;
constexpr uint32_t stage_tiles = get_arg(args::stage_tiles);
constexpr uint32_t twin_tile = stage_tile + stage_tiles;
constexpr uint32_t twin_tiles = get_arg(args::twin_tiles);
constexpr uint32_t store_tiles = twin_tile + twin_tiles;
static_assert(get_arg(args::columns_store_tiles) == store_tiles, "the host sized the store for another layout");
static_assert(twin_tiles % stick_tiles == 0 && twin_tiles >= stick_tiles, "the twin is whole tile-rows of the input");

// The signal page's words (offsets from the store's start), behind the stream's own lines.
struct Signal {
    static constexpr uint32_t line = lanes::Signal::line;
    static constexpr uint32_t progress = 7 * line;  // the count of the band's whole blocks (a chain)
    static constexpr uint32_t ready = 8 * line;     // a word a NEO: one 16-byte read brings a holder's four
    static constexpr uint32_t band_ready = 9 * line;
    static constexpr uint32_t plan = 10 * line;  // a line for fields of the plan's own, among the core's harts
    static constexpr uint32_t asks = 11 * line;  // a landing slot of ask_bytes for each core a hart asks
    // the page's last line: the count of the core before this one in its line of a chain, which that core writes
    static constexpr uint32_t told = tile_bytes - line;
};
constexpr uint32_t ask_bytes = neos * sizeof(uint32_t);
constexpr uint32_t most_asks = (Signal::told - Signal::asks) / ask_bytes;
static_assert(lanes::Signal::packed + lanes::Signal::line <= Signal::progress, "behind the stream's lines");
static_assert(ask_bytes == 16, "an ask is one 16-byte read");
// The blocks of a band of `sticks` sticks.
constexpr uint32_t chain_blocks(uint32_t sticks, uint32_t block_sticks) {
    return (sticks + block_sticks - 1) / block_sticks;
}

// The word that says "done" for the call `nonce`: a NEO's ready word, the band's.
constexpr uint32_t done_word(uint32_t nonce) { return lanes::count_word(nonce, 1); }

}  // namespace columns

#ifdef COMPILE_FOR_TRISC

namespace columns {

#ifdef TRISC_PACK
// (the pack thread of NEO `neo` of a holder) Says that the NEO's tiles of the twin are written: behind the thread's
// own sync and the packer's idle, every pack it issued has run.
ALWI void twin_written(uint32_t store, uint32_t neo, uint32_t nonce) {
    conv2d_l1::wait_packed();
    *reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(store + Signal::ready + neo * sizeof(uint32_t))) =
        done_word(nonce);
}
#endif

#ifdef TRISC_UNPACK
// (an unpack thread) Holds the thread until the core's band is whole.
ALWI void wait_band(uint32_t store, uint32_t nonce) { lanes::wait_count(store + Signal::band_ready, nonce, 1); }
// (an unpack thread; a chain) Holds the thread until the first `blocks` blocks that the core's line takes are whole,
// and gives the count it then saw.
ALWI uint32_t wait_blocks(uint32_t store, uint32_t nonce, uint32_t blocks) {
    return lanes::wait_count(store + Signal::progress, nonce, blocks);
}
#endif

}  // namespace columns

#else

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"

namespace columns {

// Asks the cores whose stores lie at the NoC addresses `noc[0 .. count)` for the 16 bytes at `offset` of their stores,
// again until `whole(answer)` says so of every core's two doublewords (see the head of this file). The hart's read
// buffer carries a transaction id of the hart's own, whose unacknowledged requests `outstanding()` counts (the
// caller sets the id; no other command of the core carries it meanwhile); the answers land in this core's ask slots
// `slot0 .. slot0 + count - 1`, which no other hart of the core uses meanwhile. `most_slots` is the caller's bound of
// `slot0 + count`, a constant of its plan: the slots lie in the signal page, and a core asked is a bit of a word that
// the loops below shift by its slot.
template <uint32_t most_slots, typename Outstanding, typename Whole>
inline void ask_until(
    uint32_t store,
    const uint64_t* noc,
    uint32_t count,
    uint32_t offset,
    uint32_t slot0,
    Outstanding&& outstanding,
    Whole&& whole) {
    static_assert(most_slots <= most_asks && most_slots < 32, "an ask slot and a bit of a word for each core asked");
    const uint32_t answers = store + Signal::asks + slot0 * ask_bytes;
    auto ask = [&](uint32_t slot) __attribute__((always_inline)) {
        lanes::read(noc[slot] + offset, answers + slot * ask_bytes, ask_bytes);
    };
    for (uint32_t slot = 0; slot < count; ++slot) {
        ask(slot);
    }
    for (uint32_t waiting = count == 32 ? ~0u : (1u << count) - 1; waiting != 0;) {
        while (outstanding() != 0) {
        }
        for (uint32_t slot = 0; (waiting >> slot) != 0; ++slot) {
            if (((waiting >> slot) & 1) && whole(lanes::shared_doubleword(answers + slot * ask_bytes))) {
                waiting &= ~(1u << slot);
            }
        }
        for (uint32_t slot = 0; (waiting >> slot) != 0; ++slot) {
            if ((waiting >> slot) & 1) {
                ask(slot);
            }
        }
    }
}

// A band as its gather is told of it: the input tile-rows whose twins it reads, `holders` consecutive ones from
// `holder0`, and its sticks, which the gather zeroes.
struct Band {
    uint32_t holder0, holders, sticks;
};

// Gathers this core's band (see the head of this file). `store_tensor` and `acc_store` are the kernel's two views of
// the store (its place in this core's L1; its shards' NoC addresses); the hart's reads carry transaction id `trid`,
// which no other command of the core carries while the gather runs, and its asks land in the ask slots from 0 on;
// `most_holders` is the most holders of any band of the plan, and the band region holds the plan's largest band (the
// plan's header static_asserts it): `band` is one of the plan's. `runs(read)` names the band's runs by calling
// read(holder, in, at, sticks) for each.
template <uint32_t most_holders, typename StoreAccessor, typename Runs>
inline void gather(
    const LocalTensorAccessor<uint32_t>& store_tensor,
    const StoreAccessor& acc_store,
    uint32_t nonce,
    uint32_t trid,
    const Band& band,
    Runs&& runs) {
    const uint32_t store = lanes::l1_address(store_tensor);
    // A holder's place: its shard of the store.
    uint64_t holder_noc[most_holders];
    for (uint32_t slot = 0; slot < band.holders; ++slot) {
        holder_noc[slot] = acc_store.get_shard_noc_addr(band.holder0 + slot);
    }
    lanes::read_trid(trid);
    // The zeros first: they run while the asks are on their way, and nothing reads the band before band_ready.
    Noc noc;
    noc.async_write_zeros(store_tensor, band.sticks * stick_bytes, {.offset_bytes = band_tile * tile_bytes});
    // The asks: every holder's four words, two doublewords, until all are the call's.
    const uint32_t ready = done_word(nonce);
    const uint64_t ready2 = (static_cast<uint64_t>(ready) << 32) | ready;
    static_assert(ask_bytes == 2 * sizeof(uint64_t), "an answer is two doublewords");
    ask_until<most_holders>(
        store,
        holder_noc,
        band.holders,
        Signal::ready,
        0,
        [&]() __attribute__((always_inline)) { return lanes::outstanding(trid); },
        [&](volatile uint64_t* answer) { return answer[0] == ready2 && answer[1] == ready2; });
    noc.write_zeros_l1_barrier();
    // Every twin the band reads holds its sticks: the runs.
    const uint32_t to = store + band_tile * tile_bytes;
    const uint32_t holder0 = band.holder0;
    runs([&](uint32_t holder, uint32_t in, uint32_t at, uint32_t sticks) __attribute__((always_inline)) {
        lanes::read(
            holder_noc[holder - holder0] + twin_tile * tile_bytes + in * stick_bytes,
            to + at * stick_bytes,
            sticks * stick_bytes);
    });
    while (lanes::outstanding(trid) != 0) {
    }
    *lanes::shared_word(store + Signal::band_ready) = ready;
    lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
}

// A chain's transaction ids on a core: a block's reads carry one of them by turns (and a head's asks of its holders
// the first, before any block). No other command of the core carries them while the band is filled: a hart takes one
// of them for other requests only once band_ready is stored, behind which the chain issues none. The runtime leaves
// a kernel the ids up to USER_TXN_ID_MAX.
constexpr uint32_t kChainTrid0 = 6, kChainTrid1 = 7;
static_assert(
    kChainTrid0 != kChainTrid1 && lanes::free_trids(kChainTrid0, 1) && lanes::free_trids(kChainTrid1, 1),
    "a chain's transaction ids: a kernel's own, and none of a stream's (a chain's core may inject one)");
// Where a core has no core before it in its line (a head: it reads the band from the holders), or none after it.
constexpr uint32_t kChainNone = ~0u;

// The band hart's place among its band's blocks, each named by its PLACE in the line's order. Blocks 0 ..
// counted - 1 are whole here and the count says so; block `cur` is the one whose runs are being asked for; the block
// before it, until it is counted, has every run asked for and some on their way, on the other id. No other block has
// a request outstanding.
struct ChainBlocks {
    uint32_t store, nonce;
    uint64_t next;  // the `told` line of the core after this one in its line, or 0
    uint32_t cur = 0, counted = 0;

    // (an id is a constant where a hart asks for its count)
    __attribute__((always_inline)) uint32_t outstanding(uint32_t block) const {
        return block % 2 == 0 ? lanes::outstanding(kChainTrid0) : lanes::outstanding(kChainTrid1);
    }
    __attribute__((always_inline)) void take_id(uint32_t block) const {
        lanes::read_trid(block % 2 == 0 ? kChainTrid0 : kChainTrid1);
    }
    // Tells the core after this one the count: the progress line as it is in L1 when the write takes it, one posted
    // write. That is the count `say` stored last or a later one (a count only grows), never an earlier one: `say`
    // orders its store before the write. The last count of a band has no write behind it to make an earlier one
    // good, and the core after this one would wait for it without end.
    // Runtime direct: no kernel API issues a posted write without the bookkeeping of a transaction id.
    __attribute__((noinline)) void tell() {
        ncrisc_noc_fast_write<noc_mode, false>(
            noc_index,
            write_cmd_buf,
            store + Signal::progress,
            next,
            Signal::line,
            NOC_UNICAST_WRITE_VC,
            false,  // one core
            false,  // not linked
            1,
            true,
            true);  // posted
    }
    __attribute__((always_inline)) void say(uint32_t count) {
        counted = count;
        if (next != 0) {
            lanes::store_to_send(store + Signal::progress, lanes::count_word(nonce, count));
            tell();
        } else {
            *lanes::shared_word(store + Signal::progress) = lanes::count_word(nonce, count);
        }
    }
    // Counts the first block that is not counted yet, once its reads are acknowledged (the block behind it carries
    // the other id).
    __attribute__((always_inline)) void settle() {
        if (counted < cur && outstanding(counted) == 0) {
            say(counted + 1);
        }
    }
    // Makes the block after `cur` the one whose runs are asked for: it takes the id of the block before `cur`, which
    // is counted first.
    __attribute__((always_inline)) void step() {
        while (counted < cur) {
            settle();
        }
        ++cur;
        take_id(cur);
    }
    // Every block of `blocks` whole: the last runs acknowledged, and the count says the band's every block.
    void close(uint32_t blocks) {
        while (counted < cur) {
            settle();
        }
        while (outstanding(cur) != 0) {
        }
        say(blocks);
    }
};

// The stride of a line's order through a band of `band_blocks` blocks (see the head of this file): the least number
// from a fifth of the band on that has no common factor with its blocks, so that the blocks a line takes one after
// the other lie apart; 1 for a band of a few blocks.
constexpr uint32_t chain_stride(uint32_t band_blocks) {
    if (band_blocks < 8) {
        return 1;
    }
    for (uint32_t stride = (band_blocks + 4) / 5;; ++stride) {
        uint32_t a = stride, b = band_blocks;
        while (b != 0) {
            const uint32_t r = a % b;
            a = b;
            b = r;
        }
        if (a == 1) {
            return stride;
        }
    }
}
// The block of a band that a line takes at place `place` of it, from block `start` on.
constexpr uint32_t chain_block_at(uint32_t place, uint32_t band_blocks, uint32_t start) {
    return (start + place * chain_stride(band_blocks)) % band_blocks;
}
static_assert(chain_stride(28) == 9 && chain_stride(18) == 5 && chain_stride(17) == 4, "strides of the plans' bands");

// Fills this core's band as a core of a chain (see the head of this file): from the holders where `source` is
// kChainNone (a head), else from the band of the store's shard `source`, the core before this one in its line,
// block by block behind the count that core tells. The band region's first `bands` bands of `band_blocks` blocks are
// taken one after the other, a band's blocks in the line's order from its block `start` on. For each block the hart
// calls block(b, head, read) with the block's number in the band region, and the plan names the block's reads by
// calling read(holder, in, at, sticks): at a head the runs of the holders' twins that fill the block (as for
// columns::gather; sticks [at, at + sticks) of the band lie in the block); at a core that copies, `sticks` sticks of
// the band before it from its stick `at` on, inside the block (`holder` and `in` are not read), which hold every
// stick of the block that a head's runs fill. The hart stores the count of whole blocks as they become whole
// (Signal::progress), tells it to the store's shard `next` (the core after this one in its line; kChainNone: none)
// and stores band_ready behind the last. Its reads carry the chain's transaction ids, and a head's asks of its
// holders land in the ask slots from 0 on. `band` is one of the plan's, as a gather's; the caller static_asserts
// that the region's `bands * band_blocks` blocks are a count of one byte; any `start` names a block (chain_block_at
// takes it round the band).
template <uint32_t most_holders, uint32_t band_blocks, typename StoreAccessor, typename Block>
inline void chain_band(
    const LocalTensorAccessor<uint32_t>& store_tensor,
    const StoreAccessor& acc_store,
    uint32_t nonce,
    const Band& band,
    uint32_t bands,
    uint32_t source,
    uint32_t next,
    uint32_t start,
    Block&& block) {
    static_assert(band_blocks >= 1, "a band has blocks");
    constexpr uint32_t stride = chain_stride(band_blocks);
    const uint32_t store = lanes::l1_address(store_tensor);
    const bool head = source == kChainNone;
    // Where a run is read from: a holder's twin (a head), or the band of the core before this one.
    uint64_t holder_noc[most_holders];
    uint64_t before = 0;
    if (head) {
        for (uint32_t slot = 0; slot < band.holders; ++slot) {
            holder_noc[slot] = acc_store.get_shard_noc_addr(band.holder0 + slot);
        }
    } else {
        before = acc_store.get_shard_noc_addr(source) + band_tile * tile_bytes;
    }
    // The zeros first, as a gather's: nothing reads the band before the count has its blocks.
    Noc noc;
    noc.async_write_zeros(store_tensor, band.sticks * stick_bytes, {.offset_bytes = band_tile * tile_bytes});
    const uint32_t ready = done_word(nonce);
    ChainBlocks blocks{store, nonce, next == kChainNone ? 0 : acc_store.get_shard_noc_addr(next) + Signal::told};
    blocks.take_id(0);
    if (head) {
        // The holders' words, until all are the call's (as columns::gather asks them).
        const uint64_t ready2 = (static_cast<uint64_t>(ready) << 32) | ready;
        static_assert(ask_bytes == 2 * sizeof(uint64_t), "an answer is two doublewords");
        ask_until<most_holders>(
            store,
            holder_noc,
            band.holders,
            Signal::ready,
            0,
            [&]() __attribute__((always_inline)) { return lanes::outstanding(kChainTrid0); },
            [&](volatile uint64_t* answer) { return answer[0] == ready2 && answer[1] == ready2; });
    }
    noc.write_zeros_l1_barrier();

    const uint32_t to = store + band_tile * tile_bytes;
    const uint32_t holder0 = band.holder0;
    // A core that copies: the blocks the core before it has whole, by the count it last looked at here.
    volatile uint32_t* const told = lanes::shared_word(store + Signal::told);
    uint32_t given = 0;
    auto read = [&](uint32_t holder, uint32_t in, uint32_t at, uint32_t sticks) __attribute__((always_inline)) {
        lanes::read(
            head ? holder_noc[holder - holder0] + twin_tile * tile_bytes + in * stick_bytes : before + at * stick_bytes,
            to + at * stick_bytes,
            sticks * stick_bytes);
    };
    const uint32_t places = bands * band_blocks;
    uint32_t in_band = start;  // the block of its band at the place the hart is at
    for (uint32_t place = 0, band_first = 0, left = band_blocks; place < places; ++place) {
        if (place != 0) {
            blocks.step();
        }
        if (!head) {
            while (given <= place) {
                blocks.settle();
                given = lanes::count_of(nonce, *told);
            }
        }
        block(band_first + in_band, head, read);
        in_band = in_band + stride < band_blocks ? in_band + stride : in_band + stride - band_blocks;
        if (--left == 0) {
            left = band_blocks;
            band_first += band_blocks;
            in_band = start;
        }
    }
    blocks.close(places);
    *lanes::shared_word(store + Signal::band_ready) = ready;
    if (blocks.next != 0) {
        // (the last count is on its way before the kernel may end)
        while (!ncrisc_noc_posted_writes_sent(noc_index)) {
        }
    }
    lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
}

}  // namespace columns

#endif
