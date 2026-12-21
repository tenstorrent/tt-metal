// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES: an injector's reader. One hart of the core that injects stream `stream` reads
// the stream's parts out of the DRAM into the core's own store (conv2d_lanes.hpp), in the slots' order: group after
// group, a group's bias tiles and then its tiles of each K tile. The pages of a bank lie back to back, so a slot's
// tiles of one bank are one run of it and one read (lanes::run_bank, lanes::bias_bank_tile, lanes::part_bank_tile);
// a slot of both banks' tiles is a read of each. (Back to back: page b of the weight or of the bias is bank b's first
// and the bank's next pages of it follow a tile apart. The host launches the kernel only on tensors that lie so: the
// factories' lanes_check_bank_runs.)
//
// The reads of at most `read_window` slots are in flight, a bank's on a transaction id of its own: a bank answers its
// reads in the order they were asked, so the count of a bank's acknowledged reads says which of its runs are whole
// here. The hart stores a slot's mark, in the slots' order, when its reads are acknowledged (and the end slot's
// after the last): the core's sender harts (conv2d_lanes_send.cpp) send a slot once it carries its mark, and the
// mark means here what it means in every other store. With more than one read in flight a bank has the next request
// before it has streamed the last one out; with one in flight it is asked only after the data has landed here.
// A lane (one of two streams) is one bank's: its reader has the shorter loop of one bank and one id.
//
// A column's reader (LANES_BANK_ROW_TILES, conv2d_lanes.hpp) reads its slice of the banks' tiles: every run lies
// `bank_tile` tiles further on in its bank's tiles of the bias and of a K tile.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_lanes.hpp"

namespace {

// A place in the stream: slot `slot` is place `r` of the stream's group `u` (its bias tiles, then its K tiles').
struct Place {
    uint32_t slot, u, r;
    void step() {
        ++slot;
        if (++r == lanes::group_slots) {
            r = 0;
            ++u;
        }
    }
};

}  // namespace

void kernel_main() {
    constexpr uint32_t window = get_arg(args::read_window);
    static_assert(window >= 1, "at least one slot's reads in flight");
    // This hart's reads, by bank (the ids are a core's: conv2d_lanes.hpp names a stream's). An id is a constant
    // wherever the hart asks for its count: the count of an id it must compute costs it far more.
    constexpr uint32_t kReadTrid0 = lanes::kReadTrid0, kReadTrid1 = lanes::kReadTrid1;
    constexpr uint32_t total = lanes::end_slot;  // the slots with tiles

    // The first read first: the first run of the first group's bias tiles, with nothing ahead of the read but what
    // it needs. What the later reads need is set up while the bank brings the first one.
    const uint32_t stream = get_arg(args::stream);
    const LocalTensorAccessor<uint32_t> store_tensor(tensor::store);
    const uint32_t store = lanes::l1_address(store_tensor);
    static_assert(lanes::bias_bank_tile(0) == 0, "the first group's bias tiles are a bank's first");
#ifdef LANES_BANK_ROW_TILES
    // A column: its tiles of a bank's row, from the row's start.
    const uint64_t column = static_cast<uint64_t>(get_arg(args::bank_tile)) * lanes::tile_bytes;
#else
    constexpr uint64_t column = 0;
#endif

    if constexpr (lanes::streams == lanes::num_banks) {
        // A lane: every slot is one run of the stream's own bank, all on one transaction id.
        lanes::read_trid(kReadTrid0);
        // Page b is bank b's first of a tensor; the bank's next pages follow it a tile apart.
        const uint64_t bias_src = TensorAccessor(tensor::bias).get_noc_addr(stream) + column;
        lanes::read(bias_src, store + lanes::data_at(stream, lanes::bias_slot(0)), lanes::data_bytes);
        const auto acc_weight = TensorAccessor(tensor::weight);
        const uint64_t weight_src = acc_weight.get_noc_addr(stream) + column;

        if constexpr (lanes::bias_rows) {
            // With the bias rows (conv2d_lanes.hpp). Slot 0 is the first group's bias tiles; slot s >= 1 is K tile
            // (s - 1) % k_tiles of group (s - 1) / k_tiles; and the slot of a group's last K tile carries the rows of
            // the next group's bias tiles too: two short reads a tile into the slot's room tile.
            //
            // A group's rows are asked for in two halves, each right behind a run of tiles, so that the bank has the
            // run to bring while the half is asked for: the first half behind the run of the group's last K tile but
            // one, the second behind that of its last K tile.
            //
            // The bank answers its reads in the order they were asked, so a slot is whole when the reads up to and
            // with its own last one are acknowledged: `need` is that count for the next slot to mark (a group's last
            // slot: the first half of the rows, its run, the second half).
            constexpr uint32_t K = lanes::k_tiles, G = lanes::stream_groups;
            constexpr uint32_t kRowReads = lanes::part_tiles * lanes::bias_tile_rows;
            constexpr uint32_t kHalf = kRowReads / 2;
            static_assert(
                K >= 2 && kRowReads == 2 * kHalf, "a half of the rows behind each of a group's last two runs");
            uint32_t asked = 2, marked = 0;   // the slots asked for, and those that carry their mark
            uint32_t reads = 2, need = 1;     // the reads asked for, and those up to and with the next slot to mark
            uint32_t ask_u = 0, ask_k = 1;    // slot `asked` is K tile ask_k of group ask_u
            uint32_t need_u = 0, need_k = 0;  // and the slot behind the next one to mark
            // Rows [first, first + kHalf) of the bias tiles of group u, into the room tile of `slot`: of each tile the
            // first row of its two top faces. The first read sets the read buffer for the others.
            auto ask_rows = [&](uint32_t u, uint32_t slot, uint32_t first) __attribute__((always_inline)) {
                const uint64_t tiles = bias_src + lanes::bias_bank_tile(u) * lanes::tile_bytes;
                const uint32_t rows = store + lanes::rows_at(stream, slot);
                auto src_of = [&](uint32_t row) __attribute__((always_inline)) {
                    return tiles + (row / lanes::bias_tile_rows) * lanes::tile_bytes +
                           (row % lanes::bias_tile_rows) * lanes::face_bytes;
                };
                auto dst_of = [&](uint32_t row)
                                  __attribute__((always_inline)) { return rows + row * lanes::face_row_bytes; };
                lanes::read(src_of(first), dst_of(first), lanes::face_row_bytes);
                lanes::read_more(
                    kHalf - 1,
                    lanes::face_row_bytes,
                    [&](uint32_t i) __attribute__((always_inline)) { return src_of(first + i); },
                    [&](uint32_t i) __attribute__((always_inline)) { return dst_of(first + i); });
                reads += kHalf;
            };
            // The bank's second read straight away: it must reach the bank while that still brings the first.
            lanes::read(
                weight_src + lanes::part_bank_tile(0, 0) * lanes::tile_bytes,
                store + lanes::data_at(stream, lanes::part_slot(0, 0)),
                lanes::data_bytes);
            if constexpr (K == 2 && G > 1) {
                ask_rows(1, lanes::part_slot(0, K - 1), 0);
            }
            const uint32_t nonce = get_arg(args::nonce);
            while (marked < total) {
                if (asked < total && asked - marked < window) {
                    lanes::read(
                        weight_src + lanes::part_bank_tile(ask_u, ask_k) * lanes::tile_bytes,
                        store + lanes::data_at(stream, asked),
                        lanes::data_bytes);
                    ++reads;
                    if (ask_u + 1 < G && ask_k + 2 >= K) {
                        // behind the run of the group's last K tile but one, or of its last
                        const bool last = ask_k + 1 == K;
                        ask_rows(ask_u + 1, last ? asked : asked + 1, last ? kHalf : 0);
                    }
                    ++asked;
                    if (++ask_k == K) {
                        ask_k = 0;
                        ++ask_u;
                    }
                }
                for (const uint32_t acked = reads - lanes::outstanding(kReadTrid0); marked < asked && acked >= need;) {
                    *lanes::shared_word(store + lanes::mark_at(stream, marked)) = lanes::mark_word(nonce, marked);
                    if (++marked < total) {
                        // the reads up to the last one of the slot now next: its run, and around the run of a group's
                        // last slot the rows it carries
                        need += need_k + 1 == K && need_u + 1 < G ? 1 + kRowReads : 1;
                        if (++need_k == K) {
                            need_k = 0;
                            ++need_u;
                        }
                    }
                }
            }
            *lanes::shared_word(store + lanes::mark_at(stream, lanes::end_slot)) =
                lanes::mark_word(nonce, lanes::end_slot);
            lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
            return;
        }
        const uint32_t nonce = get_arg(args::nonce);

        uint32_t issued = 1, done = 0;
        Place ask{1, 0, 1};  // the next slot to ask for
        while (done < total) {
            while (issued < total && issued - done < window) {
                const uint64_t src = ask.r == 0
                                         ? bias_src + lanes::bias_bank_tile(ask.u) * lanes::tile_bytes
                                         : weight_src + lanes::part_bank_tile(ask.u, ask.r - 1) * lanes::tile_bytes;
                lanes::read(src, store + lanes::data_at(stream, issued), lanes::data_bytes);
                ++issued;
                ask.step();
            }
            for (const uint32_t acked = issued - lanes::outstanding(kReadTrid0); done < acked; ++done) {
                *lanes::shared_word(store + lanes::mark_at(stream, done)) = lanes::mark_word(nonce, done);
            }
        }
        *lanes::shared_word(store + lanes::mark_at(stream, lanes::end_slot)) = lanes::mark_word(nonce, lanes::end_slot);
        lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
        return;
    }

    // One stream of both banks' parts.
    auto set_trid = [](uint32_t b) { lanes::read_trid(b == 0 ? kReadTrid0 : kReadTrid1); };
    auto outstanding_of = [](uint32_t b) {
        return b == 0 ? lanes::outstanding(kReadTrid0) : lanes::outstanding(kReadTrid1);
    };
    Place ask{0, 0, 0};                         // the slot of the next read to ask for,
    uint32_t ask_run = 0;                       // and its run of that slot
    Place got{0, 0, 0};                         // the next slot to become whole
    uint32_t asked[lanes::num_banks] = {0, 0};  // a bank's reads asked for
    uint32_t whole[lanes::num_banks] = {0, 0};  // a bank's reads of slots marked whole
    // Counts the read just asked for, of bank b.
    auto count = [&](uint32_t b) {
        ++asked[b];
        if (++ask_run == lanes::part_banks) {
            ask_run = 0;
            ask.step();
        }
    };
    const uint32_t first_bank = lanes::run_bank(stream, 0, 0), other_bank = first_bank ^ 1;
    uint32_t bank = first_bank;  // the bank whose id the read buffer carries
    set_trid(bank);
    // Page b is bank b's first of a tensor; the bank's next pages follow it a tile apart.
    const auto acc_bias = TensorAccessor(tensor::bias);
    uint64_t bias_src[lanes::num_banks], weight_src[lanes::num_banks];
    bias_src[bank] = acc_bias.get_noc_addr(bank) + column;
    lanes::read(bias_src[bank], store + lanes::data_at(stream, lanes::bias_slot(0)), lanes::run_bytes);
    count(bank);
    // The second read of a bank is asked for while the bank brings the first: between a bank's first read and its
    // second stands only what the second needs, the address of the bank's first page of the weights, and the second
    // read is asked for here, ahead of the loop. The other bank's pages are found when its first read is asked for:
    // with parts of both banks' tiles that is now.
    bool other_known = false;
    if constexpr (lanes::part_banks == lanes::num_banks) {
        // The first slot is whole only with its run of the other bank: that read next (a column's tiles of that
        // bank lie as far into the bank's row as its tiles of the first one).
        bias_src[other_bank] = acc_bias.get_noc_addr(other_bank) + column;
        bank = other_bank;
        set_trid(bank);
        lanes::read(
            bias_src[bank], store + lanes::data_at(stream, lanes::bias_slot(0)) + lanes::run_bytes, lanes::run_bytes);
        count(bank);
        other_known = true;
    }
    const auto acc_weight = TensorAccessor(tensor::weight);
    weight_src[first_bank] = acc_weight.get_noc_addr(first_bank) + column;
    if constexpr (lanes::part_banks == lanes::num_banks) {
        weight_src[other_bank] = acc_weight.get_noc_addr(other_bank) + column;
    }
    static_assert(lanes::k_tiles >= 1 && lanes::part_slot(0, 0) == 1, "the first group's first K tile is slot 1");

    if constexpr (lanes::part_banks == lanes::num_banks) {
        // A part of both banks' tiles: every slot is a run of each bank, bank 0's first, so between two slots a bank
        // has as many reads asked for as the other, and the slots that are whole are the reads that BOTH banks have
        // acknowledged. A slot's round is then its two reads, one count a bank and a mark, with nothing kept in
        // memory between them.
        //
        // The slots behind the first are asked for one after the other, ahead of the first look at the counts, so
        // that each bank has its next reads asked for while it brings its first: nothing else stands between them.
        static_assert(
            lanes::part_banks != lanes::num_banks || (lanes::run_bank(0, 0, 0) == 0 && lanes::run_bank(0, 0, 1) == 1),
            "run r of a part of both banks' tiles is bank r's");
        constexpr uint32_t kHeadSlots = 4;  // the slots asked for ahead of the first look
        uint32_t dst = store + lanes::data_at(stream, ask.slot);
        // Asks for the next slot: its runs lie as far into each bank's pages, of the bias or of the weights.
        auto ask_slot = [&]() __attribute__((always_inline)) {
            const uint64_t* const src = ask.r == 0 ? bias_src : weight_src;
            const uint32_t at = (ask.r == 0 ? lanes::bias_bank_tile(ask.u) : lanes::part_bank_tile(ask.u, ask.r - 1)) *
                                lanes::tile_bytes;
            set_trid(0);
            lanes::read(src[0] + at, dst, lanes::run_bytes);
            set_trid(1);
            lanes::read(src[1] + at, dst + lanes::run_bytes, lanes::run_bytes);
            dst += lanes::slot_bytes;
            ask.step();
        };
        uint32_t marked = 0;  // the slots that carry their mark
        uint32_t mark_at = store + lanes::mark_at(stream, 0);
        while (marked < total) {
            while (ask.slot < total && ask.slot - marked < window) {
                ask_slot();
                if (ask.slot >= kHeadSlots) {
                    break;  // from here on a look at the counts after every slot asked for
                }
            }
            const uint32_t left0 = outstanding_of(0), left1 = outstanding_of(1);
            for (const uint32_t whole_slots = ask.slot - (left0 > left1 ? left0 : left1); marked < whole_slots;
                 ++marked) {
                *lanes::shared_word(mark_at) = lanes::mark_word(get_arg(args::nonce), marked);
                mark_at += lanes::slot_bytes;
            }
        }
        *lanes::shared_word(mark_at) = lanes::mark_word(get_arg(args::nonce), lanes::end_slot);
        lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
        return;
    }

    // One stream of parts of one bank's tiles: its groups take the banks in turn (what follows counts a bank's reads
    // by the bank, whatever the runs of a part). The second read of the first group's bank, straight away: the run
    // of the group's first K tile (slot 1).
    for (uint32_t r = 0; r < lanes::part_banks; ++r) {
        const uint32_t b = lanes::run_bank(stream, 0, r);
        if (b != bank) {
            bank = b;
            set_trid(b);
        }
        lanes::read(
            weight_src[b] + lanes::part_bank_tile(0, 0) * lanes::tile_bytes,
            store + lanes::data_at(stream, lanes::part_slot(0, 0)) + r * lanes::run_bytes,
            lanes::run_bytes);
        count(b);
    }
    const uint32_t nonce = get_arg(args::nonce);

    // A slot's reads and then a look at the acknowledgements, in turn: the window fills over several rounds, and a
    // slot that has become whole meanwhile gets its mark at once (the stream's first slots become whole while the
    // window fills).
    while (got.slot < total) {
        if (ask.slot < total && ask.slot - got.slot < window) {
            do {
                const uint32_t b = lanes::run_bank(stream, ask.u, ask_run);
                if (b != bank) {
                    bank = b;
                    set_trid(b);
                    if (!other_known) {
                        bias_src[other_bank] = acc_bias.get_noc_addr(other_bank) + column;
                        weight_src[other_bank] = acc_weight.get_noc_addr(other_bank) + column;
                        other_known = true;
                    }
                }
                const uint64_t src =
                    ask.r == 0 ? bias_src[b] + lanes::bias_bank_tile(ask.u) * lanes::tile_bytes
                               : weight_src[b] + lanes::part_bank_tile(ask.u, ask.r - 1) * lanes::tile_bytes;
                lanes::read(
                    src, store + lanes::data_at(stream, ask.slot) + ask_run * lanes::run_bytes, lanes::run_bytes);
                count(b);
            } while (ask_run != 0);
        }
        // A bank's reads acknowledged so far; the slots become whole in the stream's order, each when every run of
        // it is acknowledged.
        uint32_t acked[lanes::num_banks];
        for (uint32_t b = 0; b < lanes::num_banks; ++b) {
            acked[b] = asked[b] == whole[b] ? asked[b] : asked[b] - outstanding_of(b);
        }
        while (got.slot < ask.slot) {
            bool landed = true;
            for (uint32_t r = 0; r < lanes::part_banks; ++r) {
                const uint32_t b = lanes::run_bank(stream, got.u, r);
                landed = landed && whole[b] != acked[b];
            }
            if (!landed) {
                break;
            }
            *lanes::shared_word(store + lanes::mark_at(stream, got.slot)) = lanes::mark_word(nonce, got.slot);
            for (uint32_t r = 0; r < lanes::part_banks; ++r) {
                ++whole[lanes::run_bank(stream, got.u, r)];
            }
            got.step();
        }
    }
    *lanes::shared_word(store + lanes::mark_at(stream, lanes::end_slot)) = lanes::mark_word(nonce, lanes::end_slot);
    lanes::read_trid(0);  // the hart goes back with id 0 in its read buffer
}
