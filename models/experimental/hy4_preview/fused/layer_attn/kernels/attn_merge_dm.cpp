// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The data-movement kernel of merge core u (one per user) in program P2 of the attention half
// (fused/layer_attn/program.py; PLAN.md section 5), on layer_common's and this piece's persistent words. The chip
// in mesh row r, column c owns head group r and, of it, heads 2 c and 2 c + 1.
//
//   local     wait (bounded) for A_LOCAL (attention core (u, r) has packed this chip's own partial of the group),
//             pull it into cb_acc (cb_send when there is no column stage but a row stage). This kernel is the only
//             producer of that buffer: the merge kernel never writes its results into it (attn_merge_compute.cpp
//             says why)
//   column    whenever a bit of A_COLMASK appears (the relay of merge core r' saw the column partner of mesh row r'
//             land), pull the partial of user u from that core's landing and deliver it to the merge kernel
//             (attn_merge_compute.cpp): the chain of merges runs in the order of arrival
//   row       the column result (cb_send) goes to this chip's sender core (the row op's staging, slot u) and C_ROW
//             is counted there; then the row partials are pulled as the bits of A_ROWMASK appear
//   sink      one more peer (max = sink / scale, sum = 1, O = 0), a host-written tensor under cb_sink, merged last
//             (HY4A_SINK_ARGS: built by this kernel in cb_sink from 8 runtime arguments, the heads' max values)
//             with the division
//   output    of the normalised result [8 heads, 512] the rows of the 2 heads this chip owns go into the post hub's
//             x buffer ([8 users, 32] tiles per head: row u of each), 32 bytes at a time; then A_CTX is counted there
// Every wait on another core is bounded: a wait that runs out leaves its code in this core's status word, and the
// partials still missing are delivered as the buffer holds them, so the merge kernel and the program end.
//
// Stamps (HY4L_TIMING): 0 start, 1 local partial in, 2 column partials in, 3 row partials in, 15 ctx written.
//
// HY4A_LIVE (program.py AttnLayer(live=True); attn_live.hpp): the L1 address of the pass's live mask. A landing
// then holds the partials of the rows sent only: a sent row's partial is at its place in the payload, and its
// column result goes to its place in the row staging. A row that is not sent runs the same chain with the same
// counts and waits, but takes this chip's own partial of the row (attention core (u, r): the empty partial) in
// place of every partner's and writes nothing into the row staging: its ctx is what it was (the sink alone).
// HY4A_ROW_HALVES (with HY4A_LIVE; program.py link2 >= 2: the row payload is two ops of 4 users, one a sender core,
// into the two halves of a row landing): a sent row's column result and its row partners' lie at the row's place
// in its HALF (attn_live.hpp row_place) instead of its place among all the rows sent.
// HY4A_PLACED (with HY4A_FIXED_ORDER; program.py AttnLayer(placed=True)): cb_in holds a stage's partners' partials all
// at once (the program gives it max(n_col, n_row) partials), a place per partner in the order of taking; a
// partner's partial is read into its place as soon as its bit appears, whatever the order of landing, and the
// places are handed to the merge kernel in the fixed order (attn_order.hpp stage_placed). The merges and their
// order are the ones of HY4A_FIXED_ORDER: a partner that landed behind a later one is not read only then.
// HY4A_ROW_SEQ (with HY4A_FIXED_ORDER; program.py AttnLayer(fixed_land=True)): 7 more runtime arguments behind the
// column partners' sequence, the ROW partners (mesh columns) in the order this chip takes them (padded by repeats).
// HY4A_CTX2 (program.py AttnLayer(ctx2=True)): the 64 writes of the output are shared with the core's other
// data-movement processor (the relay, attn_relay.cpp, which has seen its last arrival long before): this kernel
// leaves the result's address in the core's word A_CTX_GO and writes the rows of the chip's first head, the relay
// writes those of the second and sets A_CTX_DONE. Both words are zero again when this kernel ends (nothing is kept
// between launches); if the relay does not answer within the bound this kernel writes the second head's rows too.
//
// Compile-time args: n_col, n_row, cb_acc_ms, cb_acc_o, cb_send_ms, cb_send_o, cb_sink, cb_final, cb_in.
// Runtime args: user, own column, expected column mask, expected row mask, attention core (u, own group) NoC
// x | y << 16, partial address there, column landing address, row landing address, sender core, row staging
// address, post hub core, ctx address there, then the 8 merge cores (NoC x | y << 16).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#include "attn_common.hpp"
#ifdef HY4A_FIXED_ORDER
#include "attn_order.hpp"
#endif
#ifdef HY4A_LIVE
#include "attn_live.hpp"
#endif

constexpr uint32_t n_col = get_compile_time_arg_val(0);
constexpr uint32_t n_row = get_compile_time_arg_val(1);
constexpr uint32_t cb_acc_ms = get_compile_time_arg_val(2);
constexpr uint32_t cb_acc_o = get_compile_time_arg_val(3);
constexpr uint32_t cb_send_ms = get_compile_time_arg_val(4);
constexpr uint32_t cb_send_o = get_compile_time_arg_val(5);
constexpr uint32_t cb_sink = get_compile_time_arg_val(6);
constexpr uint32_t cb_final = get_compile_time_arg_val(7);
constexpr uint32_t cb_in = get_compile_time_arg_val(8);

namespace {
constexpr uint32_t TINY = 512;  // one [8, 32] BF16 tile
constexpr uint32_t O_TILES = 16;
constexpr uint32_t PART_TILES = 1 + O_TILES;
constexpr uint32_t PART_BYTES = PART_TILES * TINY;  // 8,704
constexpr uint32_t PIECE = 32;                      // one row of a face
constexpr uint32_t MERGE_ARGS = 12;
constexpr uint32_t SINK_ARGS = MERGE_ARGS + 8;  // HY4A_SINK_ARGS: the sink peer's max of the chip's 8 heads (BF16 bits)
// HY4A_FIXED_ORDER: behind those, the 7 column partners (mesh rows) in the order this chip takes them: the order in
// which the column's chips serve this chip (program.py col_arrivals), so that the fixed sequence is the expected
// order of arrival whatever order the chips serve their column ops in
#ifdef HY4A_SINK_ARGS
constexpr uint32_t SEQ_ARGS = SINK_ARGS + 8;
#else
constexpr uint32_t SEQ_ARGS = SINK_ARGS;
#endif

FORCE_INLINE uint64_t core_addr(uint32_t core, uint32_t address) {
    return get_noc_addr(core & 0xFFFF, core >> 16, address);
}

#ifdef HY4A_LIVE
// Where this core's partial of a partner is read from: a sent row's place in the partner's landing; a row that is
// not sent: `own` (this chip's attention core of the row and the chip's group) at `own_address`.
struct From {
    bool sent;
    uint32_t place;        // the row's partial in a landing and in the row staging, in partials
    uint32_t own;          // attention core (user, own group), NoC x | y << 16
    uint32_t own_address;  // its final partial
};
FORCE_INLINE uint64_t partial_addr(const From& from, uint32_t landing_core, uint32_t address) {
    return from.sent ? core_addr(landing_core, address + from.place * PART_BYTES)
                     : core_addr(from.own, from.own_address);
}
#define HY4A_FROM_PARAM const From& from,
#define HY4A_FROM_ARG from,
#define HY4A_FROM_ROW_ARG from_row,
#define HY4A_PARTIAL(core) partial_addr(from, core, address)
#else
#define HY4A_FROM_PARAM
#define HY4A_FROM_ARG
#define HY4A_FROM_ROW_ARG
#define HY4A_PARTIAL(core) core_addr(core, address + user * PART_BYTES)
#endif

// Wait for `pages` pages of the merge kernel's output, bounded.
inline bool wait_pages(uint32_t cb, uint32_t pages) {
    for (uint32_t polls = 0; polls < HY4L_WAIT_LIMIT; ++polls) {
        if (cb_pages_available_at_front(cb, pages)) {
            return true;
        }
    }
    return false;
}

// Deliver EXACTLY `count` partials to the merge kernel, in every outcome: the partial of user `user` from every
// landing core whose bit of this core's word `w` appears (`address` is the landing on those cores), until all bits
// of `mask` have; if the bounded wait runs out, what is missing is delivered as the buffer holds it. The merge
// kernel waits for count * PART_TILES tiles of cb_in in this stage and must get them whatever happens (a compute
// kernel left waiting cannot be recovered without a board reset: fused/README.md, fourth batch).
// seq_arg: the runtime argument index of the stage's fixed sequence of partners (HY4A_FIXED_ORDER; 0: index order).
inline void pull_stage(
    uint32_t w,
    uint32_t mask,
    uint32_t address,
    uint32_t user,
    uint32_t code,
    uint32_t count,
    HY4A_FROM_PARAM
    [[maybe_unused]] uint32_t seq_arg = 0) {
    (void)user;
#ifdef HY4A_FIXED_ORDER
    // HY4A_FIXED_ORDER (PLAN.md section 19.14): the partners in ONE fixed sequence whatever order they land in (the
    // stage waits for the first one of the sequence still missing), by attn_order.hpp's loop, which the host test
    // runs: one sequence of merges on every replay of a traced step. The loop works on positions in the sequence
    // (bit p = the sequence's p-th partner of this stage): index order when no sequence is given. The counts
    // delivered and the status are those of the loop below.
    {
        uint32_t seq[8];
        uint32_t n = 0;
        for (uint32_t i = 0; i < 8 && n < 8; ++i) {
            const uint32_t r = seq_arg != 0 ? (i < 7 ? get_arg_val<uint32_t>(seq_arg + i) & 7u : 8u) : i;
            if (r < 8 && ((mask >> r) & 1u) != 0) {
                bool again = false;
                for (uint32_t k = 0; k < n; ++k) {
                    again = again || seq[k] == r;
                }
                if (!again) {
                    seq[n++] = r;
                }
            }
        }
        const uint32_t positions = (1u << n) - 1u;
        auto sample = [&]() {
            invalidate_l1_cache();
            const uint32_t word = hy4a::word(w)[0];
            uint32_t seen = 0;
            for (uint32_t p = 0; p < n; ++p) {
                seen |= ((word >> seq[p]) & 1u) << p;
            }
            return seen;
        };
#ifdef HY4A_PLACED
        // every place of the stage at once: the buffer is empty here (the merge kernel has taken the stage before)
        // and a stage's partials fit it without a wrap (program.py: its size is max(n_col, n_row) partials and
        // n_col is 0 or not below n_row)
        cb_reserve_back(cb_in, count * PART_TILES);
        const uint32_t places = get_write_ptr(cb_in);
        const uint32_t missing = attn_order::stage_placed(
            positions,
            count,
            HY4L_WAIT_LIMIT,
            sample,
            [&](uint32_t fresh) {
                for (uint32_t p = 0; p < n; ++p) {
                    if ((fresh >> p) & 1u) {
                        noc_async_read(
                            HY4A_PARTIAL(get_arg_val<uint32_t>(MERGE_ARGS + seq[p])),
                            places + p * PART_BYTES,
                            PART_BYTES);
                    }
                }
                noc_async_read_barrier();
            },
            [&](uint32_t k) { cb_push_back(cb_in, k * PART_TILES); });
#else
        const uint32_t missing = attn_order::stage<true>(
            positions,
            count,
            HY4L_WAIT_LIMIT,
            sample,
            [&](uint32_t p) {
                cb_reserve_back(cb_in, PART_TILES);
                noc_async_read(
                    HY4A_PARTIAL(get_arg_val<uint32_t>(MERGE_ARGS + seq[p])), get_write_ptr(cb_in), PART_BYTES);
                noc_async_read_barrier();
                cb_push_back(cb_in, PART_TILES);
            },
            [&]() {
                cb_reserve_back(cb_in, PART_TILES);
                cb_push_back(cb_in, PART_TILES);
            });
#endif
        if (missing != 0 || n != static_cast<uint32_t>(__builtin_popcount(mask))) {
            uint32_t partners = 0;
            for (uint32_t p = 0; p < n; ++p) {
                partners |= ((missing >> p) & 1u) << seq[p];
            }
            hy4a::fail(code, partners);
        } else if (mask != 0) {
            hy4a::take_word(w, mask);
        }
        return;
    }
#endif
    uint32_t remaining = mask;
    uint32_t pushed = 0;
    uint32_t polls = 0;
    while (remaining != 0 && pushed < count) {
        invalidate_l1_cache();
        const uint32_t seen = hy4a::word(w)[0] & remaining;
        if (seen != 0) {
            const uint32_t r = __builtin_ctz(seen);
            cb_reserve_back(cb_in, PART_TILES);
            noc_async_read(HY4A_PARTIAL(get_arg_val<uint32_t>(MERGE_ARGS + r)), get_write_ptr(cb_in), PART_BYTES);
            noc_async_read_barrier();
            cb_push_back(cb_in, PART_TILES);
            remaining &= ~(1u << r);
            ++pushed;
            polls = 0;
        } else if (++polls >= HY4L_WAIT_LIMIT) {
            hy4a::fail(code, remaining);
            break;
        }
    }
    for (; pushed < count; ++pushed) {
        cb_reserve_back(cb_in, PART_TILES);
        cb_push_back(cb_in, PART_TILES);
    }
    if (remaining == 0 && mask != 0) {
        hy4a::take_word(w, mask);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t user = get_arg_val<uint32_t>(0);
    const uint32_t col = get_arg_val<uint32_t>(1);
    const uint32_t col_mask = get_arg_val<uint32_t>(2);
    const uint32_t row_mask = get_arg_val<uint32_t>(3);
    const uint32_t att = get_arg_val<uint32_t>(4);
    const uint32_t partial = get_arg_val<uint32_t>(5);
    const uint32_t col_landing = get_arg_val<uint32_t>(6);
    const uint32_t row_landing = get_arg_val<uint32_t>(7);
    const uint32_t sender = get_arg_val<uint32_t>(8);
    const uint32_t row_staging = get_arg_val<uint32_t>(9);
    const uint32_t post_hub = get_arg_val<uint32_t>(10);
    const uint32_t ctx = get_arg_val<uint32_t>(11);

#ifdef HY4A_LIVE
    invalidate_l1_cache();
    const uint32_t live = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4A_LIVE);
    const From from{hy4v::is_sent(live, user), hy4v::place(live, user), att, partial};
#ifdef HY4A_ROW_HALVES
    [[maybe_unused]] const From from_row{from.sent, hy4v::row_place(live, user), att, partial};
#else
    [[maybe_unused]] const From& from_row = from;
#endif
#endif
    hy4l::stamp(0);
#ifdef HY4A_SINK_ARGS
    {
        // The sink peer, built here from 8 runtime arguments while the attention cores still work: max = the head's
        // sink / scale, sum = 1, O = 0. In an [8, 32] tile's memory the first 128 values are columns 0..15 of the 8
        // rows: row h's columns 0 (max) and 1 (sum) are one 32-bit word, at word 8 h.
        // (O's 16 tiles are zeroed by one NoC zero write, not by 2,048 word stores of this processor: 13 ns a word)
        cb_reserve_back(cb_sink, PART_TILES);
        Noc noc;
        experimental::CB sink(cb_sink);
        noc.async_write_zeros(sink, O_TILES * TINY, {.offset_bytes = TINY});
        volatile tt_l1_ptr uint32_t* peer = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sink));
        for (uint32_t i = 0; i < TINY / 4; ++i) {
            peer[i] = 0;
        }
        for (uint32_t h = 0; h < 8; ++h) {
            peer[8 * h] = (get_arg_val<uint32_t>(SINK_ARGS + h) & 0xFFFFu) | (0x3F80u << 16);
        }
        noc.write_zeros_l1_barrier();
        cb_push_back(cb_sink, PART_TILES);
    }
#endif
    // the chip's own partial of its head group: the first operand of the first merge
    if (hy4a::wait_word(hy4a::A_LOCAL, 1, hy4a::ST_LOCAL)) {
        hy4a::take_word(hy4a::A_LOCAL, 1);
    }
    constexpr bool local_to_send = n_col == 0 && n_row > 0;
    constexpr uint32_t local_ms = local_to_send ? cb_send_ms : cb_acc_ms;
    constexpr uint32_t local_o = local_to_send ? cb_send_o : cb_acc_o;
    cb_reserve_back(local_ms, 1);
    cb_reserve_back(local_o, O_TILES);
    noc_async_read(core_addr(att, partial), get_write_ptr(local_ms), TINY);
    noc_async_read(core_addr(att, partial + TINY), get_write_ptr(local_o), O_TILES * TINY);
    noc_async_read_barrier();
    cb_push_back(local_ms, 1);
    cb_push_back(local_o, O_TILES);
#ifndef HY4A_SINK_ARGS
    cb_reserve_back(cb_sink, PART_TILES);  // (a host-written tensor lies under the buffer)
    cb_push_back(cb_sink, PART_TILES);
#endif
    hy4l::stamp(1);

    if constexpr (n_col > 0) {
#ifdef HY4A_FIXED_ORDER
        pull_stage(hy4a::A_COLMASK, col_mask, col_landing, user, hy4a::ST_COL, n_col, HY4A_FROM_ARG SEQ_ARGS);
#else
        pull_stage(hy4a::A_COLMASK, col_mask, col_landing, user, hy4a::ST_COL, n_col, HY4A_FROM_ARG 0);
#endif
    }
    hy4l::stamp(2);

    if constexpr (n_row > 0) {
        // the column result (or the local partial): to the other chips of the row, and kept as the first operand
        // of the row merges; the merge kernel does not touch it before the first row partial is delivered
        if (!wait_pages(cb_send_ms, 1) || !wait_pages(cb_send_o, O_TILES)) {
            hy4a::fail(hy4a::ST_ROW, 0xFFFF);
        }
#ifdef HY4A_LIVE
        if (from_row.sent) {
            const uint32_t slot = row_staging + from_row.place * PART_BYTES;
            noc_async_write(get_read_ptr(cb_send_ms), core_addr(sender, slot), TINY);
            noc_async_write(get_read_ptr(cb_send_o), core_addr(sender, slot + TINY), O_TILES * TINY);
            noc_async_write_barrier();
        }
#else
        const uint32_t slot = row_staging + user * PART_BYTES;
        noc_async_write(get_read_ptr(cb_send_ms), core_addr(sender, slot), TINY);
        noc_async_write(get_read_ptr(cb_send_o), core_addr(sender, slot + TINY), O_TILES * TINY);
        noc_async_write_barrier();
#endif
        noc_semaphore_inc(core_addr(sender, hy4a::word_addr(hy4a::C_ROW)), 1);
        noc_async_atomic_barrier();
#ifdef HY4A_ROW_SEQ
        pull_stage(hy4a::A_ROWMASK, row_mask, row_landing, user, hy4a::ST_ROW, n_row, HY4A_FROM_ROW_ARG SEQ_ARGS + 7);
#else
        pull_stage(hy4a::A_ROWMASK, row_mask, row_landing, user, hy4a::ST_ROW, n_row, HY4A_FROM_ROW_ARG 0);
#endif
    }
    hy4l::stamp(3);

    // the normalised result of the head group: rows = heads; this chip owns heads 2 col and 2 col + 1 of it
    const bool merged = wait_pages(cb_final, O_TILES);
    if (!merged) {
        hy4a::fail(hy4a::ST_CTX, 0xFFFF);
    }
    const uint32_t result = get_read_ptr(cb_final);
    auto write_head = [&](uint32_t j) {
        const uint32_t head_row = 2 * col + j;
        for (uint32_t tf = 0; tf < 2 * O_TILES; ++tf) {
            noc_async_write(
                result + tf * (TINY / 2) + head_row * PIECE,
                core_addr(post_hub, ctx + j * O_TILES * TINY + tf * (TINY / 2) + user * PIECE),
                PIECE);
        }
    };
#ifdef HY4A_CTX2
    if (merged) {
        volatile tt_l1_ptr uint32_t* go = hy4a::word(hy4a::A_CTX_GO);
        volatile tt_l1_ptr uint32_t* done = hy4a::word(hy4a::A_CTX_DONE);
        done[0] = 0;
        go[0] = result;  // (an L1 address: never 0)
        write_head(0);
        noc_async_write_barrier();
        bool answered = false;
        for (uint32_t polls = 0; polls < HY4L_WAIT_LIMIT && !answered; ++polls) {
            invalidate_l1_cache();
            answered = done[0] != 0;
        }
        go[0] = 0;
        if (!answered) {
            hy4a::fail(hy4a::ST_CTX, 0xFFFE);
            write_head(1);
            noc_async_write_barrier();
        }
        done[0] = 0;
    }
#else
    for (uint32_t j = 0; merged && j < 2; ++j) {
        write_head(j);
    }
    noc_async_write_barrier();
#endif
    if (merged) {
        cb_pop_front(cb_final, O_TILES);
    }
    noc_semaphore_inc(core_addr(post_hub, hy4a::word_addr(hy4a::A_CTX)), 1);
    noc_async_atomic_barrier();
    hy4l::stamp(4);
}
