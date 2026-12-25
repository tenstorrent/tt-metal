// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_dispatch_2d_port_reader: feeds a dispatch port's sender the rows to forward one hop over its link
// Runs on: dispatch port cores (one per direction with a neighbour and per link), RISCV_1 (NCRISC), NoC 0
// Responsibilities:
//  - reads the route plan and gathers packed rows from worker L1 on NoC 0
//  - merges own rows (trees starting in its direction) with the input rings (continue, turn +, turn -) and END markers
//  - pushes rows to CB_ROWS and 16-byte entries to CB_META `group` at a time for sparse_dispatch_2d_port_writer
//  - waits on the ring counters (bumped over the fabric by the neighbours' senders), resets them at the end
//
// The 16-byte metadata page of each row has word 0 as the manifest entry and word 1 the mask.
//
// A port first injects its local rows. Its three non-wrapping input rings have space for the entire call.
// For an axis with maximum arm H, the H-1 straight markers close the first-leg continuations in hop order.
// Then one turn marker closes all first legs. After the other axis has closed its turns, another H-1
// straight markers drain second-leg continuations. Payloads may run ahead of markers. A row turns at most
// once, so a second-leg continuation never opens a new turn. The last local END asks the writer to fence
// the link. This also covers edges with no outgoing manifest stream and lines with no incoming straight ring.
//
// The sender issues each fused manifest write + increment after the corresponding payloads on the same link.
// The reader can fetch a row when its entry arrives and gives back exactly the increments it consumed.
//
// Compile-time args: named (sparse_dispatch_2d_names.hpp): manifest_cb (this port core's input rings, at the same
// address on every port core of every chip: the program's first CB), rows_cb, meta_cb, plan_cb, row_bytes, group,
// buffered_groups, plan_bytes and the mesh constants; then the TensorAccessorArgs of plan after the span tables.
// Runtime args (sparse_dispatch_2d_layout.hpp reader_arg): plan, words (the port's semaphore words), ring_offs,
// ring_mask, my_r, my_c, dir, link: the core's block in the DRAM args table (common/args_table.hpp).

#include "sparse_dispatch_2d_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"

namespace sparse_dispatch {

struct ReaderArgs {
    uint32_t plan_addr;
    uint32_t man_addr;  // this port core's manifest rings (the same address on every port core of every chip)
    uint32_t ring_offs;
    uint32_t cnt_addr[lay::kStreamCount];
    // Input bits 0..2 identify the straight, positive turn and negative turn streams.
    uint32_t ring_mask;
    uint32_t my_r;
    uint32_t my_c;
    uint32_t dir;  // 0 X+, 1 X-, 2 Y+, 3 Y-
    uint32_t link;
};

FORCE_INLINE ReaderArgs reader_args(uint32_t man_addr) {
    namespace reader_arg = lay::reader_arg;
    ReaderArgs r{};
    r.plan_addr = moe_block_args::arg(reader_arg::kPlan);
    const uint32_t words = moe_block_args::arg(reader_arg::kWords);
    r.man_addr = man_addr;
    r.ring_offs = moe_block_args::arg(reader_arg::kRingOffsets);
    for (uint32_t k = 0; k < lay::kStreamCount; ++k) {
        r.cnt_addr[k] = words + k * SEM_STRIDE;
    }
    r.ring_mask = moe_block_args::arg(reader_arg::kRingMask);
    r.my_r = moe_block_args::arg(reader_arg::kMyRow);
    r.my_c = moe_block_args::arg(reader_arg::kMyCol);
    r.dir = moe_block_args::arg(reader_arg::kDir);
    r.link = moe_block_args::arg(reader_arg::kLink);
    return r;
}

// ring k's counter, as the neighbour's sender left it: a plain L1 read of a persistent word, so the caller invalidates
// the L1 cache first (once a pass: it polls the three counters without blocking, which no semaphore wait can do)
FORCE_INLINE uint32_t entries_arrived(volatile tt_l1_ptr uint32_t* cnt) { return *cnt; }

// whether every input in `mask` (bit k: ring k) has delivered END(phase) or later
FORCE_INLINE bool inputs_reached(const int32_t (&end_in)[lay::kStreamCount], int32_t phase, uint32_t mask) {
    for (uint32_t k = 0; k < lay::kStreamCount; ++k) {
        if (((mask >> k) & 1) && end_in[k] < phase) {
            return false;
        }
    }
    return true;
}

// The hops this port gives the own rows of the chip: read-only, from the route plan.
struct OwnRows {
    const uint32_t* words;  // the route plan
    uint32_t my_r, my_c;
    bool axis_x, plus;
    uint32_t link;

    // hops this port gives own row t (0: not this port's); sets the destination mask `m` (own chip removed) and the
    // dimension order
    FORCE_INLINE uint32_t hops(uint32_t t, uint32_t& m, uint32_t& order) const {
        const uint32_t f = route_flags(words, t);
        if (lay::kFlagLink.get(f) != link) {
            return 0;
        }
        m = route_mask(words, t) & ~(1u << (my_r * C + my_c));
        if (m == 0) {
            return 0;
        }
        order = lay::kFlagOrder.get(f);  // 0: X first
        const bool first_x = order == 0;
        // my axis is the first leg, or the turn at the origin into my axis
        const uint32_t span =
            axis_x == first_x ? first_leg_span(axis_x, my_r, my_c, m, t) : turn_span(axis_x, my_r, my_c, m, t);
        return plus ? lay::kSpanForward.get(span) : lay::kSpanBackward.get(span);
    }
};

// The rows and metadata pages being filled for the sender: `group` of each, pushed to the sender together. A group's
// pages are reserved when its first row is put and pushed (after the row reads land) when it is full or flushed.
// put / put_end / flush are the only places that reserve, push or read from xbuf.
template <uint32_t cb_rows, uint32_t cb_meta, uint32_t group>
struct RowBatch {
    uint32_t base = 0;
    uint32_t row_offset = 0;
    uint32_t filled = 0;  // pages of the open group already written
    uint32_t rows_w = 0;  // the open group's first row page / metadata page (L1)
    uint32_t meta_w = 0;

    // As in the tail's port staging reader, start reading the next group before
    // publishing the previous one. Both CBs advance in the same order as the
    // transaction IDs. The writer must never see metadata before its row lands.
    static constexpr uint32_t slots = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kBufferedGroups);
    static constexpr bool overlap = slots == 4;
    static_assert(!overlap || passes == 1);
    uint32_t first_rows = get_write_ptr(cb_rows), first_meta = get_write_ptr(cb_meta);
    uint32_t next = 0, pending = 0;

    FORCE_INLINE void push() {
        cb_push_back(cb_rows, group);
        cb_push_back(cb_meta, group);
    }

    FORCE_INLINE void publish() {
        if (pending) {
            noc_async_read_barrier_with_trid(pending);
            push();
            pending = 0;
        }
    }

    FORCE_INLINE void finish_group() {
        for (uint32_t i = filled; i < group; ++i) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_w)[i * META_WORDS] = SKIP;
        }
        if constexpr (overlap) {
            publish();
            pending = 1 + next % 2;
            ++next;
        } else {
            noc_async_read_barrier();
            push();
        }
        filled = 0;
    }

    // Drain partial rows and END markers before polling another port or exiting.
    FORCE_INLINE void flush() {
        if (filled) {
            finish_group();
        }
        if constexpr (overlap) {
            publish();
        }
    }

    FORCE_INLINE void open_group() {
        if (filled == 0) {
            const uint32_t reserved = overlap && pending ? 2 * group : group;
            cb_reserve_back(cb_rows, reserved);
            cb_reserve_back(cb_meta, reserved);
            if constexpr (overlap) {
                rows_w = first_rows + (next % slots) * group * packed_bytes;
                meta_w = first_meta + (next % slots) * group * lay::kEntryBytes;
            } else {
                rows_w = get_write_ptr(cb_rows);
                meta_w = get_write_ptr(cb_meta);
            }
        }
    }
    // Local and forwarded tokens both come from the workers' packed L1 pages.
    FORCE_INLINE void put(uint32_t slot, uint32_t w0, uint32_t w1, bool local) {
        open_group();
        if constexpr (overlap) {
            noc_async_read_set_trid(1 + next % 2);
        }
        for (uint32_t p = 0; p < pieces; ++p) {
            noc_async_read(
                packet_address(base, slot, local, p, row_offset), rows_w + filled * packed_bytes + p * wire, wire);
        }
        volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_w) + filled * META_WORDS;
        mp[0] = w0;
        mp[1] = w1;
        if (++filled == group) {
            finish_group();
        }
    }
    // an END(phase) entry (no row; its row page is not written)
    FORCE_INLINE void put_end(uint32_t phase) {
        open_group();
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_w)[filled * META_WORDS] = lay::end_word0(phase);
        if (++filled == group) {
            finish_group();
        }
    }
};

void read(const ReaderArgs& args) {
    constexpr uint32_t cb_rows = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRowsCb);
    constexpr uint32_t cb_meta = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMetaCb);
    constexpr uint32_t cb_plan = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kPlanCb);
    constexpr uint32_t group = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kGroup);
    constexpr uint32_t PLAN_BYTES = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kPlanBytes);
    constexpr auto plan_args = TensorAccessorArgs<accessor_offset>();

    const uint32_t ring_offs = args.ring_offs, ring_mask = args.ring_mask;
    const uint32_t my_r = args.my_r, my_c = args.my_c, dir = args.dir, link = args.link;
    const uint32_t me = my_r * C + my_c;
    const bool axis_x = dir < 2;
    const bool plus = (dir & 1) == 0;
    const auto plan = TensorAccessor(plan_args, args.plan_addr, PLAN_BYTES);

    cb_reserve_back(cb_plan, 1);
    const uint32_t plan_l1 = get_write_ptr(cb_plan);
    noc_async_read(plan.get_noc_addr(0), plan_l1, PLAN_BYTES);
    noc_async_read_barrier();
    const uint32_t* words = reinterpret_cast<const uint32_t*>(plan_l1);

    volatile tt_l1_ptr uint32_t* cnt[lay::kStreamCount];
    volatile tt_l1_ptr uint32_t* ring[lay::kStreamCount];
    for (uint32_t k = 0; k < lay::kStreamCount; ++k) {
        cnt[k] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.cnt_addr[k]);
        ring[k] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            args.man_addr + lay::ring_offset(ring_offs, k) * lay::kEntryBytes);
    }
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t row_offset = pass * pass_rows;
        uint32_t ring_consumed[lay::kStreamCount]{};
        int32_t end_in[lay::kStreamCount] = {-1, -1, -1};
        int32_t end_out = 0;

        const OwnRows own{words, my_r, my_c, axis_x, plus, link};
        RowBatch<cb_rows, cb_meta, group> batch{.base = args.man_addr, .row_offset = row_offset};

        const uint32_t hops = axis_x ? x_hops : y_hops;
        const int32_t turn = lay::turn_phase(hops);
        const int32_t peer_turn = static_cast<int32_t>(axis_x ? y_hops : x_hops) - 1;
        const int32_t last = lay::final_phase(hops);
        // Issue the local rows before draining relays. The input rings can hold their entire streams.
        for (uint32_t own_t = 0; own_t < pass_rows && row_offset + own_t < S; ++own_t) {
            uint32_t m = 0, order = 0;
            // All ports wait once per wave, including ports with no sends in it.
            if (own_t % relay::kWorkers == 0) {
                if constexpr (decltype(batch)::overlap) {
                    noc_async_read_set_trid(3);  // Independent of both payloads.
                }
                do {
                    noc_async_read(
                        wave_counter(own_t / relay::kWorkers), get_semaphore(wave_read_sem), sizeof(uint32_t));
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                } while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(wave_read_sem)) <
                         (pass + 1) * relay::kWorkers);
            }
            const uint32_t h = own.hops(row_offset + own_t, m, order);
            if (h) {
                const uint32_t slot = me * S + row_offset + own_t;
                batch.put(slot, lay::entry_word0(slot, h, order), m, true);
            }
        }
        batch.put_end(0);
        while (true) {
            bool did = false;
            invalidate_l1_cache();
            for (uint32_t i = 0; i < lay::kStreamCount; ++i) {
                const bool take_turns = end_out == turn;
                const uint32_t k = take_turns ? (i == lay::kStreamCount - 1 ? lay::kStraight : i + 1) : i;
                if (take_turns && i == lay::kStreamCount - 1 && did) {
                    break;
                }
                if (((ring_mask >> k) & 1) && ring_consumed[k] < entries_arrived(cnt[k])) {
                    volatile tt_l1_ptr uint32_t* entry = &ring[k][lay::kEntryWords * ring_consumed[k]];
                    const uint32_t word0 = entry[0], word1 = entry[1];
                    ++ring_consumed[k];
                    if (word0 & END) {
                        end_in[k] = static_cast<int32_t>(lay::kPhase.get(word0));
                    } else {
                        batch.put(lay::kSlot.get(word0), word0, word1, false);
                    }
                    did = true;
                    if (k == lay::kStraight && end_out < turn && end_in[lay::kStraight] < end_out) {
                        break;
                    }
                }
            }
            // Missing inputs on line edges are already closed. An END is ordered after all
            // previously consumed rows in the same CB, even when it fills a partial group.
            const bool ready = end_out == turn
                                   ? inputs_reached(end_in, peer_turn, ring_mask & lay::kTurnMask)
                                   : !(ring_mask & (1u << lay::kStraight)) || end_in[lay::kStraight] >= end_out;
            if (ready) {
                batch.put_end(++end_out);
                if (end_out == last) {
                    break;
                }
                did = true;
            }
            if (!did) {
                batch.flush();
            }
        }
        batch.flush();
        for (uint32_t k = 0; k < lay::kStreamCount; ++k) {
            if (ring_consumed[k]) {
                noc_semaphore_inc(get_noc_addr(args.cnt_addr[k]), 0u - ring_consumed[k]);
            }
        }
        noc_async_atomic_barrier();
        // The final group has finished reading its sources, and this port's incoming rings are empty.
        if (pass + 1 < passes) {
            noc_semaphore_inc(relay_counter(), 1);
            noc_async_atomic_barrier();
        }
    }
}

}  // namespace sparse_dispatch

void kernel_main() {
    constexpr uint32_t cb_man = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kManifestCb);
    moe_block_args::load();  // (this core's values: from the DRAM table, common/args_table.hpp)
    // (a port core of another chip only: one program for the mesh)
    if (moe_block_args::arg(sparse_dispatch::lay::reader_arg::kDir) == sparse_dispatch::IDLE_PORT) {
        return;
    }
    sparse_dispatch::read(sparse_dispatch::reader_args(get_write_ptr(cb_man)));
}
