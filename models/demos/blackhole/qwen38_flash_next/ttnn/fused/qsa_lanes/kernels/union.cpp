// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes union (one core per lane u, device list q and share h; both data-movement RISCs): every row's best 512 of
// the devices' candidate lists, and the blocks of list q any of the lane's rows selected with block % shares = h, each
// once, as words (block << 16) | row-token mask (bit 4 j + t: row j sees token t of the block).  The selection walks
// the sorted lists in ever smaller steps (taken_of). NCRISC reads the lists and takes the lower half of the rows, BRISC
// the upper half into marks of its own; NCRISC joins them.  The core of list 0, share 0 also adds the rows' open blocks
// (the tokens past the last complete one). Output (L1) page (u * devices + q) * shares + h: the entries from word 16;
// page lanes * devices * shares + u: the counts of lane u's lists, a word each. Compile-time args: 0 lanes, 1 rows, 2
// devices, 3 local blocks per row, 4 shares, then TensorAccessorArgs lists, positions,
//   output.  Runtime args: 0 lists, 1 positions, 2 output addresses, 3 lane, 4 list, 5 share.
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"
#include "lists.h"

namespace {
constexpr uint32_t cb_lists = 0, cb_marks = 1, cb_out = 2, cb_scalars = 3, cb_side_marks = 4, cb_side = 5;
constexpr uint32_t take = TAKE, list_bytes = LIST_BYTES;
constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
constexpr uint32_t devices = get_compile_time_arg_val(2), local_blocks = get_compile_time_arg_val(3);
constexpr uint32_t shares = get_compile_time_arg_val(4), lower = (rows + 1) / 2;
static_assert(devices == DEVICES);
static_assert((shares & (shares - 1)) == 0, "a share is the block's low bits");

FORCE_INLINE void clear_marks(uint32_t marks) {  // the caller barriers
    for (uint32_t done = 0; done < local_blocks; done += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), marks + done, MEM_ZEROS_SIZE);
    }
}

// Rows [first, last): the share's blocks of list q appended to `entries` on their first mark; returns the new count.
FORCE_INLINE uint32_t mark_rows(
    const uint32_t* words,
    uint32_t first,
    uint32_t last,
    uint32_t q,
    uint32_t share,
    uint8_t* marks,
    uint32_t* entries) {
    uint32_t count = 0;
    for (uint32_t j = first; j < last; ++j) {
        const uint32_t* mine = words + (j * devices + q) * take;
        const uint32_t* const lists[DEVICES] = {
            words + j * devices * take,
            words + (j * devices + 1) * take,
            words + (j * devices + 2) * take,
            words + (j * devices + 3) * take};
        uint32_t taken[DEVICES];
        taken_of(lists, taken);
        const uint32_t* end = mine + taken[q];
        const auto mark = [&](uint32_t word) {
            const uint32_t block = word & 0xFFFF;
            if ((block & (shares - 1)) != share || block == 0xFFFF) {  // 0xFFFF: fewer complete blocks than the budget
                return;
            }
            const uint32_t seen = marks[block];
            if (seen == 0) {
                entries[count++] = block;
            }
            marks[block] = seen | (1u << j);
        };
        for (; mine + 8 <= end; mine += 8) {  // the loads side by side: each alone would wait for L1
            const uint32_t w0 = mine[0], w1 = mine[1], w2 = mine[2], w3 = mine[3];
            const uint32_t w4 = mine[4], w5 = mine[5], w6 = mine[6], w7 = mine[7];
            if (static_cast<uint16_t>(w0) == 0xFFFF) {
                break;  // the missing entries end the list
            }
            mark(w0), mark(w1), mark(w2), mark(w3), mark(w4), mark(w5), mark(w6), mark(w7);
        }
        for (; mine != end && static_cast<uint16_t>(*mine) != 0xFFFF; ++mine) {
            mark(*mine);
        }
    }
    return count;
}
}  // namespace

void kernel_main() {
    const uint32_t lane = get_arg_val<uint32_t>(3), q = get_arg_val<uint32_t>(4), share = get_arg_val<uint32_t>(5);
#if defined(COMPILE_FOR_BRISC)
    const uint32_t marks_l1 = get_write_ptr(cb_side_marks), side_l1 = get_write_ptr(cb_side);
    clear_marks(marks_l1);
    noc_async_read_barrier();
    cb_wait_front(cb_lists, 1);
    invalidate_l1_cache();
    uint32_t* side = reinterpret_cast<uint32_t*>(side_l1);
    side[0] = mark_rows(
        reinterpret_cast<const uint32_t*>(get_read_ptr(cb_lists)),
        lower,
        rows,
        q,
        share,
        reinterpret_cast<uint8_t*>(marks_l1),
        side + 1);
    asm volatile("" ::: "memory");
    invalidate_l1_cache();
    cb_push_back(cb_side, 1);
#else
    constexpr auto lists_args = TensorAccessorArgs<5>();
    constexpr auto positions_args = TensorAccessorArgs<lists_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    const auto lists = TensorAccessor(lists_args, get_arg_val<uint32_t>(0));
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    const uint32_t lists_l1 = get_write_ptr(cb_lists), marks_l1 = get_write_ptr(cb_marks);
    const uint32_t scalars = get_write_ptr(cb_scalars), out_l1 = get_write_ptr(cb_out);
    noc_async_read(positions.get_noc_addr(0), scalars, 128);
    for (uint32_t i = 0; i < rows * devices; ++i) {  // every core of a lane reads these pages: each starts elsewhere
        const uint32_t at = (i + q * shares + share) % (rows * devices), j = at / devices, d = at % devices;
        noc_async_read(lists.get_noc_addr(d * lanes * rows + lane * rows + j), lists_l1 + at * list_bytes, list_bytes);
    }
    clear_marks(marks_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_lists, 1);

    uint8_t* marks = reinterpret_cast<uint8_t*>(marks_l1);
    uint32_t* entries = reinterpret_cast<uint32_t*>(out_l1) + 16;
    uint32_t count = mark_rows(reinterpret_cast<const uint32_t*>(lists_l1), 0, lower, q, share, marks, entries);
    cb_wait_front(cb_side, 1);
    invalidate_l1_cache();
    const uint32_t* side = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_side));
    const uint8_t* side_marks = reinterpret_cast<const uint8_t*>(get_read_ptr(cb_side_marks));
    for (uint32_t i = 1; i <= side[0]; ++i) {
        const uint32_t block = side[i], seen = marks[block];
        if (seen == 0) {
            entries[count++] = block;
        }
        marks[block] = seen | side_marks[block];
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t block = entries[i], seen = marks[block];  // bit j: row j; as bits 4 j, times 0xF
        const uint32_t mask = ((seen & 1) | (seen & 2) << 3 | (seen & 4) << 6 | (seen & 8) << 9) * 0xF;
        entries[i] = ((((block >> 5) * devices + q) * 32 + (block & 31)) << 16) | mask;
    }
    if (q == 0 && share == 0) {
        const uint32_t position = reinterpret_cast<const uint32_t*>(scalars)[lane];
        uint32_t last_open = 0xFFFFFFFF;
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t length = position + j + 1, open = length & 3, block = length >> 2;
            if (open == 0) {
                continue;
            }
            const uint32_t mask = ((1u << open) - 1) << (4 * j);
            if (block == last_open) {  // rows of one open block share an entry
                entries[count - 1] |= mask;
            } else {
                entries[count++] = (block << 16) | mask;
                last_open = block;
            }
        }
    }
    for (uint32_t w = 0; w < 4; ++w) {  // a word's place in 16 bytes must be its destination's
        reinterpret_cast<uint32_t*>(out_l1)[w] = count;
    }
    asm volatile("" ::: "memory");
    settle(out_l1 + 12);
    const uint32_t list = q * shares + share;
    constexpr uint32_t lists_per_lane = devices * shares;
    noc_async_write(out_l1, out.get_noc_addr(lane * lists_per_lane + list), 64 + count * 4);
    noc_async_write(out_l1 + (list & 3) * 4, out.get_noc_addr(lanes * lists_per_lane + lane, list * 4), 4);
    noc_async_write_barrier();
#endif
}
