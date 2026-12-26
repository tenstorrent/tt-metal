// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes select, a union core (lists.h), both data-movement RISCs: the blocks of one device's lists that any of the
// lane's rows selected with block % shares = h, each once, as words (block << 16) | row-token mask (bit 4 j + t: row j
// sees token t of the block). The RISC of list 0, share 0 also adds the rows' open blocks (the tokens past the last
// complete one). Output: union.cpp's pages. Compile-time args: 0 lanes, 1 rows, 2 local blocks per row, 3 shares, then
// TensorAccessorArgs positions, output. Runtime args: 0 positions, 1 output addresses, 2 lane, 3 list, 4 the core's
// first share, 5-6 the first hub's NoC (x, y), 7 its started count.
#include "../../kernels/settle.h"
#include "api/dataflow/dataflow_api.h"
#include "lists.h"

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t local_blocks = get_compile_time_arg_val(2), shares = get_compile_time_arg_val(3);
    static_assert((shares & (shares - 1)) == 0 && rows <= 4);
    constexpr uint32_t shift = __builtin_ctz(shares);
    constexpr auto positions_args = TensorAccessorArgs<4>();
    constexpr auto out_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(0));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
    const uint32_t lane = get_arg_val<uint32_t>(2), q = get_arg_val<uint32_t>(3);
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t risc = 0;
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7)), 1);
#else
    constexpr uint32_t risc = 1;
#endif
    const uint32_t share = get_arg_val<uint32_t>(4) + risc;
    const uint32_t marks_l1 = get_write_ptr(CB_MARKS + risc), out_l1 = get_write_ptr(CB_ENTRIES + risc);
    const bool open_blocks = q == 0 && share == 0;
    for (uint32_t done = 0; done < local_blocks >> shift; done += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), marks_l1 + done, MEM_ZEROS_SIZE);
    }
    const uint32_t scalars = get_write_ptr(CB_IN);
    if (open_blocks) {
        noc_async_read(positions.get_noc_addr(0), scalars, 128);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint8_t* marks = reinterpret_cast<uint8_t*>(marks_l1);
    uint32_t* entries = reinterpret_cast<uint32_t*>(out_l1) + LIST_HEADER;
    uint32_t count = 0;
    for (uint32_t j = 0; j < rows; ++j) {
        const uint32_t at = get_write_ptr(CB_LAND) + j * ROW_BYTES;
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW + j)), 1);
        invalidate_l1_cache();
        const uint32_t* mine = reinterpret_cast<const uint32_t*>(at + 64 + q * LIST_BYTES);
        const uint32_t* end = mine + reinterpret_cast<const uint32_t*>(at)[q];
        const auto mark = [&](uint32_t word) {
            if ((word & (shares - 1)) != share) {
                return;
            }
            const uint32_t block = (word & 0xFFFF) >> shift, seen = marks[block];
            if (seen == 0) {
                entries[count++] = block;
            }
            marks[block] = seen | (1u << j);
        };
        for (; mine + 8 <= end; mine += 8) {  // the loads side by side: each alone would wait for L1
            const uint32_t w0 = mine[0], w1 = mine[1], w2 = mine[2], w3 = mine[3];
            const uint32_t w4 = mine[4], w5 = mine[5], w6 = mine[6], w7 = mine[7];
            if (static_cast<uint16_t>(w7) == 0xFFFF) {
                break;  // the missing entries (fewer complete blocks than TAKE) end the list
            }
            mark(w0), mark(w1), mark(w2), mark(w3), mark(w4), mark(w5), mark(w6), mark(w7);
        }
        for (; mine != end && static_cast<uint16_t>(*mine) != 0xFFFF; ++mine) {
            mark(*mine);
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t kept = entries[i], seen = marks[kept], block = kept << shift | share;
        const uint32_t mask = ((seen & 1) | (seen & 2) << 3 | (seen & 4) << 6 | (seen & 8) << 9) * 0xF;
        entries[i] = ((((block >> 5) * DEVICES + q) * 32 + (block & 31)) << 16) | mask;
    }
    if (open_blocks) {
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
    constexpr uint32_t lists_per_lane = DEVICES * shares;
    noc_async_write(out_l1, out.get_noc_addr(lane * lists_per_lane + list), 64 + count * 4);
    noc_async_write(out_l1 + (list & 3) * 4, out.get_noc_addr(lanes * lists_per_lane + lane, list * 4), 4);
    noc_async_full_barrier();
}
