// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Port reader (NCRISC / NoC0), one per (direction, link). Serves the A cells c with c % L == link: rebuilds their
// chain entries in this direction from the on-device positions, polls each cell's mailbox counter (incremented by
// the cell's writer once an entry is packed) and pulls whichever entry is posted, in that cell's send order, from
// the cell's cb_kw_send into cb_port_stage; cb_port_desc tells the sender where it lands on the neighbour. A
// descriptor with bytes == 0 ends the call. The mailbox is re-armed by subtracting what was served.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "indexer_fused_roles.hpp"

using namespace indexer_fused;

constexpr uint32_t MAX_CELLS = 32;
constexpr uint32_t MAX_CELL_ENTRIES = 16;

struct Desc {
    uint32_t x, y, landing, sem, bytes, pad[3];
};

void kernel_main() {
    constexpr uint32_t cb_port_stage = get_compile_time_arg_val(0);
    constexpr uint32_t cb_port_desc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_port_meta = get_compile_time_arg_val(2);
    constexpr uint32_t R = get_compile_time_arg_val(3);
    constexpr uint32_t Hw = get_compile_time_arg_val(4);
    constexpr uint32_t S_t = get_compile_time_arg_val(5);
    constexpr uint32_t Rb = get_compile_time_arg_val(6);
    constexpr uint32_t G = get_compile_time_arg_val(7);
    constexpr uint32_t ring = get_compile_time_arg_val(8);
    constexpr uint32_t sp = get_compile_time_arg_val(9);
    constexpr uint32_t S = get_compile_time_arg_val(10);
    constexpr uint32_t L = get_compile_time_arg_val(11);
    constexpr uint32_t xtile_bytes = get_compile_time_arg_val(12);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(13);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t mailbox_slot_bytes = get_compile_time_arg_val(15);
    constexpr auto pos_args = TensorAccessorArgs<16>();
    static_assert(2 * R <= MAX_CELL_ENTRIES, "entries per A cell");

    uint32_t a = 0;
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t p = get_common_arg_val<uint32_t>(a++);
    const uint32_t s = get_common_arg_val<uint32_t>(a++);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t send_base = get_common_arg_val<uint32_t>(a++);
    uint32_t landing_base[2][2], arrive_addr[2][2];
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t dir = 0; dir < 2; ++dir) {
            landing_base[part][dir] = get_common_arg_val<uint32_t>(a++);
        }
    }
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t dir = 0; dir < 2; ++dir) {
            arrive_addr[part][dir] = get_common_arg_val<uint32_t>(a++);
        }
    }
    const uint32_t num_cells = get_common_arg_val<uint32_t>(a++);
    const uint32_t cells_idx = a;  // (x, y) per A cell
    const uint32_t my_dir = get_arg_val<uint32_t>(0);
    const uint32_t link = get_arg_val<uint32_t>(1);
    const uint32_t active = get_arg_val<uint32_t>(2);
    if (!active) {
        return;
    }

    cb_reserve_back(cb_port_meta, 1);
    const uint32_t meta = get_write_ptr(cb_port_meta);
    const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
    noc_async_read(kv_t.get_noc_addr(0), meta, sizeof(uint32_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t kv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta)[0];
    const Geometry geo{G, p, S_t, Rb, ring != 0, rotation_tiles(kv, S, sp, s)};

    // This port's entries, per served cell, in the cell's send order.
    uint32_t n_cells = 0;
    uint32_t cell_x[MAX_CELLS], cell_y[MAX_CELLS], count[MAX_CELLS], served[MAX_CELLS];
    uint32_t off[MAX_CELLS][MAX_CELL_ENTRIES], ntl[MAX_CELLS][MAX_CELL_ENTRIES], dst[MAX_CELLS][MAX_CELL_ENTRIES];
    uint32_t part_of[MAX_CELLS][MAX_CELL_ENTRIES];
    uint32_t total = 0;
    for (uint32_t c = link; c < num_cells; c += L) {
        const uint32_t j = n_cells++;
        cell_x[j] = get_common_arg_val<uint32_t>(cells_idx + 2 * c);
        cell_y[j] = get_common_arg_val<uint32_t>(cells_idx + 2 * c + 1);
        count[j] = 0;
        served[j] = 0;
        const uint32_t r0 = c * R;
        const uint32_t rows = r0 >= S_t ? 0 : (S_t - r0 < R ? S_t - r0 : R);
        for_each_send(
            geo, r0, rows, Hw, [&](uint32_t part, uint32_t i, uint32_t, uint32_t dir, uint32_t n, uint32_t o) {
                if (dir != my_dir) {
                    return;
                }
                const uint32_t k = count[j]++;
                off[j][k] = o;
                ntl[j][k] = n;
                part_of[j][k] = part;
                dst[j][k] = landing_base[part][dir] + i * n * xtile_bytes;
            });
        total += count[j];
    }

    uint32_t done = 0;
    while (done < total) {
        invalidate_l1_cache();
        for (uint32_t j = 0; j < n_cells; ++j) {
            if (served[j] == count[j]) {
                continue;
            }
            volatile tt_l1_ptr uint32_t* posted =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * mailbox_slot_bytes);
            if (*posted <= served[j]) {
                continue;
            }
            const uint32_t k = served[j]++;
            cb_reserve_back(cb_port_stage, slot_tiles);
            cb_reserve_back(cb_port_desc, 1);
            const uint32_t bytes = ntl[j][k] * xtile_bytes;
            noc_async_read(
                get_noc_addr(cell_x[j], cell_y[j], send_base + off[j][k] * xtile_bytes),
                get_write_ptr(cb_port_stage),
                bytes);
            volatile tt_l1_ptr Desc* d = reinterpret_cast<volatile tt_l1_ptr Desc*>(get_write_ptr(cb_port_desc));
            d->x = cell_x[j];
            d->y = cell_y[j];
            d->landing = dst[j][k];
            d->sem = arrive_addr[part_of[j][k]][my_dir];
            d->bytes = bytes;
            noc_async_read_barrier();
            cb_push_back(cb_port_stage, slot_tiles);
            cb_push_back(cb_port_desc, 1);
            ++done;
        }
    }
    cb_reserve_back(cb_port_desc, 1);
    reinterpret_cast<volatile tt_l1_ptr Desc*>(get_write_ptr(cb_port_desc))->bytes = 0;
    cb_push_back(cb_port_desc, 1);

    for (uint32_t j = 0; j < n_cells; ++j) {
        if (served[j] > 0) {
            noc_semaphore_inc(get_noc_addr(mailbox_addr + j * mailbox_slot_bytes), 0u - served[j]);
        }
    }
    noc_async_atomic_barrier();
}
