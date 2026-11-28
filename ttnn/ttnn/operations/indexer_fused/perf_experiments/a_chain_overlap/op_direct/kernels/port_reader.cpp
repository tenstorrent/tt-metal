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
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#ifdef AC_TRACE
#define AC_TS(name, v) DeviceTimestampedData(name, v)
#else
#define AC_TS(name, v)
#endif

using namespace indexer_fused;

struct Desc {
    uint32_t x, y, landing, sem, bytes, pad[3];
};

// Per-call tables live in cb_port_meta (L1), not on the RISC stack.
struct Cell {
    uint32_t x, y, count, served;
};
struct Entry {
    uint32_t src_off, bytes, landing, sem;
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
    constexpr uint32_t meta_head_bytes = get_compile_time_arg_val(16);
    constexpr uint32_t depth = get_compile_time_arg_val(17);
    constexpr bool early_k_relay = get_compile_time_arg_val(18) != 0;
    constexpr auto pos_args = TensorAccessorArgs<19>();
    constexpr uint32_t max_entries = 2 * R;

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
#ifdef IF_ABL_A
    return;
#endif

    cb_reserve_back(cb_port_meta, 1);
    const uint32_t meta = get_write_ptr(cb_port_meta);
    const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
    noc_async_read(kv_t.get_noc_addr(0), meta, sizeof(uint32_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t kv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta)[0];
    const Geometry geo{G, p, S_t, Rb, ring != 0, rotation_tiles(kv, S, sp, s)};
    const uint32_t hs = land_slots(geo);

    // This port's entries, per served cell, in the cell's send order.
#ifdef AC_LINKBAL
    uint32_t served_cells = 0;
    {
        uint32_t i = 0;
        for (uint32_t cls = 2; cls >= 1; --cls) {
            for (uint32_t c = 0; c < num_cells; ++c) {
                if (cell_dir_class(geo, c, R, my_dir) != cls) {
                    continue;
                }
                if (i % L == link) {
                    reinterpret_cast<volatile tt_l1_ptr Cell*>(meta + meta_head_bytes)[served_cells++].count = c;
                }
                ++i;
            }
        }
    }
#else
    const uint32_t served_cells = (num_cells + L - 1 - link) / L;
#endif
    volatile tt_l1_ptr Cell* cells = reinterpret_cast<volatile tt_l1_ptr Cell*>(meta + meta_head_bytes);
    volatile tt_l1_ptr Entry* entries =
        reinterpret_cast<volatile tt_l1_ptr Entry*>(meta + meta_head_bytes + served_cells * sizeof(Cell));
    uint32_t total = 0;
    for (uint32_t j = 0; j < served_cells; ++j) {
#ifdef AC_LINKBAL
        const uint32_t c = cells[j].count;
#else
        const uint32_t c = link + j * L;
#endif
        volatile tt_l1_ptr Cell* cell = &cells[j];
        cell->x = get_common_arg_val<uint32_t>(cells_idx + 2 * c);
        cell->y = get_common_arg_val<uint32_t>(cells_idx + 2 * c + 1);
        cell->served = 0;
        uint32_t count = 0;
        const uint32_t r0 = c * R;
        const uint32_t rows = r0 >= S_t ? 0 : (S_t - r0 < R ? S_t - r0 : R);
        for_each_send(
            geo,
            r0,
            rows,
            Hw,
            early_k_relay,
            [&](uint32_t part, uint32_t i, uint32_t, uint32_t dir, uint32_t n, uint32_t o) {
                if (dir != my_dir) {
                    return;
                }
                volatile tt_l1_ptr Entry* e = &entries[j * max_entries + count++];
                const uint32_t hops = role_of(geo, part, r0 + i).hops;
                e->src_off = send_base + o * xtile_bytes;
                e->bytes = n * xtile_bytes;
                e->landing = landing_base[part][dir] + (i * hs + hops - 1) * n * xtile_bytes;
                e->sem = arrive_addr[part][dir] | (hops << 28);
            });
        cell->count = count;
        total += count;
    }

    // Batches: every posted entry (up to the end of the slot ring) is pulled with one read barrier, then pushed.
    // cb_port_stage and cb_port_desc are rings of `depth` slots advancing in lockstep; the last batch carries the
    // terminal descriptor (bytes == 0).
    const uint32_t stage_slot_bytes = slot_tiles * xtile_bytes;
    uint32_t done = 0, pushed = 0;
    bool terminated = false;
    while (!terminated) {
        const uint32_t room = depth - pushed % depth;
        cb_reserve_back(cb_port_stage, slot_tiles);
        cb_reserve_back(cb_port_desc, 1);
        uint32_t batch = 0;
        while (batch == 0) {
            invalidate_l1_cache();
            for (uint32_t j = 0; j < served_cells && batch < room; ++j) {
                volatile tt_l1_ptr Cell* cell = &cells[j];
                const uint32_t k = cell->served;
                if (k == cell->count) {
                    continue;
                }
                volatile tt_l1_ptr uint32_t* posted =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * mailbox_slot_bytes);
                if (*posted <= k) {
                    continue;
                }
                if (batch > 0 && !(cb_pages_reservable_at_back(cb_port_stage, (batch + 1) * slot_tiles) &&
                                   cb_pages_reservable_at_back(cb_port_desc, batch + 1))) {
                    break;
                }
                cell->served = k + 1;
                AC_TS("x_pull", (uint64_t(cell->x) << 40) | (uint64_t(cell->y) << 32) | (j << 8) | k);
                volatile tt_l1_ptr Entry* e = &entries[j * max_entries + k];
                noc_async_read(
                    get_noc_addr(cell->x, cell->y, e->src_off),
                    get_write_ptr(cb_port_stage) + batch * stage_slot_bytes,
                    e->bytes);
                volatile tt_l1_ptr Desc* d =
                    reinterpret_cast<volatile tt_l1_ptr Desc*>(get_write_ptr(cb_port_desc) + batch * sizeof(Desc));
                d->x = cell->x;
                d->y = cell->y;
                d->landing = e->landing;
                d->sem = e->sem & 0x0FFFFFFF;
                d->pad[0] = e->sem >> 28;
                d->bytes = e->bytes;
                ++batch;
            }
            if (done + batch == total && batch < room &&
                (batch == 0 || (cb_pages_reservable_at_back(cb_port_stage, (batch + 1) * slot_tiles) &&
                                cb_pages_reservable_at_back(cb_port_desc, batch + 1)))) {
                reinterpret_cast<volatile tt_l1_ptr Desc*>(get_write_ptr(cb_port_desc) + batch * sizeof(Desc))->bytes =
                    0;
                terminated = true;
                ++batch;
                break;
            }
        }
        MaybeDeviceZoneScope("p_pull");
        noc_async_read_barrier();
        cb_push_back(cb_port_stage, batch * slot_tiles);
        cb_push_back(cb_port_desc, batch);
        pushed += batch;
        done += terminated ? batch - 1 : batch;
    }

    for (uint32_t j = 0; j < served_cells; ++j) {
        const uint32_t n = cells[j].served;
        if (n > 0) {
            noc_semaphore_inc(get_noc_addr(mailbox_addr + j * mailbox_slot_bytes), 0u - n);
        }
    }
    noc_async_atomic_barrier();
}
