// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Port reader (NCRISC / NoC0), one per (direction, link). Serves every L-th A cell by rank in this direction
// (port_rank: cells holding a RELAY or a multi-hop START first, so they spread over the links and are polled first):
// rebuilds their chain entries in this direction from the on-device positions, polls each cell's mailbox counter
// (incremented by the cell's writer once an entry is packed) and pulls whichever entry is posted, in that cell's send
// order, from the cell's cb_kw_send into cb_port_stage; cb_port_desc tells the sender where it lands on the neighbour.
// A descriptor with bytes == 0 ends the call. With row blocks the cells' entries are served block by block: a
// descriptor with bytes == kBlockEnd ends a block (the sender then waits for the neighbour's ready for the next), and
// every pulled entry bumps its cell's PULLED_SEM, so the cell can reuse cb_kw_send for the next block. The mailbox
// (cb_sync past the arrival counters, this call's own) counts posts over the whole call: the port zeroes it at the
// start, then lets each served cell post (MBOX_GO_SEM).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "indexer_fused_args.hpp"
#include "indexer_fused_roles.hpp"
#include <api/debug/kernel_profiler.hpp>

using namespace indexer_fused;

struct Desc {
    uint32_t x, y, landing, sem, bytes, pad[3];
};

// Per-block tables live in cb_port_meta (L1), not on the RISC stack.
struct Cell {
    uint32_t x, y, count, served, base, idx, pad[2];  // count / served: this block's; base: served before it
};
struct Entry {
    uint32_t src_off, bytes, landing, sem;
};

void kernel_main() {
    namespace ct = port_reader_ct;
    namespace ca = port_reader_common;
    constexpr uint32_t cb_port_stage = get_compile_time_arg_val(ct::CB_PORT_STAGE);
    constexpr uint32_t cb_port_desc = get_compile_time_arg_val(ct::CB_PORT_DESC);
    constexpr uint32_t cb_port_meta = get_compile_time_arg_val(ct::CB_PORT_META);
    constexpr uint32_t R = get_compile_time_arg_val(ct::R);
    constexpr uint32_t Hw = get_compile_time_arg_val(ct::HW);
    constexpr uint32_t S_t = get_compile_time_arg_val(ct::S_T);
    constexpr uint32_t Rb = get_compile_time_arg_val(ct::RB);
    constexpr uint32_t G = get_compile_time_arg_val(ct::G);
    constexpr uint32_t ring = get_compile_time_arg_val(ct::RING);
    constexpr uint32_t sp = get_compile_time_arg_val(ct::SP);
    constexpr uint32_t S = get_compile_time_arg_val(ct::S);
    constexpr uint32_t L = get_compile_time_arg_val(ct::L);
    constexpr uint32_t xtile_bytes = get_compile_time_arg_val(ct::XTILE_BYTES);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(ct::SLOT_TILES);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(ct::POS_PAGE_BYTES);
    constexpr bool pos_scalar = get_compile_time_arg_val(ct::POS_IS_SCALAR) != 0;
    constexpr uint32_t meta_head_bytes = get_compile_time_arg_val(ct::META_HEAD_BYTES);
    constexpr uint32_t depth = get_compile_time_arg_val(ct::DEPTH);
    constexpr uint32_t row_blocks = get_compile_time_arg_val(ct::ROW_BLOCKS);
    constexpr uint32_t pulled_sem = get_compile_time_arg_val(ct::PULLED_SEM);
    constexpr uint32_t mbox_go_sem = get_compile_time_arg_val(ct::MBOX_GO_SEM);
    constexpr auto pos_args = TensorAccessorArgs<ct::COUNT>();
    constexpr uint32_t Rp = rows_per_block(R, row_blocks);
    constexpr uint32_t max_entries = 2 * Rp;

    const uint32_t kv_addr = get_common_arg_val<uint32_t>(ca::KV_ADDR);
    const uint32_t p = get_common_arg_val<uint32_t>(ca::P);
    const uint32_t s = get_common_arg_val<uint32_t>(ca::S);
    // The exchange CBs sit at the same address on this port and on every A cell of every chip (the program's first
    // CBs); nothing on a port pushes or pops them, so their pointers are their bases. cb_sync holds the A cells'
    // arrival counters (written by the neighbour's port), then this port's mailbox.
    const uint32_t send_base = get_read_ptr(cb::KW_SEND);
    const uint32_t sync = get_write_ptr(cb::SYNC);
    const uint32_t mailbox_addr = sync + kSyncArriveSlots * kSyncSlotBytes;
    uint32_t landing_base[2][2], arrive_addr[2][2];
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t dir = 0; dir < 2; ++dir) {
            landing_base[part][dir] = get_write_ptr(cb::LAND_K_FWD + 2 * part + dir);
            arrive_addr[part][dir] = sync + (2 * part + dir) * kSyncSlotBytes;
        }
    }
    const uint32_t num_cells = get_common_arg_val<uint32_t>(ca::NUM_CELLS);
    const uint32_t cells_idx = ca::CELLS;  // (x, y) per A cell
    const uint32_t my_dir = get_arg_val<uint32_t>(port_reader_rt::DIR);
    const uint32_t link = get_arg_val<uint32_t>(port_reader_rt::LINK);
    const uint32_t active = get_arg_val<uint32_t>(port_reader_rt::ACTIVE);
    if (!active) {
        return;
    }

    cb_reserve_back(cb_port_meta, 1);
    const uint32_t meta = get_write_ptr(cb_port_meta);
    if constexpr (pos_scalar) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta)[0] = kv_addr;
    } else {
        const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
        noc_async_read(kv_t.get_noc_addr(0), meta, sizeof(uint32_t));
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    const uint32_t kv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta)[0];
    const Geometry geo{G, p, S_t, Rb, ring != 0, rotation_tiles(kv, S, sp, s)};

    // This port's cells: every L-th cell by rank in this direction (port_rank), chain-critical cells first.
    volatile tt_l1_ptr Cell* cells = reinterpret_cast<volatile tt_l1_ptr Cell*>(meta + meta_head_bytes);
    uint32_t served_cells = 0;
    {
        uint32_t i = 0;
        for (uint32_t cls = 2; cls >= 1; --cls) {
            for (uint32_t c = 0; c < num_cells; ++c) {
                if (cell_dir_class(geo, c, R, my_dir) != cls) {
                    continue;
                }
                if (i % L == link) {
                    volatile tt_l1_ptr Cell* cell = &cells[served_cells++];
                    cell->idx = c;
                    cell->x = get_common_arg_val<uint32_t>(cells_idx + 2 * c);
                    cell->y = get_common_arg_val<uint32_t>(cells_idx + 2 * c + 1);
                    cell->base = 0;
                }
                ++i;
            }
        }
    }
    // The mailbox is this call's: zero the served cells' slots, then let each of them post.
    for (uint32_t j = 0; j < served_cells; ++j) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * kSyncSlotBytes)[0] = 0;
    }
    for (uint32_t j = 0; j < served_cells; ++j) {
        noc_semaphore_inc(get_noc_addr(cells[j].x, cells[j].y, get_semaphore(mbox_go_sem)), 1);
    }
    volatile tt_l1_ptr Entry* entries =
        reinterpret_cast<volatile tt_l1_ptr Entry*>(meta + meta_head_bytes + served_cells * sizeof(Cell));
    const uint32_t stage_slot_bytes = slot_tiles * xtile_bytes;
    uint32_t pushed = 0;
    for (uint32_t b = 0; b < row_blocks; ++b) {
        // This port's entries of block b, per served cell, in the cell's send order.
        uint32_t total = 0;
        for (uint32_t j = 0; j < served_cells; ++j) {
            volatile tt_l1_ptr Cell* cell = &cells[j];
            const uint32_t c0 = cell->idx * R;
            const uint32_t cell_rows = c0 >= S_t ? 0 : (S_t - c0 < R ? S_t - c0 : R);
            uint32_t count = 0;
            for_each_send(
                geo,
                c0 + b * Rp,
                block_rows(cell_rows, Rp, b),
                Hw,
                [&](uint32_t part, uint32_t i, uint32_t, uint32_t dir, uint32_t n, uint32_t o) {
                    if (dir != my_dir) {
                        return;
                    }
                    volatile tt_l1_ptr Entry* e = &entries[j * max_entries + count++];
                    e->src_off = send_base + o * xtile_bytes;
                    e->bytes = n * xtile_bytes;
                    e->landing = landing_base[part][dir] + i * n * xtile_bytes;
                    e->sem = arrive_addr[part][dir];
                });
            cell->count = count;
            cell->served = 0;
            total += count;
        }
        const bool last = b + 1 == row_blocks;
        const uint32_t marker = last ? 0 : kBlockEnd;

        // Batches: every posted entry (up to the end of the slot ring) is pulled with one read barrier, then pushed.
        // cb_port_stage and cb_port_desc are rings of `depth` slots advancing in lockstep; the block's last batch
        // carries its marker descriptor.
        uint32_t done = 0;
        bool ended = false;
        while (!ended) {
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
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * kSyncSlotBytes);
                    if (*posted <= cell->base + k) {
                        continue;
                    }
                    if (batch > 0 && !(cb_pages_reservable_at_back(cb_port_stage, (batch + 1) * slot_tiles) &&
                                       cb_pages_reservable_at_back(cb_port_desc, batch + 1))) {
                        break;
                    }
                    cell->served = k + 1;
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
                    d->sem = e->sem;
                    d->bytes = e->bytes;
                    ++batch;
                }
                if (done + batch == total && batch < room &&
                    (batch == 0 || (cb_pages_reservable_at_back(cb_port_stage, (batch + 1) * slot_tiles) &&
                                    cb_pages_reservable_at_back(cb_port_desc, batch + 1)))) {
                    reinterpret_cast<volatile tt_l1_ptr Desc*>(get_write_ptr(cb_port_desc) + batch * sizeof(Desc))
                        ->bytes = marker;
                    ended = true;
                    ++batch;
                    break;
                }
            }
            DeviceZoneScopedN("p_pull");
            noc_async_read_barrier();
            const uint32_t pulled = ended ? batch - 1 : batch;
            if constexpr (row_blocks > 1) {
                // The entries just pulled free their cells' cb_kw_send pages.
                for (uint32_t t = 0; t < pulled; ++t) {
                    volatile tt_l1_ptr Desc* d =
                        reinterpret_cast<volatile tt_l1_ptr Desc*>(get_write_ptr(cb_port_desc) + t * sizeof(Desc));
                    noc_semaphore_inc(get_noc_addr(d->x, d->y, get_semaphore(pulled_sem)), 1);
                }
            }
            cb_push_back(cb_port_stage, batch * slot_tiles);
            cb_push_back(cb_port_desc, batch);
            pushed += batch;
            done += pulled;
        }
        for (uint32_t j = 0; j < served_cells; ++j) {
            cells[j].base = cells[j].base + cells[j].count;
        }
    }

    noc_async_atomic_barrier();
}
