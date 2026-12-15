// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts, reader. Per unit taken from the work queue: the first gate / up block, the unit's x rows,
// then the other gate / up blocks. A block is per k tile [gate h0, up h0, gate h1, up h1, ...]. The writer reads down.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/assert.h"
#include "work_queue.hpp"
#include "expert_dealer.hpp"
#include "expert_prof.hpp"

void kernel_main() {
    constexpr uint32_t cb_x_rm = get_named_compile_time_arg_val("cb_x_rm");
    constexpr uint32_t cb_gate_up = get_named_compile_time_arg_val("cb_gate_up");
    constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan");
    constexpr uint32_t cb_plan_writer = get_named_compile_time_arg_val("cb_plan_writer");
    constexpr uint32_t cb_routing = get_named_compile_time_arg_val("cb_routing");
    constexpr uint32_t cb_row_ids = get_named_compile_time_arg_val("cb_row_ids");
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t num_global_experts = get_named_compile_time_arg_val("num_global_experts");
    constexpr uint32_t d_tiles = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    constexpr bool blocked_gate_up = get_named_compile_time_arg_val("blocked_gate_up") != 0;
    constexpr uint32_t unit_tiles = get_named_compile_time_arg_val("unit_tiles");
    // the work queue (work_queue.hpp): the dealer core, its slots, the cores (row-major logical index)
    constexpr uint32_t dealer_x = get_named_compile_time_arg_val("dealer_x");
    constexpr uint32_t dealer_y = get_named_compile_time_arg_val("dealer_y");
    constexpr uint32_t cb_queue = get_named_compile_time_arg_val("cb_queue");
    constexpr uint32_t grid_x = get_named_compile_time_arg_val("grid_x");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t max_rows = get_named_compile_time_arg_val("max_rows");
    constexpr uint32_t x_rows = get_named_compile_time_arg_val("x_rows");
    constexpr uint32_t out_rows = get_named_compile_time_arg_val("out_rows");
    constexpr uint32_t x_head_rows = get_named_compile_time_arg_val("x_head_rows");  // rows in x; the rest: x_tail
    constexpr uint32_t x_page_rows = get_named_compile_time_arg_val("x_page_rows");  // rows per page of x
    constexpr bool x_indexed = get_named_compile_time_arg_val("x_indexed") != 0;
    constexpr uint32_t row_index_bytes = get_named_compile_time_arg_val("row_index_bytes");
    constexpr uint32_t weight_tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
    constexpr uint32_t routing_stride = get_named_compile_time_arg_val("routing_stride");  // bytes per table

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto counts_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto gate_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto row_index_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto x_tail_args = TensorAccessorArgs<row_index_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW_BYTES = d_tiles * 32 * 2;  // one bf16 row of x
    constexpr uint32_t GU_WIDTH = 2 * block_tiles;
    constexpr uint32_t GU_TILES = d_tiles * GU_WIDTH;
    constexpr uint32_t FIRST_BLOCK = get_named_compile_time_arg_val("first_block");
    constexpr uint32_t NUM_BLOCKS = get_named_compile_time_arg_val("num_blocks");
    constexpr bool PROF = get_named_compile_time_arg_val("prof") != 0;
    constexpr bool PREFETCH = get_named_compile_time_arg_val("prefetch") != 0;
    constexpr uint32_t BATCHES = get_named_compile_time_arg_val("batches");  // work_queue.hpp; 0: none
    // group order (expert_dealer.hpp): the ring size R (0: off), this device's ring position, x rows per batch,
    // the consumer cores to signal (common args 8 ...: NoC x | y << 16) and their semaphore id
    constexpr uint32_t GROUP_RING = get_named_compile_time_arg_val("group_ring");
    constexpr uint32_t RING_INDEX = get_named_compile_time_arg_val("ring_index");
    constexpr uint32_t ROWS_PER_BATCH = get_named_compile_time_arg_val("rows_per_batch");
    constexpr uint32_t NUM_SIGNAL = get_named_compile_time_arg_val("num_signal_cores");
    constexpr uint32_t SIGNAL_SEM = get_named_compile_time_arg_val("signal_semaphore");
    constexpr uint32_t X_RM_BYTES = get_named_compile_time_arg_val("x_rm_bytes");
    constexpr bool GROUPED = GROUP_RING > 0;
    // tail gate (x_tail gathered in the same program): rows of x_tail are read only once program semaphore
    // TAIL_GATE_SEM has reached TAIL_GATE_COUNT (the gathering's workers signal when done); 0: x_tail is complete
    constexpr uint32_t TAIL_GATE_COUNT = get_named_compile_time_arg_val("tail_gate_count");
    constexpr uint32_t TAIL_GATE_SEM = get_named_compile_time_arg_val("tail_gate_sem");
    // slots: 2 waits for a gate / up block's room, 3 queue takes, 4 weight reads, 5 row id reads, 6 waits for x room,
    // 7 x gathers, 8 units, 9 row tiles, 10 unit_tiles
    expert_prof::Counters<PROF> pc;

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), x_page_rows * ROW_BYTES);
    const auto counts_acc = TensorAccessor(counts_args, get_common_arg_val<uint32_t>(1), num_global_experts * 4);
    const auto idx_acc = TensorAccessor(idx_args, get_common_arg_val<uint32_t>(2), num_experts * 4);
    const auto offsets_acc = TensorAccessor(offsets_args, get_common_arg_val<uint32_t>(3), num_global_experts * 4);
    const auto gate_acc = TensorAccessor(gate_args, get_common_arg_val<uint32_t>(4), weight_tile_bytes);
    const auto up_acc = TensorAccessor(up_args, get_common_arg_val<uint32_t>(5), weight_tile_bytes);
    const auto row_index_acc = TensorAccessor(row_index_args, get_common_arg_val<uint32_t>(6), row_index_bytes);
    const auto x_tail_acc = TensorAccessor(x_tail_args, get_common_arg_val<uint32_t>(7), x_page_rows * ROW_BYTES);

    Noc noc;
    CircularBuffer cbx(cb_x_rm), cbgu(cb_gate_up), cbplan(cb_plan), cbplanw(cb_plan_writer), cbrouting(cb_routing),
        cbids(cb_row_ids);

    // the work queue: core 0 deals (computes no units); its slots are cleared first thing
    const uint32_t me = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const bool dealer = num_cores > 1 && me == 0;
    CircularBuffer cbqueue(cb_queue);
    cbqueue.reserve_back(1);
    const uint32_t slots_l1 = cbqueue.get_write_ptr();
    // the dealer's finished-unit counters: one per batch, or per group in group order
    constexpr uint32_t COUNTERS = GROUPED ? (BATCHES - 1) + (GROUP_RING / 2 + 1) : BATCHES;
    if (dealer) {
        work_queue::clear_slots(slots_l1, num_cores, COUNTERS);
    }

    // routing tables: counts [G], offsets [G], local -> global ids [E]; then per local expert rows, first row, tiles,
    // batch; then this core's work queue box (2 records)
    cbrouting.reserve_back(1);
    const uint32_t routing_l1 = cbrouting.get_write_ptr();
    const uint32_t box_l1 = routing_l1 + 7 * routing_stride;
    work_queue::Client client(get_noc_addr(dealer_x, dealer_y, slots_l1), me, box_l1);
    const auto table = [&](uint32_t i) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(routing_l1 + i * routing_stride);
    };
    noc.async_read(counts_acc, CoreLocalMem<uint32_t>(routing_l1), num_global_experts * 4, {.page_id = 0}, {});
    noc.async_read(
        offsets_acc, CoreLocalMem<uint32_t>(routing_l1 + routing_stride), num_global_experts * 4, {.page_id = 0}, {});
    noc.async_read(
        idx_acc, CoreLocalMem<uint32_t>(routing_l1 + 2 * routing_stride), num_experts * 4, {.page_id = 0}, {});
    noc.async_read_barrier();
    // Blackhole: this RISC's L1 cache may hold these addresses from an earlier kernel; the NoC does not update it.
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* counts = table(0);
    volatile tt_l1_ptr uint32_t* offsets = table(1);
    volatile tt_l1_ptr uint32_t* global_id = table(2);
    uint32_t* expert_rows = reinterpret_cast<uint32_t*>(routing_l1 + 3 * routing_stride);
    uint32_t* expert_first = reinterpret_cast<uint32_t*>(routing_l1 + 4 * routing_stride);
    uint32_t* expert_tiles = reinterpret_cast<uint32_t*>(routing_l1 + 5 * routing_stride);
    uint32_t* expert_batch = reinterpret_cast<uint32_t*>(routing_l1 + 6 * routing_stride);
    for (uint32_t e = 0; e < num_experts; ++e) {
        const uint32_t g = global_id[e];
        // batches: the global experts split into BATCHES equal ranges (e.g. one per head)
        expert_batch[e] = BATCHES > 0 && g < num_global_experts ? g / (num_global_experts / BATCHES) : 0;
        const uint32_t c = g < num_global_experts ? counts[g] : 0;
        const uint32_t first = g < num_global_experts ? offsets[g] : 0;
        const uint32_t room = first < out_rows ? out_rows - first : 0;  // rows past the output are dropped
        const uint32_t cap = room < max_rows ? room : max_rows;
        const uint32_t rows = c < cap ? c : cap;
        expert_rows[e] = rows;
        expert_first[e] = first;
        expert_tiles[e] = (rows + 31) >> 5;
    }
    work_queue::Units<unit_tiles> queue(
        expert_tiles, num_experts, BATCHES > 0 ? expert_batch : nullptr, BATCHES > 0 ? BATCHES : 1);
    // one unit page each for the compute and writer kernels: local expert, first output row, row tiles, valid rows,
    // group (the writer counts finished units per group)
    const auto hand_on = [&](uint32_t e, uint32_t first, uint32_t mt, uint32_t rows, uint32_t group) {
        cbplan.reserve_back(1);
        cbplanw.reserve_back(1);
        volatile tt_l1_ptr uint32_t* pages[2] = {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_write_ptr()),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplanw.get_write_ptr())};
        for (auto* page : pages) {
            page[0] = e;
            page[1] = first;
            page[2] = mt;
            page[3] = rows;
            page[4] = group;
        }
        asm volatile("fence" ::: "memory");  // the page's stores reach L1 before it is handed on
        cbplan.push_back(1);
        cbplanw.push_back(1);
    };
    cbids.reserve_back(1);
    const uint32_t ids_l1 = cbids.get_write_ptr();

    const auto read_gate_up = [&](uint32_t e, uint32_t j) {
        pc.mark();
        cbgu.reserve_back(GU_TILES);
        pc.add(2);
        // gate's tiles, then up's: consecutive reads go to consecutive pages (DRAM banks) of one tensor
        const auto read_half = [&](const auto& acc, uint32_t u) {
            for (uint32_t k = 0; k < d_tiles; ++k) {
                // [E, d, H]: a block's k rows are hidden_tiles apart; blocked [E, H / B, d, B]: the block is contiguous
                const uint32_t page = blocked_gate_up
                                          ? ((e * (hidden_tiles / block_tiles) + j) * d_tiles + k) * block_tiles
                                          : (e * d_tiles + k) * hidden_tiles + j * block_tiles;
                for (uint32_t h = 0; h < block_tiles; ++h) {
                    const uint32_t slot = (k * GU_WIDTH + 2 * h + u) * weight_tile_bytes;
                    noc.async_read(acc, cbgu, weight_tile_bytes, {.page_id = page + h}, {.offset_bytes = slot});
                }
            }
        };
        read_half(gate_acc, 0);
        read_half(up_acc, 1);
        noc.async_read_barrier();
        cbgu.push_back(GU_TILES);
        pc.add(4);
    };

    if (dealer && GROUPED) {
        hand_on(0, 0, 0, 0, 0);  // no units here
        // the dealer's scratch: its x row buffer (it computes no units): the unit list, the last batch's slice
        // boundaries (R + 1 words per expert), then a chunk of row ids
        constexpr uint32_t R = GROUP_RING > 0 ? GROUP_RING : 2;
        constexpr uint32_t B = BATCHES > 0 ? BATCHES : 1;
        constexpr uint32_t IDS_BYTES = 4096;
        constexpr uint32_t BND_BYTES = (num_experts * (R + 1) * 4 + 63) & ~63u;
        ASSERT(X_RM_BYTES > IDS_BYTES + BND_BYTES + 64 * 12);  // the host checks it (group mode)
        const uint32_t scratch = cbx.get_write_ptr();
        const uint32_t ids_scratch = scratch + X_RM_BYTES - IDS_BYTES;
        uint32_t* bnd = reinterpret_cast<uint32_t*>(ids_scratch - BND_BYTES);
        const uint32_t list_capacity = (X_RM_BYTES - IDS_BYTES - BND_BYTES) / (expert_dealer::kUnitWords * 4);
        constexpr uint32_t NB_ROWS = ROWS_PER_BATCH >= R ? ROWS_PER_BATCH : R;
        constexpr uint32_t T = NB_ROWS / R;  // tokens per slice
        // boundaries by slice of expert e's rows (its x row ids, in chunks); false if the ids are not increasing
        const auto scan = [&](uint32_t e, uint32_t* b) -> bool {
            const uint32_t n = expert_rows[e], first = expert_first[e];
            uint32_t next_s = 0, prev = 0;
            for (uint32_t r = 0; r < n; r += IDS_BYTES / 4 - 16) {
                const uint32_t chunk = n - r < IDS_BYTES / 4 - 16 ? n - r : IDS_BYTES / 4 - 16;
                const uint32_t first_byte = (first + r) * 4;
                const uint32_t start = first_byte & ~63u;
                uint32_t nbytes = (first_byte - start + chunk * 4 + 63) & ~63u;
                nbytes = start + nbytes > row_index_bytes ? row_index_bytes - start : nbytes;
                noc.async_read(
                    row_index_acc,
                    CoreLocalMem<uint32_t>(ids_scratch),
                    nbytes,
                    {.page_id = 0, .offset_bytes = start},
                    {});
                noc.async_read_barrier();
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t* ids =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_scratch + (first_byte - start));
                for (uint32_t k = 0; k < chunk; ++k) {
                    const uint32_t id = ids[k];
                    if (r + k > 0 && id < prev) {
                        return false;
                    }
                    prev = id;
                    const uint32_t s = (id % NB_ROWS) / T;
                    while (next_s <= s && next_s <= R) {
                        b[next_s++] = r + k;
                    }
                }
            }
            while (next_s <= R) {
                b[next_s++] = n;
            }
            return true;
        };
        const uint32_t sem_l1 = NUM_SIGNAL > 0 ? get_semaphore(SIGNAL_SEM) : 0;
        expert_dealer::deal<unit_tiles, R, B>(
            slots_l1,
            num_cores,
            box_l1,
            scratch,
            list_capacity,
            bnd,
            expert_tiles,
            expert_rows,
            expert_batch,
            num_experts,
            RING_INDEX,
            scan,
            [&](uint32_t g) {
                // group g's rows have all landed: one increment on every consumer core, in group order
                for (uint32_t c = 0; c < NUM_SIGNAL; ++c) {
                    const uint32_t xy = get_common_arg_val<uint32_t>(8 + c);
                    noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem_l1), 1);
                }
                if constexpr (PROF) {  // slots 9 + g (g < 7): group g reported, cycles from the kernel start
                    if (g < 7) {
                        pc.c[9 + g] = expert_prof::now() - pc.c[0];
                    }
                }
            });
        noc_async_atomic_barrier();
        pc.end();
        if constexpr (PROF) {
            EXPERT_PROF_EMIT(pc);
        }
        return;
    }
    if (dealer) {
        hand_on(0, 0, 0, 0, 0);  // no units here
        work_queue::deal(slots_l1, num_cores, box_l1, work_queue::count_units<unit_tiles>(expert_tiles, num_experts));
        if constexpr (BATCHES > 0) {
            // each batch's rows all written: slot 11 + b (b < 4) the time from the kernel start (profiling)
            uint32_t units[BATCHES > 0 ? BATCHES : 1];
            for (uint32_t b = 0; b < BATCHES; ++b) {
                units[b] = work_queue::count_units<unit_tiles>(expert_tiles, num_experts, expert_batch, b);
            }
            work_queue::wait_batches(slots_l1, num_cores, units, BATCHES, [&](uint32_t b) {
                if constexpr (PROF) {
                    if (b < 4) {
                        pc.c[11 + b] = expert_prof::now() - pc.c[0];
                    }
                }
            });
        }
        pc.end();
        if constexpr (PROF) {
            EXPERT_PROF_EMIT(pc);
        }
        return;
    }

    // A unit taken from the queue: local expert, first output row, row tiles, valid rows; its row ids in cb_row_ids.
    struct Unit {
        uint32_t e = 0, first = 0, mt = 0, rows = 0;
        volatile tt_l1_ptr uint32_t* ids = nullptr;
    };
    uint32_t local_next = 0;  // one core: no dealer, it takes every unit
    // Takes the next unit and hands it on; read_ids then reads its row ids (over the previous unit's: x gathered).
    const auto take = [&](Unit& u) -> bool {
        pc.mark();
        if constexpr (GROUPED) {
            // the dealer's reply is the unit: [seq, e | group << 16, first row in the expert, rows]
            volatile tt_l1_ptr uint32_t* r = client.take_reply();
            const uint32_t eg = r[1], row0 = r[2], rows = r[3];
            pc.add(3);
            if (eg == expert_dealer::kEnd) {
                return false;
            }
            u.e = eg & 0xFFFF;
            u.rows = rows;
            u.mt = (rows + 31) >> 5;
            u.first = expert_first[u.e] + row0;
            hand_on(u.e, u.first, u.mt, u.rows, eg >> 16);
            pc.count(8);
            pc.count(9, u.mt);
            return true;
        }
        uint32_t off = 0;
        if (!queue.at(num_cores > 1 ? client.take() : local_next++, u.e, off, u.mt)) {
            pc.add(3);
            return false;
        }
        pc.add(3);
        const uint32_t row0 = off * 32;
        u.rows = expert_rows[u.e] - row0 < u.mt * 32 ? expert_rows[u.e] - row0 : u.mt * 32;
        u.first = expert_first[u.e] + row0;
        hand_on(u.e, u.first, u.mt, u.rows, expert_batch[u.e]);
        pc.count(8);
        pc.count(9, u.mt);
        return true;
    };
    const auto read_ids = [&](Unit& u) {
        pc.mark();
        if constexpr (x_indexed) {
            // the unit's x row ids x_row_index[first ...], read from a 64-byte aligned start
            const uint32_t first_byte = u.first * 4;
            const uint32_t start = first_byte & ~63u;
            uint32_t nbytes = (first_byte - start + u.rows * 4 + 63) & ~63u;
            nbytes = start + nbytes > row_index_bytes ? row_index_bytes - start : nbytes;
            noc.async_read(
                row_index_acc, CoreLocalMem<uint32_t>(ids_l1), nbytes, {.page_id = 0, .offset_bytes = start}, {});
            noc.async_read_barrier();
            invalidate_l1_cache();
            u.ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1 + (first_byte - start));
        }
        pc.add(5);
    };
    // the tail gate: open once the gathering's workers have all signalled (non-blocking check / blocking wait)
    bool tail_open = TAIL_GATE_COUNT == 0;
    const auto tail_ready = [&]() -> bool {
        if constexpr (TAIL_GATE_COUNT > 0) {
            if (!tail_open) {
                invalidate_l1_cache();
                tail_open = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(TAIL_GATE_SEM)) >=
                            TAIL_GATE_COUNT;
            }
        }
        return tail_open;
    };
    const auto wait_tail = [&]() {
        if constexpr (TAIL_GATE_COUNT > 0) {
            if (!tail_open) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(TAIL_GATE_SEM)), TAIL_GATE_COUNT);
                tail_open = true;
            }
        }
    };
    // whether a unit (its ids read) starts in x_tail (an expert's rows are of one head: all in x or all in x_tail)
    [[maybe_unused]] const auto needs_tail = [&](const Unit& u) -> bool {
        if constexpr (TAIL_GATE_COUNT > 0 && x_indexed) {
            return u.rows > 0 && u.ids[0] >= x_head_rows && u.ids[0] < x_rows;
        }
        return false;
    };
    // Row tile m of the unit's x rows, gathered into cb_x_rm.
    const auto gather_x = [&](const Unit& u, uint32_t m) {
        pc.mark();
        cbx.reserve_back(d_tiles);
        pc.add(6);
        const uint32_t l1 = cbx.get_write_ptr();
        const uint32_t left = u.rows - m * 32;
        const uint32_t valid = left < 32 ? left : 32;
        for (uint32_t r = 0; r < valid; ++r) {
            const uint32_t id = x_indexed ? u.ids[m * 32 + r] : u.first + m * 32 + r;
            if (id >= x_rows) {  // out-of-range row id: not read (its output row is garbage)
                continue;
            }
            if (TAIL_GATE_COUNT > 0 && x_head_rows < x_rows && id >= x_head_rows) {
                wait_tail();
            }
            if (x_head_rows >= x_rows || id < x_head_rows) {
                noc.async_read(
                    x_acc,
                    CoreLocalMem<uint32_t>(l1 + r * ROW_BYTES),
                    ROW_BYTES,
                    {.page_id = id / x_page_rows, .offset_bytes = (id % x_page_rows) * ROW_BYTES},
                    {});
            } else {
                const uint32_t tail_id = id - x_head_rows;
                noc.async_read(
                    x_tail_acc,
                    CoreLocalMem<uint32_t>(l1 + r * ROW_BYTES),
                    ROW_BYTES,
                    {.page_id = tail_id / x_page_rows, .offset_bytes = (tail_id % x_page_rows) * ROW_BYTES},
                    {});
            }
        }
        noc.async_read_barrier();
        cbx.push_back(d_tiles);
        pc.add(7);
    };

    if constexpr (!PREFETCH) {
        Unit u;
        while (true) {
            // a unit is taken when its first weight block has room (the compute is near the end of its previous unit)
            pc.mark();
            cbgu.reserve_back(GU_TILES);
            pc.add(2);
            if (!take(u)) {
                break;
            }
            read_gate_up(u.e, FIRST_BLOCK);
            read_ids(u);
            for (uint32_t m = 0; m < u.mt; ++m) {
                gather_x(u, m);
            }
            for (uint32_t j = 1; j < NUM_BLOCKS; ++j) {
                read_gate_up(u.e, FIRST_BLOCK + j);
            }
        }
    } else {
        // Prefetch: the next unit is taken once the current unit's first weight block is read, and its x rows are
        // gathered between the current unit's later weight blocks (cb_x_rm frees as the compute tilizes the current
        // unit at its start), so at a unit boundary the compute finds the next unit's x rows and first block ready.
        Unit units[2];
        uint32_t cur = 0;
        bool have = take(units[cur]);
        if (have) {
            read_ids(units[cur]);
            for (uint32_t m = 0; m < units[cur].mt; ++m) {
                gather_x(units[cur], m);
            }
        }
        while (have) {
            const Unit& u = units[cur];
            Unit& nx = units[cur ^ 1];
            bool next = false;
            uint32_t gathered = 0;
            const uint32_t per_block = NUM_BLOCKS > 1 ? (unit_tiles + NUM_BLOCKS - 2) / (NUM_BLOCKS - 1) : unit_tiles;
            for (uint32_t j = 0; j < NUM_BLOCKS; ++j) {
                read_gate_up(u.e, FIRST_BLOCK + j);
                if (j == 0) {
                    next = take(nx);
                    if (next) {
                        read_ids(nx);
                    }
                }
                // (a unit in x_tail before the tail gate opens: gathered after this unit's blocks, not between them)
                if (next && (!needs_tail(nx) || tail_ready())) {
                    for (uint32_t i = 0; i < per_block && gathered < nx.mt; ++i) {
                        gather_x(nx, gathered++);
                    }
                }
            }
            while (next && gathered < nx.mt) {
                gather_x(nx, gathered++);
            }
            have = next;
            cur ^= 1;
        }
    }
    hand_on(0, 0, 0, 0, 0);  // no more units
    client.finish();
    pc.end();
    if constexpr (PROF) {
        pc.count(10, unit_tiles);
        EXPERT_PROF_EMIT(pc);
    }
}
