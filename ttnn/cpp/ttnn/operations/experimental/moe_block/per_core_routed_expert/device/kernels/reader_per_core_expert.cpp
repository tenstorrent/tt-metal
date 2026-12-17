// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts, reader. Per unit (this core's share of a team unit, expert_team.hpp): its gate / up blocks,
// and between them the next unit's x rows (prefetch, see below). A block is per k tile [gate h0, up h0, gate h1, up
// h1, ...] (gate / up blocked [E, H / B, d, B]: a block is contiguous); the team's leader reads it from DRAM, the other
// members from the leader's circular buffer. x is moe_pack_rows's packing (1024 / d rows a page), its rows past x's
// own in x_tail. The writer reads down the same way.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/assert.h"
#include "work_queue.hpp"
#include "expert_team.hpp"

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
    constexpr uint32_t unit_tiles = get_named_compile_time_arg_val("unit_tiles");
    // the work queue (work_queue.hpp): the dealer core, its slots, the cores (row-major logical index)
    constexpr uint32_t dealer_x = get_named_compile_time_arg_val("dealer_x");
    constexpr uint32_t dealer_y = get_named_compile_time_arg_val("dealer_y");
    constexpr uint32_t cb_queue = get_named_compile_time_arg_val("cb_queue");
    constexpr uint32_t grid_x = get_named_compile_time_arg_val("grid_x");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t max_rows = get_named_compile_time_arg_val("max_rows");
    // the row words: common args after the 8 buffers and the num_cores core coordinates (one program serves every
    // row count; get_dynamic_runtime_args rewrites them on a cache hit)
    constexpr uint32_t rows_arg = 8 + num_cores;
    const uint32_t x_rows = get_common_arg_val<uint32_t>(rows_arg);
    const uint32_t out_rows = get_common_arg_val<uint32_t>(rows_arg + 1);
    const uint32_t x_head_rows = get_common_arg_val<uint32_t>(rows_arg + 2);  // rows in x; the rest: x_tail
    const uint32_t row_index_bytes = get_common_arg_val<uint32_t>(rows_arg + 3);
    constexpr uint32_t weight_tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
    constexpr uint32_t routing_stride = get_named_compile_time_arg_val("routing_stride");  // bytes per table
    // teams (expert_team.hpp): team_size cores each (1: every core alone), num_teams of them
    constexpr uint32_t team_size = get_named_compile_time_arg_val("team_size");
    constexpr uint32_t num_teams = get_named_compile_time_arg_val("num_teams");
    constexpr uint32_t sem_gu_ready = get_named_compile_time_arg_val("sem_gu_ready");
    constexpr uint32_t sem_fwd = get_named_compile_time_arg_val("sem_fwd");
    constexpr uint32_t sem_ack = get_named_compile_time_arg_val("sem_ack");
    constexpr uint32_t CORE_ARGS = 8;  // common args: the buffers, then every core's NoC x | y << 16

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto counts_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto gate_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto row_index_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto x_tail_args = TensorAccessorArgs<row_index_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW_BYTES = d_tiles * 32 * 2;  // one bf16 row of x
    constexpr uint32_t x_page_rows = 32 / d_tiles;    // rows per 2 KB page of x
    constexpr uint32_t GU_WIDTH = 2 * block_tiles;
    constexpr uint32_t GU_TILES = d_tiles * GU_WIDTH;
    constexpr uint32_t NUM_BLOCKS = hidden_tiles / block_tiles;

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
    if (dealer) {
        work_queue::clear_slots(slots_l1, num_cores);
    }

    // routing tables: counts [G], offsets [G], local -> global ids [E]; then per local expert rows, first row, tiles;
    // then this core's work queue box (2 records), its team inbox (kRing records), forward source (1 record) and the
    // gate / up and down relays' done words (team_size each, expert_team.hpp)
    cbrouting.reserve_back(1);
    const uint32_t routing_l1 = cbrouting.get_write_ptr();
    const uint32_t box_l1 = routing_l1 + 6 * routing_stride;
    const expert_team::Scratch team_l1 = expert_team::scratch<team_size>(box_l1);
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
    for (uint32_t e = 0; e < num_experts; ++e) {
        const uint32_t g = global_id[e];
        const uint32_t c = g < num_global_experts ? counts[g] : 0;
        const uint32_t first = g < num_global_experts ? offsets[g] : 0;
        const uint32_t room = first < out_rows ? out_rows - first : 0;  // rows past the output are dropped
        const uint32_t cap = room < max_rows ? room : max_rows;
        const uint32_t rows = c < cap ? c : cap;
        expert_rows[e] = rows;
        expert_first[e] = first;
        expert_tiles[e] = (rows + 31) >> 5;
    }
    // team units: at most team_size unit_tiles row tiles of one expert
    constexpr uint32_t team_tiles = team_size * unit_tiles;
    work_queue::Units<team_tiles> queue(expert_tiles, num_experts);
    // this core's team: its rank, the members' NoC x | y << 16 (rank 0: the leader)
    const uint32_t rank = me == 0 ? 0 : (me - 1) % team_size;
    const bool in_team = num_cores == 1 || (me >= 1 && me < 1 + num_teams * team_size);
    const uint32_t leader = num_cores == 1 ? 0 : me - rank;
    uint32_t members[team_size];
    for (uint32_t r = 0; r < team_size; ++r) {
        members[r] = in_team ? get_common_arg_val<uint32_t>(CORE_ARGS + leader + r) : 0;
    }
    expert_team::Forward forward(sem_fwd, sem_ack, team_l1.inbox, team_l1.forward_src);
    // one unit page each for the compute and writer kernels: local expert, first output row, row tiles, valid rows,
    // team unit ordinal, participants besides the leader
    const auto hand_on = [&](uint32_t e, uint32_t first, uint32_t mt, uint32_t rows, uint32_t k, uint32_t p) {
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
            page[4] = k;
            page[5] = p;
        }
        asm volatile("fence" ::: "memory");  // the page's stores reach L1 before it is handed on
        cbplan.push_back(1);
        cbplanw.push_back(1);
    };
    cbids.reserve_back(1);
    const uint32_t ids_l1 = cbids.get_write_ptr();

    expert_team::Relay<team_size> relay(
        sem_gu_ready, team_l1.gate_up_done, cbgu.get_write_ptr(), GU_TILES * weight_tile_bytes, in_team && rank == 0);
    // block j of a unit (expert e, team unit ordinal k, p participants besides the leader)
    const auto read_gate_up = [&](uint32_t e, uint32_t j, uint32_t k, uint32_t p) {
        const uint32_t c = k * NUM_BLOCKS + j;
        if (rank != 0) {
            cbgu.reserve_back(GU_TILES);
            relay.fetch(c, members[0], rank, cbgu.get_write_ptr());
            cbgu.push_back(GU_TILES);
            return;
        }
        if constexpr (team_size > 1) {
            relay.claim(c, p);
        }
        cbgu.reserve_back(GU_TILES);
        // gate's tiles, then up's: consecutive reads go to consecutive pages (DRAM banks) of one tensor
        const auto read_half = [&](const auto& acc, uint32_t u) {
            for (uint32_t k = 0; k < d_tiles; ++k) {
                const uint32_t page = ((e * NUM_BLOCKS + j) * d_tiles + k) * block_tiles;
                for (uint32_t h = 0; h < block_tiles; ++h) {
                    const uint32_t slot = (k * GU_WIDTH + 2 * h + u) * weight_tile_bytes;
                    noc.async_read(acc, cbgu, weight_tile_bytes, {.page_id = page + h}, {.offset_bytes = slot});
                }
            }
        };
        read_half(gate_acc, 0);
        read_half(up_acc, 1);
        noc.async_read_barrier();
        if constexpr (team_size > 1) {
            relay.publish(members, p);
        }
        cbgu.push_back(GU_TILES);
    };

    if (dealer || !in_team) {
        hand_on(0, 0, 0, 0, 0, 0);  // no units here
        if (dealer) {  // the team leaders (slots 1, 1 + team_size, ...) request
            work_queue::deal(
                slots_l1,
                num_cores,
                box_l1,
                work_queue::count_units<team_tiles>(expert_tiles, num_experts),
                team_size,
                num_teams);
        }
        return;
    }
    // A unit: this core's share of a team unit: local expert, first output row, row tiles, valid rows, the team unit's
    // ordinal and participants besides the leader; its row ids in cb_row_ids.
    struct Unit {
        uint32_t e = 0, first = 0, mt = 0, rows = 0, k = 0, p = 0;
        volatile tt_l1_ptr uint32_t* ids = nullptr;
    };
    uint32_t local_next = 0;  // one core: no dealer, it takes every unit
    uint32_t ordinal = 0;     // the leader's team units so far
    // Takes the next unit with a share here (the leader forwards every team unit to its members) and hands it on:
    // TAKEN, or END past the last unit. A member that does not block returns NONE when no forward is waiting: it must
    // not wait for the next forward while it still has blocks of its current unit to read (the leader sends the next
    // forward only after it read the first block of a later unit, which needs this member's earlier blocks read).
    enum : uint32_t { NONE, TAKEN, END };
    const auto take = [&](Unit& u, bool block) -> uint32_t {
        while (true) {
            uint32_t index = 0, k = 0, off = 0, mt_team = 0;
            if (rank == 0) {
                index = num_cores > 1 ? client.take() : local_next++;
                k = ordinal++;
                forward.send(members, team_size, index, k);
            } else {
                if (!block && !forward.waiting()) {
                    return NONE;
                }
                index = forward.receive(members[0], k);
            }
            if (!queue.at(index, u.e, off, mt_team)) {
                return END;
            }
            uint32_t start = 0;
            expert_team::share<team_size>(mt_team, rank, start, u.mt);
            if (u.mt == 0) {
                continue;  // a small team unit: no share here
            }
            u.k = k;
            u.p = expert_team::participants<team_size>(mt_team);
            const uint32_t row0 = (off + start) * 32;
            u.rows = expert_rows[u.e] - row0 < u.mt * 32 ? expert_rows[u.e] - row0 : u.mt * 32;
            u.first = expert_first[u.e] + row0;
            hand_on(u.e, u.first, u.mt, u.rows, u.k, u.p);
            return TAKEN;
        }
    };
    // The unit's x row ids x_row_index[first ...], read from a 64-byte aligned start (over the previous unit's: its x
    // rows are gathered by then).
    const auto read_ids = [&](Unit& u) {
        const uint32_t first_byte = u.first * 4;
        const uint32_t start = first_byte & ~63u;
        uint32_t nbytes = (first_byte - start + u.rows * 4 + 63) & ~63u;
        nbytes = start + nbytes > row_index_bytes ? row_index_bytes - start : nbytes;
        noc.async_read(
            row_index_acc, CoreLocalMem<uint32_t>(ids_l1), nbytes, {.page_id = 0, .offset_bytes = start}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        u.ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1 + (first_byte - start));
    };
    // Row tile m of the unit's x rows, gathered into cb_x_rm.
    const auto gather_x = [&](const Unit& u, uint32_t m) {
        cbx.reserve_back(d_tiles);
        const uint32_t l1 = cbx.get_write_ptr();
        const uint32_t left = u.rows - m * 32;
        const uint32_t valid = left < 32 ? left : 32;
        for (uint32_t r = 0; r < valid; ++r) {
            const uint32_t id = u.ids[m * 32 + r];
            if (id >= x_rows) {  // out-of-range row id: not read (its output row is garbage)
                continue;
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
    };

    // The next unit is taken once the current unit's first weight block is read, and its x rows are gathered between
    // the current unit's later weight blocks (cb_x_rm frees as the compute tilizes the current unit at its start), so
    // at a unit boundary the compute finds the next unit's x rows and first block ready.
    constexpr uint32_t PER_BLOCK = NUM_BLOCKS > 1 ? (unit_tiles + NUM_BLOCKS - 2) / (NUM_BLOCKS - 1) : unit_tiles;
    Unit units[2];
    uint32_t cur = 0;
    uint32_t have = take(units[cur], true);
    if (have == TAKEN) {
        read_ids(units[cur]);
        for (uint32_t m = 0; m < units[cur].mt; ++m) {
            gather_x(units[cur], m);
        }
    }
    while (have == TAKEN) {
        const Unit& u = units[cur];
        Unit& nx = units[cur ^ 1];
        uint32_t next = NONE;
        uint32_t gathered = 0;
        for (uint32_t j = 0; j < NUM_BLOCKS; ++j) {
            read_gate_up(u.e, j, u.k, u.p);
            if (next == NONE) {  // the leader takes after the first block; a member once a forward is waiting
                next = take(nx, false);
                if (next == TAKEN) {
                    read_ids(nx);
                }
            }
            if (next == TAKEN) {
                for (uint32_t i = 0; i < PER_BLOCK && gathered < nx.mt; ++i) {
                    gather_x(nx, gathered++);
                }
            }
        }
        if (next == NONE) {
            next = take(nx, true);
            if (next == TAKEN) {
                read_ids(nx);
            }
        }
        while (next == TAKEN && gathered < nx.mt) {
            gather_x(nx, gathered++);
        }
        have = next;
        cur ^= 1;
    }
    hand_on(0, 0, 0, 0, 0, 0);  // no more units
    client.finish();
    noc_async_atomic_barrier();
}
