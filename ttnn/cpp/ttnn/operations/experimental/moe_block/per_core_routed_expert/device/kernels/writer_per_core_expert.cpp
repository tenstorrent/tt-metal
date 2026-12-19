// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts, writer. Per unit the reader took (one page each, up to one with no row tiles): the down
// weight blocks of its expert (down_proj [E, H, d], block_tiles hidden rows each, read here so the two weight streams
// use both NoCs; the team's leader reads them from DRAM, the other members from the leader's circular buffer,
// expert_team.hpp), then each output tile-row (32 untilized bf16 rows) to output rows first + 32 m + r, valid rows
// only.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "expert_team.hpp"

void kernel_main() {
    constexpr uint32_t cb_down = get_named_compile_time_arg_val("cb_down");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan_writer");
    constexpr uint32_t d_tiles = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t weight_tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_x = get_named_compile_time_arg_val("grid_x");
    constexpr uint32_t team_size = get_named_compile_time_arg_val("team_size");
    constexpr uint32_t num_teams = get_named_compile_time_arg_val("num_teams");
    constexpr uint32_t sem_dn_ready = get_named_compile_time_arg_val("sem_dn_ready");
    constexpr uint32_t cb_routing = get_named_compile_time_arg_val("cb_routing");
    constexpr uint32_t routing_stride = get_named_compile_time_arg_val("routing_stride");
    constexpr uint32_t CORE_ARGS = 2;  // common args: down, output, then every core's NoC x | y << 16

    constexpr auto down_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW_BYTES = d_tiles * 32 * 2;
    constexpr uint32_t DN_TILES = block_tiles * d_tiles;
    constexpr uint32_t NUM_BLOCKS = hidden_tiles / block_tiles;

    const auto down_acc = TensorAccessor(down_args, get_common_arg_val<uint32_t>(0), weight_tile_bytes);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), ROW_BYTES);

    Noc noc;
    CircularBuffer cbdn(cb_down), cbo(cb_out), cbplan(cb_plan);
    // this core's team (expert_team.hpp; idle cores and the dealer get no units)
    const uint32_t me = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const uint32_t rank = me == 0 ? 0 : (me - 1) % team_size;
    const bool in_team = num_cores == 1 || (me >= 1 && me < 1 + num_teams * team_size);
    const uint32_t leader = num_cores == 1 ? 0 : me - rank;
    uint32_t members[team_size];
    for (uint32_t r = 0; r < team_size; ++r) {
        members[r] = in_team ? get_common_arg_val<uint32_t>(CORE_ARGS + leader + r) : 0;
    }
    // the down relay's done words, in the routing scratch after the work queue box (reader_per_core_expert.cpp)
    const uint32_t dn_done_l1 =
        expert_team::scratch<team_size>(CircularBuffer(cb_routing).get_write_ptr() + 6 * routing_stride).down_done;
    expert_team::Relay<team_size> relay(
        sem_dn_ready, dn_done_l1, cbdn.get_write_ptr(), DN_TILES * weight_tile_bytes, in_team && rank == 0);
    while (true) {
        cbplan.wait_front(1);
        invalidate_l1_cache();  // the unit page was written by the reader (another RISC)
        volatile tt_l1_ptr uint32_t* unit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_read_ptr());
        const uint32_t e = unit[0], first = unit[1], mt = unit[2], rows = unit[3], k = unit[4], p = unit[5];
        cbplan.pop_front(1);
        if (mt == 0) {
            break;
        }
        for (uint32_t j = 0; j < NUM_BLOCKS; ++j) {
            const uint32_t c = k * NUM_BLOCKS + j;
            if (rank != 0) {
                cbdn.reserve_back(DN_TILES);
                relay.fetch(c, members[0], rank, cbdn.get_write_ptr());
                cbdn.push_back(DN_TILES);
                continue;
            }
            if constexpr (team_size > 1) {
                relay.claim(c, p);
            }
            cbdn.reserve_back(DN_TILES);
            const uint32_t page = (e * hidden_tiles + j * block_tiles) * d_tiles;
            for (uint32_t i = 0; i < DN_TILES; ++i) {
                noc.async_read(
                    down_acc, cbdn, weight_tile_bytes, {.page_id = page + i}, {.offset_bytes = i * weight_tile_bytes});
            }
            noc.async_read_barrier();
            if constexpr (team_size > 1) {
                relay.publish(members, p);
            }
            cbdn.push_back(DN_TILES);
        }
        for (uint32_t m = 0; m < mt; ++m) {
            cbo.wait_front(d_tiles);
            const uint32_t left = rows - m * 32;
            const uint32_t valid = left < 32 ? left : 32;
            const uint32_t base = first + m * 32;
            for (uint32_t r = 0; r < valid; ++r) {
                noc.async_write(cbo, out_acc, ROW_BYTES, {.offset_bytes = r * ROW_BYTES}, {.page_id = base + r});
            }
            noc.async_write_barrier();
            cbo.pop_front(d_tiles);
        }
    }
    noc_async_atomic_barrier();
}
