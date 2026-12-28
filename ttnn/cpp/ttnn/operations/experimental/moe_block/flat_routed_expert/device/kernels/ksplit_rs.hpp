// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Down K-split: the team's reduce-scatter, polled from the down core's NCRISC (down_weight_reader.cpp, NoC 0) so
// its writes do not queue behind the h chain on the BRISC's NoC 1. Member s of a k-member team sends the partials of
// member t's owned columns (CB 17: row tiles x team columns, bf16) into slot s of landing buffer v % depth of member t
// (CB 18), then bumps t's arrival count of that buffer; a buffer is reused once every member freed it (free count of
// that buffer). Arrivals and frees are counted per buffer: a fast member's count for one sub-block must not stand in
// for a slow member's of another.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "flat_options.hpp"

template <uint32_t ks, uint32_t rows>
struct TeamReduceScatter {
    static constexpr uint32_t ow = flat_options::down_out_columns, tcols = flat_options::down_team_columns;
    static constexpr uint32_t rsd = flat_options::reduce_depth, part_cb = 17, red_cb = 18, trid = 7;
    static constexpr uint32_t owners = flat_options::down_rs_owners;
    static constexpr bool is_owner = flat_options::down_rs_owner;
    static constexpr uint32_t part_tiles = rows * tcols;
    uint32_t member = 0, red_addr = 0, mates[ks] = {}, num_v = 0;
    static constexpr uint32_t arr_ids[] = {flat_options::reduce_arrived_sem, flat_options::reduce_arrived_sem1};
    static constexpr uint32_t free_ids[] = {flat_options::reduce_free_sem, flat_options::reduce_free_sem1};
    uint32_t sent = 0, pub = 0, cons = 0;
    bool pending = false;

    static volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t id) {
        return dataflow_kernel_lib::addr_to_l1_ptr(get_semaphore(id));
    }
    uint64_t mate(uint32_t t, uint32_t addr) const { return get_noc_addr(mates[t] >> 16, mates[t] & 0xFFFF, addr); }
    void init(uint32_t arg0, uint32_t n) {
        num_v = n;
        member = moe_block_args::arg(arg0);
        for (uint32_t t = 0; t < ks; ++t) {
            mates[t] = moe_block_args::arg(arg0 + 1 + t);
        }
        red_addr = moe_block_args::arg(arg0 + 1 + ks);
    }
    // Each landing contains 64 BF16 tiles. Eight senders fill the first 32
    // tiles. The partner delivers a contiguous column at the start of the rest.
    static constexpr uint32_t half = ks * rows, block = 2 * half, tile = 2048;
    static constexpr uint32_t relay_id = flat_options::reduce_relay_sem;
    static constexpr uint32_t relay_trid = 6, relay_cb = 16;
    static_assert(ks == 1 || (ks == 8 && rsd == 2 && owners == 4 && rows == 4 && ow == 2 && tcols == ks));
    static_assert(ks == 1 || flat_options::h_buffers == 4);
    uint32_t relay = 0, entry = 0, sub = 0;
    bool relaying = false, half_published = false;
    bool done() const { return sent >= num_v && cons >= num_v && (is_owner || relay >= num_v); }

    void poll(const ExpertSchedule& schedule) {
        invalidate_l1_cache();
        if constexpr (!is_owner) {
            if (!relaying && relay < num_v && cb_pages_available_at_front(relay_cb, rows)) {
                // Sending the input partials for v already required credit for v at every reducer.
                const uint32_t dst = red_addr + ((relay % rsd) * block + half) * tile;
                noc_async_write_one_packet_with_trid(
                    get_read_ptr(relay_cb),
                    mate(member - owners, dst),
                    rows * tile,
                    relay_trid,
                    write_cmd_buf,
                    noc_index,
                    NOC_UNICAST_WRITE_VC);
                relaying = true;
            }
            if (relaying && noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
                ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, relay_trid)) {
                noc_semaphore_inc(mate(member - owners, get_semaphore(relay_id)), 1);
                cb_pop_front(relay_cb, rows);
                ++relay;
                relaying = false;
            }
        }
        if (!pending && sent < num_v && cb_pages_available_at_front(part_cb, part_tiles) &&
            (sent < rsd || *sem_ptr(free_ids[sent % rsd]) >= ks * (sent / rsd))) {
            const uint32_t src = get_read_ptr(part_cb);
            const bool last = sub + 1 == schedule.sub_blocks[entry];
            const uint32_t active = last ? last_sub_block_row_tiles(schedule, entry) : rows;
            if (last) {
                ++entry;
                sub = 0;
            } else {
                ++sub;
            }
            const uint32_t slot = red_addr + ((sent % rsd) * block + member * rows) * tile;
            for (uint32_t i = 0; i < ks; ++i) {
                const uint32_t t = (i + member) % ks;
                noc_async_write_one_packet_with_trid(
                    src + t * rows * tile,
                    mate(t, slot),
                    active * tile,
                    trid,
                    write_cmd_buf,
                    noc_index,
                    NOC_UNICAST_WRITE_VC);
            }
            pending = true;
        }
        if (pending && noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
            ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, trid)) {
            for (uint32_t t = 0; t < ks; ++t) {
                noc_semaphore_inc(mate(t, get_semaphore(arr_ids[sent % rsd])), 1);
            }
            cb_pop_front(part_cb, part_tiles);
            ++sent;
            pending = false;
        }
        if (!half_published && pub < num_v && pub - cons < rsd &&
            *sem_ptr(arr_ids[pub % rsd]) >= ks * (pub / rsd + 1)) {
            if constexpr (is_owner) {
                cb_push_back(red_cb, half);
                half_published = true;
            } else {
                cb_push_back(red_cb, block);
                ++pub;
            }
        }
        if constexpr (is_owner) {
            if (half_published && *sem_ptr(relay_id) > pub) {
                cb_push_back(red_cb, half);
                half_published = false;
                ++pub;
            }
        }
        const uint32_t need = (rsd - (pub - cons) + 1) * block - (half_published ? half : 0);
        if (cons < pub && cb_pages_reservable_at_back(red_cb, need)) {
            for (uint32_t t = 0; t < ks; ++t) {
                noc_semaphore_inc(mate(t, get_semaphore(free_ids[cons % rsd])), 1);
            }
            ++cons;
        }
    }
};
