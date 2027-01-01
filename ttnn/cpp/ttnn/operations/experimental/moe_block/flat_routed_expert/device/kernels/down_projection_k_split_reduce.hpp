// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The down projection K split's reduce (FlatRoutedExpertPlan::down_projection_k_split). For every sub-block each member
// of a team sends each member the partials of the columns that one reduces (CB 17 -> a slot a sender of landing buffer
// v % depth, CB 18) and bumps its arrival count of that buffer; the compute sums the slots (down_compute.cpp), and the
// buffer is reused once every member has freed it. Arrivals and frees are counted per buffer: a fast member's count for
// one sub-block must not stand in for a slow member's of another. Polled from the NCRISC (down_weight_reader.cpp, NoC
// 0), so the partials do not queue behind the h chain on NoC 1. With a relay a member reduces one column. A non-writer
// sends it on to its partner, behind the slots of the partner's landing buffer, from the BRISC (poll_relay, NoC 1).
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "flat_options.hpp"

template <uint32_t ks, uint32_t rows>
struct TeamReduceScatter {
    static constexpr uint32_t tcols = flat_options::down_team_columns, writers = flat_options::down_writers;
    static constexpr uint32_t rsd = flat_options::reduce_depth, part_cb = 17, red_cb = 18, trid = 7;
    static constexpr bool relays = flat_options::down_relays;
    // a writer that takes a relayed column: its landing buffer is published in two parts
    static constexpr bool takes_relay = relays && flat_options::down_writes_y;
    static constexpr uint32_t part_tiles = rows * tcols;
    // the columns member t reduces, and the first one's place among the partials
    static constexpr uint32_t reduced(uint32_t t) { return relays ? 1 : tcols / ks + (t < tcols % ks ? 1 : 0); }
    static constexpr uint32_t place(uint32_t t) {
        return relays ? t : t * (tcols / ks) + (t < tcols % ks ? t : tcols % ks);
    }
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
    static constexpr uint32_t slots = ks * rows * flat_options::down_reduced_columns;  // (tiles)
    static constexpr uint32_t landing(uint32_t slot_tiles) { return slot_tiles + (relays ? rows : 0); }
    static constexpr uint32_t block = landing(slots), tile = 2048;
    static constexpr uint32_t relay_id = flat_options::reduce_relay_sem;
    static constexpr uint32_t relay_trid = 6, relay_cb = 16;
    static_assert(ks == 1 || rsd == 2);
    static_assert(ks == 1 || rows * tile <= NOC_MAX_BURST_SIZE);  // (a relayed column: one packet)
    uint32_t relay = 0, entry = 0, sub = 0;
    bool relaying = false, slots_published = false;
    bool done() const { return sent >= num_v && cons >= num_v; }
    bool relay_done() const { return !relays || takes_relay || relay >= num_v; }

    // A non-writer's reduced column to its partner, polled from the BRISC (down_core_writer.cpp, NoC 1): the NCRISC's
    // NoC 0 carries the partials. Its transaction id is apart from the h chain's (1..3).
    void poll_relay() {
        if constexpr (relays && !takes_relay) {
            if (!relaying && relay < num_v && cb_pages_available_at_front(relay_cb, rows)) {
                // Sending the input partials for v already required credit for v at every reducer.
                const uint32_t dst = red_addr + ((relay % rsd) * block + slots) * tile;
                noc_async_write_one_packet_with_trid(
                    get_read_ptr(relay_cb),
                    mate(member - writers, dst),
                    rows * tile,
                    relay_trid,
                    write_cmd_buf,
                    noc_index,
                    NOC_UNICAST_WRITE_VC);
                relaying = true;
            }
            if (relaying && noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
                ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, relay_trid)) {
                noc_semaphore_inc(mate(member - writers, get_semaphore(relay_id)), 1);
                cb_pop_front(relay_cb, rows);
                ++relay;
                relaying = false;
            }
        }
    }

    void poll(const ExpertSchedule& schedule) {
        invalidate_l1_cache();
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
            for (uint32_t i = 0; i < ks; ++i) {
                const uint32_t t = (i + member) % ks, n = reduced(t);
                const uint32_t slot = red_addr + ((sent % rsd) * landing(ks * rows * n) + member * rows * n) * tile;
                const uint32_t from = src + place(t) * rows * tile;
                const uint64_t to = mate(t, slot);
                const uint32_t bytes = (n == 1 ? active : n * rows) * tile;  // (one column: only the rows with tokens)
                for (uint32_t o = 0; o < bytes; o += NOC_MAX_BURST_SIZE) {
                    noc_async_write_one_packet_with_trid(
                        from + o,
                        to + o,
                        bytes - o < NOC_MAX_BURST_SIZE ? bytes - o : NOC_MAX_BURST_SIZE,
                        trid,
                        write_cmd_buf,
                        noc_index,
                        NOC_UNICAST_WRITE_VC);
                }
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
        if (!slots_published && pub < num_v && pub - cons < rsd &&
            *sem_ptr(arr_ids[pub % rsd]) >= ks * (pub / rsd + 1)) {
            if constexpr (takes_relay) {
                cb_push_back(red_cb, slots);
                slots_published = true;
            } else {
                cb_push_back(red_cb, block);
                ++pub;
            }
        }
        if constexpr (takes_relay) {
            if (slots_published && *sem_ptr(relay_id) > pub) {
                cb_push_back(red_cb, block - slots);
                slots_published = false;
                ++pub;
            }
        }
        const uint32_t need = (rsd - (pub - cons) + 1) * block - (slots_published ? slots : 0);
        if (cons < pub && cb_pages_reservable_at_back(red_cb, need)) {
            for (uint32_t t = 0; t < ks; ++t) {
                noc_semaphore_inc(mate(t, get_semaphore(free_ids[cons % rsd])), 1);
            }
            ++cons;
        }
    }
};
