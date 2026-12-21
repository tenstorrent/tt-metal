// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// LAB down K-split: the team's reduce-scatter, polled from the down core's NCRISC (down_weight_reader.cpp, NoC 0) so
// its writes do not queue behind the h chain on the BRISC's NoC 1. Member s of a k-member team sends the partials of
// member t's owned columns (CB 17: row tiles x team columns, bf16) into slot s of landing buffer v % depth of member t
// (CB 18), then bumps t's arrival count of that buffer; a buffer is reused once every member freed it (free count of
// that buffer). Arrivals and frees are counted per buffer: a fast member's count for one sub-block must not stand in
// for a slow member's of another.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "flat_options.hpp"

template <uint32_t ks, uint32_t rows>
struct TeamReduceScatter {
    static constexpr uint32_t ow = flat_options::down_out_columns, tcols = flat_options::down_team_columns;
    static constexpr uint32_t rsd = flat_options::reduce_depth, part_cb = 17, red_cb = 18, trid = 7;
    static constexpr uint32_t owners = flat_options::down_rs_owners;
    static constexpr bool is_owner = flat_options::down_rs_owner;
    static constexpr uint32_t part_tiles = rows * tcols, slot_tiles = rows * ow, slot_bytes = slot_tiles * flat_options::partial_tile_bytes;
    static_assert(rsd >= 2 && rsd <= 3);
    uint32_t member = 0, red_addr = 0, mates[ks] = {}, num_v = 0;
    uint32_t arr_ids[3] = {}, free_ids[3] = {};
    uint32_t sent = 0, pub = 0, cons = 0;
    bool pending = false;

    static volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t id) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
    }
    uint64_t mate(uint32_t t, uint32_t addr) const { return get_noc_addr(mates[t] >> 16, mates[t] & 0xFFFF, addr); }
    void init(uint32_t arg0, uint32_t n) {
        num_v = n;
        member = moe_block_args::arg(arg0);
        for (uint32_t t = 0; t < ks; ++t) {
            mates[t] = moe_block_args::arg(arg0 + 1 + t);
        }
        red_addr = moe_block_args::arg(arg0 + 1 + ks);
        arr_ids[0] = flat_options::reduce_arrived_sem;
        arr_ids[1] = flat_options::reduce_arrived_sem1;
        arr_ids[2] = flat_options::reduce_arrived_sem2;
        free_ids[0] = flat_options::reduce_free_sem;
        free_ids[1] = flat_options::reduce_free_sem1;
        free_ids[2] = flat_options::reduce_free_sem2;
    }
    bool done() const { return sent >= num_v && (!is_owner || cons >= num_v); }
    // Compute consumes the local half directly from CB17. Read the producer
    // counter independent of UNPACK's local read pointer. A flight is < 2^15 tiles.
    bool ready() const {
        const auto observed = reg_read((uintptr_t)get_cb_tiles_received_ptr(part_cb));
        return uint16_t(observed - (sent + 1) * part_tiles) < 0x8000u;
    }
    void poll() {
        invalidate_l1_cache();
        constexpr uint32_t t = ow == 4 ? 1 : 0;
        if (!pending && sent < num_v && ready() &&
            (sent < rsd || *sem_ptr(free_ids[sent % rsd]) >= sent / rsd)) {
            constexpr uint32_t width = tcols - ow, offset = t == 0 ? 0 : 4;
            constexpr uint32_t bytes = width * flat_options::partial_tile_bytes;
            const uint32_t src = get_read_ptr(part_cb) + (sent % rsd) * part_tiles * flat_options::partial_tile_bytes;
            const uint64_t dst = mate(t, red_addr + (sent % rsd) * ks * rows * bytes);
            for (uint32_t r = 0; r < rows; ++r) {
                noc_async_write_one_packet_with_trid(
                    src + (r * tcols + offset) * flat_options::partial_tile_bytes, dst + r * bytes,
                    bytes, trid, write_cmd_buf, noc_index, NOC_UNICAST_WRITE_VC);
            }
            pending = true;
        }
        if (pending && noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
            ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, trid)) {
            noc_semaphore_inc(mate(t, get_semaphore(arr_ids[sent % rsd])), 1);
            ++sent;
            pending = false;
        }
        while (is_owner && pub < sent && pub - cons < rsd && *sem_ptr(arr_ids[pub % rsd]) >= (pub / rsd + 1)) {
            cb_push_back(red_cb, ks * slot_tiles);
            ++pub;
        }
        if (is_owner && cons < pub && cb_pages_reservable_at_back(red_cb, (rsd - (pub - cons) + 1) * ks * slot_tiles)) {
            noc_semaphore_inc(mate(t, get_semaphore(free_ids[cons % rsd])), 1);
            ++cons;
        }
    }
};
