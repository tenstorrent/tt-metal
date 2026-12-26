// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// LAB down K-split: the team's reduce-scatter, polled from the down core's NCRISC (down_weight_reader.cpp, NoC 0) so
// its writes do not queue behind the h chain on the BRISC's NoC 1. The team's columns are split over its first
// `owners` members (evenly, the first ones taking the remainder: FlatRoutedExpertPlan::down_out_offset / _count).
// For each sub-block v, member s writes its partials (CB 17: row tiles x team columns) of owner t's columns, for every
// owner t but itself, into its slot of landing buffer v % depth of t (CB 18: depth buffers of k - 1 slots, the other
// members in order), then bumps t's arrival count of that buffer. An owner's compute adds its own partials straight
// from CB 17. An owner that has consumed a buffer bumps that buffer's free count at every other member; a member
// reuses a buffer once all the other owners freed it. Arrivals and frees are counted per buffer: a fast member's count
// for one sub-block must not stand in for a slow member's of another.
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
    static constexpr uint32_t ptb = flat_options::partial_tile_bytes;
    static constexpr uint32_t part_tiles = rows * tcols, landing_tiles = (ks - 1) * rows * ow;  // (a landing buffer)
    static constexpr uint32_t out_count(uint32_t t) { return tcols / owners + (t < tcols % owners ? 1 : 0); }
    static constexpr uint32_t out_offset(uint32_t t) {
        return t * (tcols / owners) + (t < tcols % owners ? t : tcols % owners);
    }
    static_assert(rsd >= 2 && rsd <= 3);
    uint32_t member = 0, red_addr = 0, part_addr = 0, other_owners = 0, mates[ks] = {}, num_v = 0;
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
        part_addr = get_read_ptr(part_cb);  // (nothing popped yet)
        other_owners = owners - (is_owner ? 1 : 0);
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
        const uint32_t buffer = sent % rsd;
        if (!pending && sent < num_v && ready() &&
            (sent < rsd || *sem_ptr(free_ids[buffer]) >= other_owners * (sent / rsd))) {
            const uint32_t src = part_addr + buffer * part_tiles * ptb;
            for (uint32_t t = 0; t < owners; ++t) {
                if (t == member) {
                    continue;
                }
                const uint32_t bytes = out_count(t) * ptb, slot = member < t ? member : member - 1;
                const uint64_t dst = mate(t, red_addr + (buffer * (ks - 1) + slot) * rows * bytes);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t o = 0; o < ((flat_options::lab_flags & (1u << 28)) ? 1u : bytes); o += NOC_MAX_BURST_SIZE) {  // LABFREE2
                        noc_async_write_one_packet_with_trid(
                            src + (r * tcols + out_offset(t)) * ptb + o,
                            dst + r * bytes + o,
                            (flat_options::lab_flags & (1u << 28)) ? 64u : bytes - o < NOC_MAX_BURST_SIZE ? bytes - o : NOC_MAX_BURST_SIZE,
                            trid,
                            write_cmd_buf,
                            noc_index,
                            flat_options::rs_vc);
                    }
                }
            }
            pending = true;
        }
        if (pending && noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
            ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, trid)) {
            for (uint32_t t = 0; t < owners; ++t) {
                if (t != member) {
                    noc_semaphore_inc(mate(t, get_semaphore(arr_ids[buffer])), 1);
                }
            }
            if constexpr (!is_owner) {  // (an owner's compute frees its partials)
                cb_pop_front(part_cb, part_tiles);
            }
            ++sent;
            pending = false;
        }
        if constexpr (is_owner) {
            while (pub < sent && pub - cons < rsd && *sem_ptr(arr_ids[pub % rsd]) >= (ks - 1) * (pub / rsd + 1)) {
                cb_push_back(red_cb, landing_tiles);
                ++pub;
            }
            if (cons < pub && cb_pages_reservable_at_back(red_cb, (rsd - (pub - cons) + 1) * landing_tiles)) {
                for (uint32_t t = 0; t < ks; ++t) {
                    if (t != member) {
                        noc_semaphore_inc(mate(t, get_semaphore(free_ids[cons % rsd])), 1);
                    }
                }
                ++cons;
            }
        }
    }
};
