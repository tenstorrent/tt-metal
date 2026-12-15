// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The work queue in group order (for a consumer that runs beside the experts, e.g. a fused combine + ring
// reduce-scatter): the dealer builds the unit list itself and replies with the unit, [seq, e | group << 16, first row
// within the expert, rows]. Groups: batches 0 .. B - 2 (e.g. heads) one group each, units largest first as the
// plain queue deals them; batch B - 1 split by the ring reduce-scatter's steps i = 0 .. R / 2 (slices
// ring_index + R / 2 -+ i, as combine_order.hpp), one group per step, its units never crossing a slice boundary.
// A row's slice: its x row id's token t = id % rows_per_head, slice t / (rows_per_head / R); an expert's rows are in
// increasing x row id (checked: an expert whose ids are not is put whole in the last group).
// The writers count each finished unit per group on the dealer (work_queue.hpp); the dealer reports groups strictly in
// order once all their units have landed, checking between its sweeps of the request slots (so a group is reported
// while later groups are still dealt).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "work_queue.hpp"

namespace expert_dealer {

constexpr uint32_t kEnd = 0xFFFFFFFFu;
constexpr uint32_t kUnitWords = 3;

template <uint32_t R, uint32_t B>
struct Groups {
    static constexpr uint32_t G = (B - 1) + (R / 2 + 1);
    static constexpr uint32_t slices(uint32_t i) { return (i == 0 || i == R / 2) ? 1 : 2; }
    // the j-th slice of the last batch's step i (j = 0: the forward workers', 1: the backward workers')
    static uint32_t slice(uint32_t ring_index, uint32_t i, uint32_t j) {
        return (ring_index + R / 2 + (j == 0 ? R - i : i)) % R;
    }
};

// The unit list in L1 (kUnitWords words per unit: e | group << 16, first row in the expert, rows).
template <uint32_t unit_tiles>
class List {
public:
    List(uint32_t l1, uint32_t capacity) : p_(reinterpret_cast<uint32_t*>(l1)), cap_(capacity) {}

    // rows [row0, row0 + rows) of expert e for group g, cut into units of at most unit_tiles row tiles
    void add(uint32_t e, uint32_t row0, uint32_t rows, uint32_t g, uint32_t* group_units) {
        for (uint32_t r = 0; r < rows; r += unit_tiles * 32) {
            const uint32_t n = rows - r < unit_tiles * 32 ? rows - r : unit_tiles * 32;
            ASSERT(n_ < cap_);
            uint32_t* u = p_ + n_ * kUnitWords;
            u[0] = e | (g << 16);
            u[1] = row0 + r;
            u[2] = n;
            ++n_;
            ++group_units[g];
        }
    }
    void add_unit(uint32_t e, uint32_t row0, uint32_t rows, uint32_t g, uint32_t* group_units) {
        ASSERT(n_ < cap_);
        uint32_t* u = p_ + n_ * kUnitWords;
        u[0] = e | (g << 16);
        u[1] = row0;
        u[2] = rows;
        ++n_;
        ++group_units[g];
    }
    uint32_t size() const { return n_; }
    const uint32_t* at(uint32_t i) const { return p_ + i * kUnitWords; }

private:
    uint32_t* p_;
    uint32_t cap_;
    uint32_t n_ = 0;
};

// The dealer in group order. Returns when every group has been reported (on_done(g), in order).
// scan(e, bnd): the boundaries of the last batch's expert e by slice (bnd[0 .. R], rows within the expert); returns
// false if its ids are not increasing.
template <uint32_t unit_tiles, uint32_t R, uint32_t B, typename Scan, typename OnDone>
void deal(
    uint32_t slots_l1,
    uint32_t num_cores,
    uint32_t box_l1,
    uint32_t list_l1,
    uint32_t list_capacity,
    uint32_t* bnd_l1,  // R + 1 words per expert
    const uint32_t* tiles,
    const uint32_t* rows,
    const uint32_t* batch,
    uint32_t num_experts,
    uint32_t ring_index,
    Scan&& scan,
    OnDone&& on_done) {
    using Gr = Groups<R, B>;
    uint32_t group_units[Gr::G];
    for (uint32_t g = 0; g < Gr::G; ++g) {
        group_units[g] = 0;
    }
    List<unit_tiles> list(list_l1, list_capacity);
    // batches 0 .. B - 2: the plain queue's order (largest first) within each batch
    {
        work_queue::Units<unit_tiles> units(tiles, num_experts, batch, B);  // batch by batch
        uint32_t e = 0, off = 0, mt = 0;
        for (uint32_t i = 0; units.at(i, e, off, mt); ++i) {
            if (batch[e] + 1 < B) {
                const uint32_t row0 = off * 32;
                const uint32_t n = rows[e] - row0 < mt * 32 ? rows[e] - row0 : mt * 32;
                list.add_unit(e, row0, n, batch[e], group_units);
            }
        }
    }
    const uint32_t head_units = list.size();

    // the last batch: scanned one expert per sweep of the request slots while the other batches are dealt
    uint32_t scan_e = 0;
    bool built = false;
    const auto scan_one = [&]() {
        while (scan_e < num_experts && batch[scan_e] != B - 1) {
            ++scan_e;
        }
        if (scan_e < num_experts) {
            uint32_t* b = bnd_l1 + scan_e * (R + 1);
            if (!scan(scan_e, b)) {
                b[0] = kEnd;  // not increasing: the whole expert goes to the last group
            }
            ++scan_e;
            return;
        }
        // every expert scanned: the units group by group
        for (uint32_t i = 0; i <= R / 2; ++i) {
            const uint32_t g = (B - 1) + i;
            for (uint32_t j = 0; j < Gr::slices(i); ++j) {
                const uint32_t s = Gr::slice(ring_index, i, j);
                for (uint32_t e = 0; e < num_experts; ++e) {
                    if (batch[e] != B - 1 || rows[e] == 0) {
                        continue;
                    }
                    const uint32_t* b = bnd_l1 + e * (R + 1);
                    if (b[0] == kEnd) {
                        if (i == R / 2 && j == 0) {
                            list.add(e, 0, rows[e], g, group_units);
                        }
                        continue;
                    }
                    if (b[s + 1] > b[s]) {
                        list.add(e, b[s], b[s + 1] - b[s], g, group_units);
                    }
                }
            }
        }
        built = true;
    };

    // groups are reported while dealing, strictly in order, once every unit of the group has landed; a group's unit
    // count is final once it is listed (batches 0 .. B - 2 up front, the last batch's groups once built)
    const uint32_t done_l1 = slots_l1 + work_queue::done_offset(num_cores);
    uint32_t reported = 0;
    const auto report = [&]() {
        const uint32_t listed = built ? Gr::G : B - 1;
        while (reported < listed) {
            volatile tt_l1_ptr uint32_t* count =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_l1 + reported * work_queue::kRecordBytes);
            invalidate_l1_cache();
            if (count[0] < group_units[reported]) {
                return;
            }
            on_done(reported++);
        }
    };

    const uint32_t replies_l1 = slots_l1 + num_cores * work_queue::kRecordBytes;
    uint32_t next = 0;
    uint32_t ended = 0;
    while (ended + 1 < num_cores) {
        report();
        if (!built) {
            scan_one();
        }
        for (uint32_t w = 1; w < num_cores; ++w) {
            volatile tt_l1_ptr uint32_t* req =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots_l1 + w * work_queue::kRecordBytes);
            volatile tt_l1_ptr uint32_t* rep =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(replies_l1 + w * work_queue::kRecordBytes);
            invalidate_l1_cache();
            const uint32_t seq = req[0];
            if (seq != rep[0] + 1) {
                continue;
            }
            if (next >= head_units) {
                while (!built) {  // the last batch's units are needed now
                    scan_one();
                }
            }
            const uint32_t xy = req[1];
            if (next < list.size()) {
                const uint32_t* u = list.at(next++);
                rep[1] = u[0];
                rep[2] = u[1];
                rep[3] = u[2];
            } else {
                rep[1] = kEnd;
                ++ended;
            }
            rep[0] = seq;
            asm volatile("fence" ::: "memory");
            noc_async_write(
                replies_l1 + w * work_queue::kRecordBytes,
                get_noc_addr(xy & 0xFFFF, xy >> 16, box_l1),
                work_queue::kRecordBytes);
        }
    }
    noc_async_write_barrier();
    while (!built) {
        scan_one();
    }
    while (reported < Gr::G) {
        report();
    }
}

}  // namespace expert_dealer
