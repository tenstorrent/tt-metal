// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, regime sharded_in_place: what the reader and the writer share (add_program_artifacts.py,
// _sharded_artifacts). A cluster's block is its whole resident shard of the shard group's spec: num_tiles (S)
// tiles in the shard's row-major tile order, ring slot i = shard tile i, NEO t of C taking slots t, t+C, ...
//
// - A borrowed ring IS the tensor's shard: the DM end only credits it, num_tiles / C entries to each NEO's tile
//   counter (explicit sync; push_back / pop_front post to one counter and step to the next).
// - A streamed ring is filled or drained through the tensor's accessor: shard tile i of the cluster whose shard
//   starts at tile (row0, col0) of the 2D tile view is page (row0 + i / shard_cols) * Wt + col0 + i % shard_cols.
// - A batched streamed ring (host knob IN_PLACE_BATCH_STREAM) is streamed the same way in one batch by one
//   explicit-sync thread: the ring is fresh and holds the whole shard, num_tiles entries, so slot i (shard tile i,
//   NEO i % C's entry i / C of the STRIDED ring) lies i entries past slot 0 and is used once. Every transfer is
//   issued at once, tagged with the user transaction id 0, one barrier; each NEO's counter is credited once. No
//   per-entry interrupt on DM0 and no implicit-sync flush at kernel exit.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"

namespace add_shard {

// The producer end of a borrowed ring: this thread's C / threads tile counters, num_tiles / C entries each.
// A borrowed ring's producer end, raw. The DataflowBuffer object is still built (its
// constructor's dfb_ensure_ready stays), then the hart posts each of its C / threads tile counters S / C entries back
// to back with overlay::fast_llk_intf_inc_posted, what push_back does for an explicit-sync STRIDED ring. Bypassed:
// DataflowBuffer::reserve_back (a free-space read of the counter: the producer's firmware reset it for this program and
// the fresh borrowed ring holds exactly S / C a counter, so it waits for nothing) and push_back's cursor step and
// counter rotation (a modulo between the posts; state no later call of this kernel reads). The count per NEO is the
// ring's entry count (g_dfb_interface[ring].num_entries = S, written by this hart's firmware, cached) instead of the
// runtime arg num_tiles (an uncached load before the first post). DataflowBuffer has no post of a known-free count to
// every counter of the hart.
template <class Ring>
inline void credit_produced(Ring& ring, uint32_t, uint32_t C, uint32_t threads) {
    const LocalDFBInterface& ri = g_dfb_interface[ring.get_id()];
    const uint32_t per_neo = ri.num_entries / C;  // a borrowed ring holds the shard: S entries
    for (uint32_t k = 0; k < C / threads; ++k) {
        const dfb::PackedTileCounter p = ri.tc_slots[k].packed_tile_counter;
        overlay::fast_llk_intf_inc_posted(dfb::get_tensix_id(p), dfb::get_counter_id(p), per_neo);
    }
}

// The consumer end of a borrowed ring: the entries the NEOs packed into the shard are retired, not moved.
template <class Ring>
inline void retire_consumed(Ring& ring, uint32_t num_tiles, uint32_t C, uint32_t threads) {
    const uint32_t per_neo = num_tiles / C;
    for (uint32_t k = 0; k < C / threads; ++k) {
        ring.wait_front(per_neo);
        ring.pop_front(per_neo);
    }
}

// Calls f(page) for the shard tiles first, first + step, ... below num_tiles, in that order.
template <class F>
inline void for_each_page(
    uint32_t num_tiles,
    uint32_t first,
    uint32_t step,
    uint32_t row0,
    uint32_t col0,
    uint32_t shard_cols,
    uint32_t Wt,
    F&& f) {
    uint32_t r = first / shard_cols;
    uint32_t c = first % shard_cols;
    for (uint32_t i = first; i < num_tiles; i += step) {
        f((row0 + r) * Wt + col0 + c);
        c += step;
        while (c >= shard_cols) {
            c -= shard_cols;
            ++r;
        }
    }
}

// The NoC (cached) view of a ring address a DM kernel reads from get_write_ptr() / get_read_ptr().
inline uint32_t noc_l1(uint32_t addr) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    if (addr >= MEM_L1_UNCACHED_BASE) {
        addr -= MEM_L1_UNCACHED_BASE;
    }
#endif
    return addr;
}

// The producer end of a batched streamed ring: the whole shard read into the fresh ring, then num_tiles / C
// entries credited to each of the C NEO counters (this kernel has one thread).
template <class Ring, class Acc>
inline void read_batched(
    const Noc& noc,
    Ring& ring,
    const Acc& acc,
    uint32_t num_tiles,
    uint32_t C,
    uint32_t row0,
    uint32_t col0,
    uint32_t shard_cols,
    uint32_t Wt) {
    const uint32_t per_neo = num_tiles / C;
    const uint32_t entry = ring.get_entry_size();
    ring.reserve_back(per_neo);  // NEO 0's counter of the fresh ring: its write pointer is slot 0
    const uint32_t slot0 = noc_l1(ring.get_write_ptr());
    uint32_t slot = slot0;
    for_each_page(num_tiles, 0, 1, row0, col0, shard_cols, Wt, [&](uint32_t page) {
        noc.async_read<NocOptions::TXN_ID>(
            acc, CoreLocalMem<uint32_t>(slot), entry, {.page_id = page}, {}, {.trid = 0});
        slot += entry;
    });
    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 0});
    ring.push_back(per_neo);
    for (uint32_t k = 1; k < C; ++k) {  // the other NEOs' slots are filled already: reserve returns at once
        ring.reserve_back(per_neo);
        ring.push_back(per_neo);
    }
}

// The consumer end of a batched streamed ring: NEO by NEO, wait for its share, write its entries (slots k, k + C,
// ... of the fresh ring) to their pages, retire them; one barrier before the kernel returns. An entry is retired
// before its write has landed: the ring holds the whole shard, so the NEO never packs into a slot twice.
template <class Ring, class Acc>
inline void write_batched(
    const Noc& noc,
    Ring& ring,
    const Acc& acc,
    uint32_t num_tiles,
    uint32_t C,
    uint32_t row0,
    uint32_t col0,
    uint32_t shard_cols,
    uint32_t Wt) {
    const uint32_t per_neo = num_tiles / C;
    const uint32_t entry = ring.get_entry_size();
    for (uint32_t k = 0; k < C; ++k) {
        ring.wait_front(per_neo);
        uint32_t slot = noc_l1(ring.get_read_ptr());  // NEO k's first entry: slot k
        for_each_page(num_tiles, k, C, row0, col0, shard_cols, Wt, [&](uint32_t page) {
            noc.async_write<NocOptions::TXN_ID>(
                CoreLocalMem<uint32_t>(slot), acc, entry, {}, {.page_id = page}, {.trid = 0});
            slot += C * entry;
        });
        ring.pop_front(per_neo);
    }
    noc.async_write_barrier<NocOptions::TXN_ID>({.trid = 0});
}

}  // namespace add_shard
