// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared argument layout and block-ownership helpers of the gen_to_memory_config movers.
//
// Compile-time args (identical layout for both kernels; the host writes them in this order):
//   0 walk                  WALK_SHARD (owned shard) | WALK_BANK (owned L1 bank stripe) | WALK_BOUNCE
//   1 page_size             bytes per tile page, equal on both sides
//   2 num_pages             P, pages of the flattened padded tile grid
//   3 movers_per_owner      RISCs sharing one owner's block (owner walks only)
//   4 mover_index           this RISC's share of the owner's block, < movers_per_owner
//   5 cb_bounce_pages       bounce staging CB (bounce walk only)
//   6 bounce_block_pages    pages per bounce block (bounce walk only)
//   7 bounce_write_run_pages  cap on pages per bounce write; 0 = the whole run contiguous in the target
//   8 bounce_order          BOUNCE_PAGE_ORDER | BOUNCE_STORAGE_ORDER (bounce walk only)
//   9 bounce_read_coalesce  0 = one bounce read per page; 1 = one read per run of pages contiguous in the source
//  10 bounce_stage_pages    pages of cb_bounce_stage, through which a coalesced strided (interleaved) source is
//                           reordered; 0 = no stage, so a strided source reads one page per NoC read
//  11 cb_bounce_stage       reader-private staging of a strided source (bounce walk only)
//  12 bank_lookup           [pbb variant] LOOKUP_ACCESSOR (baseline: get_noc_addr + is_local per bank) |
//                           LOOKUP_TABLE (scan the firmware l1_bank_to_noc_xy table for this core's node key) |
//                           LOOKUP_HINT (host-given bank id, RT arg 0, checked against the table; scan on mismatch)
//  13 pull_split            [pbb variant] SPLIT_ALTERNATE (stripe pages alternate between movers) |
//                           SPLIT_SHARE (mover 0 takes the first share/256 of the stripe, RT arg 1; mover 1 the rest)
//  14 pull_window_chunk     [pbb variant] 0 = every read of the stripe in flight at once (baseline); C > 0 = pages
//                           per transaction id, at most pull_window_trids ids (C * trids pages) in flight per mover
//  15 pull_window_trids     [pbb variant] transaction ids of the window ring (1..15)
//  16.. source TensorAccessorArgs, then target TensorAccessorArgs
// Common runtime args: 0 source base address, 1 target base address.
// Per-core runtime args: WALK_SHARD: [owned_shard_id]; WALK_BANK: none;
//   WALK_BOUNCE: [first, core_pages, rotation], first = a page id (page order) or a target storage slot (target
//   order); rotation (page order) is where the walk starts inside [first, first + core_pages).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// Stage zones, compiled in only when the host sets G6_ZONES (descriptor knob STAGE_ZONES). Under the device
// profiler a recorded zone costs about 51 cycles of the RISC that runs it, and the kernel span reports that
// cost (about 80 ns on an owner kernel, a large share of a sub-microsecond call). Without the profiler the
// macro is empty either way.
#if defined(G6_ZONES)
#define G6_ZONE(name) DeviceZoneScopedN(name)
#else
#define G6_ZONE(name) ((void)0)
#endif

namespace g6 {

constexpr uint32_t WALK_SHARD = 0;
constexpr uint32_t WALK_BANK = 1;
constexpr uint32_t WALK_BOUNCE = 2;
constexpr uint32_t NO_SHARD = 0xFFFFFFFFu;
constexpr uint32_t NO_BANK = 0xFFFFFFFFu;
// Bounce walks: page ids [first, first + core_pages), or core_pages pages of the target's storage from slot first.
constexpr uint32_t BOUNCE_PAGE_ORDER = 0;
constexpr uint32_t BOUNCE_STORAGE_ORDER = 1;
constexpr uint32_t LOOKUP_ACCESSOR = 0;
constexpr uint32_t LOOKUP_TABLE = 1;
constexpr uint32_t LOOKUP_HINT = 2;
constexpr uint32_t LOOKUP_HINT_TRUSTED = 3;  // check-only variant: the host hint, unchecked (proves the host map)
constexpr uint32_t SPLIT_ALTERNATE = 0;
constexpr uint32_t SPLIT_SHARE = 1;

constexpr uint32_t walk = get_compile_time_arg_val(0);
constexpr uint32_t page_size = get_compile_time_arg_val(1);
constexpr uint32_t num_pages = get_compile_time_arg_val(2);
constexpr uint32_t movers_per_owner = get_compile_time_arg_val(3);
constexpr uint32_t mover_index = get_compile_time_arg_val(4);
constexpr uint32_t cb_bounce_pages = get_compile_time_arg_val(5);
constexpr uint32_t bounce_block_pages = get_compile_time_arg_val(6);
constexpr uint32_t bounce_write_run_pages = get_compile_time_arg_val(7);
constexpr uint32_t bounce_order = get_compile_time_arg_val(8);
constexpr bool bounce_read_coalesce = get_compile_time_arg_val(9) != 0;
constexpr uint32_t bounce_stage_pages = get_compile_time_arg_val(10);
constexpr uint32_t cb_bounce_stage = get_compile_time_arg_val(11);
constexpr uint32_t bank_lookup = get_compile_time_arg_val(12);
constexpr uint32_t pull_split = get_compile_time_arg_val(13);
constexpr uint32_t pull_window_chunk = get_compile_time_arg_val(14);
constexpr uint32_t pull_window_trids = get_compile_time_arg_val(15);
constexpr auto src_args = TensorAccessorArgs<16>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

static_assert(walk <= WALK_BOUNCE, "unknown walk");
static_assert(movers_per_owner >= 1 && mover_index < movers_per_owner, "mover_index out of range");
static_assert(bounce_order <= BOUNCE_STORAGE_ORDER, "unknown bounce order");
static_assert(bank_lookup <= LOOKUP_HINT_TRUSTED, "unknown bank lookup");
static_assert(pull_split <= SPLIT_SHARE, "unknown pull split");
static_assert(pull_window_chunk == 0 || (pull_window_trids >= 1 && pull_window_trids <= 15), "window trids 1..15");

struct Slice {
    uint32_t begin;
    uint32_t end;
};

// This mover's contiguous share of [0, n): contiguity keeps transfers coalescible within a shard.
FORCE_INLINE Slice mover_slice(uint32_t n) {
    const uint32_t per_mover = (n + movers_per_owner - 1) / movers_per_owner;
    const uint32_t begin = mover_index * per_mover < n ? mover_index * per_mover : n;
    const uint32_t end = begin + per_mover < n ? begin + per_mover : n;
    return {begin, end};
}

// The L1 bank this core holds, found by matching each bank's NoC node to our own. The allocator places
// one bank per compute core and shuffles the ids, and no host binding exposes the map; banks past P
// own no page, so the scan stops there.
template <typename Banked>
FORCE_INLINE uint32_t find_own_bank(const Banked& banked) {
    constexpr uint32_t scan_end = num_pages < NUM_L1_BANKS ? num_pages : NUM_L1_BANKS;
    for (uint32_t bank = 0; bank < scan_end; ++bank) {
        if (noc_address_backend::is_local(banked.get_noc_addr(bank), noc_index)) {
            return bank;
        }
    }
    return NO_BANK;
}

// [pbb variant b] This core's key in the firmware's L1 bank table. The interleaved accessor builds a bank's NoC
// address as l1_bank_to_noc_xy[noc][bank] << NOC_ADDR_COORD_SHIFT | offset (noc_address_backend::bank_address),
// and is_local() compares the node bits of that address with my_x / my_y. self_address(0) carries exactly our
// node bits and nothing else, so table[bank] == own_bank_key()  <=>  is_local(get_noc_addr(bank)): the same
// predicate as find_own_bank, without the offset load, the 64-bit shift and the field extraction per bank.
FORCE_INLINE uint32_t own_bank_key() {
    return static_cast<uint32_t>(noc_address_backend::self_address(0, noc_index) >> NOC_ADDR_COORD_SHIFT);
}

// [pbb variant b] find_own_bank over the firmware table directly: one 16-bit load and compare per bank.
FORCE_INLINE uint32_t find_own_bank_table() {
    constexpr uint32_t scan_end = num_pages < NUM_L1_BANKS ? num_pages : NUM_L1_BANKS;
    const uint32_t key = own_bank_key();
    const bank_noc_xy_t* table = l1_bank_to_noc_xy[noc_index];
#pragma GCC unroll 4
    for (uint32_t bank = 0; bank < scan_end; ++bank) {
        if (table[bank] == key) {
            return bank;
        }
    }
    return NO_BANK;
}

// [pbb variant b] The host's bank id for this core (from the allocator's bank -> core map), checked against the
// firmware table in one load. Anything the check cannot confirm, a wrong hint or NO_BANK (the host places this
// core's bank at or past P), falls back to the table scan, so the host map decides only the speed, never a page.
// A NO_BANK core moves no page, so its scan (under 0.25 us for 110 banks) runs beside the page-owning cores' reads.
FORCE_INLINE uint32_t find_own_bank_hint(uint32_t hint) {
    if (hint < NUM_L1_BANKS && l1_bank_to_noc_xy[noc_index][hint] == own_bank_key()) {
        return hint;
    }
    return find_own_bank_table();
}

template <typename Banked>
FORCE_INLINE uint32_t own_bank(const Banked& banked, uint32_t hint) {
    if constexpr (bank_lookup == LOOKUP_ACCESSOR) {
        return find_own_bank(banked);
    } else if constexpr (bank_lookup == LOOKUP_TABLE) {
        return find_own_bank_table();
    } else if constexpr (bank_lookup == LOOKUP_HINT_TRUSTED) {
        return hint;
    } else {
        return find_own_bank_hint(hint);
    }
}

// Ablation stand-in for a stubbed transfer: keeps its address computation alive without touching the NoC.
FORCE_INLINE void sink(uint64_t noc_addr, uint32_t l1_addr) {
    asm volatile("" : : "r"(static_cast<uint32_t>(noc_addr)), "r"(static_cast<uint32_t>(noc_addr >> 32)), "r"(l1_addr));
}

// Local L1 address of a page that this core holds; the NoC address must name this core.
FORCE_INLINE uint32_t local_slot(uint64_t noc_addr) {
    ASSERT(noc_address_backend::is_local(noc_addr, noc_index));
    return noc_address_backend::extract_local_address(noc_addr);
}

// The page-order bounce walk, as page-id segments [begin, end): [first + rotation, first + count) then
// [first, first + rotation). The rotation staggers where movers start (bank_stagger), not what they move.
template <typename Fn>
FORCE_INLINE void for_each_page_segment(uint32_t first, uint32_t count, uint32_t rotation, Fn&& fn) {
    fn(first + rotation, first + count);
    if (rotation != 0) {
        fn(first, first + rotation);
    }
}

// Visits `count` pages of a sharded target in its storage order, starting at storage slot `slot_begin`
// (shard_id * shard_volume + slot in the shard): shard by shard, each shard's slots in order, skipping the
// slots of a ragged shard that lie past the tensor. fn gets each page (page_id(), noc_addr()). Consecutive
// pages of one shard are consecutive in its bank, which is what lets the bounce writer coalesce them.
template <typename Sharded, typename Fn>
FORCE_INLINE void for_each_storage_page(const Sharded& sharded, uint32_t slot_begin, uint32_t count, Fn&& fn) {
    const uint32_t shard_volume = sharded.dspec().shard_volume();
    uint32_t shard = slot_begin / shard_volume;
    uint32_t slot = slot_begin - shard * shard_volume;
    while (count != 0) {
        ASSERT(shard < sharded.dspec().num_shards());
        for (const auto& page : sharded.shard_pages(shard, slot, shard_volume)) {
            fn(page);
            if (--count == 0) {
                break;
            }
        }
        ++shard;
        slot = 0;
    }
}

}  // namespace g6
