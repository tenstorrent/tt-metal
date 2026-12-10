// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared argument layout and block-ownership helpers of the gen_to_memory_config movers.
// reshard_l1_route experiment copy: CT args 12..14 added (shard_runs, owned_shard_w_tiles, tensor_cols_tiles),
// accessor args moved to 15; owner walks take RT args [owned_shard_id, first_page, rows, cols].
// Raw dataflow (no kernel_lib helper): the run walk below bypasses nothing a helper offers; the op moves bytes.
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
//  12.. source TensorAccessorArgs, then target TensorAccessorArgs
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
constexpr uint32_t shard_runs = get_compile_time_arg_val(12);
constexpr uint32_t owned_shard_w_tiles = get_compile_time_arg_val(13);
constexpr uint32_t tensor_cols_tiles = get_compile_time_arg_val(14);
constexpr bool noc_plan = get_compile_time_arg_val(15) != 0;
constexpr auto src_args = TensorAccessorArgs<16>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

static_assert(walk <= WALK_BOUNCE, "unknown walk");
static_assert(movers_per_owner >= 1 && mover_index < movers_per_owner, "mover_index out of range");
static_assert(bounce_order <= BOUNCE_STORAGE_ORDER, "unknown bounce order");

struct Slice {
    uint32_t begin;
    uint32_t end;
};

// This mover's contiguous share of [0, n): contiguity keeps transfers coalescible within a shard.
FORCE_INLINE Slice mover_slice(uint32_t n) {
    if constexpr (noc_plan) {
        return {0, n};  // NoC plan: both movers walk the whole shard and pick runs by the host's per-run NoC mask
    }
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

// Ablation stand-in for a stubbed transfer: keeps its address computation alive without touching the NoC.
FORCE_INLINE void sink(uint64_t noc_addr, uint32_t l1_addr) {
    asm volatile("" : : "r"(static_cast<uint32_t>(noc_addr)), "r"(static_cast<uint32_t>(noc_addr >> 32)), "r"(l1_addr));
}

// Local L1 address of a page that this core holds; the NoC address must name this core.
FORCE_INLINE uint32_t local_slot(uint64_t noc_addr) {
    ASSERT(noc_address_backend::is_local(noc_addr, noc_index));
    return noc_address_backend::extract_local_address(noc_addr);
}

// Visits this mover's slots [slice.begin, slice.end) of the owned shard (rows x cols valid pages starting at page id
// first_page) as runs: fn(remote_noc_addr, local_l1_addr, pages), each run contiguous in one row of the owned shard and
// on the remote side (remote.num_contiguous_pages when its page stride is 1, else one page). One remote address
// computation per run instead of one per page; slots of a ragged shard past the tensor are skipped.
template <typename Owned, typename Remote, typename Fn>
FORCE_INLINE void for_each_shard_run(
    const Owned& owned,
    const Remote& remote,
    uint32_t shard_id,
    uint32_t first_page,
    uint32_t rows,
    uint32_t cols,
    Slice slice,
    Fn&& fn) {
#ifdef G6_ABLATE_WALK
    return;
#endif
    const uint32_t base = local_slot(owned.get_shard_noc_addr(shard_id));
    const bool remote_runs = remote.contiguous_page_stride() == 1;
    [[maybe_unused]] uint32_t run_index = 0;
    uint32_t slot = slice.begin;
    while (slot < slice.end) {
        const uint32_t i = slot / owned_shard_w_tiles;
        const uint32_t j = slot - i * owned_shard_w_tiles;
        if (i >= rows) {
            break;
        }
        if (j >= cols) {
            slot = (i + 1) * owned_shard_w_tiles;
            continue;
        }
        const uint32_t row_end =
            i * owned_shard_w_tiles + cols < slice.end ? i * owned_shard_w_tiles + cols : slice.end;
        const uint32_t page = first_page + i * tensor_cols_tiles + j;
        const uint32_t run = remote_runs ? remote.num_contiguous_pages(page, page + (row_end - slot)) : 1;
        if constexpr (noc_plan) {
            // RT args 4.. hold the plan's mask: bit i set = run i on NoC1, clear = NoC0; each mover issues its own
            // NoC's runs.
            const uint32_t bit = (get_arg_val<uint32_t>(4 + (run_index >> 5)) >> (run_index & 31)) & 1;
            ++run_index;
            if (bit != noc_index) {
                slot += run;
                continue;
            }
        }
        fn(remote.get_noc_addr(page), base + slot * page_size, run);
        slot += run;
    }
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
