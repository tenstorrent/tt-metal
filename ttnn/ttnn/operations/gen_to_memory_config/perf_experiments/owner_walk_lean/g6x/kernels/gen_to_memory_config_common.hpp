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
constexpr auto src_args = TensorAccessorArgs<12>();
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

// ---------------------------------------------------------------------------------------------------------------
// owner_walk_lean experiment (perf_experiments/owner_walk_lean). Compiled only when the host sets G6X_WALK; without
// it this header is the op's own. Bypassed helper: the TensorAccessor shard_pages() iterator of the owned side and
// its per-page get_noc_addr() of the remote side. Mechanism: the owned shard's slots sit back to back in this
// core's L1 from the buffer base (slot = r * owned_shard_w + c; shard_in_bank is 0 because every core holds at most
// one shard), so the host hands the owner its rectangle and the kernel addresses its slots by adding page_size. The
// remote side is addressed through its accessor per page / per run, or (interleaved remote) by an incremental
// (bank, offset) walk over the firmware bank tables, the same tables InterleavedAddrGen reads.
//
// Extra compile-time args, appended after the target TensorAccessorArgs:
//   X+0 tensor_cols      pages per row of the flattened padded tile grid
//   X+1 owned_shard_w    slots per row of the owned shard (target shard for pull, source shard for push)
//   X+2 remote_shard_w   pages per row of the remote side's shard; 0 = the remote side is interleaved
// Per-core runtime args, one group of 4 per mover (mover m reads words 4m..4m+3):
//   rows, cols, first_page, first_slot   rows == 0: this mover owns nothing
// ---------------------------------------------------------------------------------------------------------------
#if defined(G6X_WALK)
namespace g6x {

constexpr uint32_t WALK_LEAN = 1;             // lean owned walk; remote via its accessor, one transfer per page
constexpr uint32_t WALK_LEAN_INC = 2;         // + incremental bank walk when the remote side is interleaved
constexpr uint32_t WALK_COALESCE = 3;         // op's shard_pages walk; one transfer per run contiguous on both sides
constexpr uint32_t WALK_LEAN_COALESCE = 4;    // lean_inc + one transfer per run contiguous on both sides
constexpr uint32_t WALK_LEAN_RUNS = 5;        // lean_inc + sharded remote addressed once per run, one transfer per page
constexpr uint32_t WALK_LEAN_RUNS_STATE = 6;  // lean_runs with stateful one-packet issue inside a run
constexpr uint32_t WALK_LEAN_ROT = 7;         // lean, each row's walk rotated to start at column (owner % cols)
constexpr uint32_t mode = G6X_WALK;

constexpr uint32_t X = g6::dst_args.next_compile_time_args_offset();
constexpr uint32_t tensor_cols = get_compile_time_arg_val(X + 0);
constexpr uint32_t owned_shard_w = get_compile_time_arg_val(X + 1);
constexpr uint32_t remote_shard_w = get_compile_time_arg_val(X + 2);

struct Rect {
    uint32_t rows;
    uint32_t cols;
    uint32_t first_page;
    uint32_t first_slot;
};

FORCE_INLINE Rect my_rect() {
    constexpr uint32_t a = 4 * g6::mover_index;
    return {
        get_arg_val<uint32_t>(a),
        get_arg_val<uint32_t>(a + 1),
        get_arg_val<uint32_t>(a + 2),
        get_arg_val<uint32_t>(a + 3)};
}

// Page p of an interleaved buffer: bank p % nb at base + (p / nb) * page_size + bank offset. Walks pages in order
// (next) and rows in steps of tensor_cols (next_row) with adds and compares only.
template <bool DRAM>
struct BankWalk {
    static constexpr uint32_t nb = DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    static constexpr uint32_t row_bank = tensor_cols % nb;
    static constexpr uint32_t row_off = (tensor_cols / nb) * g6::page_size;
    uint32_t bank;
    uint32_t off;  // base + (p / nb) * page_size

    FORCE_INLINE BankWalk(uint32_t base, uint32_t page) : bank(page % nb), off(base + (page / nb) * g6::page_size) {}

    FORCE_INLINE uint64_t addr() const {
        return noc_address_backend::bank_address<DRAM>(
            bank, off + interleaved_addr_gen::get_bank_offset<DRAM>(bank), noc_index);
    }
    FORCE_INLINE void next() {
        if (++bank == nb) {
            bank = 0;
            off += g6::page_size;
        }
    }
    FORCE_INLINE void next_row() {
        bank += row_bank;
        off += row_off;
        if (bank >= nb) {
            bank -= nb;
            off += g6::page_size;
        }
    }
};

// One NoC transfer between this core's L1 and a remote address: pull = read into local, push = write from local.
template <bool PULL>
FORCE_INLINE void xfer_page(uint64_t remote, uint32_t local) {
#if defined(G6X_SINK)
    g6::sink(remote, local);
    return;
#endif
    if constexpr (PULL) {
        noc_async_read<g6::page_size>(remote, local, g6::page_size);
    } else {
        noc_async_write<g6::page_size>(local, remote, g6::page_size);
    }
}

template <bool PULL>
FORCE_INLINE void xfer(uint64_t remote, uint32_t local, uint32_t bytes) {
#if defined(G6X_SINK)
    g6::sink(remote, local + bytes);
    return;
#endif
    if constexpr (PULL) {
        noc_async_read(remote, local, bytes);
    } else {
        noc_async_write(local, remote, bytes);
    }
}

// Merges transfers contiguous on both sides into one; flush() issues the open one.
template <bool PULL>
struct RunMerge {
    uint64_t remote = 0;
    uint32_t local = 0;
    uint32_t bytes = 0;

    FORCE_INLINE void add(uint64_t r, uint32_t l, uint32_t n) {
        if (bytes != 0 && r == remote + bytes && l == local + bytes) {
            bytes += n;
            return;
        }
        flush();
        remote = r;
        local = l;
        bytes = n;
    }
    FORCE_INLINE void flush() {
        if (bytes != 0) {
            xfer<PULL>(remote, local, bytes);
        }
    }
};

// The owner walk of pull_shard (PULL) / push_shard (!PULL): every page of this mover's rectangle of the owned
// shard, owned slot by arithmetic from owned_base, remote page through `remote` (accessor) or a bank walk.
template <bool PULL, typename Remote>
FORCE_INLINE void owner_walk(const Remote& remote, uint32_t remote_base, uint32_t owned_base) {
    const Rect rect = my_rect();
    if (rect.rows == 0) {
        return;
    }
    constexpr uint32_t slot_row_bytes = owned_shard_w * g6::page_size;
    uint32_t row_slot = owned_base + rect.first_slot * g6::page_size;
    uint32_t row_page = rect.first_page;
    constexpr bool remote_sharded = remote_shard_w != 0;
    if constexpr (mode == WALK_LEAN_ROT) {
        // Bank stagger: owners whose rows start on the same bank start their walks on different columns.
        const uint32_t rot = (rect.first_page / rect.cols) % rect.cols;
        for (uint32_t r = 0; r < rect.rows; ++r) {
            uint32_t c = rot;
            for (uint32_t i = 0; i < rect.cols; ++i) {
                xfer_page<PULL>(remote.get_noc_addr(row_page + c), row_slot + c * g6::page_size);
                if (++c == rect.cols) {
                    c = 0;
                }
            }
            row_page += tensor_cols;
            row_slot += slot_row_bytes;
        }
    } else if constexpr (!remote_sharded && mode != WALK_LEAN) {
        // Interleaved remote: pages of one row sit in consecutive banks, so no two transfers merge.
        BankWalk<Remote::DSpec::is_dram> row(remote_base, row_page);
        for (uint32_t r = 0; r < rect.rows; ++r) {
            BankWalk<Remote::DSpec::is_dram> page = row;
            uint32_t slot = row_slot;
            for (uint32_t c = 0; c < rect.cols; ++c) {
                xfer_page<PULL>(page.addr(), slot);
                page.next();
                slot += g6::page_size;
            }
            row.next_row();
            row_slot += slot_row_bytes;
        }
    } else if constexpr (remote_sharded && mode == WALK_LEAN_COALESCE) {
        // Sharded remote: a run of a row stays inside one remote shard row, so it is contiguous there; runs of
        // consecutive rows merge when both sides continue (full-width shards).
        RunMerge<PULL> merge;
        const uint32_t first_col = rect.first_page % tensor_cols;
        for (uint32_t r = 0; r < rect.rows; ++r) {
            for (uint32_t c = 0; c < rect.cols;) {
                constexpr uint32_t rsw = remote_shard_w != 0 ? remote_shard_w : 1;  // branch is dead when 0
                const uint32_t to_edge = rsw - (first_col + c) % rsw;
                const uint32_t run = rect.cols - c < to_edge ? rect.cols - c : to_edge;
                merge.add(remote.get_noc_addr(row_page + c), row_slot + c * g6::page_size, run * g6::page_size);
                c += run;
            }
            row_page += tensor_cols;
            row_slot += slot_row_bytes;
        }
        merge.flush();
    } else if constexpr (remote_sharded && (mode == WALK_LEAN_RUNS || mode == WALK_LEAN_RUNS_STATE)) {
        // Sharded remote: one accessor lookup per run (a run of a row stays inside one remote shard row, so its
        // pages are back to back there), then one page-sized transfer per page: several transfers in flight
        // move faster than one long one (measured: a 16 KB self-read takes ~1.7x the time of 8 x 2 KB reads).
        const uint32_t first_col = rect.first_page % tensor_cols;
        constexpr uint32_t rsw = remote_shard_w != 0 ? remote_shard_w : 1;
        for (uint32_t r = 0; r < rect.rows; ++r) {
            uint32_t slot = row_slot;
            for (uint32_t c = 0; c < rect.cols;) {
                const uint32_t to_edge = rsw - (first_col + c) % rsw;
                const uint32_t run = rect.cols - c < to_edge ? rect.cols - c : to_edge;
                const uint64_t addr = remote.get_noc_addr(row_page + c);
                if constexpr (mode == WALK_LEAN_RUNS_STATE) {
                    uint32_t lo = static_cast<uint32_t>(addr);
                    if constexpr (PULL) {
                        noc_async_read_one_packet_set_state(addr, g6::page_size);
                        for (uint32_t k = 0; k < run; ++k, lo += g6::page_size, slot += g6::page_size) {
                            noc_async_read_one_packet_with_state(lo, slot);
                        }
                    } else {
                        noc_async_write_one_packet_set_state(addr, g6::page_size);
                        for (uint32_t k = 0; k < run; ++k, lo += g6::page_size, slot += g6::page_size) {
                            noc_async_write_one_packet_with_state(slot, lo);
                        }
                    }
                } else {
                    uint64_t a = addr;
                    for (uint32_t k = 0; k < run; ++k, a += g6::page_size, slot += g6::page_size) {
                        xfer_page<PULL>(a, slot);
                    }
                }
                c += run;
            }
            row_page += tensor_cols;
            row_slot += slot_row_bytes;
        }
    } else {
        // Remote through its accessor, one transfer per page.
        for (uint32_t r = 0; r < rect.rows; ++r) {
            uint32_t slot = row_slot;
            for (uint32_t c = 0; c < rect.cols; ++c) {
                xfer_page<PULL>(remote.get_noc_addr(row_page + c), slot);
                slot += g6::page_size;
            }
            row_page += tensor_cols;
            row_slot += slot_row_bytes;
        }
    }
}

}  // namespace g6x
#endif
