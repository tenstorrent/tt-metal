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
//  12 tensor_cols_tiles     pages per row of the flattened padded tile grid
//  13 owned_shard_w_tiles   slots per row of the owned shard (WALK_SHARD: target shard for pull, source for push)
//  14 remote_shard_w_tiles  WALK_SHARD with a sharded remote side: its shard width in tiles, and the walk moves one
//                           run per transfer (pages contiguous in the owned row and in one remote shard row);
//                           0 = one page per transfer
//  15 noc_plan              WALK_SHARD runs: 1 = the host chose a NoC per run (RT args 5.., bit i = run i on NoC1);
//                           every mover walks all runs and moves the runs of its own NoC
//  16 owner_rotate          WALK_SHARD pages: 1 = each row of the rectangle is walked from a rotated column, so owner
//                           k (RT arg 5) writes its first page to DRAM bank k mod NUM_DRAM_BANKS
//  17 pull_window_trids     WALK_BANK pull: 0 = every read of the stripe in flight at once; T = at most T reads in
//                           flight per mover, retired by transaction id
//  18 bounce_units          bounce walk: 0 = static split (RT args below); U = dynamic, the units [k *
//  bounce_block_pages,
//                           (k + 1) * bounce_block_pages) of the page range, k < U, claimed one by one from a shared
//                           counter, so a mover on fast NoC paths takes more of them than one on slow paths
//  19 counter_noc_x         dynamic bounce: NoC x of the core holding the claim counter (semaphore 0)
//  20 counter_noc_y         dynamic bounce: NoC y of that core
//  21 cb_bounce_ids         dynamic bounce: the claimed unit id of each block, reader -> writer (U = done)
//  22 run_address_at        WALK_SHARD runs: 0 = the remote address of a run comes from its accessor; A = from RT args
//                           A + 2 i (remote NoC x << 16 | y) and A + 2 i + 1 (byte offset in the remote shard), run i;
//                           page walks (unsharded remote): the same two words per page i of the mover's walk
//  23 run_cap_pages         WALK_SHARD runs: a run ends after this many pages at most (0 = at the remote shard edge
//                           only)
//  24 seg_count             owner / bank walks: 0 = whole pages; S = only S byte segments per page move (the face rows
//                           holding logical rows when shape[-2] < 32), same offsets on both sides
//  25..32                   (offset, length) of segments 0..3
//  33 seg_state             1 = segments go through the stateful one-packet path (coordinate and length set once)
//  34.. source TensorAccessorArgs, then target TensorAccessorArgs
// Common runtime args: 0 source base address, 1 target base address.
// Per-core runtime args of each mover kernel: WALK_SHARD: [cols, first_page, r0, c0, count, then the noc mask words
//   (noc_plan) or the owner index (owner_rotate)]; WALK_BANK: [L1 bank hint, NO_BANK = scan];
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
constexpr uint32_t tensor_cols_tiles = get_compile_time_arg_val(12);
constexpr uint32_t owned_shard_w_tiles = get_compile_time_arg_val(13);
constexpr uint32_t remote_shard_w_tiles = get_compile_time_arg_val(14);
constexpr bool noc_plan = get_compile_time_arg_val(15) != 0;
constexpr bool owner_rotate = get_compile_time_arg_val(16) != 0;
constexpr uint32_t pull_window_trids = get_compile_time_arg_val(17);
constexpr uint32_t bounce_units = get_compile_time_arg_val(18);
constexpr uint32_t counter_noc_x = get_compile_time_arg_val(19);
constexpr uint32_t counter_noc_y = get_compile_time_arg_val(20);
constexpr uint32_t cb_bounce_ids = get_compile_time_arg_val(21);
constexpr uint32_t claim_semaphore = 0;
constexpr uint32_t run_address_at = get_compile_time_arg_val(22);
constexpr uint32_t run_cap_pages = get_compile_time_arg_val(23);
// 24 seg_count: 0 = every transfer moves whole pages; S = each page moves only S byte segments (seg_off[i],
// seg_len[i]) at the same offsets on both sides: the face rows that hold logical rows (tensor H < 32), padded to
// 64 B. A run of n pages becomes n * S transfers; the target's padding rows keep whatever its L1/DRAM held.
// 25..32 (off, len) of segments 0..3.
constexpr uint32_t seg_count = get_compile_time_arg_val(24);
constexpr uint32_t seg_off[4] = {
    get_compile_time_arg_val(25),
    get_compile_time_arg_val(27),
    get_compile_time_arg_val(29),
    get_compile_time_arg_val(31)};
constexpr uint32_t seg_len[4] = {
    get_compile_time_arg_val(26),
    get_compile_time_arg_val(28),
    get_compile_time_arg_val(30),
    get_compile_time_arg_val(32)};
// 33 seg_state: 1 = the segments of a run (or page) go out through the one-packet stateful path: the remote NoC
// coordinate and the length are set once per run, each segment then writes only its two addresses (all segments
// the same length; otherwise the plain path).
constexpr bool seg_uniform = seg_count != 0 && (seg_count < 2 || seg_len[1] == seg_len[0]) &&
                             (seg_count < 3 || seg_len[2] == seg_len[0]) && (seg_count < 4 || seg_len[3] == seg_len[0]);
constexpr bool seg_state = get_compile_time_arg_val(33) != 0 && seg_uniform;
constexpr auto src_args = TensorAccessorArgs<34>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

static_assert(walk <= WALK_BOUNCE, "unknown walk");
static_assert(movers_per_owner >= 1 && mover_index < movers_per_owner, "mover_index out of range");
static_assert(bounce_order <= BOUNCE_STORAGE_ORDER, "unknown bounce order");
static_assert(pull_window_trids <= 15, "transaction ids 1..15");
static_assert(seg_count <= 4, "at most 4 valid segments per page");

// The L1 bank this core holds: the bank whose entry in the firmware's bank -> NoC node table names this core. The
// interleaved accessor builds a bank's address as l1_bank_to_noc_xy[noc][bank] << NOC_ADDR_COORD_SHIFT | offset and
// self_address(0) carries exactly this core's node bits, so the match is is_local(get_noc_addr(bank)) without the
// per-bank offset load and 64-bit address work. `hint` is the host's bank id for this core (the allocator's map,
// descriptor knob BANK_HINT); one table load confirms it. Without a hint, or if it does not match, the table is
// scanned (the allocator places one bank per compute core and shuffles the ids). Banks past P own no page.
FORCE_INLINE uint32_t find_own_bank(uint32_t hint) {
    constexpr uint32_t scan_end = num_pages < NUM_L1_BANKS ? num_pages : NUM_L1_BANKS;
    const uint32_t key = static_cast<uint32_t>(noc_address_backend::self_address(0, noc_index) >> NOC_ADDR_COORD_SHIFT);
    const auto* table = l1_bank_to_noc_xy[noc_index];
    if (hint < NUM_L1_BANKS && table[hint] == key) {
        return hint < scan_end ? hint : NO_BANK;
    }
#pragma GCC unroll 4
    for (uint32_t bank = 0; bank < scan_end; ++bank) {
        if (table[bank] == key) {
            return bank;
        }
    }
    return NO_BANK;
}

// Dynamic bounce: the page range [begin, end) of claim unit `unit`; the last unit may be short.
FORCE_INLINE uint32_t unit_begin(uint32_t unit) { return unit * bounce_block_pages; }
FORCE_INLINE uint32_t unit_end(uint32_t unit) {
    const uint32_t end = (unit + 1) * bounce_block_pages;
    return end < num_pages ? end : num_pages;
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

// Perf ablation (descriptor ABLATE_DEFINES): stub the transfers of one direction, keep their address walk.
#if defined(G6_ABLATE_READ)
constexpr bool ablate_read = true;
#else
constexpr bool ablate_read = false;
#endif
#if defined(G6_ABLATE_WRITE)
constexpr bool ablate_write = true;
#else
constexpr bool ablate_write = false;
#endif

// The valid segments of `pages` consecutive pages (seg_count != 0), same offsets on both sides: one one-packet
// transfer per segment. seg_state: the remote core and length are programmed once, each segment writes its addresses.
template <bool PULL>
FORCE_INLINE void move_valid(uint64_t remote, uint32_t local, uint32_t pages) {
    if constexpr (seg_state) {
        const uint32_t remote_lo = static_cast<uint32_t>(remote);
        if constexpr (PULL) {
            noc_async_read_one_packet_set_state(remote, seg_len[0]);
        } else {
            noc_async_write_one_packet_set_state(remote, seg_len[0]);
        }
        for (uint32_t at = 0; at < pages * page_size; at += page_size) {
#pragma GCC unroll 4
            for (uint32_t s = 0; s < seg_count; ++s) {
                if constexpr (PULL) {
                    noc_async_read_one_packet_with_state(remote_lo + at + seg_off[s], local + at + seg_off[s]);
                } else {
                    noc_async_write_one_packet_with_state(local + at + seg_off[s], remote_lo + at + seg_off[s]);
                }
            }
        }
    } else {
        for (uint32_t at = 0; at < pages * page_size; at += page_size) {
#pragma GCC unroll 4
            for (uint32_t s = 0; s < seg_count; ++s) {
                if constexpr (PULL) {
                    noc_async_read_one_packet(remote + at + seg_off[s], local + at + seg_off[s], seg_len[s]);
                } else {
                    noc_async_write_one_packet(local + at + seg_off[s], remote + at + seg_off[s], seg_len[s]);
                }
            }
        }
    }
}

// One page between this core's L1 and a remote NoC address: pull reads it into `local`, push writes it from there.
// The page_size template bound selects the one-packet path (no burst loop).
template <bool PULL>
FORCE_INLINE void move_page(uint64_t remote, uint32_t local) {
    if constexpr (PULL ? ablate_read : ablate_write) {
        sink(remote, local);
    } else if constexpr (seg_count != 0) {
        move_valid<PULL>(remote, local, 1);
    } else if constexpr (PULL) {
        noc_async_read<page_size>(remote, local, page_size);
    } else {
        noc_async_write<page_size>(local, remote, page_size);
    }
}

// A run of pages between this core's L1 and a remote NoC address (the run walk of owner_walk).
template <bool PULL>
FORCE_INLINE void move_run(uint64_t remote, uint32_t local, uint32_t bytes) {
    if constexpr (PULL ? ablate_read : ablate_write) {
        sink(remote, local + bytes);
    } else if constexpr (seg_count != 0) {
        move_valid<PULL>(remote, local, bytes / page_size);
    } else if constexpr (PULL) {
        noc_async_read(remote, local, bytes);
    } else {
        noc_async_write(local, remote, bytes);
    }
}

// The owner walk of pull_shard (PULL: target owner) and push_shard (!PULL: source owner), without the barrier.
// Each owner holds one shard (legacy shard specs), back to back in its L1 from the owned buffer's base address:
// slot (r, c) at owned_base + (r * owned_shard_w_tiles + c) * page_size. The host hands each mover its share of the
// shard's valid rectangle as `count` row-major positions from (r0, c0), with the rectangle's width `cols` and the
// page id of its first slot, so the owned side costs adds and compares per page and only the remote side goes
// through its accessor. A ragged edge shard is a narrower or shorter rectangle; its padding slots are never visited.
// Not TensorAccessor::shard_pages(): it rebuilds every page's NoC address from its tensor coordinates, measured at
// ~250 cycles to start and ~31 per page on Blackhole, where the owned slot is base + slot * page_size.
template <bool PULL, typename Owned, typename Remote>
FORCE_INLINE void owner_walk(
    [[maybe_unused]] const Owned& owned,
    const Remote& remote,
    uint32_t owned_base,
    [[maybe_unused]] uint32_t remote_base) {
    const uint32_t cols = get_arg_val<uint32_t>(0);
    const uint32_t first_page = get_arg_val<uint32_t>(1);
    const uint32_t r0 = get_arg_val<uint32_t>(2);
    uint32_t c = get_arg_val<uint32_t>(3);
    uint32_t count = get_arg_val<uint32_t>(4);
#if defined(G6_ABLATE_WALK)
    count = 0;
#endif
    if (count == 0) {
        return;
    }
    constexpr uint32_t slot_row_bytes = owned_shard_w_tiles * page_size;
    uint32_t row_page = first_page + r0 * tensor_cols_tiles;
    uint32_t row_slot = owned_base + r0 * slot_row_bytes;
    uint32_t slot = row_slot + c * page_size;
    ASSERT(local_slot(owned.get_noc_addr(row_page + c)) == slot);
    if constexpr (remote_shard_w_tiles != 0) {
        // A sharded remote holds each row of a shard back to back, so the pages of an owned row up to the next
        // remote shard column edge are one run on both sides. The host splits runs with the same rule, so run i
        // here is run i of its NoC plan.
        constexpr uint32_t remote_w = remote_shard_w_tiles != 0 ? remote_shard_w_tiles : 1;  // non-dependent branch
        const uint32_t col0 = first_page % tensor_cols_tiles;
        [[maybe_unused]] uint32_t run_index = 0;
        do {
            const uint32_t to_edge = remote_w - (col0 + c) % remote_w;
            uint32_t run = cols - c < to_edge ? cols - c : to_edge;
            if constexpr (run_cap_pages != 0) {
                run = run < run_cap_pages ? run : run_cap_pages;
            }
            run = run < count ? run : count;
            bool mine = true;
            if constexpr (noc_plan) {
                mine = ((get_arg_val<uint32_t>(5 + (run_index >> 5)) >> (run_index & 31)) & 1) == noc_index;
            }
            if (mine) {
                uint64_t remote_addr;
                if constexpr (run_address_at != 0) {
                    const uint32_t xy = get_arg_val<uint32_t>(run_address_at + 2 * run_index);
                    const uint32_t offset = get_arg_val<uint32_t>(run_address_at + 2 * run_index + 1);
                    remote_addr = get_noc_addr(xy >> 16, xy & 0xFFFF, remote_base + offset);
                    ASSERT(remote_addr == remote.get_noc_addr(row_page + c));
                } else {
                    remote_addr = remote.get_noc_addr(row_page + c);
                }
                move_run<PULL>(remote_addr, slot, run * page_size);
            }
            ++run_index;
            slot += run * page_size;
            c += run;
            count -= run;
            if (c == cols) {
                c = 0;
                row_page += tensor_cols_tiles;
                row_slot += slot_row_bytes;
                slot = row_slot;
            }
        } while (count != 0);
    } else if constexpr (owner_rotate) {
        // Rows are walked from column rot, wrapping: page first_page + rot lands on bank k mod NUM_DRAM_BANKS, so
        // owners whose rows start on the same DRAM bank (shard columns a multiple of the bank count) start apart.
        // Positions stay row-major in walk order, so the movers' shares still tile the rectangle.
        const uint32_t owner = get_arg_val<uint32_t>(5);
        uint32_t rot = (owner % NUM_DRAM_BANKS + NUM_DRAM_BANKS - first_page % NUM_DRAM_BANKS) % NUM_DRAM_BANKS;
        while (rot >= cols) {
            rot -= cols;
        }
        do {
            const uint32_t col = c + rot < cols ? c + rot : c + rot - cols;
            move_page<PULL>(remote.get_noc_addr(row_page + col), row_slot + col * page_size);
            if (++c == cols) {
                c = 0;
                row_page += tensor_cols_tiles;
                row_slot += slot_row_bytes;
            }
        } while (--count != 0);
    } else {
        // noc_plan: bit i of the mask words is page i of the walk on NoC1; each mover moves the pages of its NoC.
        // run_address_at: page i of the walk comes from RT args A + 2 i (source NoC x << 16 | y) and A + 2 i + 1
        // (byte offset from the remote base), so an interleaved source skips the accessor's divide by the bank count.
        [[maybe_unused]] uint32_t page_index = 0;
        do {
            bool mine = true;
            if constexpr (noc_plan) {
                mine = ((get_arg_val<uint32_t>(5 + (page_index >> 5)) >> (page_index & 31)) & 1) == noc_index;
            }
            if (mine) {
                uint64_t remote_addr;
                if constexpr (run_address_at != 0) {
                    const uint32_t xy = get_arg_val<uint32_t>(run_address_at + 2 * page_index);
                    const uint32_t offset = get_arg_val<uint32_t>(run_address_at + 2 * page_index + 1);
                    remote_addr = get_noc_addr(xy >> 16, xy & 0xFFFF, remote_base + offset);
                    ASSERT(remote_addr == remote.get_noc_addr(row_page + c));
                } else {
                    remote_addr = remote.get_noc_addr(row_page + c);
                }
                move_page<PULL>(remote_addr, slot);
            }
            ++page_index;
            slot += page_size;
            if (++c == cols) {
                c = 0;
                row_page += tensor_cols_tiles;
                row_slot += slot_row_bytes;
                slot = row_slot;
            }
        } while (--count != 0);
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
