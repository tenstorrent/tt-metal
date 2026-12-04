// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_permute reader of the ROW_MAJOR regimes (blocks_rm_gather, nhwc_rm_transpose): load_block.
// A unit is a run of consecutive input pages, and a core's units are consecutive, so a block is one
// page range. Units come in rows of units_per_row whose last unit holds tail_pages pages and the
// others pages_per_unit: blocks_rm_gather has one unit (n, c, h) of W * I pages per row;
// nhwc_rm_transpose cuts each row (n, h) of W pages into units of block_w pages and a shorter tail.
// Every page lands in its own slot of slot_bytes (the page's bank stride), so local and remote
// address agree mod 64 as Blackhole DRAM reads require. One read barrier and one push per block.
// Each page costs one request at the DRAM port it enters, and a port retires requests at a fixed
// rate, so the reader deals a share alt_num / alt_den of its pages to the second NoC, which enters
// every bank through a different port. Pages go to a NoC a whole bank round (num_banks consecutive
// pages, one per bank) at a time, so every bank sees the same split.
// bank_major issues a block chunk_pages at a time, each chunk bank by bank: pages k, k + num_banks, ...
// of one bank sit at consecutive bank addresses, so a core's requests to a bank arrive as one run, and
// one set_state per (bank, NoC) run serves every read of it. chunk_pages bounds the run length, which
// a DRAM port pays for in head-of-line blocking of the other cores' requests.
// stagger rotates the issue order of every block (pages, or banks when bank_major or coalesced) so cores
// that start on the same bank do not walk the banks in lockstep.
// coalesced (regime blocks_rm_bank_coalesced) reads each bank's pages of a block in one transaction of
// whole slots instead of one request per page: the pages of a bank are consecutive slots there. The
// slots land bank by bank in a staging area (cb_bank_staging, private to this kernel), and the reader
// copies each page's payload into cb_input_slots at page_stride, in page order. The reads of the next
// block are in flight during that copy when staging_depth is 2.
// direct (coalesced only): the same bank-ordered whole-slot reads land in cb_input_slots itself, one block
// per CB block, and the consumer gathers from that layout, so there is no staging area and no copy here.
// Raw dataflow: no kernel_lib helper reads ROW_MAJOR pages into strided CB slots.

#include "api/dataflow/dataflow_api.h"
#include "g6_permute_common.hpp"

#include <utility>

// perf experiment gather_tail (see gt_tail.hpp): GT_SPLIT_TAIL makes this kernel gather NCRISC's share of
// the last block after its last push; GT_TAIL_UNITS makes the core's last block at most that many units.
#ifdef GT_SPLIT_TAIL
#include "gt_tail.hpp"
#ifdef GT_SPLIT_I
#define GT_READER_TAIL()              \
    gt::reader_tail_i<GT_CB_TAIL_GO>( \
        TensorAccessor(gt_output_args, get_common_arg_val<uint32_t>(1), gt::OUT_PAGE_BYTES))
#elif defined(GT_STEAL)
#define GT_READER_TAIL() gt::reader_steal<GT_CB_TAIL_GO, GT_CB_TAIL_DONE>(gt_slots_base, gt_count)
#else
#define GT_READER_TAIL() gt::reader_tail<GT_CB_TAIL_GO, GT_CB_TAIL_DONE>()
#endif
#endif

// Ablation hooks (perf only; never defined in production): G6_ABLATE_READS drops the coalesced reads,
// keeping every barrier and CB handshake.
#ifdef G6_ABLATE_READS
#define G6_ABLATED_READS true
#else
#define G6_ABLATED_READS false
#endif

constexpr uint32_t cb_input_slots = get_compile_time_arg_val(0);
constexpr uint32_t block_h = get_compile_time_arg_val(1);
constexpr uint32_t pages_per_unit = get_compile_time_arg_val(2);
constexpr uint32_t in_page_bytes = get_compile_time_arg_val(3);
constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);
constexpr uint32_t alt_num = get_compile_time_arg_val(5);
constexpr uint32_t alt_den = get_compile_time_arg_val(6);
constexpr uint32_t num_banks = get_compile_time_arg_val(7);
constexpr bool bank_major = get_compile_time_arg_val(8) != 0;
constexpr uint32_t chunk_pages = get_compile_time_arg_val(9);
constexpr uint32_t units_per_row = get_compile_time_arg_val(10);
constexpr uint32_t tail_pages = get_compile_time_arg_val(11);
constexpr bool coalesced = get_compile_time_arg_val(12) != 0;
constexpr uint32_t cb_bank_staging = get_compile_time_arg_val(13);
constexpr uint32_t staging_rounds = get_compile_time_arg_val(14);
constexpr uint32_t staging_depth = get_compile_time_arg_val(15);
constexpr uint32_t page_stride = get_compile_time_arg_val(16);
constexpr uint32_t compact_batch_words = get_compile_time_arg_val(17);
// coalesced only: the bank-staged slots are the block handed to the consumer (no compact). Each block
// of cb_input_slots is one stage: the consumer reads page k of it in region k mod num_banks.
constexpr bool direct = get_compile_time_arg_val(18) != 0;
constexpr auto input_args = TensorAccessorArgs<19>();
#ifdef GT_SPLIT_I
// The output's accessor args follow the input's; its address is common arg 1.
constexpr auto gt_output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
#endif

// One staging region per bank holds staging_rounds slots; region b of a block starting at page p0 holds
// page g of bank b at slot g / num_banks - p0 / num_banks.
constexpr uint32_t region_bytes = staging_rounds * slot_bytes;
constexpr uint32_t stage_bytes = num_banks * region_bytes;

static_assert(slot_bytes >= in_page_bytes);
static_assert(
    (coalesced && !direct) || page_stride == slot_bytes, "the page-wise paths land each page in its own slot");
static_assert(!coalesced || (page_stride >= in_page_bytes && page_stride % sizeof(uint32_t) == 0));
static_assert(!coalesced || direct || (staging_depth == 1 || staging_depth == 2));
static_assert(!direct || coalesced, "direct hands over the coalesced staging layout");
static_assert(!bank_major || chunk_pages % num_banks == 0, "a chunk is whole bank rounds");
static_assert(alt_num < alt_den && (alt_den & (alt_den - 1)) == 0, "alt share is a power-of-two fraction below 1");
static_assert(units_per_row >= 1 && tail_pages >= 1 && tail_pages <= pages_per_unit);

FORCE_INLINE uint32_t next_extent(uint32_t remaining) {
#ifdef GT_TAIL_UNITS
    constexpr uint32_t tail_units = GT_TAIL_UNITS;
    if (remaining <= tail_units) {
        return remaining;
    }
    if (remaining <= block_h + tail_units) {
        return remaining - tail_units;
    }
    return block_h;
#else
    return remaining < block_h ? remaining : block_h;
#endif
}

// Pages of the next `extent` units; row_pos is the next unit's position in its row.
FORCE_INLINE uint32_t block_pages(uint32_t extent, uint32_t& row_pos) {
    if constexpr (tail_pages == pages_per_unit) {
        return extent * pages_per_unit;
    } else {
        uint32_t pages = extent * pages_per_unit;
        for (uint32_t u = 0; u < extent; ++u) {
            if (++row_pos == units_per_row) {
                row_pos = 0;
                pages -= pages_per_unit - tail_pages;
            }
        }
        return pages;
    }
}

// Round r goes to the second NoC when a Bresenham accumulator stepping by alt_num wraps mod alt_den.
FORCE_INLINE uint8_t page_noc(uint32_t page) {
    if constexpr (alt_num == 0) {
        return noc_index;
    } else {
        const uint32_t round = page / num_banks;
        return ((round * alt_num) & (alt_den - 1)) >= alt_den - alt_num ? 1 - noc_index : noc_index;
    }
}

// The share of a run of `count` reads that goes on the second NoC; alt_carry spreads the rounding of
// alt_num / alt_den over the runs of the core.
FORCE_INLINE uint32_t alt_run_count(uint32_t count, uint32_t& alt_carry) {
    if constexpr (alt_num == 0) {
        return 0;
    } else {
        alt_carry += count * alt_num;
        const uint32_t alt_count = alt_carry / alt_den;
        alt_carry %= alt_den;
        return alt_count;
    }
}

template <typename Accessor>
FORCE_INLINE void issue_page_range(
    const Accessor& input, uint32_t first_page, uint32_t slots, uint32_t k_begin, uint32_t k_end) {
    uint32_t slot = slots + k_begin * slot_bytes;
    for (uint32_t k = k_begin; k < k_end; ++k) {
        const uint32_t page = first_page + k;
        if constexpr (alt_num == 0) {
            noc_async_read<in_page_bytes>(input.get_noc_addr(page), slot, in_page_bytes);
        } else {
            const uint8_t noc = page_noc(page);
            noc_async_read<in_page_bytes>(input.get_noc_addr(page, 0, noc), slot, in_page_bytes, noc);
        }
        slot += slot_bytes;
    }
}

// count pages k, k + num_banks, ... of the block on one NoC; slot_bytes is also the bank address stride.
template <typename Accessor>
FORCE_INLINE void issue_bank_run(
    const Accessor& input, uint32_t first_page, uint32_t slots, uint32_t k, uint32_t count, uint8_t noc) {
    if (count == 0) {
        return;
    }
    const uint64_t src = input.get_noc_addr(first_page + k, 0, noc);
    noc_async_read_one_packet_set_state(src, in_page_bytes, 0, noc);
    uint32_t src_addr = static_cast<uint32_t>(src);
    uint32_t slot = slots + k * slot_bytes;
    for (uint32_t r = 0; r < count; ++r) {
        noc_async_read_one_packet_with_state(src_addr, slot, 0, noc);
        src_addr += slot_bytes;
        slot += num_banks * slot_bytes;
    }
}

// Each bank's run is split between the NoCs; alt_carry spreads the rounding of alt_num / alt_den over
// the runs of the core.
template <typename Accessor>
FORCE_INLINE void issue_chunk_bank_major(
    const Accessor& input,
    uint32_t first_page,
    uint32_t slots,
    uint32_t num_pages,
    uint32_t stagger,
    uint32_t& alt_carry) {
    const uint32_t runs = num_pages < num_banks ? num_pages : num_banks;
    for (uint32_t b = 0; b < runs; ++b) {
        const uint32_t k = (b + stagger) % runs;
        const uint32_t count = (num_pages - k + num_banks - 1) / num_banks;
        const uint32_t alt_count = alt_run_count(count, alt_carry);
        const uint32_t own_count = count - alt_count;
        issue_bank_run(input, first_page, slots, k, own_count, noc_index);
        issue_bank_run(input, first_page, slots, k + own_count * num_banks, alt_count, 1 - noc_index);
    }
}

template <typename Accessor>
FORCE_INLINE void issue_block_bank_major(
    const Accessor& input,
    uint32_t first_page,
    uint32_t slots,
    uint32_t num_pages,
    uint32_t stagger,
    uint32_t& alt_carry) {
    for (uint32_t done = 0; done < num_pages; done += chunk_pages) {
        const uint32_t left = num_pages - done;
        issue_chunk_bank_major(
            input,
            first_page + done,
            slots + done * slot_bytes,
            left < chunk_pages ? left : chunk_pages,
            stagger,
            alt_carry);
    }
}

template <typename Accessor>
FORCE_INLINE void issue_block_coalesced(
    const Accessor& input,
    uint32_t first_page,
    uint32_t num_pages,
    uint32_t stage,
    uint32_t stagger,
    uint32_t& alt_carry);

template <typename Accessor>
FORCE_INLINE void issue_block_reads(
    const Accessor& input, uint32_t& page, uint32_t num_pages, uint32_t stagger, uint32_t& alt_carry) {
    const uint32_t slots = get_write_ptr(cb_input_slots);
    if constexpr (direct) {
        issue_block_coalesced(input, page, num_pages, slots, stagger, alt_carry);
    } else if constexpr (bank_major) {
        issue_block_bank_major(input, page, slots, num_pages, stagger, alt_carry);
    } else {
        const uint32_t first = stagger < num_pages ? stagger : stagger % num_pages;
        issue_page_range(input, page, slots, first, num_pages);
        issue_page_range(input, page, slots, 0, first);
    }
    page += num_pages;
}

FORCE_INLINE void block_read_barrier() {
    noc_async_read_barrier(noc_index);
    if constexpr (alt_num != 0) {
        noc_async_read_barrier(1 - noc_index);
    }
}

// Bank runs of the block [first_page, first_page + num_pages): run r starts at page first_page + r, in
// bank (first_page + r) mod num_banks, and holds every num_banks-th page after it.
struct BankRun {
    uint32_t page, count, region_slot;
};

FORCE_INLINE uint32_t bank_runs(uint32_t num_pages) { return num_pages < num_banks ? num_pages : num_banks; }

FORCE_INLINE BankRun bank_run(uint32_t first_page, uint32_t bank0, uint32_t num_pages, uint32_t r, uint32_t& bank) {
    bank = bank0 + r;
    // A run whose bank precedes the block's first bank starts one round later.
    const bool next_round = bank >= num_banks;
    if (next_round) {
        bank -= num_banks;
    }
    return {first_page + r, (num_pages - r + num_banks - 1) / num_banks, next_round ? 1u : 0u};
}

// One read of whole slots per bank run (two when the run is split over the NoCs). Region and slot bases
// are slot_bytes-aligned like the bank address, so local and remote agree mod 64.
template <typename Accessor>
FORCE_INLINE void issue_block_coalesced(
    const Accessor& input,
    uint32_t first_page,
    uint32_t num_pages,
    uint32_t stage,
    uint32_t stagger,
    uint32_t& alt_carry) {
    const uint32_t bank0 = first_page % num_banks;
    const uint32_t runs = bank_runs(num_pages);
    const uint32_t r0 = stagger < runs ? stagger : stagger % runs;
    for (uint32_t i = 0; i < runs; ++i) {
        const uint32_t r = r0 + i < runs ? r0 + i : r0 + i - runs;
        uint32_t bank;
        const BankRun run = bank_run(first_page, bank0, num_pages, r, bank);
        const uint32_t dst = stage + bank * region_bytes + run.region_slot * slot_bytes;
        const uint32_t alt_count = alt_run_count(run.count, alt_carry);
        const uint32_t own_count = run.count - alt_count;
#ifndef G6_ABLATE_READS
        if (own_count != 0) {
            noc_async_read(input.get_noc_addr(run.page, 0, noc_index), dst, own_count * slot_bytes, noc_index);
        }
#endif
        if constexpr (alt_num != 0 && !G6_ABLATED_READS) {
            if (alt_count != 0) {
                const uint8_t alt_noc = 1 - noc_index;
                noc_async_read(
                    input.get_noc_addr(run.page + own_count * num_banks, 0, alt_noc),
                    dst + own_count * slot_bytes,
                    alt_count * slot_bytes,
                    alt_noc);
            }
        }
    }
}

// Pages per batch of the compact: a batch issues all its loads before its first store, so their L1
// latencies overlap (the kernel builds at -Os, which does not unroll). 1 copies page by page.
constexpr uint32_t compact_batch =
    compact_batch_words <= page_stride / sizeof(uint32_t) ? 1 : compact_batch_words / (page_stride / sizeof(uint32_t));

template <uint32_t words, uint32_t src_step, uint32_t dst_step, uint32_t... b>
FORCE_INLINE void copy_pages(
    const tt_l1_ptr uint32_t* src, tt_l1_ptr uint32_t* dst, std::integer_sequence<uint32_t, b...>) {
    const uint32_t v[] = {src[(b / words) * src_step + b % words]...};
    ((dst[(b / words) * dst_step + b % words] = v[b]), ...);
}

// Copies the payload of every page of the block from its staging slot to page_stride-spaced pages of
// cb_input_slots, in page order: run r's pages are num_banks pages apart there.
FORCE_INLINE void compact_block(uint32_t first_page, uint32_t num_pages, uint32_t stage, uint32_t pages_base) {
    constexpr uint32_t words = page_stride / sizeof(uint32_t);
    constexpr uint32_t src_step = slot_bytes / sizeof(uint32_t);
    constexpr uint32_t dst_step = num_banks * page_stride / sizeof(uint32_t);
    const uint32_t bank0 = first_page % num_banks;
    const uint32_t runs = bank_runs(num_pages);
    // Plain loads and stores: after the read barrier that made the slots current, before the push.
    asm volatile("" ::: "memory");
    for (uint32_t r = 0; r < runs; ++r) {
        uint32_t bank;
        const BankRun run = bank_run(first_page, bank0, num_pages, r, bank);
        const auto* src =
            reinterpret_cast<const tt_l1_ptr uint32_t*>(stage + bank * region_bytes + run.region_slot * slot_bytes);
        auto* dst = reinterpret_cast<tt_l1_ptr uint32_t*>(pages_base + r * page_stride);
        uint32_t m = 0;
        if constexpr (compact_batch > 1) {
            for (; m + compact_batch <= run.count; m += compact_batch) {
                copy_pages<words, src_step, dst_step>(
                    src, dst, std::make_integer_sequence<uint32_t, compact_batch * words>{});
                src += compact_batch * src_step;
                dst += compact_batch * dst_step;
            }
        }
        for (; m < run.count; ++m) {
            for (uint32_t w = 0; w < words; ++w) {
                dst[w] = src[w];
            }
            src += src_step;
            dst += dst_step;
        }
    }
    asm volatile("" ::: "memory");
}

// The block whose reads are in flight (or landed) in one stage.
struct StagedBlock {
    uint32_t page, num_pages, stage;
};

template <bool zoned, typename Accessor>
FORCE_INLINE void issue_staged(const Accessor& input, const StagedBlock& block, uint32_t stagger, uint32_t& alt_carry) {
    G6_ZONED_STEP(
        zoned,
        "PERM-RD-ISSUE",
        issue_block_coalesced(input, block.page, block.num_pages, block.stage, stagger, alt_carry));
}

// Block `cur` has been issued. Waits for it, issues `next` (when has_next) so its reads fly during the
// copy, copies `cur` into cb_input_slots and pushes it. With one stage, `next` reuses cur's stage and is
// issued after the copy.
template <bool zoned, typename Accessor>
FORCE_INLINE void load_block_coalesced(
    const Accessor& input,
    const StagedBlock& cur,
    const StagedBlock& next,
    bool has_next,
    uint32_t stagger,
    uint32_t& alt_carry) {
    G6_ZONED_STEP(zoned, "PERM-RD-BARRIER", block_read_barrier());
    if (staging_depth == 2 && has_next) {
        issue_staged<zoned>(input, next, stagger, alt_carry);
    }
    G6_ZONED_STEP(zoned, "PERM-RD-RESERVE", cb_reserve_back(cb_input_slots, block_h));
    G6_ZONED_STEP(
        zoned, "PERM-RD-COMPACT", compact_block(cur.page, cur.num_pages, cur.stage, get_write_ptr(cb_input_slots)));
    cb_push_back(cb_input_slots, block_h);
    if (staging_depth == 1 && has_next) {
        issue_staged<zoned>(input, next, stagger, alt_carry);
    }
}

template <typename Accessor>
FORCE_INLINE void read_coalesced(
    const Accessor& input, uint32_t page, uint32_t remaining, uint32_t row_pos, uint32_t stagger, uint32_t& alt_carry) {
    const uint32_t staging = get_write_ptr(cb_bank_staging);
    uint32_t extent = next_extent(remaining);
    StagedBlock cur{page, block_pages(extent, row_pos), staging};
    issue_staged<false>(input, cur, stagger, alt_carry);
    uint32_t stage_idx = 0;
    for (uint32_t block_idx = 0;; ++block_idx) {
        remaining -= extent;
        const bool has_next = remaining > 0;
        StagedBlock next{cur.page + cur.num_pages, 0, cur.stage};
        if (has_next) {
            extent = next_extent(remaining);
            next.num_pages = block_pages(extent, row_pos);
            stage_idx = staging_depth == 2 ? 1 - stage_idx : 0;
            next.stage = staging + stage_idx * stage_bytes;
        }
        if (block_idx < g6_permute::ZONED_BLOCKS) {
            DeviceZoneScopedN("PERM-RD-LOAD-BLOCK");
            load_block_coalesced<true>(input, cur, next, has_next, stagger, alt_carry);
        } else {
            load_block_coalesced<false>(input, cur, next, has_next, stagger, alt_carry);
        }
        if (!has_next) {
            return;
        }
        cur = next;
    }
}

template <bool zoned, typename Accessor>
FORCE_INLINE void load_block(
    const Accessor& input, uint32_t& page, uint32_t num_pages, uint32_t stagger, uint32_t& alt_carry) {
    G6_ZONED_STEP(zoned, "PERM-RD-RESERVE", cb_reserve_back(cb_input_slots, block_h));
    G6_ZONED_STEP(zoned, "PERM-RD-ISSUE", issue_block_reads(input, page, num_pages, stagger, alt_carry));
    G6_ZONED_STEP(zoned, "PERM-RD-BARRIER", block_read_barrier());
    // Nominal count on a ragged last block too: the writer waits and pops the same quantum.
    cb_push_back(cb_input_slots, block_h);
}

void kernel_main() {
    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    uint32_t page = get_arg_val<uint32_t>(0);
    uint32_t remaining = get_arg_val<uint32_t>(1);
    const uint32_t stagger = get_arg_val<uint32_t>(2);
    uint32_t row_pos = get_arg_val<uint32_t>(3);
    uint32_t alt_carry = 0;

    const auto input = TensorAccessor(input_args, input_addr, in_page_bytes);

#ifdef GT_SPLIT_TAIL
    const bool has_work = remaining > 0;
    // GT_STEAL: cb_input_slots' base (no push yet) and the core's unit count.
    [[maybe_unused]] const uint32_t gt_slots_base = get_write_ptr(cb_input_slots);
    [[maybe_unused]] const uint32_t gt_count = remaining;
#endif
    if constexpr (coalesced && !direct) {
        if (remaining > 0) {
            read_coalesced(input, page, remaining, row_pos, stagger, alt_carry);
        }
#ifdef GT_SPLIT_TAIL
        if (has_work) {
            GT_READER_TAIL();
        }
#endif
        return;
    }

    uint32_t block_idx = 0;
    for (; block_idx < g6_permute::ZONED_BLOCKS && remaining > 0; ++block_idx) {
        DeviceZoneScopedN("PERM-RD-LOAD-BLOCK");
        const uint32_t extent = next_extent(remaining);
        load_block<true>(input, page, block_pages(extent, row_pos), stagger, alt_carry);
        remaining -= extent;
    }
    if (remaining > 0) {
        DeviceZoneScopedN("PERM-RD-TAIL");
        while (remaining > 0) {
            const uint32_t extent = next_extent(remaining);
            load_block<false>(input, page, block_pages(extent, row_pos), stagger, alt_carry);
            remaining -= extent;
        }
    }
#ifdef GT_SPLIT_TAIL
    if (has_work) {
        GT_READER_TAIL();
    }
#endif
}
