// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_to_memory_config pull mover and bounce reader: every NoC read lands in this core's own L1.
//   WALK_SHARD  pull_shard  read each page of this mover's share of the owned target shard into its final slot
//   WALK_BANK   pull_bank   read each page of this core's target L1 bank stripe into its final slot
//   WALK_BOUNCE bounce      read bounce_block_pages pages per block into cb_bounce_pages for the writer, in
//                           page order or in the target's storage order (bounce_order); one read per page or per
//                           run contiguous in the source (bounce_read_coalesce)
// No kernel_lib helper applies: the op moves whole pages as bytes (no compute phase), and the
// self-aimed local-copy helpers cannot read a remote source.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gen_to_memory_config_common.hpp"

namespace {

template <typename Src, typename Dst>
FORCE_INLINE void pull_shard(const Src& src, const Dst& dst, uint32_t src_base, uint32_t dst_base) {
    {
        G6_ZONE("G6_PULL_ISSUE");
        g6::owner_walk<true>(dst, src, dst_base, src_base);
    }
    {
        G6_ZONE("G6_PULL_DRAIN");
        noc_async_read_barrier();
    }
}

template <typename Src, typename Dst>
FORCE_INLINE void pull_bank(const Src& src, const Dst& dst) {
    uint32_t bank;
    {
        G6_ZONE("G6_OWN_SCAN");
        bank = g6::find_own_bank(get_arg_val<uint32_t>(0));
    }
    if (bank == g6::NO_BANK) {
        return;
    }
    // The stripe bank, bank + nb, ... holds n pages; each mover takes a contiguous share of it, so each walks every
    // DRAM bank the stripe touches (alternate pages would keep each mover on half of them).
    const uint32_t n = (g6::num_pages - bank + NUM_L1_BANKS - 1) / NUM_L1_BANKS;
    const uint32_t per_mover = (n + g6::movers_per_owner - 1) / g6::movers_per_owner;
    const uint32_t begin = g6::mover_index * per_mover < n ? g6::mover_index * per_mover : n;
    const uint32_t end = begin + per_mover < n ? begin + per_mover : n;
    uint32_t page = bank + begin * NUM_L1_BANKS;
    constexpr uint32_t window = g6::pull_window_trids != 0 ? g6::pull_window_trids : 1;  // non-dependent branch
    {
        G6_ZONE("G6_PULL_ISSUE");
#ifdef G6_ABLATE_WALK
        for (uint32_t i = end; i < end; ++i, page += NUM_L1_BANKS) {
#else
        for (uint32_t i = begin; i < end; ++i, page += NUM_L1_BANKS) {
#endif
            if constexpr (g6::pull_window_trids != 0) {
                // Read i carries id (i - begin) mod T + 1; before it is issued, the read T earlier (same id) must have
                // landed, so at most T reads queue at the DRAM per mover. Pages still land in their final slots.
                const uint32_t trid = (i - begin) % window + 1;
                if (i - begin >= window) {
                    noc_async_read_barrier_with_trid(trid);
                }
                noc_async_read_set_trid(trid);
            }
#ifndef G6_ABLATE_READ
            noc_async_read(src.get_noc_addr(page), g6::local_slot(dst.get_noc_addr(page)), g6::page_size);
#else
            g6::sink(src.get_noc_addr(page), g6::local_slot(dst.get_noc_addr(page)));
#endif
        }
    }
    {
        G6_ZONE("G6_PULL_DRAIN");
        noc_async_read_barrier();
    }
    if constexpr (g6::pull_window_trids != 0) {
        noc_async_read_set_trid(0);
    }
}

// Visits the runs of source pages contiguous in memory that cover [begin, end), residue by residue of the source's
// contiguity stride: fn(first_page, run_pages, staged), where the run is pages first_page + k * stride, k < run_pages,
// and staged counts the pages of earlier runs. An interleaved source has one run per bank.
template <typename Src, typename Fn>
FORCE_INLINE void for_each_source_run(const Src& src, uint32_t begin, uint32_t end, uint32_t stride, Fn&& fn) {
    uint32_t staged = 0;
    for (uint32_t first = begin; first < end && first < begin + stride; ++first) {
        for (uint32_t page = first; page < end;) {
            const uint32_t run = src.num_contiguous_pages(page, end);
            fn(page, run, staged);
            staged += run;
            page += run * stride;
        }
    }
}

// One NoC read per page of [begin, end), page p to dst + (p - begin) * page_size.
template <typename Src>
FORCE_INLINE void read_each_page(const Src& src, uint32_t begin, uint32_t end, uint32_t dst) {
    for (uint32_t page = begin; page < end; ++page, dst += g6::page_size) {
#ifndef G6_ABLATE_READ
        noc_async_read(src.get_noc_addr(page), dst, g6::page_size);
#endif
    }
}

// Reads source pages [begin, end) to L1, page p at dst + (p - begin) * page_size. With bounce_read_coalesce one read
// covers each run contiguous in the source: a stride-1 source lands in place; a strided source (interleaved:
// consecutive pages sit in different banks) lands run by run in cb_bounce_stage, bounce_stage_pages at a time, and
// self-aimed reads put it in page order, so the DRAM sees a few long reads instead of one per page and the writer
// still gets page order.
template <typename Src>
FORCE_INLINE void read_pages(const Src& src, uint32_t begin, uint32_t end, uint32_t dst) {
    if constexpr (!g6::bounce_read_coalesce) {
        read_each_page(src, begin, end, dst);
    } else {
        // A single page is its own run.
        const uint32_t stride = end - begin == 1 ? 1 : src.contiguous_page_stride();
        if (stride != 1 && g6::bounce_stage_pages == 0) {
            read_each_page(src, begin, end, dst);
            return;
        }
        if (stride == 1) {
            for (uint32_t page = begin; page < end;) {
                const uint32_t run = src.num_contiguous_pages(page, end);
#ifndef G6_ABLATE_READ
                noc_async_read(src.get_noc_addr(page), dst + (page - begin) * g6::page_size, run * g6::page_size);
#endif
                page += run;
            }
            return;
        }
        static_assert(g6::page_size <= NOC_MAX_BURST_SIZE, "the L1 reorder moves one page per packet");
        const uint32_t stage = get_write_ptr(g6::cb_bounce_stage);
        for (uint32_t chunk = begin; chunk < end; chunk += g6::bounce_stage_pages) {
            const uint32_t chunk_end = end - chunk < g6::bounce_stage_pages ? end : chunk + g6::bounce_stage_pages;
            for_each_source_run(src, chunk, chunk_end, stride, [&](uint32_t page, uint32_t run, uint32_t staged) {
#ifndef G6_ABLATE_READ
                noc_async_read(src.get_noc_addr(page), stage + staged * g6::page_size, run * g6::page_size);
#endif
            });
            noc_async_read_barrier();
#ifndef G6_ABLATE_REORDER
            // The DRAM reads above reprogrammed the read command buffer, so the self-aimed state is set per chunk.
            noc_async_read_one_packet_set_state(get_noc_addr(stage), g6::page_size);
            for_each_source_run(src, chunk, chunk_end, stride, [&](uint32_t page, uint32_t run, uint32_t staged) {
                uint32_t from = stage + staged * g6::page_size;
                uint32_t to = dst + (page - begin) * g6::page_size;
                for (uint32_t k = 0; k < run; ++k, from += g6::page_size, to += stride * g6::page_size) {
                    noc_async_read_one_packet_with_state(from, to);
                }
            });
            // The next chunk overwrites the stage.
            noc_async_read_barrier();
#endif
        }
    }
}

// Fills cb_bounce_pages block by block: reserve the nominal block, read its pages, one barrier, push. The walk hands
// over ranges of page ids; a range that crosses a block edge is split there. The nominal count is reserved and
// pushed even for the short last block, so slots stay aligned to the ring.
class BounceFill {
public:
    explicit BounceFill(uint32_t core_pages) : left_(core_pages) {}

    template <typename Src>
    FORCE_INLINE void pages(const Src& src, uint32_t begin, uint32_t end) {
        while (begin < end) {
            if (in_block_ == 0) {
                block_pages_ = left_ < g6::bounce_block_pages ? left_ : g6::bounce_block_pages;
                {
                    G6_ZONE("G6_BOUNCE_RD_WAIT_FREE");
                    cb_reserve_back(g6::cb_bounce_pages, g6::bounce_block_pages);
                }
                slot_ = get_write_ptr(g6::cb_bounce_pages);
            }
            const uint32_t room = block_pages_ - in_block_;
            const uint32_t n = end - begin < room ? end - begin : room;
            read_pages(src, begin, begin + n, slot_);
            slot_ += n * g6::page_size;
            in_block_ += n;
            begin += n;
            if (in_block_ == block_pages_) {
                {
                    G6_ZONE("G6_BOUNCE_RD_DRAIN");
                    noc_async_read_barrier();
                }
                cb_push_back(g6::cb_bounce_pages, g6::bounce_block_pages);
                left_ -= block_pages_;
                in_block_ = 0;
            }
        }
    }

private:
    uint32_t left_;
    uint32_t in_block_ = 0;
    uint32_t block_pages_ = 0;
    uint32_t slot_ = 0;
};

// Claims the next unit of the shared counter: a NoC atomic increment-and-get on the counter core's semaphore. The
// counter's old value comes back to this core's atomic return word (MEM_NOC_ATOMIC_RET_VAL_ADDR, the return address
// noc_init programs for this RISC's atomic command buffer); the non-posted atomic's ack is its arrival.
FORCE_INLINE uint32_t claim_unit(uint64_t counter) {
    noc_semaphore_inc(counter, 1);
    noc_async_atomic_barrier();
    invalidate_l1_cache();
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NOC_ATOMIC_RET_VAL_ADDR);
}

// Dynamic bounce: a block slot first, then a claim, so this core never holds more claimed units than its ring has
// slots; the unit's pages fill that one block, and its id goes to the writer. A claim past the last unit ends the
// walk and tells the writer so.
//
// bounce_claim_prefetch experiment variants (kernel defines, both off = the op's current loop):
//   G6X_PREFETCH  the claim of the next unit is issued (non-blocking) right after this unit's claim returned, before
//                 this unit's pages are read; its return word is read at the top of the next iteration, after the
//                 next ring slot is reserved. One return word suffices: it is consumed before the next atomic is
//                 issued. The core then holds at most one claimed unit beyond its ring slots.
//   G6X_CLAIM2    one atomic increments the counter by 2 and claims units v and v + 1 (v + 1 may lie past the end);
//                 each unit still fills its own block and sends its own id, so the writer is unchanged.
// Raw NoC atomics (noc_semaphore_inc + noc_async_atomic_barrier) as in the op: no helper covers a claim counter.
FORCE_INLINE uint32_t claim_return() {
    noc_async_atomic_barrier();
    invalidate_l1_cache();
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_NOC_ATOMIC_RET_VAL_ADDR);
}

#if defined(G6X_CLAIM2)
constexpr uint32_t claim_units = 2;
#else
constexpr uint32_t claim_units = 1;
#endif

// One unit: its block slot is already reserved; fill it, push the id. False = the unit lies past the end (id pushed).
template <typename Src>
FORCE_INLINE bool fill_unit(const Src& src, uint32_t unit) {
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(g6::cb_bounce_ids)) = unit;
    if (unit >= g6::bounce_units) {
        cb_push_back(g6::cb_bounce_ids, 1);
        return false;
    }
    const uint32_t begin = g6::unit_begin(unit);
    const uint32_t end = g6::unit_end(unit);
    BounceFill(end - begin).pages(src, begin, end);
    cb_push_back(g6::cb_bounce_ids, 1);
    return true;
}

template <typename Src>
FORCE_INLINE void bounce_read_dynamic(const Src& src) {
    const uint64_t counter = get_noc_addr(g6::counter_noc_x, g6::counter_noc_y, get_semaphore(g6::claim_semaphore));
#if defined(G6X_PREFETCH)
    noc_semaphore_inc(counter, claim_units);
#endif
    for (;;) {
        cb_reserve_back(g6::cb_bounce_ids, 1);
        cb_reserve_back(g6::cb_bounce_pages, g6::bounce_block_pages);
#if !defined(G6X_PREFETCH)
        noc_semaphore_inc(counter, claim_units);
#endif
        const uint32_t unit = claim_return();
        if (unit >= g6::bounce_units) {
            fill_unit(src, unit);
            return;
        }
#if defined(G6X_PREFETCH)
        noc_semaphore_inc(counter, claim_units);
#endif
        fill_unit(src, unit);
        if constexpr (claim_units == 2) {
            cb_reserve_back(g6::cb_bounce_ids, 1);
            cb_reserve_back(g6::cb_bounce_pages, g6::bounce_block_pages);
            if (!fill_unit(src, unit + 1)) {
#if defined(G6X_PREFETCH)
                // The prefetched claim is past the end too; drain its ack before the kernel ends.
                noc_async_atomic_barrier();
#endif
                return;
            }
        }
    }
}

template <typename Src, typename Dst>
FORCE_INLINE void bounce_read(const Src& src, const Dst& dst, uint32_t first, uint32_t core_pages, uint32_t rotation) {
    if constexpr (g6::bounce_units != 0) {
        bounce_read_dynamic(src);
        return;
    }
    BounceFill fill(core_pages);
    if constexpr (g6::bounce_order == g6::BOUNCE_STORAGE_ORDER) {
        g6::for_each_storage_page(
            dst, first, core_pages, [&](const auto& page) { fill.pages(src, page.page_id(), page.page_id() + 1); });
    } else {
        g6::for_each_page_segment(
            first, core_pages, rotation, [&](uint32_t begin, uint32_t end) { fill.pages(src, begin, end); });
    }
}

}  // namespace

void kernel_main() {
    const uint32_t src_base = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_base = get_common_arg_val<uint32_t>(1);
    [[maybe_unused]] const auto src = TensorAccessor(g6::src_args, src_base, g6::page_size);
    [[maybe_unused]] const auto dst = TensorAccessor(g6::dst_args, dst_base, g6::page_size);

    if constexpr (g6::walk == g6::WALK_SHARD) {
        pull_shard(src, dst, src_base, dst_base);
    } else if constexpr (g6::walk == g6::WALK_BANK) {
        pull_bank(src, dst);
    } else {
        bounce_read(src, dst, get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2));
    }
}
