// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_clone reader (NCRISC, NoC0): load_block over this core's run of page ids
// start_page + i * page_stride.
//
// Raw dataflow by design: no kernel_lib helper moves DRAM pages into a CB behind one barrier per block
// (op_design.md, "Helpers considered and rejected"). The bytes never reach an unpacker, so every bit
// pattern of every dtype survives. Consecutive-page walks go one level lower, to raw NoC command-buffer
// writes (gen_clone_issue.hpp), for a measured win the dataflow API cannot express: a page's length is
// programmed once per block and the issue counter bumped once per block, which noc_async_read_page
// cannot do. With the writer's armed first write this took one-page copies from 727-736 to 629-644 ns
// and F10 from 1276 to 1181 ns (case bench, Blackhole p150b; perf_experiments/issue_path). Do not swap
// these calls back for noc_async_read_page without re-measuring. Also measured, same reason:
//  - first block: no cb_reserve_back. The firmware zeroes the CB's sync registers before every launch,
//    so the CB is empty at kernel start and holds cb_depth_blocks >= 1 blocks;
//  - rotate (RT arg 2) is read only with bank_stagger (the host passes 0 otherwise);
//  - the push reads the CB's tiles-received register before the barrier, so after the data lands it is
//    one store.
// A bank run (one transfer per block) keeps noc_async_read: its issue cost is one request per 16 KB.
// DM_DYNAMIC_NOC (noc_split) keeps the dataflow API path.

#include "api/dataflow/dataflow_api.h"
#include "gen_clone_zones.hpp"
#include "gen_clone_page_pieces.hpp"
#include "gen_clone_issue.hpp"

namespace {

template <
    uint32_t cb_page_staging,
    uint32_t block_pages,
    bool logical_rows,
    uint32_t page_stride,
    uint8_t bank_endpoint_noc,
    bool bank_stagger,
    bool noc_split,
    uint32_t page_bytes,
    uint32_t slot_bytes,
    typename Accessor,
    typename Walk>
FORCE_INLINE void load_block(
    const Accessor& x_accessor,
    Walk& walk,
    uint32_t first_page,
    uint32_t block_extent,
    uint32_t range_start,
    uint32_t range_pages,
    uint32_t bank_vc,
    uint32_t other_noc_pages,
    bool first_block) {
    constexpr uint8_t other_noc = 1 - noc_index;
    // Consecutive-page walks address each page on this NoC's endpoint table: bank_endpoint_noc's when it
    // names a NoC (a one-page plan on its bank's row), else this kernel's own.
    constexpr uint8_t page_endpoint_noc = bank_endpoint_noc < NUM_NOCS ? bank_endpoint_noc : noc_index;
    {
        G6C_ZONE("g6c_rd_reserve");
        if (!first_block) {
            cb_reserve_back(cb_page_staging, block_pages);
        }
    }
    uint32_t l1_write_addr = get_write_ptr(cb_page_staging);
    {
        G6C_ZONE("g6c_rd_issue");
        if constexpr (page_stride != 1) {
            ASSERT(
                x_accessor.num_contiguous_pages(first_page, first_page + (block_extent - 1) * page_stride + 1) ==
                block_extent);
            const uint64_t bank_noc_addr = x_accessor.get_noc_addr(first_page, 0, bank_endpoint_noc);
            if constexpr (noc_split) {
                const uint32_t own_extent =
                    block_extent - (other_noc_pages < block_extent ? other_noc_pages : block_extent);
                const uint32_t own_bytes = own_extent * page_bytes;
                if (own_bytes != 0) {
                    noc_async_read(bank_noc_addr, l1_write_addr, own_bytes, noc_index, bank_vc);
                }
                if (own_extent != block_extent) {
                    noc_async_read(
                        bank_noc_addr + own_bytes,
                        l1_write_addr + own_bytes,
                        (block_extent - own_extent) * page_bytes,
                        other_noc,
                        bank_vc);
                }
            } else {
                noc_async_read(bank_noc_addr, l1_write_addr, block_extent * page_bytes, noc_index, bank_vc);
            }
        } else {
            constexpr bool one_packet_pages = !logical_rows && page_bytes <= NOC_MAX_BURST_SIZE;
            if constexpr (one_packet_pages) {
                gen_issue::read_set_len(page_bytes);
            }
            uint32_t packets = 0;
            for (uint32_t i = 0; i < block_extent; ++i) {
                uint32_t page = first_page + i;
                if constexpr (bank_stagger) {
                    // The rotated walk wraps once, from the range's end back to its start.
                    if (page >= range_start + range_pages) {
                        if (page == range_start + range_pages) {
                            walk = Walk(range_start);
                        }
                        page -= range_pages;
                    }
                }
                const uint64_t page_noc_addr = x_accessor.get_noc_addr(page, 0, page_endpoint_noc);
                if constexpr (logical_rows) {
                    const gen_clone::PagePieces& pieces = walk.pieces();
                    gen_issue::read_packet<true>(
                        page_noc_addr + pieces.offset0, l1_write_addr + pieces.offset0, pieces.length0);
                    ++packets;
                    if (pieces.length1 != 0) {
                        gen_issue::read_packet<true>(
                            page_noc_addr + pieces.offset1, l1_write_addr + pieces.offset1, pieces.length1);
                        ++packets;
                    }
                    walk.advance();
                } else if constexpr (one_packet_pages) {
                    gen_issue::read_packet<false>(page_noc_addr, l1_write_addr, page_bytes);
                    ++packets;
                } else {
                    packets += gen_issue::read_span(page_noc_addr, l1_write_addr, page_bytes);
                }
                l1_write_addr += slot_bytes;
            }
            gen_issue::count_reads(packets);
        }
    }
    gen_issue::EarlyPush push(cb_page_staging, block_pages);
    {
        G6C_ZONE("g6c_rd_barrier");
        if constexpr (page_stride != 1) {
            noc_async_read_barrier();
            if constexpr (noc_split) {
                noc_async_read_barrier(other_noc);
            }
        } else {
            gen_issue::reads_barrier();
        }
    }
    push.push<cb_page_staging, block_pages>();
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr bool logical_rows = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t page_stride = get_compile_time_arg_val(3);
    constexpr uint8_t bank_endpoint_noc = get_compile_time_arg_val(4);
    constexpr bool bank_stagger = get_compile_time_arg_val(5) != 0;
    constexpr bool noc_split = get_compile_time_arg_val(6) != 0;
    constexpr bool per_core_vc = get_compile_time_arg_val(7) != 0;
    // CB slot stride: >= this side's aligned page (the two sides' aligned pages differ when DRAM and L1
    // alignments differ); equal to it on a bank run, which moves a block as one span.
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t walk_ct_base = 9;
    constexpr auto x_args = TensorAccessorArgs<walk_ct_base + gen_clone::PARTIAL_TILE_CT_ARGS>();
    constexpr uint32_t page_bytes = x_args.get_aligned_page_size();
    static_assert(slot_bytes >= page_bytes, "gen_clone: a CB slot holds one aligned page");
    static_assert(page_stride == 1 || slot_bytes == page_bytes, "gen_clone: a bank run moves its block as one span");
    static_assert(page_stride == 1 || page_stride == NUM_DRAM_BANKS, "gen_clone: a run steps 1 page or 1 bank cycle");
    static_assert(page_stride == 1 || !logical_rows, "gen_clone: logical_rows walks consecutive page ids");
    static_assert(
        bank_endpoint_noc < NUM_NOCS || (page_stride == 1 && bank_endpoint_noc == NUM_NOCS),
        "gen_clone: bank_endpoint_noc names a NoC, or NUM_NOCS (own NoC) on a consecutive-page walk");
    static_assert(page_stride == 1 || !bank_stagger, "gen_clone: a bank run is already one bank");
    static_assert(!noc_split || page_stride != 1, "gen_clone: only a bank run splits over both NoCs");
    static_assert(!noc_split || NOC_MODE == DM_DYNAMIC_NOC, "gen_clone: issuing on both NoCs needs DM_DYNAMIC_NOC");
    static_assert(!per_core_vc || page_stride != 1, "gen_clone: only a bank run picks its VC per core");
    static_assert(page_stride != 1 || NOC_MODE == DM_DEDICATED_NOC, "gen_clone: raw reads need DM_DEDICATED_NOC");

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t num_pages_this_core = get_arg_val<uint32_t>(1);
    const uint32_t rotate = bank_stagger ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t bank_vc = per_core_vc ? get_arg_val<uint32_t>(3) : NOC_UNICAST_WRITE_VC;
    const uint32_t other_noc_pages = noc_split ? get_arg_val<uint32_t>(4) : 0;

    const auto x_accessor = TensorAccessor(x_args, x_addr);
    gen_clone::PartialTileWalk<walk_ct_base> walk(start_page + rotate);

    uint32_t first_page = start_page + rotate;
    uint32_t pages_left = num_pages_this_core;
    bool first_block = true;
    while (pages_left != 0) {
        const uint32_t block_extent = pages_left < block_pages ? pages_left : block_pages;
        load_block<
            cb_page_staging,
            block_pages,
            logical_rows,
            page_stride,
            bank_endpoint_noc,
            bank_stagger,
            noc_split,
            page_bytes,
            slot_bytes>(
            x_accessor,
            walk,
            first_page,
            block_extent,
            start_page,
            num_pages_this_core,
            bank_vc,
            other_noc_pages,
            first_block);
        first_page += block_extent * page_stride;
        pages_left -= block_extent;
        first_block = false;
    }
}
