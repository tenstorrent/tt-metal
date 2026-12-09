// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cumsum writer (BRISC / NoC1) — block operation `store_block` of every regime.
//
// Mirror of the reader: same page formula (unit_stride, scan_tiles), same per-core unit / scan ranges, same block
// walk, same in-block slot layout (unit-major r * s_valid + s, or step-major s * units_valid + r). Per block: one
// cb_wait_front(block_tiles), a batch of async page writes (valid tiles only), ONE flush (the data has left L1, so the
// CB pages may be recycled), one cb_pop_front(block_tiles). A single write barrier at the end makes every write land
// before the kernel exits.
//
// row_split_exchange (Refinement 3): the band exchange is the reader's (it exports the chunk's state band too); the
// writer writes the chunk's output as above.
//
// row0_compact (ROW0_COMPACT, Refinement 6; a row split over compacted pages, see the reader): every output tile has
// one valid row (row 0: two face rows, faces 0 and 1), everything else is padding that must be zeros. Perf round 2
// (measured; perf_experiments/row0_dram_requests):
//   1. The row-0 reads are split over both DRAM endpoints: per block of compacted pages, once the reader has reserved
//      it (local flag `reserved`), this writer reads each chunk tile's face-1 row (offset face_bytes) on NoC1 into the
//      block (ring slot b % cb_depth_blocks of cb_input_tiles: this RISC never moves that CB's pointers, so its write
//      pointer is the CB's base) and raises `landed`; the reader pushes the block only then.
//   2. Nothing is padded before the row's band exchange is done (local flag `exch_done`, raised by the reader): a
//      concurrent write stream queues the grid's row-0 reads behind it in DRAM, and the reads gate the exchange.
//      Carve-out (CT arg pad_after_exchange = 0, measured): an L1 output pads at once.
//   3. Then this writer pads ONE run of output pages, `pad_first + pad_stride * j` for j < pad_count, assigned on the
//      host (`_row0_pad_runs`): for a DRAM output pages of one bank (adjacent in that bank), the bank picked so that
//      this core's NoC1 route to it is short; the runs of all cores partition the whole output. Bytes [row, face) and
//      [face + row, 4 face) of each page, from a zeroed page (cb_zero_page, zeroed once by a NoC loopback read of
//      MEM_ZEROS). Row 0 (the results) is the reader's (NoC0), so the two never write the same bytes.
// One write barrier at the end.
//
// Both-NoC dataflow (ALT_NOC_DATAFLOW, Refinement 8; whole-tile row split only, see aten_cumsum_alt_noc.hpp): before
// its writes this writer reads the chunk's alt read blocks from DRAM on NoC1 into cb_input_alt (NoC1 is otherwise idle
// until the exchange is done); its write walk skips the chunk's alt write blocks, which the reader writes on NoC0.
//
// Stage zones (MaybeDeviceZoneScope, permanent; ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp): wr_alt_read (the
// both-NoC alt reads) split per block into wr_altr_reserve / wr_altr_issue / wr_altr_barrier; wr_write (the whole write
// phase) split per block into wr_wait (starved: compute has not packed the block) and wr_issue (address generation +
// NoC command issue + flush); row0_compact instead has wr_zero_init, wr_split_read (per block wr_split_wait: the
// reader has not reserved it yet; wr_split_issue; wr_split_barrier), wr_wait_exch (the row's exchange) and wr_pad;
// wr_barrier (the last writes landing).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "aten_cumsum_alt_noc.hpp"
#include "aten_cumsum_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#ifdef ROW0_COMPACT
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#endif

#ifdef ISSUE_ROTATION
constexpr bool kIssueRotation = true;
#else
constexpr bool kIssueRotation = false;
#endif

void kernel_main() {
    using namespace aten_cumsum;
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(dm_ct::CB);
    constexpr uint32_t page_size = get_compile_time_arg_val(dm_ct::PAGE_SIZE);
    constexpr uint32_t unit_stride =
        get_compile_time_arg_val(dm_ct::UNIT_STRIDE);                             // pages between scan steps of a unit
    constexpr uint32_t scan_tiles = get_compile_time_arg_val(dm_ct::SCAN_TILES);  // the scan axis' extent in tiles
    constexpr uint32_t block_units = get_compile_time_arg_val(dm_ct::BLOCK_UNITS);
    constexpr uint32_t block_scan = get_compile_time_arg_val(dm_ct::BLOCK_SCAN);
    constexpr bool step_major = get_compile_time_arg_val(dm_ct::STEP_MAJOR) != 0;  // in-block slot s * units_valid + r
    constexpr auto out_args = TensorAccessorArgs<dm_ct::COUNT>();
    constexpr uint32_t block_tiles = block_units * block_scan;
    constexpr uint32_t group_pages = scan_tiles * unit_stride;  // pages of unit_stride consecutive units' whole lines

    const uint32_t out_addr = get_common_arg_val<uint32_t>(writer_common::OUT_ADDR);
    const uint32_t start_unit = get_arg_val<uint32_t>(writer_rt::START_UNIT);
    [[maybe_unused]] const uint32_t core_units = get_arg_val<uint32_t>(writer_rt::CORE_UNITS);  // 1 under ROW0_COMPACT
    const uint32_t start_s = get_arg_val<uint32_t>(writer_rt::START_S);
    const uint32_t core_s = get_arg_val<uint32_t>(writer_rt::CORE_S);
    // Bank stagger (catalog bank_stagger; compiled in by ISSUE_ROTATION): each line's tiles are issued from position
    // issue_rot (mod the block's valid tiles), wrapping, so cores whose lines start on the same DRAM bank start on
    // different banks. Without the define the walk is the plain in-order one.
    [[maybe_unused]] const uint32_t issue_rot = get_arg_val<uint32_t>(writer_rt::ISSUE_ROT);

    const auto out_accessor = TensorAccessor(out_args, out_addr, page_size);
#ifdef ALT_NOC_DATAFLOW
    constexpr uint32_t alt_args = out_args.next_compile_time_args_offset();
    constexpr uint32_t alt_read_period = get_compile_time_arg_val(alt_args + 0);
    constexpr uint32_t alt_write_period = get_compile_time_arg_val(alt_args + 1);
    if constexpr (alt_read_period != 0) {
        // The chunk's alt read blocks (one unit, unit_stride 1: the row split's walk), on this RISC's NoC1.
        constexpr uint32_t cb_input_alt = get_compile_time_arg_val(alt_args + 2);
        constexpr uint32_t in_page_size = get_compile_time_arg_val(alt_args + 3);
        constexpr auto x_args = TensorAccessorArgs<alt_args + 4>();
        const auto x_accessor = TensorAccessor(x_args, get_arg_val<uint32_t>(writer_rt::TAIL_X_ADDR), in_page_size);
        const uint32_t page_base = start_unit * scan_tiles + start_s;
        uint32_t b = 0;
        MaybeDeviceZoneScope("wr_alt_read");
        for (uint32_t s0 = 0; s0 < core_s; s0 += block_scan) {
            if (!alt_noc_block(alt_read_period, b++)) {
                continue;  // the reader's block (NoC0)
            }
            const uint32_t s_valid = (core_s - s0) < block_scan ? (core_s - s0) : block_scan;
            {
                MaybeDeviceZoneScope("wr_altr_reserve");
                cb_reserve_back(cb_input_alt, block_tiles);
            }
            {
                MaybeDeviceZoneScope("wr_altr_issue");
                const uint32_t l1_addr = get_write_ptr(cb_input_alt);
                for (uint32_t s = 0; s < s_valid; ++s) {
                    noc_async_read_page(page_base + s0 + s, x_accessor, l1_addr + s * in_page_size);
                }
            }
            {
                MaybeDeviceZoneScope("wr_altr_barrier");
                noc_async_read_barrier();
            }
            cb_push_back(cb_input_alt, block_tiles);
        }
    }
#else
    constexpr uint32_t alt_write_period = 0;
#endif

#ifdef ROW0_COMPACT
    {
        constexpr uint32_t cp_args = out_args.next_compile_time_args_offset();
        constexpr uint32_t cb_zero_page = get_compile_time_arg_val(cp_args + 0);
        constexpr uint32_t sem_reserved = get_compile_time_arg_val(cp_args + 1);  // read split flags, see above
        constexpr uint32_t sem_landed = get_compile_time_arg_val(cp_args + 2);
        constexpr uint32_t sem_exch_done = get_compile_time_arg_val(cp_args + 3);
        constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(cp_args + 4);
        constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(cp_args + 5);  // blocks in cb_input_tiles' ring
        // 0 for an L1 output (carve-out, measured): no DRAM queue to keep the reads out of, so the padding goes out at
        // once (the exchange wait cost (1, 151936) 21.8 -> 34.2 us there).
        constexpr bool pad_after_exchange = get_compile_time_arg_val(cp_args + 6) != 0;
        constexpr auto x_args = TensorAccessorArgs<cp_args + 7>();
        constexpr uint32_t face_bytes = page_size / 4;   // a tile is 4 faces
        constexpr uint32_t row_bytes = face_bytes / 16;  // a face is 16 rows
        constexpr uint32_t lanes = 32;                   // x rows of a compacted page
        static_assert(row_bytes / 16 == 4, "row0_compact moves 32-bit elements");
        const uint32_t n = core_s;
        const uint32_t pages = (n + lanes - 1) / lanes;
        const uint32_t page_base = start_unit * scan_tiles + start_s;  // the chunk's first tile (unit_stride 1)
        const auto x_accessor =
            TensorAccessor(x_args, get_arg_val<uint32_t>(writer_rt::TAIL_X_ADDR), page_size);  // x: 32-bit, same page
        const uint32_t pad_first = get_arg_val<uint32_t>(writer_rt::PAD_FIRST);
        const uint32_t pad_stride = get_arg_val<uint32_t>(writer_rt::PAD_STRIDE);
        const uint32_t pad_count = get_arg_val<uint32_t>(writer_rt::PAD_COUNT);
        volatile tt_l1_ptr uint32_t* reserved =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_reserved));
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_landed));
        volatile tt_l1_ptr uint32_t* exch_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_exch_done));

        Noc noc;
        CircularBuffer zero_cb(cb_zero_page);
        {
            MaybeDeviceZoneScope("wr_zero_init");
            noc.async_write_zeros(zero_cb, page_size);
            noc.write_zeros_l1_barrier();
        }
        const uint32_t zeros = get_write_ptr(cb_zero_page);  // never reserved: the page's base

        {
            // 1. This writer's share of the row-0 reads: the face-1 row of each chunk tile, block by block.
            MaybeDeviceZoneScope("wr_split_read");
            const uint32_t in_base = get_write_ptr(cb_input_tiles);
            constexpr uint32_t block_bytes = block_units * block_scan * page_size;
            for (uint32_t m0 = 0, b = 0; m0 < pages; m0 += block_scan, ++b) {
                const uint32_t m_valid = (pages - m0) < block_scan ? (pages - m0) : block_scan;
                {
                    MaybeDeviceZoneScope("wr_split_wait");
                    while (*reserved < b + 1) {
                    }
                }
                const uint32_t block_addr = in_base + (b % cb_depth_blocks) * block_bytes;
                {
                    MaybeDeviceZoneScope("wr_split_issue");
                    for (uint32_t mm = 0; mm < m_valid; ++mm) {
                        for (uint32_t r = 0; r < lanes; ++r) {
                            const uint32_t t = r * pages + m0 + mm;  // chunk tile of x row r of page m
                            if (t >= n) {
                                break;  // the reader fills the slots past the chunk
                            }
                            const uint32_t slot =
                                mm * page_size + (r < 16 ? 0 : 2 * face_bytes) + (r & 15) * row_bytes + face_bytes;
                            noc_async_read(
                                x_accessor.get_noc_addr(page_base + t) + face_bytes, block_addr + slot, row_bytes);
                        }
                    }
                }
                {
                    MaybeDeviceZoneScope("wr_split_barrier");
                    noc_async_read_barrier();
                }
                *landed = b + 1;
            }
        }
        if constexpr (pad_after_exchange) {
            // 2. Nothing is padded before the row's exchange (DRAM output).
            MaybeDeviceZoneScope("wr_wait_exch");
            while (*exch_done == 0) {
            }
        }
        {
            // 3. This core's padding run (face 0 rows 1-15, then face 1 rows 1-15 and faces 2, 3: two writes a page).
            MaybeDeviceZoneScope("wr_pad");
            for (uint32_t j = 0, page = pad_first; j < pad_count; ++j, page += pad_stride) {
                const uint64_t dst = out_accessor.get_noc_addr(page);
                noc_async_write(zeros, dst + row_bytes, face_bytes - row_bytes);
                noc_async_write(zeros, dst + face_bytes + row_bytes, 3 * face_bytes - row_bytes);
            }
        }
    }
#else
    [[maybe_unused]] uint32_t block_index = 0;  // walk order, as compute's (aten_cumsum_alt_noc.hpp)
    {
        MaybeDeviceZoneScope("wr_write");
        for (uint32_t u0 = 0; u0 < core_units; u0 += block_units) {
            const uint32_t units_valid = (core_units - u0) < block_units ? (core_units - u0) : block_units;
            for (uint32_t s0 = 0; s0 < core_s; s0 += block_scan) {
                const uint32_t s_valid = (core_s - s0) < block_scan ? (core_s - s0) : block_scan;
                if (alt_noc_block(alt_write_period, block_index++)) {
                    continue;  // the reader writes this block on NoC0 (from cb_output_alt)
                }

                {
                    MaybeDeviceZoneScope("wr_wait");
                    cb_wait_front(cb_output_tiles, block_tiles);
                }
                {
                    MaybeDeviceZoneScope("wr_issue");
                    const uint32_t block_addr = get_read_ptr(cb_output_tiles);
                    // In-block slot of tile (r, s): unit-major r * s_valid + s, or step-major s * units_valid + r.
                    const uint32_t slot_step_bytes = step_major ? units_valid * page_size : page_size;
                    for (uint32_t r = 0; r < units_valid; ++r) {
                        const uint32_t u = start_unit + u0 + r;
                        const uint32_t page0 =
                            (u / unit_stride) * group_pages + (u % unit_stride) + (start_s + s0) * unit_stride;
                        const uint32_t l1_addr0 = block_addr + (step_major ? r : r * s_valid) * page_size;
                        uint32_t page = page0;
                        uint32_t l1_addr = l1_addr0;
                        if constexpr (kIssueRotation) {
                            // Issue order: the line's s_valid tiles starting at issue_rot (mod s_valid), wrapping.
                            const uint32_t rot = issue_rot < s_valid ? issue_rot : issue_rot % s_valid;
                            page += rot * unit_stride;
                            l1_addr += rot * slot_step_bytes;
                            for (uint32_t s = rot, n = 0; n < s_valid; ++n) {
                                noc_async_write_page(page, out_accessor, l1_addr);
                                if (++s == s_valid) {
                                    s = 0;
                                    page = page0;
                                    l1_addr = l1_addr0;
                                } else {
                                    page += unit_stride;
                                    l1_addr += slot_step_bytes;
                                }
                            }
                        } else {
                            for (uint32_t s = 0; s < s_valid; ++s) {
                                noc_async_write_page(page, out_accessor, l1_addr);
                                page += unit_stride;
                                l1_addr += slot_step_bytes;
                            }
                        }
                    }
                    noc_async_writes_flushed();
                }
                cb_pop_front(cb_output_tiles, block_tiles);
            }
        }
    }
#endif
    MaybeDeviceZoneScope("wr_barrier");
    noc_async_write_barrier();
}
