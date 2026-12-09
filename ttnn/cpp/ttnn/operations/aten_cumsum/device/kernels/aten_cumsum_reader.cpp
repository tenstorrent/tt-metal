// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cumsum reader (NCRISC / NoC0) — block operation `load_block` of every regime.
//
// One page walk serves all three regimes (op_design.md -> Blocking Model). x is viewed as units (independent scan
// lines: rows of tiles, columns of tiles, or tile positions) x scan steps; tile (unit u, step s) is page
//   (u / unit_stride) * scan_tiles * unit_stride + (u % unit_stride) + s * unit_stride
// with unit_stride = 1 for stream_rows (rows of tiles, W contiguous), tensor_w_tiles for stream_columns (a column of
// tiles at page stride W) and inner for stream_outer (whole tiles at stride inner along d). unit_stride and scan_tiles
// are compile-time, so stream_rows' walk folds to its plain `row * tensor_w_tiles + w`.
//
// This core owns units [start_unit, start_unit + core_units) and, of each, the scan range [start_s, start_s +
// core_s). It walks them block by block in the same order as compute and the writer: unit blocks of block_units units,
// and inside each unit block, scan blocks of block_scan tiles. A block's valid tiles land contiguously: unit-major
// (slot r * s_valid + s) for the line scans, whose compute walks a block line by line; step-major (slot
// s * units_valid + r, CT flag step_major) for stream_outer, whose compute walks a block step by step (block_units
// positions x block_scan steps of the outer dim).
//
// Per block: one cb_reserve_back(block_tiles), a batch of async page reads (valid tiles only, whole pages), ONE read
// barrier, one cb_push_back(block_tiles). Push/wait/pop always use the NOMINAL block_tiles so the CB ring closes on
// ragged blocks too (ttnn-cb-memory-fundamentals.md, ring-wrap invariant).
//
// row_split_exchange (ROW_SPLIT_EXCHANGE, Refinement 3): this core's range is chunk k of one row of tiles. After the
// chunk is read, the reader runs the row's band exchange (op_design.md, "Tensix-to-Tensix contract"):
//   - export (every chunk but the row's last, whose total is nobody's offset): wait for compute's band tile in
//     cb_state_band, write its first BAND_BYTES (the (hi, lo) carry, slot 0) to slot k of the root's cb_totals_gather,
//     and bump the root's arrival semaphore once the write has landed. (Refinement 6 moved this from the writer to the
//     reader, which is idle here: the writer of a row0_compact chunk is streaming the output's zero padding from the
//     start, and a write barrier there would wait for all of it.)
//   - the root (k = 0) waits until the K - 1 bands of chunks 0..K-2 have landed in its cb_totals_gather, then
//     multicasts the whole gathered array once to the same address on the row's other cores (ttnn.Mcast channel
//     `bands_mcast`). The root folds nothing from the gather: its offset is 0.
//   - every other core waits for the multicast and hands compute the gather tiles that hold bands 0..k-1.
//
// row0_compact (ROW0_COMPACT, Refinement 6; with ROW_SPLIT_EXCHANGE): x has one valid row per tile (H == 1), so only
// row 0 of each tile is read: its two 64 B face rows (faces 0 and 1 for a 32-bit tile). TILE tiles' row 0 land in one
// compacted page, x row r of the page (lane r of the scan) holding a contiguous segment of the chunk: with M =
// ceil(n / TILE) pages for the chunk's n tiles, compacted page m, row r = row 0 of chunk tile r * M + m. Slots past the
// chunk (r * M + m >= n: the tail of the last segments) are zeroed (a NoC loopback read of MEM_ZEROS), so they add 0 to
// their segments' totals. Blocks are block_scan compacted pages; one read barrier per block, as above.
// op "prod" (Refinement 7): the identity is 1, so those slots are filled with x-format 1s instead (CT arg
// slot_fill_bits != 0), by NoC loopback reads of one tile row of 1s (cb_identity_row, written once here: 16 words), so
// a partial last segment keeps its product and the chunk's product (its exported band) is the product of its tiles.
// Perf round 2 (measured; perf_experiments/row0_dram_requests): the row-0 reads are a pure read phase split over both
// DRAM endpoints of each bank, and the result rows go out on this reader's NoC0:
//   - this reader reads each tile's face-0 row (offset 0) on NoC0; the writer reads its face-1 row (offset face_bytes)
//     on NoC1 into the same reserved block, under two local L1 flag words: after cb_reserve_back of block b this
//     reader publishes `reserved = b + 1`, the writer lands its share and publishes `landed = b + 1`, and only then is
//     the block pushed (the writer never calls the CB API on cb_input_tiles: one producer, the block's bytes from two
//     RISCs);
//   - once the band exchange is done this reader raises `exch_done`, which releases the writer's zero padding (nothing
//     pads before it: the write stream would queue the reads behind it in DRAM);
//   - this reader then consumes cb_output_tiles: each chunk tile's row 0 as two 64 B face-row writes on NoC0 (W edge of
//     x's last tile zeroed in L1 first), overlapping the writer's padding on NoC1.
//
// Both-NoC dataflow (ALT_NOC_DATAFLOW, Refinement 8; whole-tile row split only, see aten_cumsum_alt_noc.hpp): the
// chunk's alt read blocks are the writer's (NoC1), so this walk skips them (same block indices as compute's); after the
// exchange this reader writes the chunk's alt write blocks to DRAM on NoC0 from cb_output_alt (NoC0 is otherwise idle
// once the reads are done).
//
// Stage zones (MaybeDeviceZoneScope, permanent; ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp): rd_read (the
// whole read phase) split per block into rd_reserve (back-pressure: compute has not freed the CB), rd_issue (address
// generation + NoC command issue, RISC-serial) and rd_barrier (waiting for the reads to land); the exchange as
// rd_export (band out to the root), rd_gather_wait / rd_mcast_send (root) or rd_mcast_recv (the others: waiting for
// the root's multicast); the both-NoC alt writes as rd_alt_write split per block into rd_altw_wait / rd_altw_issue,
// plus rd_altw_barrier; row0_compact adds rd_wait_landed (per block: the writer's face-1 share) and the result rows as
// rd_rows split per block into rd_rows_wait (starved: compute has not packed the block) / rd_rows_issue, plus
// rd_rows_barrier.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "aten_cumsum_alt_noc.hpp"
#include "aten_cumsum_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#ifdef ROW_SPLIT_EXCHANGE
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#endif

#ifdef ISSUE_ROTATION
constexpr bool kIssueRotation = true;
#else
constexpr bool kIssueRotation = false;
#endif

void kernel_main() {
    using namespace aten_cumsum;
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(dm_ct::CB);
    constexpr uint32_t page_size = get_compile_time_arg_val(dm_ct::PAGE_SIZE);
    constexpr uint32_t unit_stride =
        get_compile_time_arg_val(dm_ct::UNIT_STRIDE);                             // pages between scan steps of a unit
    constexpr uint32_t scan_tiles = get_compile_time_arg_val(dm_ct::SCAN_TILES);  // the scan axis' extent in tiles
    constexpr uint32_t block_units = get_compile_time_arg_val(dm_ct::BLOCK_UNITS);
    constexpr uint32_t block_scan = get_compile_time_arg_val(dm_ct::BLOCK_SCAN);
    constexpr bool step_major = get_compile_time_arg_val(dm_ct::STEP_MAJOR) != 0;  // in-block slot s * units_valid + r
    constexpr auto x_args = TensorAccessorArgs<dm_ct::COUNT>();
    constexpr uint32_t block_tiles = block_units * block_scan;
    constexpr uint32_t group_pages = scan_tiles * unit_stride;  // pages of unit_stride consecutive units' whole lines

    const uint32_t x_addr = get_common_arg_val<uint32_t>(reader_common::X_ADDR);
    const uint32_t start_unit = get_arg_val<uint32_t>(reader_rt::START_UNIT);
    [[maybe_unused]] const uint32_t core_units = get_arg_val<uint32_t>(reader_rt::CORE_UNITS);  // 1 under ROW0_COMPACT
    const uint32_t start_s = get_arg_val<uint32_t>(reader_rt::START_S);
    const uint32_t core_s = get_arg_val<uint32_t>(reader_rt::CORE_S);
    // Bank stagger (catalog bank_stagger; compiled in by ISSUE_ROTATION): each line's tiles are issued from position
    // issue_rot (mod the block's valid tiles), wrapping, so cores whose lines start on the same DRAM bank start on
    // different banks. Without the define the walk is the plain in-order one.
    [[maybe_unused]] const uint32_t issue_rot = get_arg_val<uint32_t>(reader_rt::ISSUE_ROT);

    const auto x_accessor = TensorAccessor(x_args, x_addr, page_size);
#ifdef ALT_NOC_DATAFLOW
    constexpr uint32_t alt_args = x_args.next_compile_time_args_offset() + 5;  // after the exchange's 5
    constexpr uint32_t alt_read_period = get_compile_time_arg_val(alt_args + 0);
    constexpr uint32_t alt_write_period = get_compile_time_arg_val(alt_args + 1);
#else
    constexpr uint32_t alt_read_period = 0;
#endif

#ifdef ROW0_COMPACT
    {
        // One unit (a row split core holds one chunk); n = core_s tiles of it, M compacted pages.
        constexpr uint32_t face_bytes = page_size / 4;   // a tile is 4 faces
        constexpr uint32_t row_bytes = face_bytes / 16;  // a face is 16 rows
        constexpr uint32_t lanes = 32;                   // x rows of a compacted page = TILE segments
        const uint32_t n = core_s;
        const uint32_t pages = (n + lanes - 1) / lanes;
        const uint32_t page_base = start_unit * scan_tiles + start_s;  // the chunk's first tile (unit_stride 1)
        // After the exchange's 5 CT args: the bits of the op's identity in x's format (0: a sum, the zeros path).
        constexpr uint32_t cx_args = x_args.next_compile_time_args_offset() + 5;
        constexpr uint32_t slot_fill_bits = get_compile_time_arg_val(cx_args + 0);
        constexpr uint32_t cb_identity_row = get_compile_time_arg_val(cx_args + 1);
        // The read split's flag words (local semaphores, 0 at launch): see the header.
        constexpr uint32_t sem_reserved = get_compile_time_arg_val(cx_args + 2);
        constexpr uint32_t sem_landed = get_compile_time_arg_val(cx_args + 3);
        volatile tt_l1_ptr uint32_t* reserved =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_reserved));
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_landed));
        Noc noc;
        CircularBuffer in_cb(cb_input_tiles);
        [[maybe_unused]] uint64_t identity_row = 0;
        if constexpr (slot_fill_bits != 0) {
            // One tile row of 1s (row_bytes / 4 words), the loopback source of every fill below; reader-only scratch.
            const uint32_t row_addr = get_write_ptr(cb_identity_row);
            volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_addr);
            for (uint32_t i = 0; i < row_bytes / sizeof(uint32_t); ++i) {
                row[i] = slot_fill_bits;
            }
            identity_row = get_noc_addr(row_addr);
        }
        MaybeDeviceZoneScope("rd_read");
        for (uint32_t m0 = 0, b = 0; m0 < pages; m0 += block_scan, ++b) {
            const uint32_t m_valid = (pages - m0) < block_scan ? (pages - m0) : block_scan;
            {
                MaybeDeviceZoneScope("rd_reserve");
                cb_reserve_back(cb_input_tiles, block_tiles);
            }
            *reserved = b + 1;  // the writer may land its face-1 rows in this block
            const uint32_t block_addr = get_write_ptr(cb_input_tiles);
            {
                MaybeDeviceZoneScope("rd_issue");
                for (uint32_t mm = 0; mm < m_valid; ++mm) {
                    const uint32_t m = m0 + mm;
                    for (uint32_t r = 0; r < lanes; ++r) {
                        // x row r of the page: face 0 / 1 for r < 16, faces 2 / 3 below; the second face row is
                        // face_bytes on
                        const uint32_t slot =
                            mm * page_size + (r < 16 ? 0 : 2 * face_bytes) + (r & 15) * row_bytes;  // from block_addr
                        const uint32_t t = r * pages + m;  // chunk tile of this slot
                        if (t < n) {
                            // The face-0 row; the writer reads the face-1 row (+ face_bytes) on NoC1.
                            noc_async_read(x_accessor.get_noc_addr(page_base + t), block_addr + slot, row_bytes);
                        } else if constexpr (slot_fill_bits == 0) {
                            noc.async_write_zeros(in_cb, row_bytes, {.offset_bytes = slot});
                            noc.async_write_zeros(in_cb, row_bytes, {.offset_bytes = slot + face_bytes});
                        } else {
                            noc_async_read(identity_row, block_addr + slot, row_bytes);
                            noc_async_read(identity_row, block_addr + slot + face_bytes, row_bytes);
                        }
                    }
                }
            }
            {
                MaybeDeviceZoneScope("rd_barrier");
                noc_async_read_barrier();  // the reads and the loopback zero reads alike
            }
            {
                MaybeDeviceZoneScope("rd_wait_landed");
                while (*landed < b + 1) {  // the writer's face-1 rows of this block have landed
                }
            }
            cb_push_back(cb_input_tiles, block_tiles);
        }
    }
#else
    [[maybe_unused]] uint32_t block_index = 0;  // walk order, as compute's (aten_cumsum_alt_noc.hpp)
    {
        MaybeDeviceZoneScope("rd_read");
        for (uint32_t u0 = 0; u0 < core_units; u0 += block_units) {
            const uint32_t units_valid = (core_units - u0) < block_units ? (core_units - u0) : block_units;
            for (uint32_t s0 = 0; s0 < core_s; s0 += block_scan) {
                const uint32_t s_valid = (core_s - s0) < block_scan ? (core_s - s0) : block_scan;
                if (alt_noc_block(alt_read_period, block_index++)) {
                    continue;  // the writer reads this block on NoC1 (into cb_input_alt)
                }

                {
                    MaybeDeviceZoneScope("rd_reserve");
                    cb_reserve_back(cb_input_tiles, block_tiles);
                }
                const uint32_t block_addr = get_write_ptr(cb_input_tiles);
                // In-block slot of tile (r, s): unit-major r * s_valid + s, or step-major s * units_valid + r.
                const uint32_t slot_step_bytes = step_major ? units_valid * page_size : page_size;
                {
                    MaybeDeviceZoneScope("rd_issue");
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
                                noc_async_read_page(page, x_accessor, l1_addr);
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
                                noc_async_read_page(page, x_accessor, l1_addr);
                                page += unit_stride;
                                l1_addr += slot_step_bytes;
                            }
                        }
                    }
                }
                {
                    MaybeDeviceZoneScope("rd_barrier");
                    noc_async_read_barrier();
                }
                cb_push_back(cb_input_tiles, block_tiles);
            }
        }
    }
#endif

#ifdef ROW_SPLIT_EXCHANGE
    constexpr uint32_t ex_args = x_args.next_compile_time_args_offset();
    constexpr uint32_t cb_state_band = get_compile_time_arg_val(ex_args + 0);
    constexpr uint32_t cb_totals_gather = get_compile_time_arg_val(ex_args + 1);
    constexpr uint32_t sem_bands_arrived = get_compile_time_arg_val(ex_args + 2);
    constexpr uint32_t num_bands = get_compile_time_arg_val(ex_args + 3);  // K - 1: bands of chunks 0..K-2
    constexpr uint32_t band_bytes = get_compile_time_arg_val(ex_args + 4);
    constexpr auto bands_mcast = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("bands_mcast_ct_offset"),
        get_named_compile_time_arg_val("bands_mcast_rt_offset")>();
    const uint32_t chunk_index = get_arg_val<uint32_t>(reader_rt::CHUNK_INDEX);
    const uint32_t gather_tiles = get_arg_val<uint32_t>(reader_rt::GATHER_TILES);  // bands 0..k-1 (0 on the root)
    const uint32_t root_x = get_arg_val<uint32_t>(reader_rt::ROOT_X);
    const uint32_t root_y = get_arg_val<uint32_t>(reader_rt::ROOT_Y);
    const uint32_t exports_band = get_arg_val<uint32_t>(reader_rt::EXPORTS_BAND);

    Noc noc;
    Semaphore<> bands_arrived(sem_bands_arrived);
    // The gather CB has one layout on every core, so its base is the same L1 address everywhere: the chunk cores
    // target it on the root, and the multicast lands at it on the other cores.
    if (exports_band) {
        MaybeDeviceZoneScope("rd_export");
        // This core never reserves the gather CB before its multicast lands, so its write pointer is the base.
        const uint32_t slot_addr = get_write_ptr(cb_totals_gather) + chunk_index * band_bytes;
        cb_wait_front(cb_state_band, 1);
        noc_async_write(get_read_ptr(cb_state_band), get_noc_addr(root_x, root_y, slot_addr), band_bytes);
        noc_async_write_barrier();  // the band has landed before the root may count it
        bands_arrived.up(noc, root_x, root_y, 1);
        cb_pop_front(cb_state_band, 1);
        noc_async_atomic_barrier();  // the increment is acked (the root's own included) before the root counts
    }
    if (chunk_index == 0) {
        const uint32_t gather_base = get_write_ptr(cb_totals_gather);
        {
            MaybeDeviceZoneScope("rd_gather_wait");
            bands_arrived.wait_min(num_bands);
        }
        MaybeDeviceZoneScope("rd_mcast_send");
#ifdef ROW0_COMPACT
        // The gathered bands are never rewritten, so the source needs no guard (Guard's trid-scoped flush has no
        // dynamic-NoC form); the barrier keeps the kernel alive until the multicast has landed.
        bands_mcast.sender(noc).send<dataflow_kernel_lib::SourceL1Guard::CallerManaged>(
            gather_base, gather_base, num_bands * band_bytes);
        noc_async_write_barrier();
#else
        bands_mcast.sender(noc).send(gather_base, gather_base, num_bands * band_bytes);
#endif
    } else {
        MaybeDeviceZoneScope("rd_mcast_recv");
        cb_reserve_back(cb_totals_gather, gather_tiles);
        bands_mcast.receiver(noc).receive();
        cb_push_back(cb_totals_gather, gather_tiles);
    }
#ifdef ROW0_COMPACT
    {
        constexpr uint32_t cx_args = x_args.next_compile_time_args_offset() + 5;  // after the exchange's 5
        constexpr uint32_t sem_exch_done = get_compile_time_arg_val(cx_args + 4);
        constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(cx_args + 5);
        constexpr uint32_t out_page_size = get_compile_time_arg_val(cx_args + 6);
        constexpr uint32_t w_tail = get_compile_time_arg_val(cx_args + 7);  // valid columns of x's last tile
        constexpr auto out_args = TensorAccessorArgs<cx_args + 9>();
        // The row's exchange is done: release the writer's zero padding (it pads nothing before this).
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_exch_done)) = 1;
        const auto out_accessor =
            TensorAccessor(out_args, get_arg_val<uint32_t>(reader_rt::TAIL_OUT_ADDR), out_page_size);
        constexpr uint32_t face_bytes = out_page_size / 4;
        constexpr uint32_t row_bytes = face_bytes / 16;
        {
            // This reader's share of the output padding, pages rd_pad_first + rd_pad_stride * j, j < rd_pad_count, from
            // the writer's zero page (zeroed before the writer's split reads, which precede this exchange). The host
            // gives it pages only for an L1 output (a DRAM output's padding is all the writer's: measured faster).
            const uint32_t rd_pad_first = get_arg_val<uint32_t>(reader_rt::PAD_FIRST);
            const uint32_t rd_pad_stride = get_arg_val<uint32_t>(reader_rt::PAD_STRIDE);
            const uint32_t rd_pad_count = get_arg_val<uint32_t>(reader_rt::PAD_COUNT);
            constexpr uint32_t cb_zero_page = get_compile_time_arg_val(cx_args + 8);
            const uint32_t zeros = get_write_ptr(cb_zero_page);  // never reserved: the page's base
            MaybeDeviceZoneScope("rd_pad");
            for (uint32_t j = 0, page = rd_pad_first; j < rd_pad_count; ++j, page += rd_pad_stride) {
                const uint64_t dst = out_accessor.get_noc_addr(page);
                noc_async_write(zeros, dst + row_bytes, face_bytes - row_bytes);
                noc_async_write(zeros, dst + face_bytes + row_bytes, 3 * face_bytes - row_bytes);
            }
        }

        // Row 0 of every chunk tile of the compacted result pages, block by block as compute packs them: compacted
        // page m, x row r = chunk tile r * M + m; two face-row writes per tile. Before that, x's last tile (the row's
        // last chunk only) has its columns >= w_tail zeroed in the page (at most 31 words): its padding columns came
        // out of the scan, compute runs no edge pass in this regime. The writer's padding never touches these bytes.
        constexpr uint32_t lanes = 32;
        const uint32_t n = core_s;
        const uint32_t pages = (n + lanes - 1) / lanes;
        const uint32_t page_base = start_unit * scan_tiles + start_s;
        const uint32_t w_edge_tile = (w_tail < lanes && start_s + core_s == scan_tiles) ? n - 1 : 0xFFFFFFFFu;
        {
            MaybeDeviceZoneScope("rd_rows");
            for (uint32_t m0 = 0; m0 < pages; m0 += block_scan) {
                const uint32_t m_valid = (pages - m0) < block_scan ? (pages - m0) : block_scan;
                {
                    MaybeDeviceZoneScope("rd_rows_wait");
                    cb_wait_front(cb_output_tiles, block_tiles);
                }
                MaybeDeviceZoneScope("rd_rows_issue");
                const uint32_t block_addr = get_read_ptr(cb_output_tiles);
                for (uint32_t mm = 0; mm < m_valid; ++mm) {
                    for (uint32_t r = 0; r < lanes; ++r) {
                        const uint32_t t = r * pages + m0 + mm;  // chunk tile of x row r of page m
                        if (t >= n) {
                            break;  // t grows with r: the rest of the page is past the chunk
                        }
                        const uint32_t l1 =
                            block_addr + mm * out_page_size + (r < 16 ? 0 : 2 * face_bytes) + (r & 15) * row_bytes;
                        if (t == w_edge_tile) {
                            // Columns >= w_tail of this row 0 (face row 0 holds columns 0-15, face row 1 16-31).
                            volatile tt_l1_ptr uint32_t* row0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
                            volatile tt_l1_ptr uint32_t* row1 =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + face_bytes);
                            for (uint32_t c = w_tail; c < lanes; ++c) {
                                (c < 16 ? row0[c] : row1[c - 16]) = 0;
                            }
                        }
                        const uint64_t dst = out_accessor.get_noc_addr(page_base + t);
                        noc_async_write(l1, dst, row_bytes);
                        noc_async_write(l1 + face_bytes, dst + face_bytes, row_bytes);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_output_tiles, block_tiles);
            }
        }
        MaybeDeviceZoneScope("rd_rows_barrier");
        noc_async_write_barrier();
    }
#endif
#ifdef ALT_NOC_DATAFLOW
    if constexpr (alt_write_period != 0) {
        // The chunk's alt write blocks (one unit, unit_stride 1: the row split's walk), on this RISC's NoC0.
        constexpr uint32_t cb_output_alt = get_compile_time_arg_val(alt_args + 2);
        constexpr uint32_t out_page_size = get_compile_time_arg_val(alt_args + 3);
        constexpr auto out_args = TensorAccessorArgs<alt_args + 4>();
        const auto out_accessor =
            TensorAccessor(out_args, get_arg_val<uint32_t>(reader_rt::TAIL_OUT_ADDR), out_page_size);
        const uint32_t page_base = start_unit * scan_tiles + start_s;
        uint32_t b = 0;
        MaybeDeviceZoneScope("rd_alt_write");
        for (uint32_t s0 = 0; s0 < core_s; s0 += block_scan) {
            if (!alt_noc_block(alt_write_period, b++)) {
                continue;  // the writer's block (NoC1)
            }
            const uint32_t s_valid = (core_s - s0) < block_scan ? (core_s - s0) : block_scan;
            {
                MaybeDeviceZoneScope("rd_altw_wait");
                cb_wait_front(cb_output_alt, block_tiles);
            }
            {
                MaybeDeviceZoneScope("rd_altw_issue");
                const uint32_t l1_addr = get_read_ptr(cb_output_alt);
                for (uint32_t s = 0; s < s_valid; ++s) {
                    noc_async_write_page(page_base + s0 + s, out_accessor, l1_addr + s * out_page_size);
                }
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_output_alt, block_tiles);
        }
        {
            MaybeDeviceZoneScope("rd_altw_barrier");
            noc_async_write_barrier();
        }
    }
#endif
#endif
}
