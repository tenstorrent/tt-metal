// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding reader (NCRISC / NoC0).
//
// Per core: a contiguous range of units u in [unit_begin, unit_begin + num_units);
// unit u = (tile_row = u / width_chunks, chunk = u % width_chunks), 32 token slots x
// block_width_tiles tile-columns. Units are processed in blocks of block_tile_rows.
//
// Block operations (op_design.md -> Block schedule):
//   fetch_index_block  : one <=128 B index read per tile-row of the block into the
//                        reader-private slot ring (no barrier of its own). A TILE index
//                        (regime R2) is read as two 64 B face rows into the same slot.
//   gather_rows_block  : every valid slot's index value (read in L1, on device) becomes
//                        a table page id; one row-chunk read per valid slot.
//   fill_padding_block : rows past `valid` in a partial tile-row are zero-filled with
//                        local NoC reads from MEM_ZEROS (no DRAM traffic).
// Block retirement (CT arg read_trid_depth = T):
//   T == 0 : one drain-everything noc_async_read_barrier() per block; the index read of
//            block k+1 is issued before it, so its latency hides under block k's rows.
//   T >= 1 : trid sliding window (examples/trid_double_issue). Block k's row reads carry
//            transaction id (k % T) + 1; once T blocks are outstanding the OLDEST is retired
//            with a per-id barrier and pushed, so newer blocks stay on the wire. The CB write
//            pointer lags the in-flight blocks, so block k lands `in_flight` block-slots past
//            get_write_ptr(), wrapped at the end of cb_gathered_rows (sized row_cb_depth
//            blocks). Index reads carry their own id (T + 1); block k+1's index read is issued
//            BEFORE block k's rows so it has landed by the time block k+1 is gathered.
//
// Helper note: read_sticks_for_tilize cannot express a gather (its page ids are
// consecutive; here each page id is a device-read index value), so the reads are raw
// NoC reads through TensorAccessor (see op_design.md -> Helpers considered and rejected).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_index_slots = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(1);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t width_chunks = get_compile_time_arg_val(3);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(4);
    constexpr uint32_t index_slot_depth = get_compile_time_arg_val(5);
    constexpr uint32_t tensor_rows_per_image = get_compile_time_arg_val(6);
    constexpr uint32_t tokens_per_image = get_compile_time_arg_val(7);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t weight_page_bytes = get_compile_time_arg_val(9);
    constexpr bool index_is_tile = get_compile_time_arg_val(10) != 0;   // regime R2: TILE index tensor
    constexpr uint32_t read_trid_depth = get_compile_time_arg_val(11);  // 0 = full barrier per block
    constexpr uint32_t row_cb_depth = get_compile_time_arg_val(12);     // blocks in cb_gathered_rows
    constexpr auto index_args = TensorAccessorArgs<13>();
    constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

    const uint32_t index_addr = get_arg_val<uint32_t>(0);
    const uint32_t weight_addr = get_arg_val<uint32_t>(1);
    const uint32_t unit_begin = get_arg_val<uint32_t>(2);
    const uint32_t num_units = get_arg_val<uint32_t>(3);

    constexpr uint32_t tile_height = 32;
    constexpr uint32_t elem_bytes = 2;                                     // bf16
    constexpr uint32_t chunk_bytes = block_width_tiles * 32 * elem_bytes;  // one row chunk
    constexpr uint32_t slot_bytes = tile_height * sizeof(uint32_t);        // 32 indices
    constexpr uint32_t dram_read_align = 64;
    constexpr uint32_t zeros_bytes = MEM_ZEROS_SIZE;

    const uint32_t unit_bytes = get_tile_size(cb_gathered_rows) * block_width_tiles;
    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const auto weight_acc = TensorAccessor(weight_args, weight_addr, weight_page_bytes);
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);

#ifndef FRI_VARIANT
#define FRI_VARIANT 0
#endif
#if FRI_VARIANT != 0
    // fast_row_issue: per-bank (NoC xy, bank base) table, built once through the accessor itself
    // (page id b < NUM_DRAM_BANKS sits at offset 0 of bank b), so the per-row address is
    // bank_lo[id % NB] + (id / NB) * bank_stride + col_offset: no global-table loads per row.
    static_assert(noc_mode == DM_DEDICATED_NOC, "fast_row_issue raw issue assumes the dedicated-NoC counters");
    constexpr uint32_t NB = NUM_DRAM_BANKS;
    uint32_t bank_lo[NB];
    uint32_t bank_xy[NB];
    for (uint32_t b = 0; b < NB; ++b) {
        const uint64_t a = weight_acc.get_noc_addr(b, 0);
        bank_lo[b] = static_cast<uint32_t>(a);
        bank_xy[b] = static_cast<uint32_t>(a >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
    }
#if FRI_VARIANT >= 4
    // Bank-local page stride = the accessor's aligned page size (compile time: a shift for pow2 rows).
    constexpr uint32_t bank_stride =
        align_power_of_2(weight_page_bytes, interleaved_addr_gen::get_allocator_alignment<true>());
    ASSERT(bank_stride == static_cast<uint32_t>(weight_acc.get_noc_addr(NB, 0)) - bank_lo[0]);
#else
    const uint32_t bank_stride = static_cast<uint32_t>(weight_acc.get_noc_addr(NB, 0)) - bank_lo[0];
#endif
#endif
    const uint32_t unit_end = unit_begin + num_units;
    const uint32_t num_blocks = (num_units + block_tile_rows - 1) / block_tile_rows;
    const uint32_t slot_ring_base = get_write_ptr(cb_index_slots);

    auto slot_set_base = [&](uint32_t block_idx) {
        return slot_ring_base + (block_idx % index_slot_depth) * block_tile_rows * slot_bytes;
    };
    auto units_in_block = [&](uint32_t block_idx) {
        const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
        const uint32_t left = unit_end - u0;
        return left < block_tile_rows ? left : block_tile_rows;
    };
    auto valid_tokens = [&](uint32_t tile_row) {
        const uint32_t r = tile_row % tensor_rows_per_image;
        const uint32_t left = tokens_per_image - r * tile_height;
        return left < tile_height ? left : tile_height;
    };

    // fetch_index_block: one read per distinct tile-row of the block. Consecutive chunk units
    // of the same tile-row reuse the first unit's slot (no re-read).
    auto fetch_index_block = [&](uint32_t block_idx) {
        if (block_idx >= num_blocks) {
            return;
        }
        const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
        const uint32_t n = units_in_block(block_idx);
        const uint32_t base = slot_set_base(block_idx);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t u = u0 + k;
            const uint32_t tile_row = u / width_chunks;
            if (k > 0 && (u - 1) / width_chunks == tile_row) {
                continue;
            }
            const uint32_t b = tile_row / tensor_rows_per_image;
            const uint32_t r = tile_row % tensor_rows_per_image;
            const uint32_t dst = base + k * slot_bytes;
            if constexpr (index_is_tile) {
                // R2: the 32 indices of unit (b, r) are row b%32 of index tile
                // (b/32)*ceil(S/32) + r, i.e. one face row of the left face (cols 0-15) and one of
                // the right face (cols 16-31). Two 64 B reads land them contiguously in the slot.
                // The tile's padding is read only when it shares a face row with valid tokens and
                // is never turned into a page id (only slots t < valid are, below).
                constexpr uint32_t face_dim = 16;
                constexpr uint32_t face_row_bytes = face_dim * sizeof(uint32_t);  // 64
                constexpr uint32_t face_bytes = face_dim * face_row_bytes;        // 1024
                const uint32_t tile_id = (b / tile_height) * tensor_rows_per_image + r;
                const uint32_t row = b % tile_height;
                const uint32_t offset = (row >= face_dim ? 2 * face_bytes : 0) + (row % face_dim) * face_row_bytes;
                noc_async_read(index_acc.get_noc_addr(tile_id, offset), dst, face_row_bytes);
                if (valid_tokens(tile_row) > face_dim) {
                    noc_async_read(
                        index_acc.get_noc_addr(tile_id, offset + face_bytes), dst + face_row_bytes, face_row_bytes);
                }
            } else {
                const uint32_t bytes =
                    (valid_tokens(tile_row) * sizeof(uint32_t) + dram_read_align - 1) & ~(dram_read_align - 1);
                noc_async_read(index_acc.get_noc_addr(b, r * slot_bytes), dst, bytes);
            }
        }
    };

    // gather_rows_block + fill_padding_block for block `block_idx`, landing at `rows_base`.
    // `on_read(packets)` runs before every read (per-trid pending-counter guard on the trid path).
    auto gather_rows_block = [&](uint32_t block_idx, uint32_t rows_base, auto on_read) {
        G6_ZONE("gather_rows_block");
        constexpr uint32_t row_packets = (chunk_bytes + NOC_MAX_BURST_SIZE - 1) / NOC_MAX_BURST_SIZE;
        constexpr uint32_t zero_packets = (chunk_bytes + zeros_bytes - 1) / zeros_bytes;
        const uint32_t u0 = unit_begin + block_idx * block_tile_rows;
        const uint32_t n = units_in_block(block_idx);
        const uint32_t slots = slot_set_base(block_idx);
        uint32_t slot_k = 0;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t u = u0 + k;
            const uint32_t tile_row = u / width_chunks;
            const uint32_t chunk = u % width_chunks;
            if (!(k > 0 && (u - 1) / width_chunks == tile_row)) {
                slot_k = k;
            }
            volatile tt_l1_ptr uint32_t* slot =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots + slot_k * slot_bytes);
            const uint32_t valid = valid_tokens(tile_row);
            const uint32_t col_offset = chunk * chunk_bytes;
            uint32_t dst = rows_base + k * unit_bytes;
            // gather_rows_block: the index value read in L1 is the table page id.
#if FRI_VARIANT == 0
            for (uint32_t t = 0; t < valid; ++t) {
                on_read(row_packets);
                noc_async_read(weight_acc.get_noc_addr(slot[t], col_offset), dst, chunk_bytes);
                dst += chunk_bytes;
            }
#elif FRI_VARIANT == 3
            // LUT addressing only; the stock one-packet issue.
            static_assert(row_packets == 1);
            for (uint32_t t = 0; t < valid; ++t) {
                on_read(row_packets);
                const uint32_t id = slot[t];
                const uint32_t b = id % NB;
                const uint64_t src = (static_cast<uint64_t>(bank_xy[b]) << NOC_ADDR_COORD_SHIFT) |
                                     (bank_lo[b] + (id / NB) * bank_stride + col_offset);
                noc_async_read_one_packet(src, dst, chunk_bytes);
                dst += chunk_bytes;
            }
#else
            {
                // Raw read command buffer issue (bypasses noc_async_read): AT_LEN_BE is written once
                // per unit, per row only RET_ADDR_LO / TARG_ADDR_LO / TARG_ADDR_COORDINATE / CMD_CTRL,
                // and the issued-reads counter is bumped once per unit (the barrier only reads it).
                asm volatile("" ::: "memory");  // slots were landed by the NoC: no load may be hoisted above
                const uint32_t* ids = reinterpret_cast<const uint32_t*>(slots + slot_k * slot_bytes);
                constexpr uint32_t pkt = row_packets == 1 ? chunk_bytes : NOC_MAX_BURST_SIZE;
                const uint32_t lo_off = col_offset;
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, pkt);
                auto issue = [&](uint32_t id, uint32_t d) {
                    const uint32_t b = id % NB;
                    uint32_t lo = bank_lo[b] + (id / NB) * bank_stride + lo_off;
                    const uint32_t xy = bank_xy[b];
                    if constexpr (row_packets == 1) {
                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, d);
                        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, lo);
                        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, xy);
                        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
                    } else {
                        uint32_t left = chunk_bytes;
                        while (left) {
                            const uint32_t n = left < NOC_MAX_BURST_SIZE ? left : NOC_MAX_BURST_SIZE;
                            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, n);
                            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, d);
                            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, lo);
                            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, xy);
                            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
                            lo += n;
                            d += n;
                            left -= n;
                        }
                    }
                };
#if FRI_VARIANT == 1
                for (uint32_t t = 0; t < valid; ++t) {
                    on_read(row_packets);
                    issue(slot[t], dst);
                    dst += chunk_bytes;
                }
#elif FRI_VARIANT >= 4  // indices loaded ahead of the issue, 8 at a time
                uint32_t t = 0;
                for (; t + 8 <= valid; t += 8) {
                    uint32_t i[8];
#pragma GCC unroll 8
                    for (uint32_t j = 0; j < 8; ++j) {
                        i[j] = ids[t + j];
                    }
#pragma GCC unroll 8
                    for (uint32_t j = 0; j < 8; ++j) {
                        on_read(row_packets);
                        issue(i[j], dst + j * chunk_bytes);
                    }
                    dst += 8 * chunk_bytes;
                }
                for (; t < valid; ++t) {
                    on_read(row_packets);
                    issue(ids[t], dst);
                    dst += chunk_bytes;
                }
#else  // FRI_VARIANT == 2: indices loaded ahead of the issue (4 at a time), plain (non-volatile) loads
                uint32_t t = 0;
                for (; t + 4 <= valid; t += 4) {
                    const uint32_t i0 = ids[t], i1 = ids[t + 1], i2 = ids[t + 2], i3 = ids[t + 3];
                    on_read(row_packets);
                    issue(i0, dst);
                    on_read(row_packets);
                    issue(i1, dst + chunk_bytes);
                    on_read(row_packets);
                    issue(i2, dst + 2 * chunk_bytes);
                    on_read(row_packets);
                    issue(i3, dst + 3 * chunk_bytes);
                    dst += 4 * chunk_bytes;
                }
                for (; t < valid; ++t) {
                    on_read(row_packets);
                    issue(ids[t], dst);
                    dst += chunk_bytes;
                }
#endif
                (void)ids;
                noc_reads_num_issued[noc_index] += valid * row_packets;
            }
#endif
            // fill_padding_block: rows past `valid` of a partial tile-row (core-local zeros).
            for (uint32_t t = valid; t < tile_height; ++t) {
                on_read(zero_packets);
                for (uint32_t off = 0; off < chunk_bytes; off += zeros_bytes) {
                    const uint32_t left = chunk_bytes - off;
                    noc_async_read(zeros_noc_addr, dst + off, left < zeros_bytes ? left : zeros_bytes);
                }
                dst += chunk_bytes;
            }
        }
    };

    if constexpr (read_trid_depth == 0) {
        auto no_guard = [](uint32_t) {};
        {
            G6_ZONE("fetch_index_block0_wait");
            fetch_index_block(0);
            noc_async_read_barrier();
        }
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t pages = units_in_block(block_idx) * block_width_tiles;
            {
                G6_ZONE("gather_reserve_back");
                cb_reserve_back(cb_gathered_rows, pages);
            }
            gather_rows_block(block_idx, get_write_ptr(cb_gathered_rows), no_guard);
            // Lift the next block's index read into this block's barrier shadow.
            fetch_index_block(block_idx + 1);
            {
                G6_ZONE("gather_barrier");
                noc_async_read_barrier();
            }
            cb_push_back(cb_gathered_rows, pages);
        }
    } else {
        constexpr uint32_t T = read_trid_depth;
        constexpr uint32_t index_trid = T + 1;
        static_assert(index_trid <= NOC_MAX_TRANSACTION_ID, "read_trid_depth exceeds the NoC transaction id range");
        static_assert(T <= row_cb_depth, "read_trid_depth blocks must fit cb_gathered_rows");
        const Noc noc;
        const uint32_t block_pages = block_tile_rows * block_width_tiles;
        const uint32_t block_bytes = block_tile_rows * unit_bytes;
        const uint32_t cb_base = get_write_ptr(cb_gathered_rows);  // before any push: region start
        const uint32_t cb_bytes = row_cb_depth * block_bytes;
        const uint32_t cb_end = cb_base + cb_bytes;

        // Per-id pending-read counter is NOC_MAX_TRANSACTION_ID_COUNT wide: when a block's
        // packets could exceed it, wait for the oldest of them before issuing more.
        uint32_t tagged = 0;
        uint32_t cur_trid = 0;
        auto guard = [&](uint32_t packets) {
            if (tagged + packets > NOC_MAX_TRANSACTION_ID_COUNT) {
                uint32_t avail;
                while ((avail = noc_available_transactions(noc_index, cur_trid)) < packets) {
                }
                tagged = NOC_MAX_TRANSACTION_ID_COUNT - avail;
            }
            tagged += packets;
        };

        dataflow_kernel_lib::set_read_trid(noc, index_trid);
        fetch_index_block(0);
        for (uint32_t k = 0; k < num_blocks; ++k) {
            const uint32_t trid = (k % T) + 1;
            if (k >= T) {
                G6_ZONE("gather_barrier");
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                cb_push_back(cb_gathered_rows, units_in_block(k - T) * block_width_tiles);
            }
            const uint32_t in_flight = (k < T) ? k : (T - 1);  // blocks the CB write pointer lags by
            {
                G6_ZONE("gather_reserve_back");
                // Only the last block can be short, and it is issued last: in-flight blocks are full.
                cb_reserve_back(cb_gathered_rows, in_flight * block_pages + units_in_block(k) * block_width_tiles);
            }
            uint32_t landing = get_write_ptr(cb_gathered_rows) + in_flight * block_bytes;
            landing = landing >= cb_end ? landing - cb_bytes : landing;
            {
                G6_ZONE("fetch_index_wait");
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, index_trid);  // block k's slots
            }
            // Block k+1's index read goes out ahead of block k's rows (its slot set differs).
            fetch_index_block(k + 1);
            dataflow_kernel_lib::set_read_trid(noc, trid);
            cur_trid = trid;
            tagged = 0;
            gather_rows_block(k, landing, guard);
            dataflow_kernel_lib::set_read_trid(noc, index_trid);
        }
        const uint32_t to_drain = num_blocks < T ? num_blocks : T;
        for (uint32_t d = 0; d < to_drain; ++d) {
            const uint32_t j = num_blocks - to_drain + d;
            G6_ZONE("gather_barrier");
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, (j % T) + 1);
            cb_push_back(cb_gathered_rows, units_in_block(j) * block_width_tiles);
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged, as the firmware expects
        noc_async_read_barrier();
    }
}
