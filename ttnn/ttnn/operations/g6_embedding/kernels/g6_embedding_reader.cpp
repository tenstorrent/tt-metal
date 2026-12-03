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
//
// Perf 1 (changelog.md, measured, bench median DEVICE KERNEL DURATION):
//   token_split (CT 13): a unit's 32 tokens are shared by token_split cores when the grid has idle
//     cores; this core gathers rows [t0, t0 + 32/token_split) only. q233 2242 -> 1690 ns.
//   dual_noc (CT 14): row reads alternate NoC0 / NoC1 (second route, second DRAM endpoint per bank,
//     second set of outstanding reads); off for chunks >= 1280 B where it measured +11..14%.
//     q191 150519 -> 106281 ns, q193 74860 -> 50267 ns. NoC1 is BRISC's NoC in dedicated mode: this
//     RISC seeds its own NoC1 counters (noc_local_state_init) and the writer adopts the NIU read
//     count at its end. No kernel_lib helper issues a gather, let alone over two NoCs - keep raw.
// Perf 2 (changelog.md, measured): remainder tail. The block schedule below is one templated phase,
//   run for the core's whole units and then for its tail pieces: the plan cuts the units-mod-cores
//   remainder units into tail_split pieces tail_width_tiles wide and spreads them over every core.
//   A piece is a unit of the virtual split (width_chunks * tail_split chunks), so the same formulas apply.
//   q198 195109 -> ~192400 ns, q220 97487 -> ~96600 ns (perf_experiments/tail_static).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

constexpr uint32_t cb_index_slots = get_compile_time_arg_val(0);
constexpr uint32_t cb_gathered_rows = get_compile_time_arg_val(1);
constexpr uint32_t main_width_tiles = get_compile_time_arg_val(2);  // block_width_tiles of the whole units
constexpr uint32_t main_width_chunks = get_compile_time_arg_val(3);
constexpr uint32_t main_block_tile_rows = get_compile_time_arg_val(4);
constexpr uint32_t index_slot_depth = get_compile_time_arg_val(5);
constexpr uint32_t ct_rows_per_image = get_compile_time_arg_val(6);    // 0 with rows_at_runtime
constexpr uint32_t ct_tokens_per_image = get_compile_time_arg_val(7);  // 0 with rows_at_runtime
constexpr uint32_t ct_index_page_bytes = get_compile_time_arg_val(8);
constexpr uint32_t weight_page_bytes = get_compile_time_arg_val(9);
constexpr bool index_is_tile = get_compile_time_arg_val(10) != 0;    // regime R2: TILE index tensor
constexpr uint32_t read_trid_depth = get_compile_time_arg_val(11);   // 0 = full barrier per block
constexpr uint32_t row_cb_depth = get_compile_time_arg_val(12);      // blocks in cb_gathered_rows
constexpr uint32_t main_token_split = get_compile_time_arg_val(13);  // cores sharing one unit's 32 tokens
// dual_noc: row reads alternate NoC0 / NoC1 (Perf 1). NoC1 carries only this RISC's reads (the writer
// on BRISC/NoC1 only writes), so its dedicated-mode read counter is ours; the firmware seeds only
// noc_index, hence noc_local_state_init below. Off for row chunks >= 1280 B (plan carve-out).
constexpr bool main_dual_noc = get_compile_time_arg_val(14) != 0;
// Perf 2 remainder tail: pieces of tail_width_tiles, tail_width_chunks per tile-row (virtual split),
// tail_block pieces per block (tail_block * tail_width_tiles == main_width_tiles: a tail block is one
// whole-unit slot of cb_gathered_rows, so it never crosses the CB end). tail_dual_noc: the same chunk rule.
constexpr uint32_t tail_width_tiles = get_compile_time_arg_val(15);
constexpr uint32_t tail_width_chunks = get_compile_time_arg_val(16);
constexpr uint32_t tail_block = get_compile_time_arg_val(17);
constexpr bool tail_dual_noc = get_compile_time_arg_val(18) != 0;
constexpr uint32_t slot_ring_stride = get_compile_time_arg_val(19);  // slots per ring block (max of the phases)
// Refinement 4 (ttnn.embedding's call surface):
//   index_is_bf16  : a bfloat16 index (its values are exact integers); converted on device, never on the host.
//   weight_is_tile : a TILE table. Row v of it is face row v % 16 of faces {0,1} or {2,3} of tile-row v / 32,
//                    32 B per face per tile-column. A 32 B DRAM read at an odd face row would break the 64 B
//                    read alignment, so each unit first lands the 64 B windows holding its face rows in
//                    cb_weight_staging (reader-private, never pushed), then copies the 32 B halves into the
//                    gathered rows with local L1 reads.
//   rows_at_runtime: runtime_rows=True; the index length (S, its tile-rows, the index page size) is read from
//                    runtime args, so one program serves every length. batch and table_rows are compile-time
//                    only so that the program cache keys on them as ttnn does (unused otherwise).
constexpr bool index_is_bf16 = get_compile_time_arg_val(20) != 0;
constexpr bool weight_is_tile = get_compile_time_arg_val(21) != 0;
constexpr bool rows_at_runtime = get_compile_time_arg_val(22) != 0;
[[maybe_unused]] constexpr uint32_t ct_batch = get_compile_time_arg_val(23);
[[maybe_unused]] constexpr uint32_t ct_table_rows = get_compile_time_arg_val(24);
constexpr uint32_t cb_weight_staging = get_compile_time_arg_val(25);
constexpr uint32_t weight_width_tiles = get_compile_time_arg_val(26);  // tile-columns of a TILE table
static_assert(!(main_dual_noc && read_trid_depth > 0), "dual_noc runs on the full-barrier block schedule only");
static_assert(!(weight_is_tile && (main_dual_noc || tail_dual_noc)), "the staged TILE-table gather is single-NoC");
static_assert(!(weight_is_tile && read_trid_depth > 0), "the staged TILE-table gather barriers per unit");
constexpr auto index_args = TensorAccessorArgs<27>();
constexpr auto weight_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

constexpr uint32_t tile_height = 32;
constexpr uint32_t slot_bytes = tile_height * sizeof(uint32_t);  // 32 indices
constexpr uint32_t dram_read_align = 64;

// A bfloat16 index holds an exact non-negative integer: mantissa (with its hidden bit) shifted by the exponent.
inline uint32_t bf16_to_index(uint32_t bits) {
    const uint32_t e = (bits >> 7) & 0xFF;
    if ((bits & 0x8000) || e < 127) {
        return 0;
    }
    const uint32_t m = (bits & 0x7F) | 0x80;
    return e >= 134 ? (m << (e - 134)) : (m >> (134 - e));
}

// Token t of a slot. uint32: slot[t]. bf16 ROW_MAJOR: 16-bit element t. bf16 TILE: the slot holds the 64 B
// window of the left face row at +0 and of the right face row at +64; `shift` is the face row's offset in it.
inline uint32_t index_at(uint32_t slot_addr, uint32_t t, uint32_t shift) {
    if constexpr (!index_is_bf16) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr)[t];
    } else if constexpr (index_is_tile) {
        const uint32_t addr = slot_addr + (t < 16 ? shift + t * 2 : 64 + shift + (t - 16) * 2);
        return bf16_to_index(*reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr));
    } else {
        return bf16_to_index(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(slot_addr)[t]);
    }
}

// One phase of the block schedule: units [unit_begin, unit_begin + num_units) of the split
// (block_width_tiles, width_chunks, token_split); unit u = (tile_row, chunk, token band).
template <
    uint32_t block_width_tiles,
    uint32_t width_chunks,
    uint32_t block_tile_rows,
    uint32_t token_split,
    bool dual_noc,
    uint32_t trid_depth,
    typename IndexAcc,
    typename WeightAcc>
void run_phase(
    const IndexAcc& index_acc,
    const WeightAcc& weight_acc,
    uint32_t unit_begin,
    uint32_t num_units,
    uint32_t slot_ring_base,
    uint64_t zeros_noc_addr,
    const uint32_t rt_rows_per_image,
    const uint32_t rt_tokens_per_image) {
    if (num_units == 0) {
        return;
    }
    // Compile-time constants unless rows_at_runtime: the per-unit divisions stay constant divisions.
    const uint32_t tensor_rows_per_image = rows_at_runtime ? rt_rows_per_image : ct_rows_per_image;
    const uint32_t tokens_per_image = rows_at_runtime ? rt_tokens_per_image : ct_tokens_per_image;
    constexpr uint32_t elem_bytes = 2;                                     // bf16
    constexpr uint32_t chunk_bytes = block_width_tiles * 32 * elem_bytes;  // one row chunk
    constexpr uint32_t zeros_bytes = MEM_ZEROS_SIZE;
    constexpr uint32_t sub_rows = tile_height / token_split;  // tokens of a unit this sub-unit owns
    static_assert(sub_rows * token_split == tile_height, "token_split must divide 32");

    const uint32_t unit_bytes = get_tile_size(cb_gathered_rows) * block_width_tiles;
    const uint8_t row_noc_b = 1 - noc_index;

    const uint32_t unit_end = unit_begin + num_units;
    const uint32_t num_blocks = (num_units + block_tile_rows - 1) / block_tile_rows;

    auto slot_set_base = [&](uint32_t block_idx) {
        return slot_ring_base + (block_idx % index_slot_depth) * slot_ring_stride * slot_bytes;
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
            const uint32_t tile_row = (u / token_split) / width_chunks;
            if (k > 0 && ((u - 1) / token_split) / width_chunks == tile_row) {
                continue;
            }
            if constexpr (token_split > 1) {
                // A sub-unit holding padding rows only needs no index, nor do the later sub-units of the
                // same (tile_row, chunk) unit. Skip the slot read when no unit of a LATER chunk of this
                // tile-row in the block reuses this slot (those start at token 0 and need it).
                const uint32_t run_last_u = (tile_row + 1) * width_chunks * token_split - 1;
                const uint32_t block_last_u = u0 + n - 1;
                const uint32_t last_u = run_last_u < block_last_u ? run_last_u : block_last_u;
                if ((u % token_split) * sub_rows >= valid_tokens(tile_row) && last_u / token_split == u / token_split) {
                    continue;
                }
            }
            const uint32_t b = tile_row / tensor_rows_per_image;
            const uint32_t r = tile_row % tensor_rows_per_image;
            const uint32_t dst = base + k * slot_bytes;
            if constexpr (index_is_tile && index_is_bf16) {
                // bf16 TILE index: 16 tokens are a 32 B face row; read the 64 B-aligned window holding it
                // (left face at +0, right face at +64 of the slot); index_at() applies the offset.
                constexpr uint32_t face_dim = 16;
                constexpr uint32_t face_bytes = face_dim * face_dim * 2;  // 512
                const uint32_t tile_id = (b / tile_height) * tensor_rows_per_image + r;
                const uint32_t row = b % tile_height;
                const uint32_t offset = (row >= face_dim ? 2 * face_bytes : 0) + (row % face_dim) * face_dim * 2;
                const uint32_t window = offset & ~(dram_read_align - 1);
                noc_async_read(index_acc.get_noc_addr(tile_id, window), dst, dram_read_align);
                if (valid_tokens(tile_row) > face_dim) {
                    noc_async_read(index_acc.get_noc_addr(tile_id, window + face_bytes), dst + 64, dram_read_align);
                }
            } else if constexpr (index_is_tile) {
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
                constexpr uint32_t index_elem = index_is_bf16 ? 2 : sizeof(uint32_t);
                const uint32_t bytes =
                    (valid_tokens(tile_row) * index_elem + dram_read_align - 1) & ~(dram_read_align - 1);
                noc_async_read(index_acc.get_noc_addr(b, r * tile_height * index_elem), dst, bytes);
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
            const uint32_t wu = u / token_split;  // the (tile_row, chunk) unit
            const uint32_t t0 = (u % token_split) * sub_rows;
            const uint32_t t1 = t0 + sub_rows;
            const uint32_t tile_row = wu / width_chunks;
            const uint32_t chunk = wu % width_chunks;
            if (!(k > 0 && ((u - 1) / token_split) / width_chunks == tile_row)) {
                slot_k = k;
            }
            const uint32_t slot = slots + slot_k * slot_bytes;
            // bf16 TILE index: the face row's offset inside its 64 B window (see fetch_index_block).
            const uint32_t shift = ((tile_row / tensor_rows_per_image) % tile_height & 1) * 32;
            const uint32_t valid = valid_tokens(tile_row);
            const uint32_t col_offset = chunk * chunk_bytes;
            uint32_t dst = rows_base + k * unit_bytes + t0 * chunk_bytes;
            const uint32_t t_valid = valid < t1 ? valid : t1;
            if constexpr (weight_is_tile) {
                // TILE table: land the 64 B windows of every token's face rows, then copy the halves.
                constexpr uint32_t face_bytes = 512;
                const uint32_t staging = get_write_ptr(cb_weight_staging);
                const uint32_t first_col = col_offset / (tile_height * elem_bytes);
                for (uint32_t t = t0; t < t_valid; ++t) {
                    const uint32_t v = index_at(slot, t, shift);
                    const uint32_t rr = v % tile_height;
                    const uint32_t window = (rr >= 16 ? 2 * face_bytes : 0) + ((rr % 16) & ~1u) * 32;
                    uint32_t s = staging + (t - t0) * block_width_tiles * 128;
                    for (uint32_t c = 0; c < block_width_tiles; ++c, s += 128) {
                        const uint32_t tile = (v / tile_height) * weight_width_tiles + first_col + c;
                        noc_async_read(weight_acc.get_noc_addr(tile, window), s, 64);
                        noc_async_read(weight_acc.get_noc_addr(tile, window + face_bytes), s + 64, 64);
                    }
                }
                noc_async_read_barrier();
                for (uint32_t t = t0; t < t_valid; ++t) {
                    const uint32_t half = (index_at(slot, t, shift) & 1) * 32;
                    uint32_t s = staging + (t - t0) * block_width_tiles * 128;
                    for (uint32_t c = 0; c < block_width_tiles; ++c, s += 128) {
                        noc_async_read(get_noc_addr(s + half), dst + c * 64, 32);
                        noc_async_read(get_noc_addr(s + 64 + half), dst + c * 64 + 32, 32);
                    }
                    dst += chunk_bytes;
                }
            } else {
                // gather_rows_block: the index value read in L1 is the table page id.
                for (uint32_t t = t0; t < t_valid; ++t) {
                    on_read(row_packets);
                    const uint32_t page = index_at(slot, t, shift);
                    if constexpr (dual_noc) {
                        const uint8_t noc = (t & 1) ? row_noc_b : noc_index;
                        noc_async_read(weight_acc.get_noc_addr(page, col_offset, noc), dst, chunk_bytes, noc);
                    } else {
                        noc_async_read(weight_acc.get_noc_addr(page, col_offset), dst, chunk_bytes);
                    }
                    dst += chunk_bytes;
                }
            }
            // fill_padding_block: rows past `valid` of a partial tile-row (core-local zeros).
            for (uint32_t t = (t_valid > t0 ? t_valid : t0); t < t1; ++t) {
                on_read(zero_packets);
                for (uint32_t off = 0; off < chunk_bytes; off += zeros_bytes) {
                    const uint32_t left = chunk_bytes - off;
                    noc_async_read(zeros_noc_addr, dst + off, left < zeros_bytes ? left : zeros_bytes);
                }
                dst += chunk_bytes;
            }
        }
    };

    if constexpr (trid_depth == 0) {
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
                if constexpr (dual_noc) {
                    noc_async_read_barrier(row_noc_b);
                }
            }
            cb_push_back(cb_gathered_rows, pages);
        }
    } else {
        constexpr uint32_t T = trid_depth;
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

void kernel_main() {
    const uint32_t index_addr = get_arg_val<uint32_t>(0);
    const uint32_t weight_addr = get_arg_val<uint32_t>(1);
    const uint32_t unit_begin = get_arg_val<uint32_t>(2);
    const uint32_t num_units = get_arg_val<uint32_t>(3);
    const uint32_t tail_begin = get_arg_val<uint32_t>(4);  // first tail piece (virtual unit index)
    const uint32_t tail_pieces = get_arg_val<uint32_t>(5);
    // rows_at_runtime: the index length and its page size are runtime args 6..8 (compile-time otherwise).
    const uint32_t tokens_per_image = rows_at_runtime ? get_arg_val<uint32_t>(6) : ct_tokens_per_image;
    const uint32_t tensor_rows_per_image = rows_at_runtime ? get_arg_val<uint32_t>(7) : ct_rows_per_image;
    const uint32_t index_page_bytes = rows_at_runtime ? get_arg_val<uint32_t>(8) : ct_index_page_bytes;

    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const auto weight_acc = TensorAccessor(weight_args, weight_addr, weight_page_bytes);
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
    if constexpr (main_dual_noc || tail_dual_noc) {
        noc_local_state_init(1 - noc_index);
    }
    const uint32_t slot_ring_base = get_write_ptr(cb_index_slots);

    // The trid schedule computes its landing slots from the CB region start, so it runs first (and
    // the plan gives no tail when read_trid_depth > 0).
    run_phase<
        main_width_tiles,
        main_width_chunks,
        main_block_tile_rows,
        main_token_split,
        main_dual_noc,
        read_trid_depth>(
        index_acc,
        weight_acc,
        unit_begin,
        num_units,
        slot_ring_base,
        zeros_noc_addr,
        tensor_rows_per_image,
        tokens_per_image);
    {
        G6_ZONE("tail_phase");
        run_phase<tail_width_tiles, tail_width_chunks, tail_block, 1, tail_dual_noc, 0>(
            index_acc,
            weight_acc,
            tail_begin,
            tail_pieces,
            slot_ring_base,
            zeros_noc_addr,
            tensor_rows_per_image,
            tokens_per_image);
    }
}
