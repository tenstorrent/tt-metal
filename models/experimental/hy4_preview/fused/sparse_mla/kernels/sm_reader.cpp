// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Sparse-MLA row reader (data movement, on every reader / converter core). For every chunk its S-block serves it
// fetches the chunk's row ids from the selection table and reads the rows of its own slabs (sm_common.hpp
// own_slabs) straight out of the KV storage in DRAM, one NoC read per row at the row's own address (kv_row_*):
// only pages that hold a selected row are touched. Rows land in 32-row slabs at the DRAM page stride, the layout
// the converter tilizes in place; each row's four block scales are copied into column 0 of four FP32 broadcast
// tiles. A slab with fewer than 32 rows is zero-filled, a slab with none is not produced.
//
// Per chunk with own slabs the converter gets one control page [own slabs]; CTRL_END ends the stream.
//
// SM_READ_ONLY (read-rate measurement): the rows are read into the slab buffer and dropped, nothing is handed on.
// SM_STAMP_R (measurement; the define's value is the L1 address, the same on every reader core, of persistent words):
// wall clock, low word: 0 this kernel's start, 1 the count row (and the early ids) read, 2 the last row read landed.
// Words 3 and 7 are sm_mcast.cpp's.
// SM_ROLE_FROM_ARGS: the S-block index is runtime argument 0 (any set of cores, one converter per S-block).
// SM_SOURCE (a DFly2 draft row; sm_dm.hpp read_source): a row's ids are its source row's table entries followed by
// its block's own stripe rows; off for every backbone layer.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#include "sm_common.hpp"
#include "sm_dm.hpp"
#ifdef SM_FRAMES
#include "kv_frames.hpp"  // fused/kv_store/kernels: where a stripe row of a paged conversation is
#endif

// SM_RSTAMP (measurement; op.py SparseMla / HY4_SM_READER_STAMPS=1; the define's value: the L1 address of 16 words of
// this core): wall clock, low word: 0 this kernel's start, 1 the counts read; for the kernel's first two slabs k = 0, 1
// at 2 + 4 k: its 32 reads issued, landed, its scales copied (and its tail zeroed), handed to the converter.
// Words 10..15 are sm_mcast.cpp's.
#ifdef SM_RSTAMP
#define SM_RS(i) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_RSTAMP)[(i)] = get_timestamp_32b()
#define SM_RS_SLAB(k, j)          \
    if ((k) < 2) {                \
        SM_RS(2 + 4 * (k) + (j)); \
    }
#else
#define SM_RS(i)
#define SM_RS_SLAB(k, j)
#endif

void kernel_main() {
#ifdef SM_NOP
    return;
#endif
#ifdef SM_RSTAMP
    for (uint32_t i = 0; i < 10; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_RSTAMP)[i] = 0;
    }
    [[maybe_unused]] uint32_t rs_slab = 0;  // slabs handed to the converter so far
    SM_RS(0);
#endif
#ifdef SM_STAMP_R
    volatile tt_l1_ptr uint32_t* stamps_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_STAMP_R);
    stamps_r[0] = get_timestamp_32b();
    stamps_r[1] = 0;
    stamps_r[2] = 0;
#endif
    constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
    constexpr uint32_t cb_scale = get_named_compile_time_arg_val("cb_scale");
    constexpr uint32_t cb_ctrl = get_named_compile_time_arg_val("cb_ctrl");
    constexpr uint32_t cb_idx = get_named_compile_time_arg_val("cb_idx");
    constexpr uint32_t USERS = get_named_compile_time_arg_val("users");
    constexpr uint32_t GROUPS = get_named_compile_time_arg_val("groups");
    constexpr uint32_t NCONV = get_named_compile_time_arg_val("converters");
    constexpr uint32_t CHUNK = get_named_compile_time_arg_val("chunk_rows");
    constexpr uint32_t STRIDE = get_named_compile_time_arg_val("row_stride");
    constexpr uint32_t LATENT = get_named_compile_time_arg_val("latent");
    constexpr uint32_t SCALE_BLOCKS = get_named_compile_time_arg_val("scale_blocks");
#ifndef SM_FRAMES
    constexpr uint32_t ROWS_PER_SLOT = get_named_compile_time_arg_val("rows_per_slot");
    constexpr uint32_t SLOT_STRIDE = get_named_compile_time_arg_val("slot_stride");
    constexpr uint32_t BANKS = get_named_compile_time_arg_val("banks");
    constexpr uint32_t SHARD_ROWS = get_named_compile_time_arg_val("shard_rows");
#else
    // SM_FRAMES: a row's address comes from the frame table of its user (an L1 tensor under cb_frames, 128 frame
    // bases per user; fused/kv_store) instead of the slot arithmetic above; with identity tables the same bytes
    constexpr uint32_t cb_frames = get_named_compile_time_arg_val("cb_frames");
    constexpr uint32_t SLOT_BYTES = get_named_compile_time_arg_val("slot_bytes");  // bank bytes per layer step
    static_assert(get_named_compile_time_arg_val("banks") == 8 && get_named_compile_time_arg_val("shard_rows") == 32);
#endif
    static_assert(USERS <= sm::MAX_USERS && CHUNK % sm::TILE_ROWS == 0 && STRIDE % 64 == 0);

    constexpr auto sel_args = TensorAccessorArgs<0>();

#ifdef SM_ROLE_FROM_ARGS
    const sm::Role role{get_arg_val<uint32_t>(0), 0};
#else
    const sm::Role role =
        sm::role_from_position<get_named_compile_time_arg_val("x0_left"), get_named_compile_time_arg_val("x0_right")>();
#endif
    const uint32_t block = role.block;
    const uint32_t conv = role.slot;
    if (conv >= NCONV) {
        return;  // a core of the reader columns that holds no converter
    }
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t sel_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t layer = get_common_arg_val<uint32_t>(2);
#ifdef SM_FRAMES
    volatile tt_l1_ptr uint32_t* frame_bases = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_frames));
    const uint32_t frame_layer_bytes = layer * SLOT_BYTES;
#endif

    const auto sel = TensorAccessor(sel_args, sel_addr);
    Noc noc;
    experimental::CB rows_cb(cb_rows);

    // Scratch (one page, reserved once and never pushed): [ids of the current chunk | ids of chunk 0 of user
    // `block` | header]. Chunk 0 of user `block` is this S-block's chunk whenever that user has a row, so its
    // ids are fetched together with the header instead of after it.
    cb_reserve_back(cb_idx, 1);
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_idx));
    volatile tt_l1_ptr uint32_t* early_ids = ids + CHUNK;
    volatile tt_l1_ptr uint32_t* header = ids + 2 * CHUNK;
    const bool early = block < USERS;

    static_assert(get_named_compile_time_arg_val("topk") == sm::COUNT_CAP);
    uint32_t counts[sm::MAX_USERS];
#if defined(SM_READ_AHEAD) && !defined(SM_READ_ONLY)
    // (nothing is reserved or pushed yet: the write pointers are the buffers' first slabs)
    const uint32_t rows_base = get_write_ptr(cb_rows);
    const uint32_t scale_base = get_write_ptr(cb_scale);
    uint32_t pushed = 0;  // slabs this kernel has handed to the converter
    static_assert(get_named_compile_time_arg_val("rows_slabs") == 2, "the read-ahead form: buffers of two slabs");
#endif
#ifdef SM_RANGES
    // The range form (sm_dm.hpp read_ranges): a row's ids on this chip are first .. first + n - 1, computed from the
    // positions page and the starts page; the selection table is not read.
    (void)sel;
    (void)early;
    (void)header;
    (void)early_ids;
    uint32_t firsts[sm::MAX_USERS];
    static_assert(CHUNK * sizeof(uint32_t) >= 64, "the scratch page's id part holds the two pages of the range form");
    sm::read_ranges<USERS>(reinterpret_cast<uint32_t>(ids), counts, firsts);
#elif defined(SM_SOURCE)
    // The source form (sm_dm.hpp read_source, a DFly2 draft row): a row's list on this chip is the source row's table
    // entries [0, hist) followed by its block's own stripe rows first .. first + own - 1. The ids of a chunk are
    // assembled in the scratch page: the table part read from row 1 + src, the block part written behind it.
    (void)early;
    (void)header;
    (void)early_ids;
    uint32_t hists[sm::MAX_USERS], firsts[sm::MAX_USERS], srcs[sm::MAX_USERS];
    static_assert(CHUNK * sizeof(uint32_t) >= sm::SOURCE_SCRATCH_BYTES, "the scratch page's id part holds the pages");
    uint32_t cut = 0;
    sm::read_source<USERS>(sel, reinterpret_cast<uint32_t>(ids), counts, hists, firsts, srcs, &cut);
#ifdef SM_SOURCE_DROPS
    // (SM_SOURCE_DROPS: the DRAM address, bank 0, of the chip's counter page (one 64-byte page, word 0; op.py
    // SparseMla.source_drops; a DRAM word survives a prefill pass): the reader core of S-block 0, converter 0 adds
    // the token rows whose history was cut this launch: read, add, write back, only when a row was cut. The scratch
    // page's first 64 bytes carry it: read_source's pages there are read again by nothing, and the chunk loop
    // writes the page only after the write has left.)
    if (block == 0 && conv == 0 && cut != 0) {
        const uint64_t drops = get_noc_addr_from_bank_id<true>(0, SM_SOURCE_DROPS);
        noc_async_read(drops, reinterpret_cast<uint32_t>(ids), 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        ids[0] = ids[0] + cut;
        noc_async_write(reinterpret_cast<uint32_t>(ids), drops, 64);
        noc_async_write_barrier();
    }
#else
    (void)cut;
#endif
#else
#ifdef SM_COUNTS
    // (the count row from a page of its own, the id rows from the table)
    noc_async_read(
        get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(SM_COUNTS)),
        reinterpret_cast<uint32_t>(header),
        USERS * sizeof(uint32_t));
#else
    noc_async_read(sel.get_noc_addr(0), reinterpret_cast<uint32_t>(header), USERS * sizeof(uint32_t));
#endif
    if (early) {
        noc_async_read(sel.get_noc_addr(1 + block), reinterpret_cast<uint32_t>(early_ids), CHUNK * sizeof(uint32_t));
    }
    noc_async_read_barrier();
    // (clamped to the table's capacity like every other reader of the count row: sm_dm.hpp COUNT_CAP)
    for (uint32_t u = 0; u < USERS; ++u) {
        counts[u] = sm::clamp_count(header[u]);
    }
#ifdef SM_MASK
    sm::apply_row_mask<USERS>(counts);
#endif
#endif

#ifdef SM_STAMP_R
    stamps_r[1] = get_timestamp_32b();
#endif
    SM_RS(1);
    sm::for_each_chunk<USERS, GROUPS, CHUNK>(counts, block, [&](uint32_t u, uint32_t c, uint32_t valid) {
        const uint32_t own = sm::own_slabs<NCONV>(sm::ceil_div(valid, sm::TILE_ROWS), conv);
        if (own == 0) {
            return;
        }
#ifdef SM_RANGES
        const uint32_t id0 = firsts[u] + c * CHUNK;  // the chunk's first stripe row
#define SM_ROW_ID(i) (id0 + (i))
#elif defined(SM_SOURCE)
        volatile tt_l1_ptr uint32_t* idx = ids;
        const uint32_t lo = c * CHUNK;  // the chunk's first list entry
        const uint32_t from_table = hists[u] > lo ? (hists[u] - lo < valid ? hists[u] - lo : valid) : 0;
        if (from_table != 0) {
            noc_async_read(
                sel.get_noc_addr(1 + srcs[u], lo * sizeof(uint32_t)),
                reinterpret_cast<uint32_t>(idx),
                from_table * sizeof(uint32_t));
            noc_async_read_barrier();
            invalidate_l1_cache();  // (this page's lines were written by this core for the chunk before)
        }
        for (uint32_t i = from_table; i < valid; ++i) {
            idx[i] = firsts[u] + (lo + i - hists[u]);  // the block's own rows behind the history
        }
#define SM_ROW_ID(i) (idx[(i)])
#else
        volatile tt_l1_ptr uint32_t* idx = early_ids;
        if (!(early && u == block && c == 0)) {
            idx = ids;
            noc_async_read(
                sel.get_noc_addr(1 + u, c * CHUNK * sizeof(uint32_t)),
                reinterpret_cast<uint32_t>(idx),
                valid * sizeof(uint32_t));
            noc_async_read_barrier();
        }
#define SM_ROW_ID(i) (idx[(i)])
#endif
#ifndef SM_READ_ONLY
        cb_reserve_back(cb_ctrl, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl))[0] = own;
        cb_push_back(cb_ctrl, 1);
#endif

#ifndef SM_FRAMES
        const uint32_t page_base = (u * SLOT_STRIDE + layer) * ROWS_PER_SLOT;
#else
        volatile tt_l1_ptr uint32_t* frame_table = frame_bases + u * kv_frames::TABLE_FRAMES;
#endif
#if defined(SM_READ_AHEAD) && !defined(SM_READ_ONLY)
        // SM_READ_AHEAD (op.py SparseMla / HY4_SM_READ_AHEAD=1): the rows of the chunk's NEXT own slab are requested
        // from DRAM before this slab's scales are copied and it is handed to the converter, when the buffers have
        // room for both slabs at that moment (they hold two: slab k of this kernel lies at base + (k % 2) slabs, every
        // push is one slab). The next slab's reads then fly under this slab's 128 word copies and its conversion
        // instead of behind them. The same reads into the same places, the same pushes in the same order.
        auto request = [&](uint32_t i, uint32_t dst) {
            const uint32_t first = (conv + i * NCONV) * sm::TILE_ROWS;
            const uint32_t rows = (valid - first) < sm::TILE_ROWS ? (valid - first) : sm::TILE_ROWS;
            for (uint32_t r = 0; r < rows; ++r) {
#ifndef SM_FRAMES
                const uint32_t page = page_base + SM_ROW_ID(first + r);
                const uint64_t src = get_noc_addr_from_bank_id<true>(
                    sm::kv_row_bank<BANKS, SHARD_ROWS>(page),
                    kv_addr + sm::kv_row_offset<BANKS, SHARD_ROWS>(page, STRIDE));
#else
                const kv_frames::Loc at =
                    kv_frames::locate(frame_table, frame_layer_bytes, SM_ROW_ID(first + r), STRIDE);
                const uint64_t src = get_noc_addr_from_bank_id<true>(at.bank, kv_addr + at.offset);
#endif
                noc_async_read_one_packet(src, dst + r * STRIDE, STRIDE);
            }
        };
        bool ahead = false;
        for (uint32_t i = 0; i < own; ++i) {
            const uint32_t first = (conv + i * NCONV) * sm::TILE_ROWS;
            const uint32_t rows = (valid - first) < sm::TILE_ROWS ? (valid - first) : sm::TILE_ROWS;
            cb_reserve_back(cb_rows, sm::TILE_ROWS);
            cb_reserve_back(cb_scale, SCALE_BLOCKS);
            const uint32_t dst = rows_base + (pushed % 2) * sm::TILE_ROWS * STRIDE;
            const uint32_t scale_at = scale_base + (pushed % 2) * SCALE_BLOCKS * 4096;
            if (!ahead) {
                request(i, dst);
                SM_RS_SLAB(pushed, 0);
            }
            noc_async_read_barrier();
            SM_RS_SLAB(pushed, 1);
#ifdef SM_STAMP_R
            stamps_r[2] = get_timestamp_32b();
#endif
            ahead = i + 1 < own && cb_pages_reservable_at_back(cb_rows, 2 * sm::TILE_ROWS) &&
                    cb_pages_reservable_at_back(cb_scale, 2 * SCALE_BLOCKS);
            if (ahead) {
                request(i + 1, rows_base + ((pushed + 1) % 2) * sm::TILE_ROWS * STRIDE);
                SM_RS_SLAB(pushed + 1, 0);
            }
#ifdef SM_SCALE_FAST
            // SM_SCALE_FAST (HY4_SM_SCALE_FAST=1, with SM_READ_AHEAD): the same 128 words to the same places (row r's
            // four scale words, the 16 B behind its latent bytes, into column 0 of row r of the four scale tiles), as a
            // loop over the rows with the four words of a row in registers: the copy is 2.2 us of the reader's 3.4 us
            // a slab (stamps, g50c_rs1_base). The rows landed before the barrier above, which leaves the L1 cache
            // invalidated; the reads requested since go to the other slab.
            {
                static_assert(SCALE_BLOCKS == 4 && STRIDE % 4 == 0 && LATENT % 4 == 0);
                invalidate_l1_cache();
                tt_l1_ptr uint32_t* out = reinterpret_cast<tt_l1_ptr uint32_t*>(scale_at);
                const tt_l1_ptr uint32_t* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(dst + LATENT);
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t at = sm::tile_col0_offset(r);
                    const uint32_t s0 = in[0], s1 = in[1], s2 = in[2], s3 = in[3];
                    out[at] = s0;
                    out[1024 + at] = s1;
                    out[2048 + at] = s2;
                    out[3072 + at] = s3;
                    in += STRIDE / 4;
                }
                for (uint32_t r = rows; r < sm::TILE_ROWS; ++r) {
                    const uint32_t at = sm::tile_col0_offset(r);
                    out[at] = 0;
                    out[1024 + at] = 0;
                    out[2048 + at] = 0;
                    out[3072 + at] = 0;
                }
            }
#else
            volatile tt_l1_ptr uint32_t* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            volatile tt_l1_ptr uint32_t* scales = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scale_at);
            for (uint32_t r = 0; r < sm::TILE_ROWS; ++r) {
                const uint32_t at = sm::tile_col0_offset(r);
                for (uint32_t blk = 0; blk < SCALE_BLOCKS; ++blk) {
                    scales[blk * 1024 + at] = r < rows ? packed[(r * STRIDE + LATENT) / 4 + blk] : 0;
                }
            }
#endif
            if (rows < sm::TILE_ROWS) {
                noc.async_write_zeros(rows_cb, (sm::TILE_ROWS - rows) * STRIDE, {.offset_bytes = rows * STRIDE});
                noc.write_zeros_l1_barrier();
            }
            SM_RS_SLAB(pushed, 2);
            cb_push_back(cb_rows, sm::TILE_ROWS);
            cb_push_back(cb_scale, SCALE_BLOCKS);
            SM_RS_SLAB(pushed, 3);
            ++pushed;
        }
#else
        for (uint32_t i = 0; i < own; ++i) {
            const uint32_t first = (conv + i * NCONV) * sm::TILE_ROWS;
            const uint32_t rows = (valid - first) < sm::TILE_ROWS ? (valid - first) : sm::TILE_ROWS;

            cb_reserve_back(cb_rows, sm::TILE_ROWS);
            cb_reserve_back(cb_scale, SCALE_BLOCKS);
            const uint32_t dst = get_write_ptr(cb_rows);
            for (uint32_t r = 0; r < rows; ++r) {
#ifndef SM_FRAMES
                const uint32_t page = page_base + SM_ROW_ID(first + r);
                const uint64_t src = get_noc_addr_from_bank_id<true>(
                    sm::kv_row_bank<BANKS, SHARD_ROWS>(page),
                    kv_addr + sm::kv_row_offset<BANKS, SHARD_ROWS>(page, STRIDE));
#else
                const kv_frames::Loc at =
                    kv_frames::locate(frame_table, frame_layer_bytes, SM_ROW_ID(first + r), STRIDE);
                const uint64_t src = get_noc_addr_from_bank_id<true>(at.bank, kv_addr + at.offset);
#endif
                noc_async_read_one_packet(src, dst + r * STRIDE, STRIDE);
            }
#ifdef SM_RSTAMP
            SM_RS_SLAB(rs_slab, 0);
#endif
            noc_async_read_barrier();
#ifdef SM_RSTAMP
            SM_RS_SLAB(rs_slab, 1);
#endif
#ifdef SM_STAMP_R
            stamps_r[2] = get_timestamp_32b();
#endif
#ifndef SM_READ_ONLY
            volatile tt_l1_ptr uint32_t* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            volatile tt_l1_ptr uint32_t* scales =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scale));
            for (uint32_t r = 0; r < sm::TILE_ROWS; ++r) {
                const uint32_t at = sm::tile_col0_offset(r);
                for (uint32_t blk = 0; blk < SCALE_BLOCKS; ++blk) {
                    scales[blk * 1024 + at] = r < rows ? packed[(r * STRIDE + LATENT) / 4 + blk] : 0;
                }
            }
            if (rows < sm::TILE_ROWS) {
                noc.async_write_zeros(rows_cb, (sm::TILE_ROWS - rows) * STRIDE, {.offset_bytes = rows * STRIDE});
                noc.write_zeros_l1_barrier();
            }
#ifdef SM_RSTAMP
            SM_RS_SLAB(rs_slab, 2);
#endif
            cb_push_back(cb_rows, sm::TILE_ROWS);
            cb_push_back(cb_scale, SCALE_BLOCKS);
#ifdef SM_RSTAMP
            SM_RS_SLAB(rs_slab, 3);
            ++rs_slab;
#endif
#endif
        }
#endif
    });

#ifndef SM_READ_ONLY
    cb_reserve_back(cb_ctrl, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl))[0] = sm::CTRL_END;
    cb_push_back(cb_ctrl, 1);
#endif
}
