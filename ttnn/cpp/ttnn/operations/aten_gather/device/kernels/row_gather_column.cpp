// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_gather / row_gather — COLUMN-RESIDENT realization (Perf 1, graduated from
// perf_experiments/opt_column_resident, variant ts_mcast): ONE source for both data-movement RISCs (CT `loader`: 1 on
// NCRISC / NoC0, 0 on BRISC / NoC1).
//
// Instead of one 544-B DRAM span per (selected row, table tile column) — 8.5x the 64 useful bytes; OPT positions read
// 35.6 MB and sat at the chip's DRAM rate — the table's tile COLUMN a core needs is made resident in L1 once and every
// selected row's two face rows are placed from it. Units (output tiles) are walked column-major by key (one x tile
// column: row_gather_column.hpp); the host groups the cores per key in rectangles (one key per group) and the group's
// root reads the column (x_tile_rows whole tiles, mc_chunks chunks) and multicasts each landed chunk to the group, then
// sets the group's column semaphore — DRAM reads ~one copy of the table.
//
// The core's units are split between the two RISCs in two contiguous runs (RT my_first / my_n: the host gives the BRISC
// the first run; a loading NCRISC the smaller share); each RISC assembles AND writes its own tiles — no per-tile
// handshake between the RISCs. Per RISC:
//   ids        each RISC reads its own tiles' ids in batches of res_batch tiles (two face-row reads per tile), two
//              batches in flight (one trid each, a ring of 2 halves).
//   resolve    per batch: every row's signed clamp -> the L1 address of the row's face 0 / 2 row in the resident
//              column (cb_src). The first batch is resolved while the column is still on its way (the column does not
//              depend on the ids), so the placement loop only issues moves.
//   column     wait until the tile's key is resident: the column semaphore >= key ordinal + 1 — the loader stores it
//              once its own column read landed (own / root), the root's multicast sets it (receiver)
//   place      (padding rows: NoC zeros) + per valid row two self-aimed one-packet NoC reads into the tile's slot,
//              tagged with the tile's move trid (2 alternating)
//   store      one tile behind: wait the previous tile's move trid, zero its partial face-row tails (RISC stores),
//              write it whole to its output page (write trid = its slot + 1; the slot is re-used out_depth tiles later
//              once that write has left L1)
// loader = 1 also loads the column(s): share_role 0 own (every key of the core, one trid each), 1 root (one key in
// mc_chunks chunks: each chunk multicast to the group rectangle as soon as it lands, interleaved with the issue of the
// later chunks; then the flag multicast), 2 receiver (nothing).
//
// Raw NoC (justification, measured — OPT positions 134.2 us spans -> 36.0 us here): the column load is a
// data-independent strided tile read; the moves are the op's stateful self-aimed one-packet reads (issue_row_moves'
// mechanism, through the Noc wrapper: the raw one-packet call measured flat against it, Perf 1) with per-row sources in
// the resident column; the multicasts are raw noc_async_write_multicast(_loopback_src) + semaphore sets because the
// ttnn.Mcast / McastArgs helper binds ONE fixed sender per rectangle and here every key's group (32 on OPT) has its own
// root; the tile writes are the op's one-packet trid writes.

// Perf 2 / I8 (graduated from perf_experiments/column_tile_phase, variant cand_nfc): two tile-phase changes:
//   1. two command buffers for the moves: a full-width row's face 0 / 2 move issues on the read command buffer and its
//      face 1 / 3 move on the AT command buffer, re-programmed as a second self-aimed one-packet read buffer for the
//      tile phase (and given back at the drain: RET_ADDR_LO = the atomic return word, PACKET_TAG = 0 — every atomic
//      rewrites the other fields it uses). A move's cost is the RISC waiting for its command buffer to take the next
//      request; with two buffers each has a move's time to drain (opt_positions: ~1.6-2.1k -> ~1.25-1.35k cycles per
//      tile). A third buffer (write-reg) measured slower; per-move raw issue on one buffer measured slower than the Noc
//      wrapper. The partial last tile column keeps the wrapper's move_rows (two buffers measured slower on 16-B moves).
//   2. padding zeroed once: each RISC NoC-zeroes its output slots before its first tile (one write_zeros_l1_barrier,
//      while its first ids are on the wire); the moves move only valid bytes, so padding columns / row tails stay zero
//      and the per-tile zero_padding_face_column / zero_row_tails go away; a slot's padding rows are re-zeroed only
//      when its tile has fewer valid rows than the slot's previous tile (dirty rows).
// Raw NoC (justification, measured): kernel_lib's Noc / local-copy helpers bind one command buffer per RISC
// (read_cmd_buf) and re-poll it per move, the bottleneck here; no helper issues self-aimed reads on a second command
// buffer (opt_positions 35.5 -> 33.6 us with the second buffer). Requires dedicated NoC mode (the op's: the AT and read
// command buffers are distinct there).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "row_gather_common.hpp"
#include "row_gather_column.hpp"
#include "aten_gather_args.hpp"

using namespace row_gather;

void kernel_main() {
    namespace ct = ::aten_gather::row_gather_column::ct;
    namespace common = ::aten_gather::row_gather_column::common;
    namespace rt = ::aten_gather::row_gather_column::rt;
    constexpr bool loader = get_compile_time_arg_val(ct::LOADER) != 0;
    constexpr uint32_t cb_ids = get_compile_time_arg_val(ct::CB_IDS);
    constexpr uint32_t cb_col = get_compile_time_arg_val(ct::CB_COL);
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t cb_src = get_compile_time_arg_val(ct::CB_SRC);
    constexpr uint32_t res_batch = get_compile_time_arg_val(ct::RES_BATCH);
    constexpr uint32_t out_depth = get_compile_time_arg_val(ct::OUT_DEPTH);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(ct::X_PAGE_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t ids_face_row_bytes = get_compile_time_arg_val(ct::IDS_FACE_ROW_BYTES);
    constexpr uint32_t ids_face_bytes = get_compile_time_arg_val(ct::IDS_FACE_BYTES);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(ct::INDEX_PAGE_BYTES);
    constexpr uint32_t max_keys = get_compile_time_arg_val(ct::MAX_KEYS);
    constexpr uint32_t mc_chunks = get_compile_time_arg_val(ct::MC_CHUNKS);
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto index_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

    constexpr uint32_t ids_slot_bytes = 2 * ids_face_row_bytes;  // one tile row's ids: two face rows
    constexpr uint32_t ids_trid0 = 1;                            // 2 ids batches in flight
    constexpr uint32_t move_trid0 = 3;                           // 2 alternating move trids
    constexpr uint32_t write_trid0 = 5;                          // out_depth write trids (one per slot)
    constexpr uint32_t col_trid0 = write_trid0 + out_depth;      // the column load (loader)
    static_assert(col_trid0 + (max_keys > mc_chunks ? max_keys : mc_chunks) - 1 <= NOC_MAX_TRANSACTION_ID);
    static_assert(2 * res_batch <= NOC_MAX_TRANSACTION_ID_COUNT, "one ids batch per trid");
    static_assert(ids_face_row_bytes == FACE_WIDTH * sizeof(int32_t));
    static_assert(face_row_bytes % NOC_L1_READ_ALIGNMENT_BYTES == 0);
    static_assert(out_depth >= 2 && tile_bytes <= NOC_MAX_BURST_SIZE);

    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t index_addr = get_common_arg_val<uint32_t>(common::INDEX_ADDR);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);
    const uint32_t table_rows = get_common_arg_val<uint32_t>(common::TABLE_ROWS);
    const uint32_t tensor_rows = get_common_arg_val<uint32_t>(common::TENSOR_ROWS);
    const uint32_t tensor_row_tiles = get_common_arg_val<uint32_t>(common::TENSOR_ROW_TILES);
    const uint32_t tensor_col_tiles = get_common_arg_val<uint32_t>(common::TENSOR_COL_TILES);
    const uint32_t first_unit = get_arg_val<uint32_t>(rt::FIRST_UNIT);
    const uint32_t num_units = get_arg_val<uint32_t>(rt::NUM_UNITS);
    const uint32_t x_matrix_pages = get_common_arg_val<uint32_t>(common::X_MATRIX_PAGES);
    const uint32_t ids_rows = get_common_arg_val<uint32_t>(common::IDS_ROWS);
    const uint32_t ids_b = get_common_arg_val<uint32_t>(common::IDS_B);
    const uint32_t ids_row_tiles = get_common_arg_val<uint32_t>(common::IDS_ROW_TILES);
    const uint32_t ids_col_tiles = get_common_arg_val<uint32_t>(common::IDS_COL_TILES);
    const uint32_t x_tile_rows = get_common_arg_val<uint32_t>(common::X_TILE_ROWS);
    const uint32_t units_per_key = get_common_arg_val<uint32_t>(common::UNITS_PER_KEY);
    const uint32_t mpk = get_common_arg_val<uint32_t>(common::MPK);
    const uint32_t share_role = get_arg_val<uint32_t>(rt::SHARE_ROLE);
    const uint32_t mc_slot = get_arg_val<uint32_t>(rt::MC_ROW);  // its group's mc_row in the common args (root only)
    const uint32_t sem_id = get_common_arg_val<uint32_t>(common::SEM_ID);
    const uint32_t my_first = get_arg_val<uint32_t>(rt::MY_FIRST);  // this RISC's units: [my_first, my_first + my_n)
    const uint32_t my_n = get_arg_val<uint32_t>(rt::MY_N);

    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const Noc noc;
    const uint8_t noc_id = noc.get_noc_id();
    const uint32_t ids_region = get_write_ptr(cb_ids);
    // the value 1 every semaphore set multicasts: a word past every ids slot (the flag itself may be rewritten by a
    // loopback multicast)
    const uint32_t one = ids_region + 4 * res_batch * ids_slot_bytes;

    // ids of key (r, R) -> L1 dst: the face 0 / 2 row (ids 0..15) and, if `both`, the face 1 / 3 row right after it
    auto read_ids_key = [&](uint32_t r, uint32_t tile_row, uint32_t dst, bool both) {
        const uint32_t l = ids_b == 1 ? r : r / ids_b;
        const uint32_t bb = r - l * ids_b;
        const uint32_t ids_page = (l * ids_row_tiles + bb / TILE_HEIGHT) * ids_col_tiles + tile_row;
        const uint32_t ids_off = ids_entry_offset<ids_face_row_bytes, ids_face_bytes>(bb & (TILE_HEIGHT - 1), 0);
        noc_async_read<ids_face_row_bytes>(index_acc.get_noc_addr(ids_page, ids_off), dst, ids_face_row_bytes, noc_id);
        if (both) {
            noc_async_read<ids_face_row_bytes>(
                index_acc.get_noc_addr(ids_page, ids_off + ids_face_bytes),
                dst + ids_face_row_bytes,
                ids_face_row_bytes,
                noc_id);
        }
    };

    if (num_units == 0) {
        return;  // an idle core of the groups' bounding rectangle
    }

    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const col_resident::Walk walk{units_per_key, mpk, tensor_col_tiles, tensor_row_tiles, tensor_rows};
    const uint32_t end = first_unit + num_units;
    const uint32_t first_key = first_unit / units_per_key;
    const uint32_t n_keys = (end - 1) / units_per_key - first_key + 1;
    ASSERT(n_keys <= max_keys);
    const uint32_t col_bytes = x_tile_rows * x_page_bytes;
    const uint32_t col_base = get_write_ptr(cb_col);
    volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
    auto unit_of = [&](uint32_t j) { return walk.at(first_unit + my_first + j); };

    // ---- ids batches (this RISC's region of cb_ids, 2 halves of res_batch slots) ----
    const uint32_t ids_base = ids_region + (loader ? 0 : 2 * res_batch * ids_slot_bytes);
    const uint32_t n_batches = (my_n + res_batch - 1) / res_batch;
    auto ids_addr = [&](uint32_t b, uint32_t j) -> uint32_t {  // this RISC's tile j of batch b
        return ids_base + ((b & 1) * res_batch + (j - b * res_batch)) * ids_slot_bytes;
    };
    auto fetch_batch = [&](uint32_t b) {
        dataflow_kernel_lib::set_read_trid(noc, ids_trid0 + (b & 1));
        const uint32_t j1 = (b + 1) * res_batch < my_n ? (b + 1) * res_batch : my_n;
        for (uint32_t j = b * res_batch; j < j1; ++j) {
            const col_resident::Unit un = unit_of(j);
            const uint32_t r = ids_rows == 1 ? 0 : un.m % ids_rows;
            read_ids_key(r, un.tile_row, ids_addr(b, j), un.block_rows > FACE_WIDTH);
        }
    };
    // ---- resolve: batch b's rows -> cb_src (this RISC's region: res_batch x 32 L1 addresses) ----
    uint32_t* src = reinterpret_cast<uint32_t*>(get_write_ptr(cb_src) + (loader ? 0 : res_batch * TILE_HEIGHT * 4));
    const int32_t last_row = static_cast<int32_t>(table_rows) - 1;
    auto resolve_batch = [&](uint32_t b) {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, ids_trid0 + (b & 1));
        invalidate_l1_cache();  // the ids were written by the NoC: plain (cacheable, pipelined) loads below
        const uint32_t j1 = (b + 1) * res_batch < my_n ? (b + 1) * res_batch : my_n;
        for (uint32_t j = b * res_batch; j < j1; ++j) {
            const col_resident::Unit un = unit_of(j);
            const int32_t* ids = reinterpret_cast<const int32_t*>(ids_addr(b, j));
            const uint32_t base = col_base + (un.key - first_key) * col_bytes;
            uint32_t* s = src + (j - b * res_batch) * TILE_HEIGHT;  // this RISC's own words
            for (uint32_t t = 0; t < un.block_rows; ++t) {
                const uint32_t v = clamp_entry(ids[t], last_row);  // ids 16..31 landed right after ids 0..15
                s[t] = base + (v / TILE_HEIGHT) * x_page_bytes + row_offset<face_row_bytes, face_bytes>(v & 31);
            }
        }
    };

    {
        MaybeDeviceZoneScope("ct_prologue");  // the first ids batches (+ the loader's column issue / root multicast)
        if (my_n > 0) {
            fetch_batch(0);
        }
        if (n_batches > 1) {
            fetch_batch(1);
        }
        if constexpr (loader) {
            auto read_rows = [&](uint32_t key, uint32_t tr0, uint32_t tr1) {
                const uint32_t xm = key / tensor_col_tiles;
                const uint32_t page0 = xm * x_matrix_pages + (key - xm * tensor_col_tiles);
                const uint32_t dst = col_base + (key - first_key) * col_bytes;
                for (uint32_t tr = tr0; tr < tr1; ++tr) {
                    noc_async_read<x_page_bytes>(
                        x_acc.get_noc_addr(page0 + tr * tensor_col_tiles),
                        dst + tr * x_page_bytes,
                        x_page_bytes,
                        noc_id);
                }
            };
            if (share_role == 0) {
                for (uint32_t j = 0; j < n_keys; ++j) {
                    dataflow_kernel_lib::set_read_trid(noc, col_trid0 + j);
                    read_rows(first_key + j, 0, x_tile_rows);
                }
            } else if (share_role == 1) {
                namespace mcw = ::aten_gather::row_gather_column::mc_row;
                const uint32_t mc_x0 = get_common_arg_val<uint32_t>(mc_slot + mcw::X0);
                const uint32_t mc_y0 = get_common_arg_val<uint32_t>(mc_slot + mcw::Y0);
                const uint32_t mc_x1 = get_common_arg_val<uint32_t>(mc_slot + mcw::X1);
                const uint32_t mc_y1 = get_common_arg_val<uint32_t>(mc_slot + mcw::Y1);
                const uint32_t mc_dests = get_common_arg_val<uint32_t>(mc_slot + mcw::DESTS);
                const uint32_t mc_loopback = get_common_arg_val<uint32_t>(mc_slot + mcw::LOOPBACK);
                const uint32_t chunk = (x_tile_rows + mc_chunks - 1) / mc_chunks;
                const uint32_t nch = (x_tile_rows + chunk - 1) / chunk;
                uint32_t sent = 0;  // chunks multicast
                auto send = [&](uint32_t ch) {
                    const uint32_t tr = ch * chunk;
                    const uint32_t n = tr + chunk < x_tile_rows ? chunk : x_tile_rows - tr;
                    const uint32_t a = col_base + tr * x_page_bytes;
                    const uint64_t mc = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, a, noc_id);
                    if (mc_loopback) {
                        noc_async_write_multicast_loopback_src(a, mc, n * x_page_bytes, mc_dests, false, noc_id);
                    } else {
                        noc_async_write_multicast(a, mc, n * x_page_bytes, mc_dests, false, noc_id);
                    }
                };
                for (uint32_t ch = 0; ch < nch; ++ch) {
                    dataflow_kernel_lib::set_read_trid(noc, col_trid0 + ch);
                    const uint32_t tr = ch * chunk;
                    read_rows(first_key, tr, tr + chunk < x_tile_rows ? tr + chunk : x_tile_rows);
                    while (sent < ch && noc.is_read_trid_flushed(col_trid0 + sent)) {
                        send(sent++);  // a landed chunk goes out while the later chunks are issued
                    }
                }
                while (sent < nch) {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, col_trid0 + sent);
                    send(sent++);
                }
                *flag = 1;  // the root's own copy landed (its BRISC may start)
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one) = 1;
                const uint64_t mc_flag =
                    get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, reinterpret_cast<uint32_t>(flag), noc_id);
                if (mc_loopback) {
                    noc_semaphore_set_multicast_loopback_src(one, mc_flag, mc_dests, false, noc_id);
                } else {
                    noc_semaphore_set_multicast(one, mc_flag, mc_dests, false, noc_id);
                }
            }
        }
    }
    // own: the loader publishes key k once its trid has flushed (polled each tile, waited when a tile needs it)
    uint32_t published = 0;
    auto publish = [&](uint32_t need) {
        if constexpr (loader) {
            if (share_role == 0) {
                while (published < n_keys && (published < need || noc.is_read_trid_flushed(col_trid0 + published))) {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, col_trid0 + published);
                    *flag = ++published;
                }
            }
        }
    };

    const uint32_t out_base = get_write_ptr(cb_out) + (loader ? 0 : out_depth * tile_bytes);
    // padding once: this RISC's slots zeroed before their first tile (the moves never write a padding byte)
    uint32_t dirty[out_depth];  // rows [0, dirty) of a slot may hold a previous tile's data; the rest is zero
    if (my_n > 0) {
        for (uint32_t si = 0; si < out_depth && si < my_n; ++si) {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(out_base + si * tile_bytes), tile_bytes);
            dirty[si] = 0;
        }
        noc.write_zeros_l1_barrier();
    }
    uint32_t ready = 0;  // keys known resident on this RISC
    uint32_t prev_slot = 0, prev_page = 0;
    auto store_prev = [&](uint32_t pj) {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, move_trid0 + (pj & 1));  // its moves + zeros landed
        const uint32_t slot = out_base + prev_slot * tile_bytes;
        noc_async_write_one_packet_with_trid(
            slot, out_acc.get_noc_addr(prev_page), tile_bytes, write_trid0 + prev_slot, write_cmd_buf, noc_id);
    };
    const UnicastEndpoint self_ep;
    // the AT command buffer as the second move buffer: a self-aimed one-packet read of one face row
    constexpr uint32_t buf2 = write_at_cmd_buf;
    {
        const uint32_t my_co =
            (uint32_t)(NOC_XY_ADDR(my_x[noc_id], my_y[noc_id], 0) >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
        while (!noc_cmd_buf_ready(noc_id, buf2));
        NOC_CMD_BUF_WRITE_REG(
            noc_id,
            buf2,
            NOC_CTRL,
            NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
        NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_RET_ADDR_MID, 0);
        NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_RET_ADDR_COORDINATE, my_co);
        NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_TARG_ADDR_MID, 0);
        NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_TARG_ADDR_COORDINATE, my_co);
        NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_AT_LEN_BE, face_row_bytes);
    }
    for (uint32_t b = 0; b < n_batches; ++b) {
        {
            MaybeDeviceZoneScope("ct_resolve");  // the batch's ids land, its rows resolved
            resolve_batch(b);
        }
        if (b + 2 < n_batches) {
            fetch_batch(b + 2);  // into the half just resolved
        }
        const uint32_t j1 = (b + 1) * res_batch < my_n ? (b + 1) * res_batch : my_n;
        for (uint32_t j = b * res_batch; j < j1; ++j) {
            MaybeDeviceZoneScope("ct_tile");
            const col_resident::Unit un = unit_of(j);
            const uint32_t slot_idx = j % out_depth;
            const uint32_t slot = out_base + slot_idx * tile_bytes;
            const uint32_t cols = tile_cols<last_cols>(un.c, tensor_col_tiles);
            const uint32_t key_ord = un.key - first_key;
            if (key_ord >= ready) {
                MaybeDeviceZoneScope("ct_col_wait");  // keys [0, key_ord] of the core resident
                publish(key_ord + 1);
                while (*flag < key_ord + 1) {
                    invalidate_l1_cache();
                }
                invalidate_l1_cache();  // the column was written by the NoC
                ready = key_ord + 1;
            } else {
                publish(0);
            }
            if (j >= out_depth) {
                noc_async_write_flushed_with_trid(write_trid0 + slot_idx, noc_id);  // the slot's previous tile left L1
            }
            dataflow_kernel_lib::set_read_trid(noc, move_trid0 + (j & 1));
            if (un.block_rows < dirty[slot_idx]) {  // padding rows [block_rows, dirty) the slot's last tile filled
                const CoreLocalMem<uint32_t> zd(slot);
                const uint32_t r0 = un.block_rows, r1 = dirty[slot_idx];
                for (uint32_t h = 0; h < 2; ++h) {  // rows < 16 (faces 0 / 1), rows >= 16 (faces 2 / 3)
                    const uint32_t a0 = r0 > FACE_HEIGHT * h ? r0 : FACE_HEIGHT * h;
                    const uint32_t a1 = r1 < FACE_HEIGHT * (h + 1) ? r1 : FACE_HEIGHT * (h + 1);
                    if (a0 < a1) {
                        const uint32_t off = 2 * h * face_bytes + (a0 - FACE_HEIGHT * h) * face_row_bytes;
                        noc.async_write_zeros(zd, (a1 - a0) * face_row_bytes, {.offset_bytes = off});
                        noc.async_write_zeros(zd, (a1 - a0) * face_row_bytes, {.offset_bytes = off + face_bytes});
                    }
                }
            }
            dirty[slot_idx] = un.block_rows;
            const uint32_t* s = src + (j - b * res_batch) * TILE_HEIGHT;
            if (cols >= TILE_WIDTH) {
                // face 0 / 2 row on the read buffer, face 1 / 3 row on buf2 (both self-aimed, face_row_bytes long)
                noc.set_async_read_state<NocOptions::DEFAULT, face_row_bytes>(
                    self_ep, face_row_bytes, dataflow_kernel_lib::local_addr(slot, noc_id));
                while (!noc_cmd_buf_ready(noc_id, buf2));
                NOC_CMD_BUF_WRITE_REG(
                    noc_id, buf2, NOC_PACKET_TAG, NOC_PACKET_TAG_TRANSACTION_ID(move_trid0 + (j & 1)));
                uint32_t d = slot;
                for (uint32_t t = 0; t < un.block_rows; ++t) {
                    if (t == FACE_HEIGHT) {
                        d = slot + 2 * face_bytes;  // rows 16..31: faces 2 / 3
                    }
                    const uint32_t a = s[t];
                    while (!noc_cmd_buf_ready(noc_id, read_cmd_buf));
                    NOC_CMD_BUF_WRITE_REG(noc_id, read_cmd_buf, NOC_RET_ADDR_LO, d);
                    NOC_CMD_BUF_WRITE_REG(noc_id, read_cmd_buf, NOC_TARG_ADDR_LO, a);
                    NOC_CMD_BUF_WRITE_REG(noc_id, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
                    while (!noc_cmd_buf_ready(noc_id, buf2));
                    NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_RET_ADDR_LO, d + face_bytes);
                    NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_TARG_ADDR_LO, a + face_bytes);
                    NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
                    d += face_row_bytes;
                }
                noc_reads_num_issued[noc_id] += 2 * un.block_rows;  // the barriers count issued reads
            } else {
                col_resident::move_rows<elem_bytes, face_row_bytes, face_bytes>(noc, s, slot, 0, un.block_rows, cols);
            }
            if (j > 0) {
                store_prev(j - 1);
            }
            prev_slot = slot_idx;
            prev_page = un.out_page;
        }
    }
    {
        MaybeDeviceZoneScope("ct_drain");
        if (my_n > 0) {
            store_prev(my_n - 1);
        }
        publish(n_keys);  // own: every key published (the other RISC may still need one this RISC never used)
        noc_async_write_barrier(noc_id);
        noc_async_read_barrier(noc_id);
        // buf2 back to the AT buffer's noc_init state for later atomics (they rewrite CTRL / TARG / AT_LEN_BE / AT_DATA
        // themselves; RET_ADDR MID / COORDINATE were left as noc_init sets them)
        while (!noc_cmd_buf_ready(noc_id, buf2));
        NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
        NOC_CMD_BUF_WRITE_REG(noc_id, buf2, NOC_PACKET_TAG, 0);
        dataflow_kernel_lib::set_read_trid(noc, 0);
        noc_async_write_set_trid(0, noc_id);
    }
}
