// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// GDN verify step (tt/fused/gdn_verify.py, grouped = True), reader. kernels/gdn_verify/reader.cpp with the work units
// of one head taken as a group: the consecutive units of this core with the same (user b, head j) (u / Vt), G of them
// (unit_group below; the compute and writer kernels split the same way). Per group the G state columns are read
// once at the start, and per token q, k, g and beta once (they depend on (b, j, t) only, not on the V-column tile),
// and the G v tiles of the token (consecutive pages). Compute makes the token's scalars once per group.
//
// Never compiled or run (2026-11-27, offline): the bitwise test test_galaxy_gdn_verify compares it with the ungrouped
// kernels and with gdn_decode.
//
// The ungrouped reader: a copy of gdn_decode's reader
// (ttnn/cpp/ttnn/operations/transformer/gdn_decode/device/kernels/dataflow/reader_gdn_decode.cpp) with a token loop:
// one work unit is (user b, head j, V-column tile vt) and runs the user's `tokens` inputs back to back.
//
// Per unit: the state h[b, j, :, vt] is read ONCE, from prefix slot sel[b] (slot 0: the live state tensor; slot s >= 1:
// block s - 1 of the ahead tensor); then, for t = 0 .. tokens - 1, token t's q, k (rows and columns), v, g and beta of
// input row r = t * users + b (rows are token-major). Compute keeps the state on chip between tokens.
//
// sel is one uint32 per user in a row-major [1, 1, 1, 32] tensor (one 128 B page), read once at the start.
// The per-head caching of gdn_decode (q, k and the scalars once per head on a core) is gone: they depend on the token.
//
//
// Runtime args:
//   0 q   1 k   2 v   3 g   4 beta   5 live state   6 ahead state   7 sel   (addresses)
//   8 start_unit   9 num_units
// Named compile-time args: H, Ht, Kt, Vt, users, tokens, slots, cb_* (the CB plan of gdn_verify.py).
// Compile-time args: TensorAccessorArgs of q, k, v, g, beta, live, ahead, sel, chained from 0.

#include <stdint.h>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
constexpr uint32_t cb_kc = get_named_compile_time_arg_val("cb_kc");
constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");
constexpr uint32_t cb_beta = get_named_compile_time_arg_val("cb_beta");
constexpr uint32_t cb_h = get_named_compile_time_arg_val("cb_h");
constexpr uint32_t cb_h32 = get_named_compile_time_arg_val("cb_h32");  // same L1 as cb_h
constexpr uint32_t cb_qc = get_named_compile_time_arg_val("cb_qc");
constexpr uint32_t cb_sel = get_named_compile_time_arg_val("cb_sel");  // scratch page for sel, never pushed

// fp32 tile: four 16x16 faces of 1 KiB, a face row is 64 bytes.
constexpr uint32_t FACE_BYTES = 1024;
constexpr uint32_t FACE_ROW_BYTES = 64;
constexpr uint32_t SEL_PAGE_BYTES = 32 * sizeof(uint32_t);  // sel: one uint32 per user, at most 32 users

// Byte offset of row r (0..31) inside the left face pair of a tile; the right half of the row is FACE_BYTES later.
inline uint32_t row_offset(uint32_t r) { return (r / 16) * 2 * FACE_BYTES + (r % 16) * FACE_ROW_BYTES; }

// Copies row `row` of `num_tiles` source tiles into row 0 of consecutive CB tiles. (gdn_decode's)
template <typename Accessor>
inline void read_rows(
    const Noc& noc,
    const Accessor& src,
    const CircularBuffer& cb,
    uint32_t first_page,
    uint32_t num_tiles,
    uint32_t row,
    uint32_t tile_bytes) {
    const uint32_t off = row_offset(row);
    for (uint32_t t = 0; t < num_tiles; t++) {
        noc.async_read(
            src,
            cb,
            FACE_ROW_BYTES,
            {.page_id = first_page + t, .offset_bytes = off},
            {.offset_bytes = t * tile_bytes});
        noc.async_read(
            src,
            cb,
            FACE_ROW_BYTES,
            {.page_id = first_page + t, .offset_bytes = off + FACE_BYTES},
            {.offset_bytes = t * tile_bytes + FACE_BYTES});
    }
}

// Writes the row-0 vector of Kt row tiles as column 0 of Kt column tiles: element [0, c] goes to [c, 0]. (gdn_decode's)
template <uint32_t Kt, uint32_t tile_bytes>
inline void row_to_column(const CircularBuffer& row_cb, const CircularBuffer& col_cb) {
    constexpr uint32_t tile_words = tile_bytes / sizeof(uint32_t);
    auto* row = reinterpret_cast<volatile uint32_t*>(row_cb.get_write_ptr());
    auto* col = reinterpret_cast<volatile uint32_t*>(col_cb.get_write_ptr());
    for (uint32_t kt = 0; kt < Kt; kt++) {
        for (uint32_t c = 0; c < 32; c++) {
            col[kt * tile_words + (c / 16) * 512 + (c % 16) * 16] = row[kt * tile_words + (c / 16) * 256 + c % 16];
        }
    }
}

// Puts element [0, col] of a [*, 1, H] tile into element [0, 0] of the CB tile. (gdn_decode's)
template <typename Accessor>
inline void read_scalar(const Noc& noc, const Accessor& src, const CircularBuffer& cb, uint32_t page, uint32_t col) {
    noc.async_read(
        src, cb, FACE_ROW_BYTES, {.page_id = page, .offset_bytes = (col / 16) * FACE_BYTES}, {.offset_bytes = 0});
    noc.async_read_barrier();
    auto* p = reinterpret_cast<volatile uint32_t*>(cb.get_write_ptr());
    p[0] = p[col % 16];
}

// The group of unit u inside this core's units [u, end): the units of the same (b, j) = u / Vt -> one past its last.
template <uint32_t Vt>
inline uint32_t unit_group_end(uint32_t u, uint32_t end) {
    const uint32_t head_end = (u / Vt + 1) * Vt;
    return head_end < end ? head_end : end;
}

void kernel_main() {
    constexpr uint32_t H = get_named_compile_time_arg_val("H");
    constexpr uint32_t Ht = get_named_compile_time_arg_val("Ht");
    constexpr uint32_t Kt = get_named_compile_time_arg_val("Kt");
    constexpr uint32_t Vt = get_named_compile_time_arg_val("Vt");
    constexpr uint32_t users = get_named_compile_time_arg_val("users");    // B: users per mesh row (state dim 0)
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");  // k + 1 inputs per user
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");    // 1 (live) + ahead blocks
    static_assert(users >= 1 && users * sizeof(uint32_t) <= SEL_PAGE_BYTES, "sel holds at most 32 users");
    static_assert(tokens >= 1 && tokens <= slots, "every token's state needs a slot");

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_arg_val<uint32_t>(3);
    const uint32_t beta_addr = get_arg_val<uint32_t>(4);
    const uint32_t live_addr = get_arg_val<uint32_t>(5);
    const uint32_t ahead_addr = get_arg_val<uint32_t>(6);
    const uint32_t sel_addr = get_arg_val<uint32_t>(7);
    const uint32_t start_unit = get_arg_val<uint32_t>(8);
    const uint32_t num_units = get_arg_val<uint32_t>(9);

    constexpr uint32_t tile_bytes = get_tile_size(cb_h);

    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    constexpr auto ahead_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    constexpr auto sel_args = TensorAccessorArgs<ahead_args.next_compile_time_args_offset()>();
    const auto q = TensorAccessor(q_args, q_addr, tile_bytes);
    const auto k = TensorAccessor(k_args, k_addr, tile_bytes);
    const auto v = TensorAccessor(v_args, v_addr, tile_bytes);
    const auto g = TensorAccessor(g_args, g_addr, tile_bytes);
    const auto beta = TensorAccessor(beta_args, beta_addr, tile_bytes);
    const auto live = TensorAccessor(live_args, live_addr, tile_bytes);
    const auto ahead = TensorAccessor(ahead_args, ahead_addr, tile_bytes);
    const auto sel = TensorAccessor(sel_args, sel_addr, SEL_PAGE_BYTES);

    Noc noc;
    CircularBuffer q_cb(cb_q), k_cb(cb_k), kc_cb(cb_kc), v_cb(cb_v);
    CircularBuffer g_cb(cb_g), beta_cb(cb_beta), h_cb(cb_h), h32_cb(cb_h32), qc_cb(cb_qc), sel_cb(cb_sel);

    // Each user's slot: read once, kept in the scratch page (never pushed, nobody else uses cb_sel).
    noc.async_read(sel, sel_cb, SEL_PAGE_BYTES, {.page_id = 0}, {.offset_bytes = 0});

    // Zero every page of the row and column CBs once; later writes only touch row 0 or column 0. (gdn_decode's)
    // The host's DOUBLE, the depth of the q / k / kc / qc / v CBs: the zeroing covers exactly their pages.
    constexpr uint32_t num_buffers = get_named_compile_time_arg_val("buffers");
    static_assert(num_buffers >= 1, "the row and column CBs hold at least one buffer");
    q_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(q_cb, num_buffers * Kt * tile_bytes);
    k_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(k_cb, num_buffers * Kt * tile_bytes);
    kc_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(kc_cb, num_buffers * Kt * tile_bytes);
    qc_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(qc_cb, num_buffers * Kt * tile_bytes);
    constexpr uint32_t group = get_named_compile_time_arg_val("group");  // the most units of one group on a core
    v_cb.reserve_back(num_buffers * group);
    noc.async_write_zeros(v_cb, num_buffers * group * tile_bytes);
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();
    auto* sel_of_user = reinterpret_cast<volatile uint32_t*>(sel_cb.get_write_ptr());

    const uint32_t end_unit = start_unit + num_units;
    for (uint32_t u = start_unit; u < end_unit;) {
        const uint32_t group_end = unit_group_end<Vt>(u, end_unit);
        const uint32_t G = group_end - u;  // units of this group, V-column tiles vt0 .. vt0 + G - 1
        ASSERT(G >= 1 && G <= group);
        const uint32_t b = u / (H * Vt);
        const uint32_t j = (u / Vt) % H;
        const uint32_t vt0 = u % Vt;
        ASSERT(b < users);
        const uint32_t row = j % 32;  // head j's row inside its tile row
        // The host writes only 0 .. slots - 1 (GdnSlotSelection.write, and the GDN checks its slot count against
        // the selection's). Bounds check (kernel safety): an out-of-range value never addresses outside the state
        // tensors; it reads slot 0 instead, which the bitwise test would show, and watcher's ASSERT names it.
        const bool slot_in_range = b < users && sel_of_user[b] < slots;
        ASSERT(slot_in_range);
        const uint32_t slot = slot_in_range ? sel_of_user[b] : 0;

        // The G state columns h[b, j, :, vt] at slot sel[b], unit after unit: Kt tiles each. cb_h32 is the same
        // memory, so push it too.
        h_cb.reserve_back(G * Kt);
        h32_cb.reserve_back(G * Kt);
        for (uint32_t g = 0; g < G; g++) {
            const uint32_t vt = vt0 + g;
            for (uint32_t kt = 0; kt < Kt; kt++) {
                const uint32_t dst = (g * Kt + kt) * tile_bytes;
                if (slot == 0) {
                    noc.async_read(
                        live, h_cb, tile_bytes, {.page_id = ((b * H + j) * Kt + kt) * Vt + vt}, {.offset_bytes = dst});
                } else {
                    const uint32_t block_user =
                        (slot - 1) * users + b;  // the ahead tensor is [(slots - 1) * users, H, K, V]
                    noc.async_read(
                        ahead,
                        h_cb,
                        tile_bytes,
                        {.page_id = ((block_user * H + j) * Kt + kt) * Vt + vt},
                        {.offset_bytes = dst});
                }
            }
        }

        for (uint32_t t = 0; t < tokens; t++) {
            const uint32_t input_row = t * users + b;            // token-major rows of q, k, v, g, beta
            const uint32_t head_tile = input_row * Ht + j / 32;  // tile row of [rows, 1, H, *] that holds head j

            q_cb.reserve_back(Kt);
            read_rows(noc, q, q_cb, head_tile * Kt, Kt, row, tile_bytes);
            k_cb.reserve_back(Kt);
            read_rows(noc, k, k_cb, head_tile * Kt, Kt, row, tile_bytes);
            v_cb.reserve_back(G);  // the group's v tiles vt0 .. vt0 + G - 1: consecutive pages
            read_rows(noc, v, v_cb, head_tile * Vt + vt0, G, row, tile_bytes);
            noc.async_read_barrier();  // the states of t = 0 too: every column is in L1 before any write of it

            // k as a column, for the outer product, q . k and k . k; q as a column, for q . q.
            kc_cb.reserve_back(Kt);
            row_to_column<Kt, tile_bytes>(k_cb, kc_cb);
            qc_cb.reserve_back(Kt);
            row_to_column<Kt, tile_bytes>(q_cb, qc_cb);

            g_cb.reserve_back(1);
            read_scalar(noc, g, g_cb, head_tile, row);
            beta_cb.reserve_back(1);
            read_scalar(noc, beta, beta_cb, head_tile, row);

            if (t == 0) {
                h_cb.push_back(G * Kt);
                h32_cb.push_back(G * Kt);
            }
            q_cb.push_back(Kt);
            k_cb.push_back(Kt);
            kc_cb.push_back(Kt);
            qc_cb.push_back(Kt);
            g_cb.push_back(1);
            beta_cb.push_back(1);
            v_cb.push_back(G);
        }
        u = group_end;
    }
}
