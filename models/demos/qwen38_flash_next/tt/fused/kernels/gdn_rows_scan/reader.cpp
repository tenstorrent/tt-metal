// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// GDN verify rows as one program (tt/fused/gdn_rows_scan.py), reader. One work item per (user b, value head j), item
// u = b * H + j.
//
// After upstream Flash-Next's gdn_rows_scan reader_lanes.cpp (Apache-2.0): per item the conv's inputs are assembled
// per column tile from the projection and the conv history, and the compute's gate tiles are taken apart per row.
// What differs: the user's rows are token-major (row t * users + b) and are COMPACTED into rows 0 .. tokens - 1 of
// the conv tiles; the history is the user's start window (row b of start taps 1..3, the window at its slot); the
// recurrence's inputs are gdn_verify's (tt/fused/kernels/gdn_verify_grouped): per input, q and k as row 0 and column 0
// of fp32 tiles, v as row 0, g and beta as element [0, 0], cut from compute's silu(conv) tiles and gate tiles; the
// state is read from prefix slot sel[b] (gdn_verify_grouped's reader).
//
// Per item:
//   1. per conv column tile c (the key head's q and k tiles, the value head's v tiles): the projection tile and the
//      start window's taps 1..3 into scratch, the four conv taps into cb_t; then by RISC row copies cb_p row i <-
//      input i (projection row i * users + b) and cb_s slot s row i <- window[i + s], window = [start taps 1..3 of
//      user b, inputs 0..]; rows >= tokens stay zero (zeroed once: only rows < tokens are ever written);
//   2. z (raw tiles, token-major rows), the packed a / b tile, the user's keep flag, the state at slot sel[b];
//   3. wait for compute's silu(conv) tiles (compacted rows) and gate tiles (g, beta of every (row, column)); per input
//      i the recurrence inputs (gdn_verify_grouped's order); a held user (keep = 0) gets g = beta = 0, as the chain's
//      held-user gate multiply gives it (the identity step).
//
// FINITENESS: compute runs the conv over whole tiles; the rows past the user's inputs are zeros, never stale L1.
//
// Runtime args: 0 projected 1 start 2-5 taps 6 constants 7 norm 8 keep 9 sel 10 live 11 ahead (addresses)
//               12 first item 13 items
// Compile-time args: TensorAccessorArgs of the same 12 tensors, chained from 0.

#include <stdint.h>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");
constexpr uint32_t cb_s = get_named_compile_time_arg_val("cb_s");
constexpr uint32_t cb_t = get_named_compile_time_arg_val("cb_t");
constexpr uint32_t cb_raw = get_named_compile_time_arg_val("cb_raw");
constexpr uint32_t cb_conv = get_named_compile_time_arg_val("cb_conv");
constexpr uint32_t cb_ab = get_named_compile_time_arg_val("cb_ab");
constexpr uint32_t cb_dtna = get_named_compile_time_arg_val("cb_dtna");
constexpr uint32_t cb_gall = get_named_compile_time_arg_val("cb_gall");
constexpr uint32_t cb_keep = get_named_compile_time_arg_val("cb_keep");
constexpr uint32_t cb_z = get_named_compile_time_arg_val("cb_z");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
constexpr uint32_t cb_kc = get_named_compile_time_arg_val("cb_kc");
constexpr uint32_t cb_qc = get_named_compile_time_arg_val("cb_qc");
constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");
constexpr uint32_t cb_beta = get_named_compile_time_arg_val("cb_beta");
constexpr uint32_t cb_h = get_named_compile_time_arg_val("cb_h");
constexpr uint32_t cb_h32 = get_named_compile_time_arg_val("cb_h32");  // same L1 as cb_h
constexpr uint32_t cb_sel = get_named_compile_time_arg_val("cb_sel");  // scratch page, never pushed

constexpr uint32_t users = get_named_compile_time_arg_val("users");
constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
constexpr uint32_t H = get_named_compile_time_arg_val("H");
constexpr uint32_t Kt = get_named_compile_time_arg_val("Kt");
constexpr uint32_t Vt = get_named_compile_time_arg_val("Vt");
constexpr uint32_t repeat = get_named_compile_time_arg_val("repeat");  // value heads per key head (GQA)
constexpr uint32_t conv_tiles = get_named_compile_time_arg_val("conv_tiles");
constexpr uint32_t Ct = get_named_compile_time_arg_val("Ct");  // column tiles of the conv state (qkv)
constexpr uint32_t q_tile0 = get_named_compile_time_arg_val("q_tile0");
constexpr uint32_t k_tile0 = get_named_compile_time_arg_val("k_tile0");
constexpr uint32_t v_tile0 = get_named_compile_time_arg_val("v_tile0");
constexpr uint32_t z_tile0 = get_named_compile_time_arg_val("z_tile0");
constexpr uint32_t ab_tile = get_named_compile_time_arg_val("ab_tile");
constexpr uint32_t num_buffers = get_named_compile_time_arg_val("buffers");
constexpr uint32_t has_keep = get_named_compile_time_arg_val("has_keep");

constexpr uint32_t HISTORY = 3;  // conv taps 0..2 read the history slots, tap 3 the input
constexpr uint32_t G = Vt;       // gdn_verify_grouped's group: the whole head
constexpr uint32_t SEL_PAGE_BYTES = 32 * sizeof(uint32_t);
static_assert(conv_tiles == 2 * Kt + Vt, "q, k of the key head, v of the value head");
static_assert(tokens >= 1 && tokens <= slots, "every input's state needs a slot");
static_assert(tokens * users <= 32, "the verify rows are one tile row");
static_assert(users * sizeof(uint32_t) <= SEL_PAGE_BYTES, "sel holds at most 32 users");

// Element (r, c) of a 32 x 32 tile in 16 x 16 faces (bf16: halfword index; fp32: word index).
constexpr uint32_t face_element(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}

// Copy tile row src_row of the bf16 tile at src into row dst_row of the bf16 tile at dst: two 32 B face pieces.
inline void copy_row_bf16(uint32_t dst, uint32_t dst_row, uint32_t src, uint32_t src_row) {
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    const uint32_t dw = face_element(dst_row, 0) / 2, sw = face_element(src_row, 0) / 2;  // 2 elements per word
    for (uint32_t k = 0; k < 8; ++k) {
        d[dw + k] = s[sw + k];              // columns 0..15
        d[dw + 128 + k] = s[sw + 128 + k];  // columns 16..31: the next face (256 halfwords = 128 words)
    }
}

// Row `row` of the bf16 tile at src as row 0 (as_column false) or column 0 (true) of the fp32 tile at dst (exact).
inline void bf16_row_to_fp32(uint32_t dst, uint32_t src, uint32_t row, bool as_column) {
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    for (uint32_t c = 0; c < 32; ++c) {
        const uint32_t value = static_cast<uint32_t>(s[face_element(row, c)]) << 16;
        d[as_column ? face_element(c, 0) : face_element(0, c)] = value;
    }
}

inline uint32_t word_at(uint32_t l1, uint32_t index) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1)[index];
}

inline void set_word(uint32_t l1, uint32_t index, uint32_t value) {
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1)[index] = value;
}

void kernel_main() {
    const uint32_t projected_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_addr = get_arg_val<uint32_t>(1);
    const uint32_t tap_addr[4] = {
        get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};
    const uint32_t constants_addr = get_arg_val<uint32_t>(6);
    const uint32_t norm_addr = get_arg_val<uint32_t>(7);
    const uint32_t keep_addr = get_arg_val<uint32_t>(8);
    const uint32_t sel_addr = get_arg_val<uint32_t>(9);
    const uint32_t live_addr = get_arg_val<uint32_t>(10);
    const uint32_t ahead_addr = get_arg_val<uint32_t>(11);
    const uint32_t first_item = get_arg_val<uint32_t>(12);
    const uint32_t items = get_arg_val<uint32_t>(13);

    constexpr uint32_t bf16_bytes = get_tile_size(cb_p);
    constexpr uint32_t fp32_bytes = get_tile_size(cb_h);

    constexpr auto projected_args = TensorAccessorArgs<0>();
    constexpr auto start_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto constants_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<constants_args.next_compile_time_args_offset()>();
    constexpr auto keep_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto sel_args = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto live_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();
    constexpr auto ahead_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    const auto projected = TensorAccessor(projected_args, projected_addr, bf16_bytes);
    const auto start = TensorAccessor(start_args, start_addr, bf16_bytes);
    const auto tap0 = TensorAccessor(tap0_args, tap_addr[0], bf16_bytes);
    const auto tap1 = TensorAccessor(tap1_args, tap_addr[1], bf16_bytes);
    const auto tap2 = TensorAccessor(tap2_args, tap_addr[2], bf16_bytes);
    const auto tap3 = TensorAccessor(tap3_args, tap_addr[3], bf16_bytes);
    const auto constants = TensorAccessor(constants_args, constants_addr, fp32_bytes);
    const auto norm = TensorAccessor(norm_args, norm_addr, bf16_bytes);
    const auto keep = TensorAccessor(keep_args, keep_addr, fp32_bytes);
    const auto sel = TensorAccessor(sel_args, sel_addr, SEL_PAGE_BYTES);
    const auto live = TensorAccessor(live_args, live_addr, fp32_bytes);
    const auto ahead = TensorAccessor(ahead_args, ahead_addr, fp32_bytes);

    Noc noc;
    CircularBuffer p_cb(cb_p), s_cb(cb_s), t_cb(cb_t), raw_cb(cb_raw), conv_cb(cb_conv), ab_cb(cb_ab);
    CircularBuffer dtna_cb(cb_dtna), gall_cb(cb_gall), keep_cb(cb_keep), z_cb(cb_z), w_cb(cb_w);
    CircularBuffer q_cb(cb_q), k_cb(cb_k), kc_cb(cb_kc), qc_cb(cb_qc), v_cb(cb_v), g_cb(cb_g), beta_cb(cb_beta);
    CircularBuffer h_cb(cb_h), h32_cb(cb_h32), sel_cb(cb_sel);

    // Once: each user's slot (scratch page), the zeroed row / column CBs (only row 0 / column 0 of the recurrence's
    // tiles and rows < tokens of the conv operands are ever written), the reduce scaler, the norm weight and the gate
    // constants (compute keeps the last three for the whole launch).
    noc.async_read(sel, sel_cb, SEL_PAGE_BYTES, {.page_id = 0}, {.offset_bytes = 0});
    q_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(q_cb, num_buffers * Kt * fp32_bytes);
    k_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(k_cb, num_buffers * Kt * fp32_bytes);
    kc_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(kc_cb, num_buffers * Kt * fp32_bytes);
    qc_cb.reserve_back(num_buffers * Kt);
    noc.async_write_zeros(qc_cb, num_buffers * Kt * fp32_bytes);
    v_cb.reserve_back(num_buffers * G);
    noc.async_write_zeros(v_cb, num_buffers * G * fp32_bytes);
    p_cb.reserve_back(num_buffers);
    noc.async_write_zeros(p_cb, num_buffers * bf16_bytes);
    s_cb.reserve_back(HISTORY * num_buffers);
    noc.async_write_zeros(s_cb, HISTORY * num_buffers * bf16_bytes);
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();
    auto* sel_of_user = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sel_cb.get_write_ptr());

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    w_cb.reserve_back(Vt);
    for (uint32_t c = 0; c < Vt; ++c) {
        noc.async_read(norm, w_cb, bf16_bytes, {.page_id = c}, {.offset_bytes = c * bf16_bytes});
    }
    dtna_cb.reserve_back(2);
    for (uint32_t c = 0; c < 2; ++c) {
        noc.async_read(constants, dtna_cb, fp32_bytes, {.page_id = c}, {.offset_bytes = c * fp32_bytes});
    }
    noc.async_read_barrier();
    w_cb.push_back(Vt);
    dtna_cb.push_back(2);

    for (uint32_t item = first_item; item < first_item + items; ++item) {
        const uint32_t b = item / H;
        const uint32_t j = item % H;
        const uint32_t kh = j / repeat;
        ASSERT(b < users);

        // 1. The conv operands, column tile by column tile.
        for (uint32_t c = 0; c < conv_tiles; ++c) {
            const uint32_t col = c < Kt       ? q_tile0 + kh * Kt + c
                                 : c < 2 * Kt ? k_tile0 + kh * Kt + (c - Kt)
                                              : v_tile0 + j * Vt + (c - 2 * Kt);
            ASSERT(col < Ct);
            // scratch: [0] the projection tile, [1..3] start window taps 1..3 (row b: user b's history)
            const uint32_t raw = raw_cb.get_write_ptr();
            noc.async_read(projected, raw_cb, bf16_bytes, {.page_id = col}, {.offset_bytes = 0});
            for (uint32_t s = 1; s <= HISTORY; ++s) {
                noc.async_read(start, raw_cb, bf16_bytes, {.page_id = s * Ct + col}, {.offset_bytes = s * bf16_bytes});
            }
            t_cb.reserve_back(4);
            noc.async_read(tap0, t_cb, bf16_bytes, {.page_id = col}, {.offset_bytes = 0});
            noc.async_read(tap1, t_cb, bf16_bytes, {.page_id = col}, {.offset_bytes = bf16_bytes});
            noc.async_read(tap2, t_cb, bf16_bytes, {.page_id = col}, {.offset_bytes = 2 * bf16_bytes});
            noc.async_read(tap3, t_cb, bf16_bytes, {.page_id = col}, {.offset_bytes = 3 * bf16_bytes});
            p_cb.reserve_back(1);
            s_cb.reserve_back(HISTORY);
            noc.async_read_barrier();
            const uint32_t p_l1 = p_cb.get_write_ptr();
            const uint32_t s_l1 = s_cb.get_write_ptr();
            for (uint32_t i = 0; i < tokens; ++i) {
                copy_row_bf16(p_l1, i, raw, i * users + b);  // tap 3: input i
                for (uint32_t s = 0; s < HISTORY; ++s) {     // tap s: window[i + s]
                    const uint32_t m = i + s;
                    if (m < HISTORY) {
                        copy_row_bf16(s_l1 + s * bf16_bytes, i, raw + (1 + m) * bf16_bytes, b);
                    } else {
                        copy_row_bf16(s_l1 + s * bf16_bytes, i, raw, (m - HISTORY) * users + b);
                    }
                }
            }
            p_cb.push_back(1);
            s_cb.push_back(HISTORY);
            t_cb.push_back(4);
        }

        // 2. z, the a / b tile, the keep flag, the state at slot sel[b].
        z_cb.reserve_back(Vt);
        for (uint32_t c = 0; c < Vt; ++c) {
            noc.async_read(
                projected, z_cb, bf16_bytes, {.page_id = z_tile0 + j * Vt + c}, {.offset_bytes = c * bf16_bytes});
        }
        ab_cb.reserve_back(1);
        noc.async_read(projected, ab_cb, bf16_bytes, {.page_id = ab_tile}, {.offset_bytes = 0});
        if constexpr (has_keep) {
            noc.async_read(keep, keep_cb, fp32_bytes, {.page_id = b}, {.offset_bytes = 0});  // DecodeKeep.gate[b]
        }
        // The host writes sel in 0 .. slots - 1; out of range reads slot 0 instead (kernel safety, gdn_verify's rule).
        const bool slot_in_range = sel_of_user[b] < slots;
        ASSERT(slot_in_range);
        const uint32_t slot = slot_in_range ? sel_of_user[b] : 0;
        h_cb.reserve_back(G * Kt);
        h32_cb.reserve_back(G * Kt);
        for (uint32_t vt = 0; vt < G; ++vt) {
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                const uint32_t dst = (vt * Kt + kt) * fp32_bytes;
                if (slot == 0) {
                    noc.async_read(
                        live, h_cb, fp32_bytes, {.page_id = ((b * H + j) * Kt + kt) * Vt + vt}, {.offset_bytes = dst});
                } else {
                    const uint32_t block_user = (slot - 1) * users + b;  // ahead [(slots - 1) * users, H, K, V]
                    noc.async_read(
                        ahead,
                        h_cb,
                        fp32_bytes,
                        {.page_id = ((block_user * H + j) * Kt + kt) * Vt + vt},
                        {.offset_bytes = dst});
                }
            }
        }
        noc.async_read_barrier();  // the whole state column is in L1 before any slot write of it (writer)
        const bool taken = !has_keep || word_at(keep_cb.get_write_ptr(), 0) != 0;
        z_cb.push_back(Vt);
        ab_cb.push_back(1);
        h_cb.push_back(G * Kt);
        h32_cb.push_back(G * Kt);

        // 3. The recurrence's inputs, input by input, from compute's silu(conv) and gate tiles.
        conv_cb.wait_front(conv_tiles);
        gall_cb.wait_front(2);
        const uint32_t conv_l1 = conv_cb.get_read_ptr();
        const uint32_t gall_l1 = gall_cb.get_read_ptr();
        for (uint32_t i = 0; i < tokens; ++i) {
            const uint32_t row = i * users + b;  // the input's token-major row of the projection / gate tiles
            q_cb.reserve_back(Kt);
            qc_cb.reserve_back(Kt);
            k_cb.reserve_back(Kt);
            kc_cb.reserve_back(Kt);
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                const uint32_t q_src = conv_l1 + kt * bf16_bytes, k_src = conv_l1 + (Kt + kt) * bf16_bytes;
                bf16_row_to_fp32(q_cb.get_write_ptr() + kt * fp32_bytes, q_src, i, false);
                bf16_row_to_fp32(qc_cb.get_write_ptr() + kt * fp32_bytes, q_src, i, true);
                bf16_row_to_fp32(k_cb.get_write_ptr() + kt * fp32_bytes, k_src, i, false);
                bf16_row_to_fp32(kc_cb.get_write_ptr() + kt * fp32_bytes, k_src, i, true);
            }
            v_cb.reserve_back(G);
            for (uint32_t vt = 0; vt < G; ++vt) {
                bf16_row_to_fp32(
                    v_cb.get_write_ptr() + vt * fp32_bytes, conv_l1 + (2 * Kt + vt) * bf16_bytes, i, false);
            }
            g_cb.reserve_back(1);
            beta_cb.reserve_back(1);
            // the packed a / b tile: a (-> g) of head j in column j, b (-> beta) in column H + j
            set_word(g_cb.get_write_ptr(), 0, taken ? word_at(gall_l1, face_element(row, j)) : 0);
            set_word(beta_cb.get_write_ptr(), 0, taken ? word_at(gall_l1 + fp32_bytes, face_element(row, H + j)) : 0);
            q_cb.push_back(Kt);
            k_cb.push_back(Kt);
            kc_cb.push_back(Kt);
            qc_cb.push_back(Kt);
            g_cb.push_back(1);
            beta_cb.push_back(1);
            v_cb.push_back(G);
        }
        conv_cb.pop_front(conv_tiles);
        gall_cb.pop_front(2);
    }
}
