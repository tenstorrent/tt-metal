// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// GDN verify rows as one program (tt/fused/gdn_rows_scan.py), writer. One work item per (user b, value head j).
//
// Per item, as gdn_verify_grouped's writer orders it (input by input, unit vt by unit): row 0 of each o tile goes into
// row i * users + b (the input's token-major row) of the head's assembled o-rows tile vt (cb_orows, zeroed per item:
// every other row stays exactly zero through the gated norm), and the Kt state tiles after input i go to prefix slot
// i of the user (slot 0: the live state, in place; slot i >= 1: ahead block i - 1). Then the o rows go to compute's
// gated norm, and only user b's rows of the head's Vt gated tiles are written to the output (32-byte face pieces,
// L1: the other users' cores write theirs); the cores of the last user also write the pad rows past tokens * users as
// zeros (upstream gdn_rows_scan writer_lanes.cpp's split of the output rows).
//
// The slot the reader read (sel[b]) may be one written here: the reader has the whole state column in L1 (its read
// barrier) before it pushes it, and compute makes no state before that (gdn_verify's argument).
//
// Runtime args: 0 out 1 live 2 ahead (addresses) 3 first item 4 items
// Compile-time args: TensorAccessorArgs of out, live, ahead, chained from 0.

#include <stdint.h>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");
constexpr uint32_t cb_h_out = get_named_compile_time_arg_val("cb_h_out");
constexpr uint32_t cb_orows = get_named_compile_time_arg_val("cb_orows");
constexpr uint32_t cb_outg = get_named_compile_time_arg_val("cb_outg");
constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");  // scratch, never pushed

constexpr uint32_t users = get_named_compile_time_arg_val("users");
constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
constexpr uint32_t H = get_named_compile_time_arg_val("H");
constexpr uint32_t Kt = get_named_compile_time_arg_val("Kt");
constexpr uint32_t Vt = get_named_compile_time_arg_val("Vt");
constexpr uint32_t G = Vt;
constexpr uint32_t ROWS = tokens * users;
static_assert(tokens >= 1 && tokens <= slots, "every input's state needs a slot");
static_assert(ROWS <= 32, "the verify rows are one tile row");

constexpr uint32_t FP32_FACE_BYTES = 1024, FP32_ROW_BYTES = 64;  // a 16-element face row
constexpr uint32_t BF16_FACE_BYTES = 512, BF16_ROW_BYTES = 32;

constexpr uint32_t fp32_row_offset(uint32_t r) { return (r >> 4) * 2 * FP32_FACE_BYTES + (r & 15) * FP32_ROW_BYTES; }
constexpr uint32_t bf16_row_offset(uint32_t r) { return (r >> 4) * 2 * BF16_FACE_BYTES + (r & 15) * BF16_ROW_BYTES; }

// Row 0 of the fp32 tile at src into row `row` of the fp32 tile at dst (two 64 B face pieces, RISC words).
inline void copy_fp32_row0(uint32_t dst, uint32_t row, uint32_t src) {
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + fp32_row_offset(row));
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t k = 0; k < 16; ++k) {
        d[k] = s[k];
        d[k + FP32_FACE_BYTES / 4] = s[k + FP32_FACE_BYTES / 4];
    }
}

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t live_addr = get_arg_val<uint32_t>(1);
    const uint32_t ahead_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_item = get_arg_val<uint32_t>(3);
    const uint32_t items = get_arg_val<uint32_t>(4);

    constexpr uint32_t fp32_bytes = get_tile_size(cb_h_out);
    constexpr uint32_t bf16_bytes = get_tile_size(cb_outg);
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto live_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto ahead_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr, bf16_bytes);
    const auto live = TensorAccessor(live_args, live_addr, fp32_bytes);
    const auto ahead = TensorAccessor(ahead_args, ahead_addr, fp32_bytes);

    Noc noc;
    CircularBuffer o_cb(cb_o), h_out_cb(cb_h_out), orows_cb(cb_orows), outg_cb(cb_outg), zero_cb(cb_zero);

    noc.async_write_zeros(zero_cb, bf16_bytes);  // the pad rows' source
    noc.write_zeros_l1_barrier();

    for (uint32_t item = first_item; item < first_item + items; ++item) {
        const uint32_t b = item / H;
        const uint32_t j = item % H;
        ASSERT(b < users);

        orows_cb.reserve_back(Vt);
        noc.async_write_zeros(orows_cb, Vt * fp32_bytes);
        noc.write_zeros_l1_barrier();
        const uint32_t orows = orows_cb.get_write_ptr();

        for (uint32_t i = 0; i < tokens; ++i) {
            for (uint32_t vt = 0; vt < G; ++vt) {
                o_cb.wait_front(1);
                copy_fp32_row0(orows + vt * fp32_bytes, i * users + b, o_cb.get_read_ptr());
                o_cb.pop_front(1);

                h_out_cb.wait_front(Kt);
                auto h_src = use<CircularBuffer::AddrSelector::READ_PTR>(h_out_cb);
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    const uint32_t src = kt * fp32_bytes;
                    if (i == 0) {
                        noc.async_write(
                            h_src,
                            live,
                            fp32_bytes,
                            {.offset_bytes = src},
                            {.page_id = ((b * H + j) * Kt + kt) * Vt + vt});
                    } else {
                        const uint32_t block_user = (i - 1) * users + b;  // ahead block i - 1
                        noc.async_write(
                            h_src,
                            ahead,
                            fp32_bytes,
                            {.offset_bytes = src},
                            {.page_id = ((block_user * H + j) * Kt + kt) * Vt + vt});
                    }
                }
                noc.async_write_barrier();
                h_out_cb.pop_front(Kt);
            }
        }
        orows_cb.push_back(Vt);

        // User b's rows of the head's gated tiles; the last user's cores write the pad rows as zeros.
        outg_cb.wait_front(Vt);
        auto g_src = use<CircularBuffer::AddrSelector::READ_PTR>(outg_cb);
        auto z_src = use<CircularBuffer::AddrSelector::WRITE_PTR>(zero_cb);
        for (uint32_t vt = 0; vt < Vt; ++vt) {
            const uint32_t page = j * Vt + vt;
            for (uint32_t i = 0; i < tokens; ++i) {
                const uint32_t off = bf16_row_offset(i * users + b);
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t o = off + half * BF16_FACE_BYTES;
                    noc.async_write(
                        g_src,
                        out,
                        BF16_ROW_BYTES,
                        {.offset_bytes = vt * bf16_bytes + o},
                        {.page_id = page, .offset_bytes = o});
                }
            }
            if (b + 1 == users) {
                for (uint32_t r = ROWS; r < 32; ++r) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t o = bf16_row_offset(r) + half * BF16_FACE_BYTES;
                        noc.async_write(
                            z_src, out, BF16_ROW_BYTES, {.offset_bytes = 0}, {.page_id = page, .offset_bytes = o});
                    }
                }
            }
        }
        noc.async_write_barrier();
        outg_cb.pop_front(Vt);
    }
}
