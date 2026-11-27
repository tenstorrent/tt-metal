// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// GDN verify step (tt/fused/gdn_verify.py, grouped = True), writer. kernels/gdn_verify/writer.cpp in the grouped
// order: per group of units of one head (the reader's unit_group_end), per token, each unit's o row and state, as
// the grouped compute makes them. Galaxy: bitwise gdn_decode's (2026-11-27, test_galaxy_gdn_verify).
//
// The ungrouped writer: a copy of gdn_decode's writer
// (ttnn/cpp/ttnn/operations/transformer/gdn_decode/device/kernels/dataflow/writer_gdn_decode.cpp) with a token loop.
// Per work unit (user b, head j, V-column tile vt) and token t: row 0 of the o tile goes to row j of output tile
// (t * users + b, vt) (token-major rows), and the Kt state tiles after token t go to prefix slot t of the user
// (slot 0: the live state tensor, in place as gdn_decode; slot t >= 1: block t - 1 of the ahead tensor).
//
// The slot a unit read (sel[b]) may be one it writes: the reader has the whole column in L1 (its read barrier) before
// it pushes token 0, and compute makes no state before that, so every write of the column follows its read. No other
// unit touches the column.
//
//
// Runtime args: 0 o   1 live state   2 ahead state (addresses)   3 start_unit   4 num_units
// Named compile-time args: H, Ht, Kt, Vt, users, tokens, slots, cb_o, cb_h_out.
// Compile-time args: TensorAccessorArgs of o, live, ahead, chained from 0.

#include <stdint.h>
#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");
constexpr uint32_t cb_h_out = get_named_compile_time_arg_val("cb_h_out");

constexpr uint32_t FACE_BYTES = 1024;
constexpr uint32_t FACE_ROW_BYTES = 64;

inline uint32_t row_offset(uint32_t r) { return (r / 16) * 2 * FACE_BYTES + (r % 16) * FACE_ROW_BYTES; }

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
    constexpr uint32_t users = get_named_compile_time_arg_val("users");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
    static_assert(tokens >= 1 && tokens <= slots, "every token's state needs a slot");

    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t live_addr = get_arg_val<uint32_t>(1);
    const uint32_t ahead_addr = get_arg_val<uint32_t>(2);
    const uint32_t start_unit = get_arg_val<uint32_t>(3);
    const uint32_t num_units = get_arg_val<uint32_t>(4);

    constexpr uint32_t tile_bytes = get_tile_size(cb_h_out);

    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr auto live_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto ahead_args = TensorAccessorArgs<live_args.next_compile_time_args_offset()>();
    const auto o = TensorAccessor(o_args, o_addr, tile_bytes);
    const auto live = TensorAccessor(live_args, live_addr, tile_bytes);
    const auto ahead = TensorAccessor(ahead_args, ahead_addr, tile_bytes);

    Noc noc;
    CircularBuffer o_cb(cb_o), h_out_cb(cb_h_out);

    const uint32_t end_unit = start_unit + num_units;
    for (uint32_t u = start_unit; u < end_unit;) {
        const uint32_t group_end = unit_group_end<Vt>(u, end_unit);
        const uint32_t b = u / (H * Vt);
        const uint32_t j = (u / Vt) % H;
        ASSERT(b < users);

        for (uint32_t t = 0; t < tokens; t++) {
            for (uint32_t gu = u; gu < group_end; gu++) {
                const uint32_t vt = gu % Vt;
                // Row j of output tile (t * users + b, vt); the other rows belong to the other heads' units.
                o_cb.wait_front(1);
                auto o_src = use<CircularBuffer::AddrSelector::READ_PTR>(o_cb);
                const uint32_t o_page = ((t * users + b) * Ht + j / 32) * Vt + vt;
                const uint32_t off = row_offset(j % 32);
                noc.async_write(
                    o_src, o, FACE_ROW_BYTES, {.offset_bytes = 0}, {.page_id = o_page, .offset_bytes = off});
                noc.async_write(
                    o_src,
                    o,
                    FACE_ROW_BYTES,
                    {.offset_bytes = FACE_BYTES},
                    {.page_id = o_page, .offset_bytes = off + FACE_BYTES});

                // The state after token t into slot t.
                h_out_cb.wait_front(Kt);
                auto h_src = use<CircularBuffer::AddrSelector::READ_PTR>(h_out_cb);
                for (uint32_t kt = 0; kt < Kt; kt++) {
                    const uint32_t src = kt * tile_bytes;
                    if (t == 0) {
                        noc.async_write(
                            h_src,
                            live,
                            tile_bytes,
                            {.offset_bytes = src},
                            {.page_id = ((b * H + j) * Kt + kt) * Vt + vt});
                    } else {
                        const uint32_t block_user = (t - 1) * users + b;  // ahead block t - 1
                        noc.async_write(
                            h_src,
                            ahead,
                            tile_bytes,
                            {.offset_bytes = src},
                            {.page_id = ((block_user * H + j) * Kt + kt) * Vt + vt});
                    }
                }
                noc.async_write_barrier();
                o_cb.pop_front(1);
                h_out_cb.pop_front(Kt);
            }
        }
        u = group_end;
    }
}
