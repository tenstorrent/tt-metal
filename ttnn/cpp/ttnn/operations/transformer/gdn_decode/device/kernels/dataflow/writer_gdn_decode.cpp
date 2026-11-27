// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer for gdn_decode. Per work unit (user b, head j, V-column tile vt) it writes row 0 of the o tile into
// row j of output tile (b, vt), and the Kt updated state tiles back to the state tensor (in place).
// With a mask, a user whose mask value is 0 keeps its state: its state tiles are not written (its o still is).
//
// Runtime args:
//   0  o_addr   1  h_addr   2  start_unit   3  num_units   4  mask_addr (with a mask)
//
// Compile-time args: H, Ht, Kt, Vt, has_mask, then TensorAccessorArgs for o, h (and mask, with a mask).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_o = tt::CBIndex::c_16;
constexpr uint32_t cb_h_out = tt::CBIndex::c_17;
constexpr uint32_t cb_mask = tt::CBIndex::c_18;  // scratch: user b's mask value

constexpr uint32_t FACE_BYTES = 1024;
constexpr uint32_t FACE_ROW_BYTES = 64;

inline uint32_t row_offset(uint32_t r) { return (r / 16) * 2 * FACE_BYTES + (r % 16) * FACE_ROW_BYTES; }

// Whether user b's state is written: its mask value (element [0, 0] of tile b of the [B, 1, 1] mask) is nonzero;
// always without a mask. A template, so that without a mask the mask's accessor args (which then do not exist) are
// never instantiated: if constexpr discards only inside a template.
template <bool has_mask, uint32_t mask_args_offset>
inline bool takes_step(const Noc& noc, uint32_t b, uint32_t tile_bytes) {
    if constexpr (!has_mask) {
        return true;
    } else {
        constexpr auto mask_args = TensorAccessorArgs<mask_args_offset>();
        const auto mask = TensorAccessor(mask_args, get_arg_val<uint32_t>(4), tile_bytes);
        CircularBuffer mask_cb(cb_mask);
        noc.async_read(mask, mask_cb, FACE_ROW_BYTES, {.page_id = b, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        auto* m = reinterpret_cast<volatile uint32_t*>(mask_cb.get_write_ptr());
        return (m[0] & 0x7fffffff) != 0;  // fp32 bits: +0 and -0 hold
    }
}

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t Kt = get_compile_time_arg_val(2);
    constexpr uint32_t Vt = get_compile_time_arg_val(3);
    constexpr bool has_mask = get_compile_time_arg_val(4) == 1;

    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_unit = get_arg_val<uint32_t>(2);
    const uint32_t num_units = get_arg_val<uint32_t>(3);

    constexpr uint32_t tile_bytes = get_tile_size(cb_h_out);

    constexpr auto o_args = TensorAccessorArgs<5>();
    constexpr auto h_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto o = TensorAccessor(o_args, o_addr, tile_bytes);
    const auto h = TensorAccessor(h_args, h_addr, tile_bytes);

    Noc noc;
    CircularBuffer o_cb(cb_o), h_out_cb(cb_h_out);

    // takes_step of the current user, read when b changes.
    uint32_t mask_b = UINT32_MAX;
    bool write_state = true;

    for (uint32_t u = start_unit; u < start_unit + num_units; u++) {
        const uint32_t b = u / (H * Vt);
        const uint32_t j = (u / Vt) % H;
        const uint32_t vt = u % Vt;

        if (b != mask_b) {
            write_state = takes_step<has_mask, h_args.next_compile_time_args_offset()>(noc, b, tile_bytes);
            mask_b = b;
        }

        // Row j of the output tile; the other rows belong to the other heads' units.
        o_cb.wait_front(1);
        auto o_src = use<CircularBuffer::AddrSelector::READ_PTR>(o_cb);
        const uint32_t o_page = (b * Ht + j / 32) * Vt + vt;
        const uint32_t off = row_offset(j % 32);
        noc.async_write(o_src, o, FACE_ROW_BYTES, {.offset_bytes = 0}, {.page_id = o_page, .offset_bytes = off});
        noc.async_write(
            o_src, o, FACE_ROW_BYTES, {.offset_bytes = FACE_BYTES}, {.page_id = o_page, .offset_bytes = off + FACE_BYTES});

        h_out_cb.wait_front(Kt);
        if (write_state) {
            auto h_src = use<CircularBuffer::AddrSelector::READ_PTR>(h_out_cb);
            for (uint32_t kt = 0; kt < Kt; kt++) {
                noc.async_write(
                    h_src,
                    h,
                    tile_bytes,
                    {.offset_bytes = kt * tile_bytes},
                    {.page_id = ((b * H + j) * Kt + kt) * Vt + vt});
            }
        }
        noc.async_write_barrier();
        o_cb.pop_front(1);
        h_out_cb.pop_front(Kt);
    }
}
