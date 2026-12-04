// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gates, writer: per row tile r the beta and g tiles ([B, S, HV] fp32, page r) and, when HAS_MASK,
// the Kt masked x tiles ([1, 1, N, hidden] bf16). INPLACE: the masked tiles go back into x itself and only for row
// tiles whose mask has a zero (the writer reads the mask tile and checks its column 0), so a padded batch rewrites
// ~1 row tile per sequence instead of all of x.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(1);
    constexpr uint32_t INPLACE = get_compile_time_arg_val(2);
    constexpr auto be_args = TensorAccessorArgs<3>();
    constexpr auto g_args = TensorAccessorArgs<be_args.next_compile_time_args_offset()>();
    constexpr auto xm_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<xm_args.next_compile_time_args_offset()>();
    // AB: the beta tile holds b in columns 16..31 (faces 1, 3): written face-swapped (0<->1, 2<->3) so beta's columns
    // 0..15 get it (fp32 tile: 4 faces of 1 KB)
    constexpr uint32_t AB = get_compile_time_arg_val(m_args.next_compile_time_args_offset());
    const uint32_t be_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t xm_addr = get_arg_val<uint32_t>(2);
    const uint32_t r_start = get_arg_val<uint32_t>(3);
    const uint32_t r_count = get_arg_val<uint32_t>(4);
    const uint32_t m_addr = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_be = 16, cb_g = 17, cb_xm = 18, cb_ms = 19;
    const auto be_acc = TensorAccessor(be_args, be_addr);
    const auto g_acc = TensorAccessor(g_args, g_addr);
    const auto xm_acc = TensorAccessor(xm_args, xm_addr);
    const auto m_acc = TensorAccessor(m_args, m_addr);
    Noc noc;
    DataflowBuffer be(cb_be), g(cb_g), xm(cb_xm), ms(cb_ms);
#if defined(GATES_DECAY)
    // [decay, decay_exp, decayfac, dl] per row tile -> dec [N, 4 tile columns] fp32, page r * 4 + j
    constexpr auto dec_args = TensorAccessorArgs<m_args.next_compile_time_args_offset() + 1>();
    const auto dec_acc = TensorAccessor(dec_args, get_arg_val<uint32_t>(6));
    DataflowBuffer dec(21);
#endif
    if constexpr (INPLACE) {
        ms.reserve_back(1);  // private scratch for the mask tile (never pushed)
    }
    for (uint32_t i = 0; i < r_count; i++) {
        const uint32_t r = r_start + i;
        be.wait_front(1);
        if constexpr (AB) {
            const uint32_t src = be.get_read_ptr();
            constexpr uint32_t FB = 1024;
            for (uint32_t f = 0; f < 4; f++) {
                noc_async_write(src + (f ^ 1) * FB, be_acc.get_noc_addr(r, f * FB), FB);
            }
        } else {
            noc.async_write(be, be_acc, be.get_entry_size(), {.offset_bytes = 0}, {.page_id = r});
        }
        g.wait_front(1);
        noc.async_write(g, g_acc, g.get_entry_size(), {.offset_bytes = 0}, {.page_id = r});
#if defined(GATES_DECAY)
        dec.wait_front(4);
        for (uint32_t j = 0; j < 4; j++) {
            noc.async_write(dec, dec_acc, dec.get_entry_size(), {.offset_bytes = j * dec.get_entry_size()}, {.page_id = r * 4 + j});
        }
#endif
        if constexpr (HAS_MASK) {
            bool write = true;
            if constexpr (INPLACE) {
                noc.async_read(m_acc, ms, ms.get_entry_size(), {.page_id = r}, {.offset_bytes = 0});
                noc.async_read_barrier();
                // bf16 tile: column 0 of rows 0..15 is face 0 element row*16, of rows 16..31 face 2 (512 + ...)
                volatile tt_l1_ptr uint16_t* mp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ms.get_write_ptr());
                write = false;
                for (uint32_t row = 0; row < 32; row++) {
                    const uint32_t off = row < 16 ? row * 16 : 512 + (row - 16) * 16;
                    if ((mp[off] & 0x7fff) == 0) {
                        write = true;
                    }
                }
            }
            const uint32_t tb = xm.get_entry_size();
            xm.wait_front(Kt);
            if (write) {
                for (uint32_t k = 0; k < Kt; k++) {
                    noc.async_write(xm, xm_acc, tb, {.offset_bytes = k * tb}, {.page_id = r * Kt + k});
                }
            }
        }
        noc.async_write_barrier();
        be.pop_front(1);
        g.pop_front(1);
#if defined(GATES_DECAY)
        dec.pop_front(4);
#endif
        if constexpr (HAS_MASK) {
            xm.pop_front(Kt);
        }
    }
}
