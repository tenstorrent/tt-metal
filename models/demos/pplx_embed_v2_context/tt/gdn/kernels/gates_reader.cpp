// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gates, reader: once the b / a projection weights (Kt tiles each) and the dt / -exp(A) tiles; per
// 32-token row tile r the Kt tiles of x (and the row mask tile when HAS_MASK).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#if defined(GATES_MCAST)
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto m_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wb_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto wa_args = TensorAccessorArgs<wb_args.next_compile_time_args_offset()>();
    constexpr auto dt_args = TensorAccessorArgs<wa_args.next_compile_time_args_offset()>();
    constexpr auto na_args = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto rs_args = TensorAccessorArgs<na_args.next_compile_time_args_offset()>();
    constexpr uint32_t AB = get_compile_time_arg_val(rs_args.next_compile_time_args_offset());  // one [W_a|W_b] tile column
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t m_addr = get_arg_val<uint32_t>(1);
    const uint32_t wb_addr = get_arg_val<uint32_t>(2);
    const uint32_t wa_addr = get_arg_val<uint32_t>(3);
    const uint32_t dt_addr = get_arg_val<uint32_t>(4);
    const uint32_t na_addr = get_arg_val<uint32_t>(5);
    const uint32_t r_start = get_arg_val<uint32_t>(6);
    const uint32_t r_count = get_arg_val<uint32_t>(7);
    const uint32_t rs_addr = get_arg_val<uint32_t>(8);
    const uint32_t w_rot = get_arg_val<uint32_t>(9);   // GATES_STAGGER: first weight page of this core (< Kt)
    const uint32_t c_page = get_arg_val<uint32_t>(10);  // GATES_STAGGER: this core's replica of dt / na / rs
    constexpr uint32_t cb_x = 0, cb_m = 1, cb_wb = 2, cb_wa = 3, cb_dt = 4, cb_na = 5;
    const auto x_acc = TensorAccessor(x_args, x_addr);
    const auto m_acc = TensorAccessor(m_args, m_addr);
    const auto wb_acc = TensorAccessor(wb_args, wb_addr);
    const auto wa_acc = TensorAccessor(wa_args, wa_addr);
    const auto dt_acc = TensorAccessor(dt_args, dt_addr);
    const auto na_acc = TensorAccessor(na_args, na_addr);
    const auto rs_acc = TensorAccessor(rs_args, rs_addr);
    Noc noc;
    DataflowBuffer x(cb_x), m(cb_m), wb(cb_wb), wa(cb_wa), dt(cb_dt), na(cb_na), rs(7);
    const uint32_t xb = x.get_entry_size(), wbb = wb.get_entry_size(), wab = wa.get_entry_size();

#if defined(GATES_MCAST)
    // (PPLX_GATES_MCAST): the 64 KB [W_a|W_b] column is read from DRAM ONCE, by the sender core (logical 0,0),
    // and multicast into the same CB slot of every other core of the op (up to 3 rectangles: the rest of grid row 0,
    // the full rows below it, the partial last row); then semaphore 0 := 1 on them. Before: every core read it.
    static_assert(AB, "GATES_MCAST needs the AB weight layout");
    {
        constexpr uint32_t MC = 11
#if defined(GATES_DECAY)
                                + 1
#endif
            ;
        const uint32_t is_sender = get_arg_val<uint32_t>(MC);
        Semaphore<> wsem(0);
        wb.reserve_back(Kt);
        if (is_sender) {
            for (uint32_t k = 0; k < Kt; k++) {
                noc.async_read(wb_acc, wb, wbb, {.page_id = k}, {.offset_bytes = k * wbb});
            }
            noc.async_read_barrier();
            const uint32_t base = CircularBuffer(cb_wb).get_write_ptr();
            const uint32_t nrect = get_arg_val<uint32_t>(MC + 1);
            MulticastEndpoint mdst;
            for (uint32_t r = 0; r < nrect; r++) {
                const uint32_t a = MC + 2 + 5 * r;
                uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
                uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
                if constexpr (NOC_INDEX == 1) {  // NOC_1 multicasts from bottom-right to top-left
                    uint32_t t = x0; x0 = x1; x1 = t;
                    t = y0; y0 = y1; y1 = t;
                }
                noc.async_write_multicast(
                    CoreLocalMem<uint32_t>(base),
                    mdst,
                    Kt * wbb,
                    get_arg_val<uint32_t>(a + 4),
                    {},
                    {.noc_x_start = x0, .noc_y_start = y0, .noc_x_end = x1, .noc_y_end = y1, .addr = base},
                    /*linked=*/false);
            }
            noc.async_write_barrier();  // the weights have landed (acked) before any flag is raised
            wsem.set(1);
            for (uint32_t r = 0; r < nrect; r++) {
                const uint32_t a = MC + 2 + 5 * r;
                uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
                uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
                if constexpr (NOC_INDEX == 1) {
                    uint32_t t = x0; x0 = x1; x1 = t;
                    t = y0; y0 = y1; y1 = t;
                }
                wsem.set_multicast(noc, x0, y0, x1, y1, get_arg_val<uint32_t>(a + 4));
            }
            noc.async_write_barrier();
        } else {
            wsem.wait(1);
        }
    }
#else
    wb.reserve_back(Kt);
    if constexpr (!AB) {
        wa.reserve_back(Kt);
    }
    for (uint32_t kk = 0; kk < Kt; kk++) {
        const uint32_t k = (kk + w_rot) % Kt;  // same CB slot per page, only the request order rotates
        noc.async_read(wb_acc, wb, wbb, {.page_id = k}, {.offset_bytes = k * wbb});
        if constexpr (!AB) {
            noc.async_read(wa_acc, wa, wab, {.page_id = k}, {.offset_bytes = k * wab});
        }
    }
#endif
    dt.reserve_back(1);
    na.reserve_back(1);
    noc.async_read(dt_acc, dt, dt.get_entry_size(), {.page_id = c_page}, {.offset_bytes = 0});
    noc.async_read(na_acc, na, na.get_entry_size(), {.page_id = c_page}, {.offset_bytes = 0});
    rs.reserve_back(1);
    noc.async_read(rs_acc, rs, rs.get_entry_size(), {.page_id = c_page}, {.offset_bytes = 0});
#if defined(GATES_DECAY)
    // the decay constants (tril with diagonal, ones; fp32), this core's replica pair
    constexpr auto tro_args = TensorAccessorArgs<rs_args.next_compile_time_args_offset() + 1>();
    const auto tro_acc = TensorAccessor(tro_args, get_arg_val<uint32_t>(11));
    DataflowBuffer tro(8);
    tro.reserve_back(2);
    noc.async_read(tro_acc, tro, tro.get_entry_size(), {.page_id = 2 * c_page}, {.offset_bytes = 0});
    noc.async_read(tro_acc, tro, tro.get_entry_size(), {.page_id = 2 * c_page + 1}, {.offset_bytes = tro.get_entry_size()});
#endif
    noc.async_read_barrier();
    rs.push_back(1);
#if defined(GATES_DECAY)
    tro.push_back(2);
#endif
    wb.push_back(Kt);
    if constexpr (!AB) {
        wa.push_back(Kt);
    }
    dt.push_back(1);
    na.push_back(1);

    for (uint32_t i = 0; i < r_count; i++) {
        const uint32_t r = r_start + i;
        x.reserve_back(Kt);
        for (uint32_t k = 0; k < Kt; k++) {
            noc.async_read(x_acc, x, xb, {.page_id = r * Kt + k}, {.offset_bytes = k * xb});
        }
        if constexpr (HAS_MASK) {
            m.reserve_back(1);
            noc.async_read(m_acc, m, m.get_entry_size(), {.page_id = r}, {.offset_bytes = 0});
        }
        noc.async_read_barrier();
        x.push_back(Kt);
        if constexpr (HAS_MASK) {
            m.push_back(1);
        }
    }
}
