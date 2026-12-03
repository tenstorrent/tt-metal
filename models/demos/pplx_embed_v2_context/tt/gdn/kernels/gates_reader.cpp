// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN fused gates, reader: once the [W_a | W_b] projection weights (Kt tiles) and the dt / -exp(A) tiles; per
// 32-token row tile r the Kt tiles of x (and the row mask tile when HAS_MASK).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto m_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto dt_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto na_args = TensorAccessorArgs<dt_args.next_compile_time_args_offset()>();
    constexpr auto rs_args = TensorAccessorArgs<na_args.next_compile_time_args_offset()>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t m_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t dt_addr = get_arg_val<uint32_t>(3);
    const uint32_t na_addr = get_arg_val<uint32_t>(4);
    const uint32_t r_start = get_arg_val<uint32_t>(5);
    const uint32_t r_count = get_arg_val<uint32_t>(6);
    const uint32_t rs_addr = get_arg_val<uint32_t>(7);
    const uint32_t w_rot = get_arg_val<uint32_t>(8);   // first weight page of this core (< Kt)
    const uint32_t c_page = get_arg_val<uint32_t>(9);  // this core's replica of dt / na / rs
    constexpr uint32_t cb_x = 0, cb_m = 1, cb_w = 2, cb_dt = 4, cb_na = 5;
    const auto x_acc = TensorAccessor(x_args, x_addr);
    const auto m_acc = TensorAccessor(m_args, m_addr);
    const auto w_acc = TensorAccessor(w_args, w_addr);
    const auto dt_acc = TensorAccessor(dt_args, dt_addr);
    const auto na_acc = TensorAccessor(na_args, na_addr);
    const auto rs_acc = TensorAccessor(rs_args, rs_addr);
    Noc noc;
    DataflowBuffer x(cb_x), m(cb_m), w(cb_w), dt(cb_dt), na(cb_na), rs(7);
    const uint32_t xb = x.get_entry_size(), wb = w.get_entry_size();

    w.reserve_back(Kt);
    for (uint32_t kk = 0; kk < Kt; kk++) {
        const uint32_t k = (kk + w_rot) % Kt;  // same CB slot per page, only the request order rotates
        noc.async_read(w_acc, w, wb, {.page_id = k}, {.offset_bytes = k * wb});
    }
    dt.reserve_back(1);
    na.reserve_back(1);
    noc.async_read(dt_acc, dt, dt.get_entry_size(), {.page_id = c_page}, {.offset_bytes = 0});
    noc.async_read(na_acc, na, na.get_entry_size(), {.page_id = c_page}, {.offset_bytes = 0});
    rs.reserve_back(1);
    noc.async_read(rs_acc, rs, rs.get_entry_size(), {.page_id = c_page}, {.offset_bytes = 0});
    noc.async_read_barrier();
    rs.push_back(1);
    w.push_back(Kt);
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
