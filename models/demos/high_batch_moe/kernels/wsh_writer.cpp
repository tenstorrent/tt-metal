// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// ws_expert shared expert, cluster core BRISC (NOC0: DRAM reads only). Preloads this core's resident weights: its
// NPAIR gate/up pairs (KT x GW tiles of the interleaved gate/up matrix, CB 1) and its DC down columns (KTD x DC tiles
// from column C0, CB 3).
// Arguments: kernel_args.WSH_WRITER_CT / WSH_WRITER_RT. RT: RT_W w addr, RT_WD wd addr, RT_J J, RT_C0 C0.
// CT: CT_KT KT, CT_GW GW, CT_WCOLS WCOLS (gate/up matrix tile columns), CT_KTD KTD, CT_DC DC, CT_HT HT, CT_ACCESSORS:
// TensorAccessorArgs(w), (wd).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(CT_KT);
    constexpr uint32_t GW = get_compile_time_arg_val(CT_GW);
    constexpr uint32_t WCOLS = get_compile_time_arg_val(CT_WCOLS);
    constexpr uint32_t KTD = get_compile_time_arg_val(CT_KTD);
    constexpr uint32_t DC = get_compile_time_arg_val(CT_DC);
    constexpr uint32_t HT = get_compile_time_arg_val(CT_HT);
    constexpr auto wargs = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto dargs = TensorAccessorArgs<wargs.next_compile_time_args_offset()>();
    constexpr uint32_t w_cb = tt::CBIndex::c_1, wd_cb = tt::CBIndex::c_3;
    const uint32_t J = get_arg_val<uint32_t>(RT_J), C0 = get_arg_val<uint32_t>(RT_C0);
    const uint32_t wb = get_tile_size(w_cb), db = get_tile_size(wd_cb);
    const auto ws = TensorAccessor(wargs, get_arg_val<uint32_t>(RT_W), wb);
    const auto ds = TensorAccessor(dargs, get_arg_val<uint32_t>(RT_WD), db);
    cb_reserve_back(w_cb, KT * GW);
    uint32_t l1 = get_write_ptr(w_cb);
    for (uint32_t k = 0; k < KT; ++k) {
        for (uint32_t t = 0; t < GW; ++t, l1 += wb) {
            noc_async_read_page(k * WCOLS + J * GW + t, ws, l1);
        }
    }
    cb_reserve_back(wd_cb, KTD * DC);
    l1 = get_write_ptr(wd_cb);
    for (uint32_t k = 0; k < KTD; ++k) {
        for (uint32_t t = 0; t < DC; ++t, l1 += db) {
            noc_async_read_page(k * HT + C0 + t, ds, l1);
        }
    }
    noc_async_read_barrier();
    cb_push_back(w_cb, KT * GW);
    cb_push_back(wd_cb, KTD * DC);
}
