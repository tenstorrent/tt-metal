// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared expert, cluster core weight preload (BRISC, NOC0: DRAM reads only). Host side: fold.shared_parts(). Cluster
// core J's weights stay resident in L1 for the whole launch:
// - its NPAIR gate/up pairs: KT x GW tiles of the interleaved gate/up matrix (tile columns J GW .. J GW + GW - 1),
//   k-major, into CB 1;
// - its DC down columns: KTD x DC tiles of W2 from tile column C0, k-major, into CB 3.
// Both CBs are pushed once every read has landed.
// CT: 0 KT (x row tiles), 1 GW (= 2 NPAIR, gate/up tile columns a core), 2 WCOLS (the gate/up matrix's tile columns),
//     3 KTD (h row tiles), 4 DC (down columns a core), 5 HT (W2's tile columns), then TensorAccessorArgs(gate/up),
//     TensorAccessorArgs(W2).
// RT: 0 gate/up matrix address, 1 W2 address, 2 J (the core's index in its cluster), 3 C0 (its first down column).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t GW = get_compile_time_arg_val(1);
    constexpr uint32_t WCOLS = get_compile_time_arg_val(2);
    constexpr uint32_t KTD = get_compile_time_arg_val(3);
    constexpr uint32_t DC = get_compile_time_arg_val(4);
    constexpr uint32_t HT = get_compile_time_arg_val(5);
    constexpr auto gu_args = TensorAccessorArgs<6>();
    constexpr auto down_args = TensorAccessorArgs<gu_args.next_compile_time_args_offset()>();
    constexpr uint32_t gu_cb = tt::CBIndex::c_1, down_cb = tt::CBIndex::c_3;
    const uint32_t J = get_arg_val<uint32_t>(2), C0 = get_arg_val<uint32_t>(3);
    const uint32_t gu_tile_bytes = get_tile_size(gu_cb), down_tile_bytes = get_tile_size(down_cb);
    const auto gu_weights = TensorAccessor(gu_args, get_arg_val<uint32_t>(0), gu_tile_bytes);
    const auto down_weights = TensorAccessor(down_args, get_arg_val<uint32_t>(1), down_tile_bytes);
    cb_reserve_back(gu_cb, KT * GW);
    uint32_t dst = get_write_ptr(gu_cb);
    for (uint32_t k = 0; k < KT; ++k) {
        for (uint32_t t = 0; t < GW; ++t, dst += gu_tile_bytes) {
            noc_async_read_page(k * WCOLS + J * GW + t, gu_weights, dst);
        }
    }
    cb_reserve_back(down_cb, KTD * DC);
    dst = get_write_ptr(down_cb);
    for (uint32_t k = 0; k < KTD; ++k) {
        for (uint32_t t = 0; t < DC; ++t, dst += down_tile_bytes) {
            noc_async_read_page(k * HT + C0 + t, down_weights, dst);
        }
    }
    noc_async_read_barrier();
    cb_push_back(gu_cb, KT * GW);
    cb_push_back(down_cb, KTD * DC);
}
