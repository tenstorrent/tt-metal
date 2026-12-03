// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// pone APC (tt/p_apc.py, DSV41_PONE_APC=1): SAVE / RESTORE the window halo of one chunk end (positions [s - 128, s) of
// every layer of a part) between per-layer halo tensors and the APC halo record store. A generic page copy: the same
// bytes, page for page (ROW_MAJOR rows of 512 bf16 = 1024 B, 128 pages a lane and layer, or TILE pages), so it is
// exact for any page format as long as save and restore use tensors of the same layout. Tensor driven (slot table).
//
//   tab    uint32 ROW_MAJOR [LANES, 32]          per device: row u, element 0 = record slot of lane u, SKIP = none
//   store  [K * NL, 1, 128, 512]                 the records (written IN PLACE on save): page of (slot k, layer l,
//                                                 page p) = (k * NL + l) * PPU + p
//   halos  NL tensors [LANES, 1, 128, 512]       page of (lane u, page p) = u * PPU + p (restored IN PLACE)
//
// DIR 0 = save (store <- halos), 1 = restore (halos <- store). Core c copies pages [c * PPC, (c + 1) * PPC) of every
// (lane, layer); runtime arg c.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t NL = get_compile_time_arg_val(0);
    constexpr uint32_t LANES = get_compile_time_arg_val(1);
    constexpr uint32_t PPU = get_compile_time_arg_val(2);
    constexpr uint32_t PPC = get_compile_time_arg_val(3);
    constexpr uint32_t DIR = get_compile_time_arg_val(4);
    constexpr uint32_t PAGE_B = get_compile_time_arg_val(5);
    constexpr uint32_t cb_id = get_compile_time_arg_val(6);
    constexpr uint32_t K = get_compile_time_arg_val(7);
    constexpr auto tab_args = TensorAccessorArgs<8>();
    constexpr auto store_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr auto halo_args = TensorAccessorArgs<store_args.next_compile_time_args_offset()>();

    constexpr uint32_t TAB_B = 128;
    constexpr uint32_t SKIP = 0xFFFFFFFFu;

    const uint32_t a_tab = get_common_arg_val<uint32_t>(0), a_store = get_common_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(0);

    Noc noc;
    const auto tab_acc = TensorAccessor(tab_args, a_tab, TAB_B);
    const auto store_acc = TensorAccessor(store_args, a_store, PAGE_B);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    constexpr uint32_t B_T = TAB_B;

    for (uint32_t u = 0; u < LANES; ++u) {
        noc.async_read(tab_acc, cb, TAB_B, {.page_id = u, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();
        const uint32_t slot = tab[0];
        if (slot == SKIP || slot >= K) {
            continue;
        }
        for (uint32_t l = 0; l < NL; ++l) {
            const auto halo_acc = TensorAccessor(halo_args, get_common_arg_val<uint32_t>(2 + l), PAGE_B);
            const uint32_t sp0 = (slot * NL + l) * PPU + c * PPC;
            const uint32_t hp0 = u * PPU + c * PPC;
            for (uint32_t p = 0; p < PPC; ++p) {
                if constexpr (DIR == 0) {
                    noc.async_read(
                        halo_acc,
                        cb,
                        PAGE_B,
                        {.page_id = hp0 + p, .offset_bytes = 0},
                        {.offset_bytes = B_T + p * PAGE_B});
                } else {
                    noc.async_read(
                        store_acc,
                        cb,
                        PAGE_B,
                        {.page_id = sp0 + p, .offset_bytes = 0},
                        {.offset_bytes = B_T + p * PAGE_B});
                }
            }
            noc.async_read_barrier();
            for (uint32_t p = 0; p < PPC; ++p) {
                if constexpr (DIR == 0) {
                    noc.async_write(
                        cb,
                        store_acc,
                        PAGE_B,
                        {.offset_bytes = B_T + p * PAGE_B},
                        {.page_id = sp0 + p, .offset_bytes = 0});
                } else {
                    noc.async_write(
                        cb,
                        halo_acc,
                        PAGE_B,
                        {.offset_bytes = B_T + p * PAGE_B},
                        {.page_id = hp0 + p, .offset_bytes = 0});
                }
            }
            noc.async_write_barrier();
        }
    }
}
