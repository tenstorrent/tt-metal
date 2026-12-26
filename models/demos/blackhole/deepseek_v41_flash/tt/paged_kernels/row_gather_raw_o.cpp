// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tier split read (tt/tier_io.py read_set_async): row_gather_raw.cpp with a runtime OFFSET into the ids tensor (common
// arg 6, a multiple of 16): ONE ids upload serves the latent, key and halo gathers
//   out[c0 + i] = pool[ids[ids_off + c0 + i] + base]. Everything else as row_gather_raw.cpp below.
//
// pone ST-2 (tt/p_views.py KVView): DMA-only row gather out of the paged KV pool, bytes as they are:
//   out[c0 + i] = pool[ids[c0 + i] + base]  for i in [0, N), ROW_B bytes a row (fp8 pool: 512 B), no conversion on the
//   RISC
// (D2: P's sparse_sdpa reads the fp8 rows as they are). From audit-p's G4 kernel (wt/pone_auditp pf_two_node/kernels/
// row_gather_raw.cpp: 0.0094 us a row on 64 cores [M audit-p]) + a runtime start c0 (one program serves every piece of
// a view longer than one call's id list in L1; c0 % 16 == 0: the ids read starts 64-byte aligned) and a runtime base
// row. ids uint32 [1, NT] (0xFFFFFFFF = leave out[c0 + i]); rows i with i % NCORES == core go to core ``core`` (runtime
// arg 0), G rows in flight, read straight into the staging and written back. N (the call's rows, <= NMAX) is a runtime
// value (F-S10: one program per id-list size and core count, not one per view length: nothing is built after rel7's
// trace capture).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t NMAX = get_compile_time_arg_val(0);  // the most rows a call takes (the L1 staging of its ids)
    constexpr uint32_t NCORES = get_compile_time_arg_val(1);
    constexpr uint32_t cb_id = get_compile_time_arg_val(2);
    constexpr uint32_t ROW_B = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t NT = get_compile_time_arg_val(5);  // the ids tensor's length (its one page: NT * 4 bytes)
    constexpr auto ids_args = TensorAccessorArgs<6>();
    constexpr auto pool_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pool_args.next_compile_time_args_offset()>();
    constexpr uint32_t IDS_B = ((NMAX * 4 + 63) / 64) * 64;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t a_ids = get_common_arg_val<uint32_t>(0), a_pool = get_common_arg_val<uint32_t>(1),
                   a_out = get_common_arg_val<uint32_t>(2), base_row = get_common_arg_val<uint32_t>(3),
                   c0 = get_common_arg_val<uint32_t>(4), N = get_common_arg_val<uint32_t>(5),
                   ids_off = get_common_arg_val<uint32_t>(6);
    if (core >= N || N > NMAX) {
        return;
    }
    Noc noc;
    const auto ids_acc = TensorAccessor(ids_args, a_ids, NT * 4);
    const auto pool_acc = TensorAccessor(pool_args, a_pool, ROW_B);
    const auto out_acc = TensorAccessor(out_args, a_out, ROW_B);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    noc.async_read(ids_acc, cb, N * 4, {.page_id = 0, .offset_bytes = (ids_off + c0) * 4}, {.offset_bytes = 0});
    noc.async_read_barrier();
    for (uint32_t i0 = core; i0 < N; i0 += NCORES * G) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                noc.async_read(
                    pool_acc,
                    cb,
                    ROW_B,
                    {.page_id = ids[i] + base_row, .offset_bytes = 0},
                    {.offset_bytes = IDS_B + g * ROW_B});
            }
        }
        noc.async_read_barrier();
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                noc.async_write(
                    cb, out_acc, ROW_B, {.offset_bytes = IDS_B + g * ROW_B}, {.page_id = c0 + i, .offset_bytes = 0});
            }
        }
        noc.async_write_barrier();
    }
}
