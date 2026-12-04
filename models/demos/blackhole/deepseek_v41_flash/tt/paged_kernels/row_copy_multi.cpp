// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// pone ST-3 batched (tt/p_views.py, PONE_STORE_LOAD_BATCH=1): DMA-only row copy into K destination tensors of ONE
// geometry (P's window rings of several layers), every layer's carry in one dispatch:
//   dst_k[dids[i] + base] = src[sids[i]]   for i in [0, N), k = i / W, N = K x W
// bytes as they are (bf16 rows of 1024 B: the store's decoded ring rows, or the switch halos' rows).
//   ids   uint32 ROW_MAJOR [1, H + 2N] (one page): words [0, H) a header (0; keeps the ids 64-byte aligned), words
//         [H, H + N) the source row of every row i, words [H + N, H + 2N) its destination row in dst_k
//         (0xFFFFFFFF = skip: rows of p < 0, blocks k past the call's layers)
//   src   ROW_MAJOR rows of ROW_B bytes; dst_k ROW_MAJOR rows of ROW_B bytes, all with dst_0's accessor (one geometry)
//   common runtime args: [ids, src, base, dst_0 .. dst_{K-1}] (addresses: an unused k repeats dst_0's, its rows SKIP)
// Rows i with i % NCORES == core go to core ``core`` (runtime arg 0), G rows in flight. Everything that changes per
// call (the rows) is device data; the destinations' addresses are runtime args (eager: a bind, outside the traces).
// SBASE_DEV (compile-time, after the accessors; pone rebuild lever 3, PONE_STORE_REBUILD_KEYS_LOCALSEL=1): every source
// row offset by a PER-DEVICE base read from a device table (src[sids[i] + sbase]): a captured key piece copies block
// (user's mesh row, own row) of the SP-gathered tiles with ONE replicated ids table a piece and the base set once a
// bind:
//   common runtime args: [ids, src, base, dst_0 .. dst_{K-1}, sbase]
//   sbase  uint32 ROW_MAJOR [1, 16] (one page of 64 B): word 0 = this device's source row offset

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t NCORES = get_compile_time_arg_val(1);
    constexpr uint32_t cb_id = get_compile_time_arg_val(2);
    constexpr uint32_t ROW_B = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t H = get_compile_time_arg_val(5);  // header words (16)
    constexpr uint32_t W = get_compile_time_arg_val(6);  // rows a destination
    constexpr uint32_t K = get_compile_time_arg_val(7);  // destinations
    static_assert(N == K * W, "N = K x W");
    constexpr auto ids_args = TensorAccessorArgs<8>();
    constexpr auto src_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr uint32_t SBASE_DEV = get_compile_time_arg_val(dst_args.next_compile_time_args_offset());
    constexpr auto sb_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset() + 1>();
    constexpr uint32_t IDS_B = (((H + 2 * N) * 4 + 63) / 64) * 64;
    constexpr uint32_t SB_B = SBASE_DEV ? 64 : 0;  // (the sbase page in the CB after the ids)
    constexpr uint32_t OFF = IDS_B + SB_B;         // (the rows in flight)

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t a_ids = get_common_arg_val<uint32_t>(0), a_src = get_common_arg_val<uint32_t>(1),
                   base = get_common_arg_val<uint32_t>(2);
    if (core >= N) {
        return;
    }
    Noc noc;
    const auto ids_acc = TensorAccessor(ids_args, a_ids, (H + 2 * N) * 4);
    const auto src_acc = TensorAccessor(src_args, a_src, ROW_B);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    noc.async_read(ids_acc, cb, (H + 2 * N) * 4, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    uint32_t sbase = 0;
    if constexpr (SBASE_DEV) {
        const auto sb_acc = TensorAccessor(sb_args, get_common_arg_val<uint32_t>(3 + K), 64);
        noc.async_read(sb_acc, cb, 64, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = IDS_B});
    }
    noc.async_read_barrier();
    if constexpr (SBASE_DEV) {
        sbase = words[IDS_B / 4];
    }
    volatile tt_l1_ptr uint32_t* sids = words + H;
    volatile tt_l1_ptr uint32_t* dids = words + H + N;
    for (uint32_t i0 = core; i0 < N; i0 += NCORES * G) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && dids[i] != 0xFFFFFFFFu) {
                noc.async_read(
                    src_acc,
                    cb,
                    ROW_B,
                    {.page_id = sids[i] + sbase, .offset_bytes = 0},
                    {.offset_bytes = OFF + g * ROW_B});
            }
        }
        noc.async_read_barrier();
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && dids[i] != 0xFFFFFFFFu) {
                const auto dst_acc = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(3 + i / W), ROW_B);
                noc.async_write(
                    cb,
                    dst_acc,
                    ROW_B,
                    {.offset_bytes = OFF + g * ROW_B},
                    {.page_id = dids[i] + base, .offset_bytes = 0});
            }
        }
        noc.async_write_barrier();
    }
}
