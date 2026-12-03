// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// pone store fix 2 (tt/p_store.py, PONE_STORE_LAT_ONCE=1): DMA-only row copy whose SOURCE offset is device data
// (trace-safe):
//   dst[ids[H + i] + base] = src[src0 + i]   for i in [0, N),   src0 = ids[0]
// bytes as they are (the replicated fp8 view's rows, already converted once by the LUT scatter, into the paged pool).
//   ids   uint32 ROW_MAJOR [1, H + N] (one page): words [0, H) a header (word 0 = the source start row src0, the rest
//   0; H = 16
//         keeps the ids 64-byte aligned), words [H, H + N) the destination row of every source row (0xFFFFFFFF = skip:
//         other mesh rows, entries past the chunk's complete groups)
//   src   ROW_MAJOR rows of ROW_B bytes (the view), dst ROW_MAJOR rows of ROW_B bytes (the pool)
//   base  runtime arg: a constant per call site (SRC_OFF[layer]: frozen in a trace, correctly)
// SS (compile-time, pone put_carries): the source stride. 1: the above. 0: every row copies the ONE source row src0
// (read once, on the first row this core writes: a zero row of the pool's format filling a list of ring slots).
// Rows i with i % NCORES == core go to core ``core`` (runtime arg 0), G rows in flight. Everything that changes per
// chunk (src0, the ids) is read from the id table, which the host rewrites in place before the chunk (or a captured
// chunk's replay).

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
    constexpr uint32_t SS =
        get_compile_time_arg_val(6);  // source stride: 1 (rows src0 + i) or 0 (row src0 for every i)
    constexpr auto ids_args = TensorAccessorArgs<7>();
    constexpr auto src_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr uint32_t IDS_B = (((H + N) * 4 + 63) / 64) * 64;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t a_ids = get_common_arg_val<uint32_t>(0), a_src = get_common_arg_val<uint32_t>(1),
                   a_dst = get_common_arg_val<uint32_t>(2), base = get_common_arg_val<uint32_t>(3);
    if (core >= N) {
        return;
    }
    Noc noc;
    const auto ids_acc = TensorAccessor(ids_args, a_ids, (H + N) * 4);
    const auto src_acc = TensorAccessor(src_args, a_src, ROW_B);
    const auto dst_acc = TensorAccessor(dst_args, a_dst, ROW_B);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    noc.async_read(ids_acc, cb, (H + N) * 4, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    const uint32_t src0 = words[0];
    volatile tt_l1_ptr uint32_t* ids = words + H;
    if constexpr (SS == 0) {
        bool have = false;
        uint32_t inflight = 0;
        for (uint32_t i = core; i < N; i += NCORES) {
            if (ids[i] == 0xFFFFFFFFu) {
                continue;
            }
            if (!have) {  // (a mesh row whose ids are all SKIP reads nothing: its header may be SKIP too)
                noc.async_read(src_acc, cb, ROW_B, {.page_id = src0, .offset_bytes = 0}, {.offset_bytes = IDS_B});
                noc.async_read_barrier();
                have = true;
            }
            noc.async_write(cb, dst_acc, ROW_B, {.offset_bytes = IDS_B}, {.page_id = ids[i] + base, .offset_bytes = 0});
            if (++inflight == G) {
                noc.async_write_barrier();
                inflight = 0;
            }
        }
        noc.async_write_barrier();
        return;
    }
    for (uint32_t i0 = core; i0 < N; i0 += NCORES * G) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                noc.async_read(
                    src_acc, cb, ROW_B, {.page_id = src0 + i, .offset_bytes = 0}, {.offset_bytes = IDS_B + g * ROW_B});
            }
        }
        noc.async_read_barrier();
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                noc.async_write(
                    cb,
                    dst_acc,
                    ROW_B,
                    {.offset_bytes = IDS_B + g * ROW_B},
                    {.page_id = ids[i] + base, .offset_bytes = 0});
            }
        }
        noc.async_write_barrier();
    }
}
