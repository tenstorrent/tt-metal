// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// pone store (tt/p_store.py, PONE_STORE_LAT_KERNEL=lut): row_scatter.cpp with the bf16 -> fp8 e4m3 conversion done by a
// 65,536-entry table instead of the branchy bf16_to_e4m3:  pool[ids[i] + base] = lut[src[i]]  for i in [0, N).
//   src   bf16 [N, 512] ROW_MAJOR (page = 1 row = 1024 B)
//   ids   uint32 ROW_MAJOR [1, N] (one page): pool row of every source row (base added); 0xFFFFFFFF = skip this row
//   lut   uint8 ROW_MAJOR [1, 32768] (one page): lut[m] = rel7's bf16_to_e4m3(m) for every bf16 MAGNITUDE pattern m < 0x8000
//         (built on the host from pf_two_node/zc_emit.bf16_to_e4m3_np, equal to row_scatter.cpp's conversion on all patterns);
//         rel7's conversion is sign | f(magnitude) for every pattern (NaN: sign | 0x7F), so e4m3(b) = lut[b & 0x7FFF] |
//         ((b >> 8) & 0x80): the same bytes as row_scatter.cpp by construction (G0 checks all 65,536)
//   pool  fp8_e4m3 [1, 1, R, 512] ROW_MAJOR
// Rows i with i % NCORES == core are handled by core ``core`` (runtime arg 0), 8 rows in flight. The table is read into
// L1 once per call (32 KiB a core). L1: [ids | 8 x 1024 B rows | 32 KiB lut].

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

// 512 bf16 (uint16 pairs in 256 words) -> 512 e4m3 bytes (128 words), in place at ``w`` (word i is written after words
// 2i and 2i + 1 were read: in place is safe)
static inline uint32_t e4m3(uint32_t h, volatile tt_l1_ptr uint8_t* lut) {  // h: one bf16 pattern (16 bits)
    return (uint32_t)lut[h & 0x7FFF] | ((h >> 8) & 0x80);
}

static inline void row_to_fp8_lut(volatile tt_l1_ptr uint32_t* w, volatile tt_l1_ptr uint8_t* lut) {
    for (uint32_t i = 0; i < 128; ++i) {
        const uint32_t a = w[2 * i], b = w[2 * i + 1];
        w[i] = e4m3(a & 0xFFFF, lut) | (e4m3(a >> 16, lut) << 8) | (e4m3(b & 0xFFFF, lut) << 16) | (e4m3(b >> 16, lut) << 24);
    }
}

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t NCORES = get_compile_time_arg_val(1);
    constexpr uint32_t cb_id = get_compile_time_arg_val(2);
    constexpr auto src_args = TensorAccessorArgs<3>();
    constexpr auto ids_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto lut_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto pool_args = TensorAccessorArgs<lut_args.next_compile_time_args_offset()>();
    constexpr uint32_t IDS_B = ((N * 4 + 63) / 64) * 64;
    constexpr uint32_t G = 8;
    constexpr uint32_t LUT_OFF = IDS_B + G * 1024;
    constexpr uint32_t LUT_B = 32768;

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t a_src = get_common_arg_val<uint32_t>(0), a_ids = get_common_arg_val<uint32_t>(1),
                   a_lut = get_common_arg_val<uint32_t>(2), a_pool = get_common_arg_val<uint32_t>(3);
    const uint32_t base_off = get_common_arg_val<uint32_t>(4);  // added to every (non-skipped) row id
    if (core >= N) {
        return;
    }
    Noc noc;
    const auto src_acc = TensorAccessor(src_args, a_src, 1024);
    const auto ids_acc = TensorAccessor(ids_args, a_ids, N * 4);
    const auto lut_acc = TensorAccessor(lut_args, a_lut, LUT_B);
    const auto pool_acc = TensorAccessor(pool_args, a_pool, 512);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    volatile tt_l1_ptr uint8_t* lut = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base + LUT_OFF);
    noc.async_read(ids_acc, cb, N * 4, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(lut_acc, cb, LUT_B, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = LUT_OFF});
    noc.async_read_barrier();
    for (uint32_t i0 = core; i0 < N; i0 += NCORES * G) {
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                noc.async_read(
                    src_acc, cb, 1024, {.page_id = i, .offset_bytes = 0}, {.offset_bytes = IDS_B + g * 1024});
            }
        }
        noc.async_read_barrier();
        for (uint32_t g = 0; g < G; ++g) {
            const uint32_t i = i0 + g * NCORES;
            if (i < N && ids[i] != 0xFFFFFFFFu) {
                row_to_fp8_lut(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + IDS_B + g * 1024), lut);
                noc.async_write(
                    cb, pool_acc, 512, {.offset_bytes = IDS_B + g * 1024}, {.page_id = ids[i] + base_off, .offset_bytes = 0});
            }
        }
        noc.async_write_barrier();
    }
}
