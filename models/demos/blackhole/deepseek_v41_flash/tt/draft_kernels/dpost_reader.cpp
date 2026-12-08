// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter post-SDPA glue, rope cores (one per (user t, rope column tile j in {0,1})): the x tile is tile (t, 14 + j) of the
// TILE SDPA output [1,T,32,512] (rows = heads), read whole; R / R2 / RI are built from row 0 of the cos / (negated) sin
// table tiles exactly as attn_kernels/post_reader.cpp builds them, so post_compute.cpp produces the stock values.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_r = get_compile_time_arg_val(1);
    constexpr uint32_t cb_s = get_compile_time_arg_val(2);  // scratch, 1 page: cos / sin row pieces
    constexpr uint32_t TS = get_compile_time_arg_val(3);    // tile pages per user of o and of the tables (512 / 32)
    constexpr bool UNF = get_compile_time_arg_val(4) != 0;  // stock unfused rotation: m = x*c, out = m + (x@P)*s
    constexpr uint32_t cb_r2 = get_compile_time_arg_val(5);
    constexpr uint32_t cb_ri = get_compile_time_arg_val(6);
    constexpr auto o_args = TensorAccessorArgs<7>();
    constexpr auto c_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

    const uint32_t w = get_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t t = w >> 1, j = w & 1;

    Noc noc;
    const auto o_acc = TensorAccessor(o_args, o_addr, 2048);
    const auto c_acc = TensorAccessor(c_args, c_addr, 2048);
    const auto s_acc = TensorAccessor(s_args, s_addr, 2048);
    experimental::CB cbx(cb_x), cbr(cb_r), cbs(cb_s);
    experimental::CB cbr2(cb_r2), cbri(cb_ri);

    cbx.reserve_back(1);
    cbr.reserve_back(1);
    cbs.reserve_back(1);
    if constexpr (UNF) {
        cbr2.reserve_back(1);
        cbri.reserve_back(1);
    }
    noc.async_read(o_acc, cbx, 2048, {.page_id = t * TS + 14 + j, .offset_bytes = 0}, {.offset_bytes = 0});
    const uint32_t tp = t * TS + 14 + j;
    noc.async_read(c_acc, cbs, 64, {.page_id = tp, .offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(c_acc, cbs, 64, {.page_id = tp, .offset_bytes = 512}, {.offset_bytes = 64});
    noc.async_read(s_acc, cbs, 64, {.page_id = tp, .offset_bytes = 0}, {.offset_bytes = 128});
    noc.async_read(s_acc, cbs, 64, {.page_id = tp, .offset_bytes = 512}, {.offset_bytes = 192});
    noc.async_write_zeros(cbr, 2048, {.offset_bytes = 0});
    if constexpr (UNF) {
        noc.async_write_zeros(cbr2, 2048, {.offset_bytes = 0});
        noc.async_write_zeros(cbri, 2048, {.offset_bytes = 0});
    }
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();

    volatile tt_l1_ptr uint16_t* sc = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbs.get_write_ptr());
    volatile tt_l1_ptr uint16_t* R = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbr.get_write_ptr());
    // element (row r, col q) of a bf16 tile: face (r>>4)*2 + (q>>4), within-face (r&15)*16 + (q&15)
#define EL(r, q) ((((((r) >> 4) << 1) + ((q) >> 4)) << 8) + (((r) & 15) << 4) + ((q) & 15))
    if constexpr (UNF) {
        volatile tt_l1_ptr uint16_t* R2 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbr2.get_write_ptr());
        volatile tt_l1_ptr uint16_t* RI = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbri.get_write_ptr());
        for (uint32_t e = 0; e < 32; e += 2) {
            R2[EL(e, e + 1)] = 0x3F80;
            R2[EL(e + 1, e)] = 0xBF80;
        }
        for (uint32_t q = 0; q < 32; ++q) {
            R[EL(0, q)] = sc[(q >> 4) * 32 + (q & 15)];
            RI[EL(0, q)] = sc[64 + (q >> 4) * 32 + (q & 15)];
        }
        volatile tt_l1_ptr uint32_t* W = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbri.get_write_ptr());
        volatile tt_l1_ptr uint32_t* V = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbr.get_write_ptr());
        for (uint32_t r = 1; r < 32; ++r) {
            for (uint32_t f = 0; f < 2; ++f) {
                for (uint32_t q = 0; q < 8; ++q) {
                    const uint32_t d = (((r >> 4) << 1) + f) * 128 + (r & 15) * 8 + q;
                    W[d] = W[f * 128 + q];
                    V[d] = V[f * 128 + q];
                }
            }
        }
        cbr2.push_back(1);
        cbri.push_back(1);
    } else {
        for (uint32_t e = 0; e < 32; e += 2) {
            const uint32_t half = e >> 4;
            const uint16_t c = sc[half * 32 + (e & 15)];
            const uint16_t s = sc[64 + half * 32 + (e & 15)];
            R[EL(e, e)] = c;
            R[EL(e + 1, e + 1)] = c;
            R[EL(e, e + 1)] = s;
            R[EL(e + 1, e)] = s ^ 0x8000;
        }
    }
#undef EL
    cbr.push_back(1);
    cbx.push_back(1);
}
