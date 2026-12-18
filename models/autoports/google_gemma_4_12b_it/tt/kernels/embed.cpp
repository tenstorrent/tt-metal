// SPDX-License-Identifier: Apache-2.0
// Decode embedding (BRISC, one of NW workers): for its NC hidden column tiles, gathers rows ids[b] (b < B) of the
// raw bf16 embedding table, multiplies by the exact fp32 scale sqrt(hidden) (integer arithmetic, round to nearest
// even: these cores have no FPU) into [TH, 32] tiles, and writes layer 0's input as the fp32 residual and its bf16
// copy (rounded from fp32). Rows >= B are zero.
// Compile-time args: cb_scr, TH, B, NC, SCALE_BITS, then TensorAccessor args: ids, table, xf, xb
// Runtime args: col0, ids_addr, table_addr, xf_addr, xb_addr
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_scr = get_compile_time_arg_val(0);
constexpr uint32_t TH = get_compile_time_arg_val(1);
constexpr uint32_t B = get_compile_time_arg_val(2);
constexpr uint32_t NC = get_compile_time_arg_val(3);
constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(4);

// bf16 value x fp32 constant, fp32 result, round to nearest even (normal inputs; zero/denormal -> 0)
static inline uint32_t mul_bf16_const(uint32_t v) {
    const uint32_t e = (v >> 7) & 0xff;
    if (e == 0) {
        return 0;
    }
    constexpr uint32_t es = (SCALE_BITS >> 23) & 0xff;
    constexpr uint32_t ms = (SCALE_BITS & 0x7fffff) | 0x800000;
    const uint32_t prod = (0x80 | (v & 0x7f)) * ms;  // in [2^30, 2^32)
    int32_t ex = (int32_t)e + (int32_t)es - 127;
    uint32_t sh = 7;
    if (prod >> 31) {
        sh = 8;
        ex += 1;
    }
    uint32_t m = prod >> sh;
    const uint32_t rem = prod & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (m & 1))) {
        m += 1;
        if (m >> 24) {
            m >>= 1;
            ex += 1;
        }
    }
    return ((v & 0x8000) << 16) | ((uint32_t)ex << 23) | (m & 0x7fffff);
}
static inline uint16_t f32_to_bf16(uint32_t f) { return (uint16_t)((f + 0x7fff + ((f >> 16) & 1)) >> 16); }
constexpr uint32_t T16 = TH * 64, T32 = TH * 128;
constexpr uint32_t ROWB = NC * 64;  // bytes of our columns in one table row

void kernel_main() {
    uint32_t a = 0;
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t table_addr = get_arg_val<uint32_t>(a++);
    const uint32_t xf_addr = get_arg_val<uint32_t>(a++);
    const uint32_t xb_addr = get_arg_val<uint32_t>(a++);
    constexpr auto ids_args = TensorAccessorArgs<5>();
    constexpr auto tab_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto xf_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr auto xb_args = TensorAccessorArgs<xf_args.next_compile_time_args_offset()>();
    const auto ids_t = TensorAccessor(ids_args, ids_addr, B * 4);
    const auto tab = TensorAccessor(tab_args, table_addr, 3840 * 2);
    const auto xf = TensorAccessor(xf_args, xf_addr, T32);
    const auto xb = TensorAccessor(xb_args, xb_addr, T16);

    // scratch layout: ids (64 B) | rows B x ROWB | bf16 tiles NC x T16 | fp32 tiles NC x T32
    cb_reserve_back(cb_scr, 1);
    const uint32_t s_ids = get_write_ptr(cb_scr);
    const uint32_t s_rows = s_ids + 64;
    const uint32_t s_b = s_rows + B * ROWB;
    const uint32_t s_f = s_b + NC * T16;
    noc_async_read(ids_t.get_noc_addr(0), s_ids, 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_ids);
    for (uint32_t b = 0; b < B; ++b) {
        noc_async_read(tab.get_noc_addr(ids[b]) + col0 * 64, s_rows + b * ROWB, ROWB);
    }
    {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_b);
        for (uint32_t i = 0; i < NC * (T16 + T32) / 4; ++i) {
            z[i] = 0;
        }
    }
    noc_async_read_barrier();
    for (uint32_t b = 0; b < B; ++b) {
        volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_rows + b * ROWB);
        for (uint32_t i = 0; i < NC; ++i) {
            volatile tt_l1_ptr uint16_t* tb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_b + i * T16);
            volatile tt_l1_ptr uint32_t* tf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_f + i * T32);
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t f = mul_bf16_const(row[i * 32 + c]);
                const uint32_t face = c >> 4, cc = c & 15;
                const uint32_t idx = face * TH * 16 + b * 16 + cc;
                tf[idx] = f;
                tb[idx] = f32_to_bf16(f);
            }
        }
    }
    for (uint32_t i = 0; i < NC; ++i) {
        noc_async_write(s_b + i * T16, xb.get_noc_addr(col0 + i), T16);
        noc_async_write(s_f + i * T32, xf.get_noc_addr(col0 + i), T32);
    }
    noc_async_write_barrier();
}
