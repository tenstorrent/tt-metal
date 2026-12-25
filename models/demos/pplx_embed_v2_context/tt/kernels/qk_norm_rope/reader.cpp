// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the fused QKV post-processing: per tile row r (32 tokens) of the packed
// qkv [1, 1, N, (NQ + 2 NKV) * Dt * 32] it pushes cos (Dt tiles), signed sin (Dt), then the Dt tiles of every
// q and k head (cb_x, in head order) and of every v head (cb_v). Once at start: the reduce scaler tile and
// the replicated gamma rows of q_norm / k_norm (Dt fp32 tiles each). Scaler/gamma handling as in
// tt/kernels/add_rms_norm/reader.cpp.
// Compile-time args: Dt, NQ, NKV, TensorAccessorArgs(qkv), (cos), (sin), (gamma_q), (gamma_k)
// Runtime args: qkv_addr, cos_addr, sin_addr, gq_addr, gk_addr, num_units, start_unit (unit = row * (NQ + 2 NKV) + head)

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t gq_addr = get_arg_val<uint32_t>(3);
    const uint32_t gk_addr = get_arg_val<uint32_t>(4);
    const uint32_t num_units = get_arg_val<uint32_t>(5);
    const uint32_t start_unit = get_arg_val<uint32_t>(6);

    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t NQ = get_compile_time_arg_val(1);
    constexpr uint32_t NKV = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto c_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();
    constexpr uint32_t Wt = (NQ + 2 * NKV) * Dt;

    constexpr uint32_t x_cb_id = tt::CBIndex::c_0;
    constexpr uint32_t v_cb_id = tt::CBIndex::c_1;
    constexpr uint32_t cos_cb_id = tt::CBIndex::c_2;
    constexpr uint32_t sin_cb_id = tt::CBIndex::c_3;
    constexpr uint32_t scaler_cb_id = tt::CBIndex::c_4;
    constexpr uint32_t gq_cb_id = tt::CBIndex::c_5;
    constexpr uint32_t gk_cb_id = tt::CBIndex::c_6;

    Noc noc;
    CircularBuffer cb_x(x_cb_id);
    CircularBuffer cb_v(v_cb_id);
    CircularBuffer cb_cos(cos_cb_id);
    CircularBuffer cb_sin(sin_cb_id);
    CircularBuffer cb_scaler(scaler_cb_id);
    CircularBuffer cb_gq(gq_cb_id);
    CircularBuffer cb_gk(gk_cb_id);
    const uint32_t x_bytes = get_tile_size(x_cb_id);
    const uint32_t c_bytes = get_tile_size(cos_cb_id);
    const uint32_t g_bytes = get_tile_size(gq_cb_id);
    const auto x = TensorAccessor(x_args, qkv_addr);
    const auto cs = TensorAccessor(c_args, cos_addr);
    const auto sn = TensorAccessor(s_args, sin_addr);
    const auto gq = TensorAccessor(gq_args, gq_addr);
    const auto gk = TensorAccessor(gk_args, gk_addr);

    cb_scaler.reserve_back(1);
    volatile tt_l1_ptr uint32_t* scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = 0;
    }
    constexpr uint32_t one_one_bf16 = 0x3F803F80;
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t i = 0; i < 8; ++i) {
            scaler[face * 128 + i] = one_one_bf16;
        }
    }
    cb_scaler.push_back(1);

    // only what this core's heads use: with few rows these tables are most of the op's reads
    constexpr uint32_t HPR = NQ + 2 * NKV;
    const uint32_t end_unit = start_unit + num_units;
    bool any_q = false, any_k = false;
    for (uint32_t u = start_unit; u < end_unit; ++u) {
        any_q |= u % HPR < NQ;
        any_k |= u % HPR >= NQ && u % HPR < NQ + NKV;
    }
    cb_gq.reserve_back(Dt);
    cb_gk.reserve_back(Dt);
    for (uint32_t j = 0; j < Dt; ++j) {
        if (any_q) {
            noc.async_read(gq, cb_gq, g_bytes, {.page_id = j}, {.offset_bytes = j * g_bytes});
        }
        if (any_k) {
            noc.async_read(gk, cb_gk, g_bytes, {.page_id = j}, {.offset_bytes = j * g_bytes});
        }
    }
    noc.async_read_barrier();
    cb_gq.push_back(Dt);
    cb_gk.push_back(Dt);

    // flat work units u = row * HPR + h (h: q heads, k heads, v heads); cos/sin pushed once per row visit
    for (uint32_t u = start_unit; u < end_unit; ++u) {
        const uint32_t row = u / HPR;
        const uint32_t h = u % HPR;
        if (u == start_unit || h == 0) {
            cb_cos.reserve_back(Dt);
            cb_sin.reserve_back(Dt);
            for (uint32_t j = 0; j < Dt && h < NQ + NKV; ++j) {  // the v heads take no RoPE
                noc.async_read(cs, cb_cos, c_bytes, {.page_id = row * Dt + j}, {.offset_bytes = j * c_bytes});
                noc.async_read(sn, cb_sin, c_bytes, {.page_id = row * Dt + j}, {.offset_bytes = j * c_bytes});
            }
            noc.async_read_barrier();
            cb_cos.push_back(Dt);
            cb_sin.push_back(Dt);
        }
        CircularBuffer& cb = h < NQ + NKV ? cb_x : cb_v;
        cb.reserve_back(Dt);
        for (uint32_t j = 0; j < Dt; ++j) {
            noc.async_read(x, cb, x_bytes, {.page_id = row * Wt + h * Dt + j}, {.offset_bytes = j * x_bytes});
        }
        noc.async_read_barrier();
        cb.push_back(Dt);
    }
}
