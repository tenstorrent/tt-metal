// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the fused QKV post-processing (attn role, -PPLX): per tile row r, the Dt tiles of each q head
// to q [1, NQ, N, D], each k head to k [1, NKV, N, D], each v head to v [1, NKV, N, D] (head-major pages
// h * Rt * Dt + r * Dt + j, Rt = N / 32), in the compute kernel's order.
// Rs > 0: batched output [B, H, S, D] with S = Rs * 32 rows per batch: page ((b * H + h) * Rs + rr) * Dt + j
// for global row r = b * Rs + rr (Rs = 0: packed [1, H, N, D]).
// Compile-time args: Dt, NQ, NKV, Rt, Rs, TensorAccessorArgs(q), (k), (v)
// Runtime args: q_addr, k_addr, v_addr, num_units, start_unit (unit = row * (NQ + 2 NKV) + head)

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

template <typename Accessor>
FORCE_INLINE void write_head(
    Noc& noc, CircularBuffer& cb, const Accessor& dst, uint32_t tile_bytes, uint32_t first_page, uint32_t Dt) {
    cb.wait_front(Dt);
    for (uint32_t d = 0; d < Dt; ++d) {
        noc.async_write(cb, dst, tile_bytes, {.offset_bytes = d * tile_bytes}, {.page_id = first_page + d});
    }
    noc.async_writes_flushed();
    cb.pop_front(Dt);
}

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t num_units = get_arg_val<uint32_t>(3);
    const uint32_t start_unit = get_arg_val<uint32_t>(4);

    constexpr uint32_t Dt = get_compile_time_arg_val(0);
    constexpr uint32_t NQ = get_compile_time_arg_val(1);
    constexpr uint32_t NKV = get_compile_time_arg_val(2);
    constexpr uint32_t Rt = get_compile_time_arg_val(3);
    constexpr uint32_t Rs = get_compile_time_arg_val(4);
    constexpr auto q_args = TensorAccessorArgs<5>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    constexpr uint32_t q_cb_id = tt::CBIndex::c_16;
    constexpr uint32_t k_cb_id = tt::CBIndex::c_17;
    constexpr uint32_t v_cb_id = tt::CBIndex::c_18;

    Noc noc;
    CircularBuffer cb_q(q_cb_id);
    CircularBuffer cb_k(k_cb_id);
    CircularBuffer cb_v(v_cb_id);
    const uint32_t q_bytes = get_tile_size(q_cb_id);
    const uint32_t k_bytes = get_tile_size(k_cb_id);
    const uint32_t v_bytes = get_tile_size(v_cb_id);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto k = TensorAccessor(k_args, k_addr);
    const auto v = TensorAccessor(v_args, v_addr);

    constexpr uint32_t HPR = NQ + 2 * NKV;
    for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
        const uint32_t row = u / HPR;
        const uint32_t h = u % HPR;
        uint32_t b = 0, rr = row, rows = Rt;
        if constexpr (Rs > 0) {
            constexpr uint32_t rs = Rs > 0 ? Rs : 1;
            b = row / rs;
            rr = row % rs;
            rows = rs;
        }
        if (h < NQ) {
            write_head(noc, cb_q, q, q_bytes, ((b * NQ + h) * rows + rr) * Dt, Dt);
        } else if (h < NQ + NKV) {
            write_head(noc, cb_k, k, k_bytes, ((b * NKV + h - NQ) * rows + rr) * Dt, Dt);
        } else {
            write_head(noc, cb_v, v, v_bytes, ((b * NKV + h - NQ - NKV) * rows + rr) * Dt, Dt);
        }
    }
    noc.async_write_barrier();
}
