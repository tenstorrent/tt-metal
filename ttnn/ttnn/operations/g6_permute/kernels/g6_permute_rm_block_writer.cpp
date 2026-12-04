// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_permute generic regime rm_block_transpose, writer: transpose_block + store_block.
// The staged nk x nw slab is transposed on this RISC into nw output rows of nk elements (scratch,
// out_row_bytes apart), and row ww is written to output stick (acc1 + ww * OSS_j) from element k0.
// Values are moved as raw 1-, 2- or 4-byte words, so every bit survives (NaN payloads, -0, ints).
// Raw dataflow: no kernel_lib helper transposes row-major slabs in L1.

#include "api/dataflow/dataflow_api.h"
#include "g6_permute_generic_common.hpp"

using namespace g6_permute_generic;

constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
constexpr uint32_t elem_bytes = get_compile_time_arg_val(1);
constexpr uint32_t K = get_compile_time_arg_val(2);
constexpr uint32_t W = get_compile_time_arg_val(3);
constexpr uint32_t Kb = get_compile_time_arg_val(4);
constexpr uint32_t Wb = get_compile_time_arg_val(5);
constexpr uint32_t in_row_bytes = get_compile_time_arg_val(6);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(7);
constexpr uint32_t out_row_bytes = get_compile_time_arg_val(8);
constexpr uint32_t out_stick_stride_j = get_compile_time_arg_val(9);
constexpr uint32_t out_aligned_page_bytes = get_compile_time_arg_val(10);
constexpr auto output_args = TensorAccessorArgs<11>();

template <typename T>
FORCE_INLINE void transpose_slab(uint32_t src_addr, uint32_t dst_addr, uint32_t nk, uint32_t nw) {
    constexpr uint32_t in_stride = in_row_bytes / sizeof(T);
    constexpr uint32_t out_stride = out_row_bytes / sizeof(T);
    const T* src = reinterpret_cast<const T*>(src_addr);
    T* dst = reinterpret_cast<T*>(dst_addr);
    for (uint32_t ww = 0; ww < nw; ++ww) {
        const T* s = src + ww;
        T* d = dst + ww * out_stride;
        for (uint32_t kk = 0; kk < nk; ++kk) {
            d[kk] = *s;
            s += in_stride;
        }
    }
}

void kernel_main() {
    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    uint32_t remaining = get_arg_val<uint32_t>(1);
    Odometer odo;
    odo.load();
    const auto output = TensorAccessor(output_args, output_addr, out_aligned_page_bytes);
    const uint32_t scratch = align64(get_write_ptr(cb_scratch));

    for (; remaining > 0; --remaining) {
        const uint32_t nk = min_u32(Kb, K - odo.acc[3]);
        const uint32_t nw = min_u32(Wb, W - odo.acc[2]);
        cb_wait_front(cb_stage, 1);
        // The previous block's writes read the scratch rows.
        noc_async_writes_flushed();
        compiler_fence();
        const uint32_t staged = align64(get_read_ptr(cb_stage));
        if constexpr (elem_bytes == 4) {
            transpose_slab<uint32_t>(staged, scratch, nk, nw);
        } else if constexpr (elem_bytes == 2) {
            transpose_slab<uint16_t>(staged, scratch, nk, nw);
        } else {
            transpose_slab<uint8_t>(staged, scratch, nk, nw);
        }
        compiler_fence();
        cb_pop_front(cb_stage, 1);

        const uint32_t offset = odo.acc[3] * elem_bytes;
        uint32_t row = scratch;
        uint32_t stick = odo.acc[1];
        for (uint32_t ww = 0; ww < nw; ++ww) {
            noc_async_write(row, output.get_noc_addr(stick, offset), nk * elem_bytes);
            row += out_row_bytes;
            stick += out_stick_stride_j;
        }
        odo.advance();
    }
    noc_async_write_barrier();
}
