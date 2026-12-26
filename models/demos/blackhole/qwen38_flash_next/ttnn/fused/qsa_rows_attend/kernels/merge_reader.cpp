// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend merge reader, columns 32 j .. 32 j + 31 of every head: the gate's rows out of the projection's L1
// shard as a query tile, and the arrivals of the parts' weighted values and of the scales. Compile-time args: 0 parts,
// 1 landing tiles (parts, rounded up to a pair), accessor (projection). Runtime args: 0 its address, 1 the gate's tile
// of head 0, 2 tiles between heads.

#include "api/dataflow/dataflow_api.h"
#include "attend.h"

using namespace attend;

constexpr uint32_t parts = get_compile_time_arg_val(0), pairs = get_compile_time_arg_val(1);
constexpr auto gate_args = TensorAccessorArgs<2>();

void kernel_main() {
    const auto gate = TensorAccessor(gate_args, get_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(1), stride = get_arg_val<uint32_t>(2);
    cb_reserve_back(CB_GATE, 1);
    const uint32_t to = get_write_ptr(CB_GATE);
    for (uint32_t h = 0; h < HEADS; ++h) {
        for (uint32_t f = 0; f < 2; ++f) {
            noc_async_read(
                gate.get_noc_addr(first + h * stride, f * FACE16),
                to + element(h * MAX_ROWS, f * 16) * 2,
                MAX_ROWS * 32);
        }
    }
    const uint32_t landing = get_write_ptr(CB_LAND);
    for (uint32_t tile = parts; tile < pairs; ++tile) {
        for (uint32_t done = 0; done < T16; done += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), landing + tile * T16 + done, MEM_ZEROS_SIZE);
        }
    }
    noc_async_read_barrier();
    cb_push_back(CB_GATE, 1);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_O)), parts);
    cb_reserve_back(CB_LAND, pairs);
    cb_push_back(CB_LAND, pairs);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_SCALE)), 1);
    cb_reserve_back(CB_SCALE, 1);
    cb_push_back(CB_SCALE, 1);
}
