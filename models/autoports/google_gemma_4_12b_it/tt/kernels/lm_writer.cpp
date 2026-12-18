// SPDX-License-Identifier: Apache-2.0
// LM head worker dataflow (BRISC): ones tile, x multicast handshake, logits tiles out to DRAM. The logits tensor
// has 32x32 fp32 tiles; a [TH, 32] tile (faces 0, 1) is its first TH*128 bytes for TH = 16 or 32.
// Compile-time args: cb_x, cb_ones, cb_lg, TH, KTX, sem_in, then TensorAccessor args of the logits tensor
// Runtime args: NT, tile0 (first vocab column tile), lg_addr
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
constexpr uint32_t cb_lg = get_compile_time_arg_val(2);
constexpr uint32_t TH = get_compile_time_arg_val(3);
constexpr uint32_t KTX = get_compile_time_arg_val(4);
constexpr uint32_t sem_in_id = get_compile_time_arg_val(5);
constexpr uint32_t T32 = TH * 128;

void kernel_main() {
    const uint32_t NT = get_arg_val<uint32_t>(0);
    const uint32_t tile0 = get_arg_val<uint32_t>(1);
    const uint32_t lg_addr = get_arg_val<uint32_t>(2);
    constexpr auto lg_args = TensorAccessorArgs<6>();
    const auto lg = TensorAccessor(lg_args, lg_addr, 4096);  // logits: standard fp32 32x32 tiles; rows < TH written
    cb_reserve_back(cb_ones, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3f803f80u;
        }
    }
    cb_push_back(cb_ones, 1);
    cb_reserve_back(cb_x, KTX);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_in_id)), 1);
    cb_push_back(cb_x, KTX);
    for (uint32_t n = 0; n < NT; ++n) {
        cb_wait_front(cb_lg, 1);
        noc_async_write(get_read_ptr(cb_lg), lg.get_noc_addr(tile0 + n), T32);
        noc_async_writes_flushed();
        cb_pop_front(cb_lg, 1);
    }
    noc_async_write_barrier();
}
