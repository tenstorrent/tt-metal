// SPDX-License-Identifier: Apache-2.0
// Test stand-in for one M core (tests/test_attn_stage.py): sends its raw q/k/v head tiles ([TH,32] bf16, TH*64 B, from
// 1 KB pages of a DRAM row-major [n, 512] tensor) to the H cores one tile at a time with a SEM_QKV increment each, then
// waits for SEM_ATTN. Timestamps: dbg[0] start, dbg[1] all tiles sent, dbg[2] SEM_ATTN reached.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    const uint32_t delay = get_arg_val<uint32_t>(3);
    const uint32_t attn_count = get_arg_val<uint32_t>(4);
    const uint32_t dbg = get_arg_val<uint32_t>(5);
    const uint32_t scratch = get_arg_val<uint32_t>(6);
    const uint32_t tb = get_arg_val<uint32_t>(7);  // bytes per tile sent ([TH, 32] bf16)
    volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(dbg);
    auto ts = []() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    d[0] = ts();
    InterleavedAddrGen<true> g{.bank_base_address = src, .page_size = 1024};
    for (uint32_t i = 0; i < n; ++i) {
        noc_async_read(g.get_noc_addr(first + i), scratch + i * 1024, 1024);
    }
    noc_async_read_barrier();
    if (delay) {
        const uint32_t t0 = ts();
        while (ts() - t0 < delay) {
        }
    }
    const uint32_t sem_qkv = get_semaphore(8);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(8 + 2 * i);
        const uint32_t addr = get_arg_val<uint32_t>(9 + 2 * i);
        noc_async_write(scratch + i * 1024, get_noc_addr(xy >> 16, xy & 0xFFFF, addr), tb);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, sem_qkv), 1);
    }
    noc_async_atomic_barrier();
    d[1] = ts();
    volatile uint32_t* sem_attn = reinterpret_cast<volatile uint32_t*>(get_semaphore(0));
    noc_semaphore_wait_min(sem_attn, attn_count);
    d[2] = ts();
}
