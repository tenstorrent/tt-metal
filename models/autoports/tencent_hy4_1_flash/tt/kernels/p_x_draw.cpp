// tests/test_p_draw.py: draws numbers with atomic adds and keeps what comes back. TASKS: one at a time from one core, as p_x_work.cpp;
// ROWS: 32 at a time from the 32 reader cores, a row of 3 KB written behind each, as p_x_out.cpp.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), rounds = get_common_arg_val<uint32_t>(1);
    auto draw = [&](uint32_t xy, uint32_t counter, uint32_t ret) {
        noc_fast_atomic_increment<noc_mode, true>(noc_index, write_at_cmd_buf, get_noc_addr(xy & 0xff, xy >> 8, B + counter), NOC_UNICAST_WRITE_VC, 1, 31, false, false, B + ret);
    };
#ifdef TASKS
    const uint32_t at = get_common_arg_val<uint32_t>(2);
    volatile uint32_t* log = reinterpret_cast<volatile uint32_t*>(B + 0x10000);
    for (uint32_t i = 0; i < rounds; ++i) {
        draw(at, 0x10, 0x40);
        noc_async_atomic_barrier();
        invalidate_l1_cache();
        log[i] = *reinterpret_cast<volatile uint32_t*>(B + 0x40);
    }
    (void)log[rounds - 1];
#else
    volatile uint32_t* log = reinterpret_cast<volatile uint32_t*>(B + 0x20000);
    for (uint32_t i = 0; i < rounds; ++i) {
        for (uint32_t k = 0; k < 32; ++k) draw(get_common_arg_val<uint32_t>(2 + k), 0x30, 0x400 + 16 * k);
        noc_async_atomic_barrier();
        invalidate_l1_cache();
        for (uint32_t k = 0; k < 32; ++k) {
            const uint32_t xy = get_common_arg_val<uint32_t>(2 + k);
            log[32 * i + k] = *reinterpret_cast<volatile uint32_t*>(B + 0x400 + 16 * k);
            noc_async_write(B + 0x50000 + k * 3072, get_noc_addr(xy & 0xff, xy >> 8, B + 0x70000 + (log[32 * i + k] & 31) * 3072), 3072);
        }
        noc_async_writes_flushed();
    }
    (void)log[32 * rounds - 1];
    noc_async_write_barrier();
#endif
    // the kernel's own atomics go on returning to the usual place
    while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
}
