// 2D matmul, inputs: the core of grid row s % 10 multicasts its block of step s [token rows x M_KB tiles] along its column.
#include "p_m.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1), x = get_arg_val<uint32_t>(2), y0 = get_arg_val<uint32_t>(3), y1 = get_arg_val<uint32_t>(4);
    constexpr uint32_t IN0 = 0;
    const uint32_t bytes = rows * M_KB * 2048;
    const uint64_t col = get_noc_multicast_addr(x, y0, x, y1, 0);
    uint32_t own = 0, got = 0;
    for (uint32_t s = 0; s < M_STEPS; ++s) {
        cb_reserve_back(IN0, 1);
        const uint32_t to = get_write_ptr(IN0), o = s % GY;
        if (o == me) {
            ++own;
            wait_ge(B + C_RDY0, (GY - 1) * own);
            if (bytes) noc_async_write_multicast_loopback_src(B + M_HOME + (own - 1) * bytes, col | to, bytes, GY);
            noc_async_write_barrier();  // an atomic may overtake the data written before it
            noc_semaphore_inc_multicast(col | (B + C_ARR0), 1, GY - 1);
        } else {
            noc_semaphore_inc(get_noc_addr(x, W32(B + XYS)[o], B + C_RDY0), 1);
            wait_ge(B + C_ARR0, ++got);
        }
        cb_push_back(IN0, 1);
    }
    noc_async_atomic_barrier();
}
