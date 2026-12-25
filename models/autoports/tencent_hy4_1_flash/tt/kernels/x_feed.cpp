// Test only, on the W cores' other data-movement RISC: stands in for the root core. When every core has finished the
// previous round it picks a common clock time and announces that round's ids and weights on all cores at that time.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t flags = get_arg_val<uint32_t>(0), rounds = get_arg_val<uint32_t>(1), me = get_arg_val<uint32_t>(2), res = get_arg_val<uint32_t>(3);
    const uint32_t rx = get_arg_val<uint32_t>(4), ry = get_arg_val<uint32_t>(5), n = get_common_arg_val<uint32_t>(0);
    auto word = [&](uint32_t i) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags + 16 * i); };  // 0 ids, 1 weights, 2 done, 3 time, 4 count
    for (uint32_t r = 0; r < rounds; ++r) {
        while (*word(2) < r) invalidate_l1_cache();
        noc_semaphore_inc(get_noc_addr(rx, ry, flags + 64), 1);
        if (me == 0) {
            while (*word(4) < n * (r + 1)) invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* t = word(5);
            t[0] = get_timestamp_32b() + 6000;
            t[1] = r + 1;
            for (uint32_t i = 0; i < n; ++i)
                noc_async_write(flags + 80, get_noc_addr(get_common_arg_val<uint32_t>(1 + 2 * i), get_common_arg_val<uint32_t>(2 + 2 * i), flags + 48), 16);
            noc_async_write_barrier();
        }
        while (word(3)[1] < r + 1) invalidate_l1_cache();
        const uint32_t at = word(3)[0];
        while ((int32_t)(get_timestamp_32b() - at) < 0);
        *word(0) = r + 1;
        *word(1) = r + 1;
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res + r * 128)[6] = at;
    }
    noc_async_atomic_barrier();
}
