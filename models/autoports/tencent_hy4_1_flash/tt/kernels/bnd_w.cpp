// boundary, W core: its partial sums (3072 fp32) to the owners, then wait for the next layer input
#include "api/dataflow/dataflow_api.h"
#include "bnd.hpp"
using namespace bnd;
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), gen0 = get_common_arg_val<uint32_t>(3), iters = get_common_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + RES);
    for (uint32_t gen = gen0; gen < gen0 + iters; ++gen) {
        res[0] = get_timestamp_32b();
        for (uint32_t i = 0; i < OWNERS; ++i) {
            const uint32_t k = (i + me * 3) % OWNERS;  // start at different owners
            const uint32_t xy = get_arg_val<uint32_t>(1 + k);
            const uint64_t o = get_noc_addr(xy & 0xFF, xy >> 8, B);
            noc_async_write(B + OUT + 256 * k, o + IN + 256 * me, 256);
            noc_semaphore_inc(o + SEM_IN, 1);
        }
        res[1] = get_timestamp_32b();
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B + SEM_X);
        do { invalidate_l1_cache(); } while (*s < gen);
        res[2] = get_timestamp_32b();
    }
    noc_async_full_barrier();
}
