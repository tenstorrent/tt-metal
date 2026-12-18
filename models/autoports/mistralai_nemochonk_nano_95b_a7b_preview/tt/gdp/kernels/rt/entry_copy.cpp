// Runtime-indexed entry copy (tt/gdp/rtcopy.py EntryCopy): dst entry j <- src entry i, both DRAM interleaved with
// the same page size and pages per entry (an entry = the pages of one index of dim 0). Every value is a runtime
// arg, so one compiled program serves every (i, j), tensor and entry size.
// Common args: src, dst, i, j, pages per entry, page size (<= the CB's slot size). Per core: core k of n.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0), dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t i = get_common_arg_val<uint32_t>(2), j = get_common_arg_val<uint32_t>(3);
    const uint32_t per = get_common_arg_val<uint32_t>(4), psz = get_common_arg_val<uint32_t>(5);
    const uint32_t slot = get_common_arg_val<uint32_t>(6);  // bytes per L1 slot (2 slots)
    const uint32_t k = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const InterleavedAddrGen<true> src{src_addr, psz};
    const InterleavedAddrGen<true> dst{dst_addr, psz};
    const uint32_t base = per / n, extra = per % n;
    const uint32_t first = k * base + (k < extra ? k : extra), cnt = base + (k < extra ? 1 : 0);
    if (cnt == 0) {
        return;
    }
    const uint32_t l1 = get_write_ptr(0);
    for (uint32_t p = 0; p < cnt; ++p) {
        const uint32_t buf = l1 + (p & 1) * slot;
        if (p >= 2) {
            noc_async_writes_flushed();  // the write that used this slot two pages ago has left L1
        }
        noc_async_read(src.get_noc_addr(i * per + first + p), buf, psz);
        noc_async_read_barrier();
        noc_async_write(buf, dst.get_noc_addr(j * per + first + p), psz);
    }
    noc_async_write_barrier();
}
