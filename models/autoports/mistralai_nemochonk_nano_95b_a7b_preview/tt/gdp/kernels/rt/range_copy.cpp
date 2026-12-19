// Runtime-indexed page-range copy (tt/gdp/rtcopy.py RangeCopy): dst pages [d0, d0 + count) <- src pages
// [s0, s0 + count) (wrap > 0: src page s0 + (p mod wrap), a small source repeated, e.g. one zero tile row), both DRAM
// interleaved with the same page size. Every value is a runtime arg, so one compiled program serves every offset,
// count and tensor (the batched-row prefill's per-row segments of a TILE tensor are page ranges: tile row r of a
// [.., T, W] TILE tensor is pages [r * W/32, (r + 1) * W/32)).
// Common args: src, dst, s0, d0, count, page size (<= the CB's slot size), slot bytes, wrap. Per core: core k of n.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0), dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t s0 = get_common_arg_val<uint32_t>(2), d0 = get_common_arg_val<uint32_t>(3);
    const uint32_t count = get_common_arg_val<uint32_t>(4), psz = get_common_arg_val<uint32_t>(5);
    const uint32_t slot = get_common_arg_val<uint32_t>(6);  // bytes per L1 slot (2 slots)
    const uint32_t wrap = get_common_arg_val<uint32_t>(7);
    const uint32_t k = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const InterleavedAddrGen<true> src{src_addr, psz};
    const InterleavedAddrGen<true> dst{dst_addr, psz};
    const uint32_t base = count / n, extra = count % n;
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
        const uint32_t q = first + p;
        noc_async_read(src.get_noc_addr(s0 + (wrap ? q % wrap : q)), buf, psz);
        noc_async_read_barrier();
        noc_async_write(buf, dst.get_noc_addr(d0 + q), psz);
    }
    noc_async_write_barrier();
}
