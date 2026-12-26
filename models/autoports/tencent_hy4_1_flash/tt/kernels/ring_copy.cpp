// Copies the sliding-window rings of one slot to a snapshot entry or back, inside one DRAM bank. Args: see tt/decode/snapshots.py
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0), l1 = get_arg_val<uint32_t>(1);
    const uint32_t src = get_common_arg_val<uint32_t>(0), src_step = get_common_arg_val<uint32_t>(1), dst = get_common_arg_val<uint32_t>(2), dst_step = get_common_arg_val<uint32_t>(3),
                   n = get_common_arg_val<uint32_t>(4), bytes = get_common_arg_val<uint32_t>(5);
    constexpr uint32_t CHUNK = 16384;
    uint32_t half = 0;
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t o = 0; o < bytes; o += CHUNK) {  // the write of a half is over before the half is filled again
            const uint32_t a = l1 + half * CHUNK, k = bytes - o < CHUNK ? bytes - o : CHUNK;
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src + i * src_step + o), a, k);
            noc_async_read_barrier();
            noc_async_write(a, get_noc_addr_from_bank_id<true>(bank, dst + i * dst_step + o), k);
            half ^= 1;
            if (half == 0) noc_async_write_barrier();
        }
    noc_async_write_barrier();
}
