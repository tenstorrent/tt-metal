// Every core: its part of a program's L1 image from DRAM. Args: see tt/decode/arena.py
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(0), image = get_common_arg_val<uint32_t>(1), pages = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t PAGE = 16384;
    for (uint32_t p = 0; p < pages; ++p) {  // cores start at different pages: even load on the banks
        const uint32_t q = (p + core) % pages, i = core * pages + q;
        noc_async_read(get_noc_addr_from_bank_id<true>(i & 7, image + (i >> 3) * PAGE), base + q * PAGE, PAGE);
    }
    noc_async_read_barrier();
    for (uint32_t i = 3; i < get_common_arg_val<uint32_t>(3) + 3; ++i)  // flags behind the image that must start from zero
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + get_common_arg_val<uint32_t>(i + 1)) = 0;
}
