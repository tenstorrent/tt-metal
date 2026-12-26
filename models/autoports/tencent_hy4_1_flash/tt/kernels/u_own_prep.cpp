// owner, second data-movement RISC: one item ahead, reads the constants of a boundary (mix matrix, norm weights) from DRAM
#include "u_dm.hpp"
using namespace d16;
void kernel_main() {
    U_ARGS;
    U_WHO(DM1);
    const uint32_t me = get_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(A_CONSTS);
    for (uint32_t it = item0; it < item0 + items; ++it) {
        wait_for(B + S_ITEM, it);  // items begun: the buffer of item it - 2 is free
        const uint32_t pg = entry(B, it, ntab)[T_CONST] * OWN + me;
        noc_async_read(get_noc_addr_from_bank_id<true>(pg & 7, base + (pg >> 3) * CO_BYTES), B + CO + (it & 1) * CO_BYTES, CO_BYTES);
        noc_async_read_barrier();
        *L(B + S_NX) = it + 1;
    }
    cnt.save(items);
}
