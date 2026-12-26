// user core, second data-movement RISC: the 16 best of the second half of the user's routing scores, as (value, id) lists
#include "s_best.hpp"
using namespace sv;
void kernel_main() {
    U_ARGS;
    U_WHO(DM1);
    const uint32_t me = get_arg_val<uint32_t>(0);
    uint32_t& moe = cnt[0];
    for (uint32_t it = item0; it < item0 + items; ++it) {
        if (entry(B, it, ntab)[T_KIND] != MOE) continue;
        wait_for(B + S_SC, ++moe);
        const uint32_t row = B + SCORES + me * 64;
        Best best;
        best.scan(row, 16, 32);
        volatile tt_l1_ptr uint32_t* o = L(B + THALF);
        for (uint32_t i = 0; i < TOPK; ++i) o[i] = L(row)[best.id[i] / 16 * (H32 / 8) + best.id[i] % 16], o[TOPK + i] = best.id[i];
        (void)o[2 * TOPK - 1];
        *L(B + S_HALF) = moe;
    }
    cnt.save(items);
}
