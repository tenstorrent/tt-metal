#include "bnd_compute.hpp"
#include "dec.hpp"
using namespace bnd;
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(dec::A_BASE), item0 = get_common_arg_val<uint32_t>(dec::A_ITEM0), items = get_common_arg_val<uint32_t>(dec::A_ITEMS),
                   ntab = get_common_arg_val<uint32_t>(dec::A_TABLE);
    compute_kernel_hw_startup(C_DST, C_O32);
    begin_sfpu();
    for (uint32_t item = item0; item < item0 + items; ++item) {
        if (reinterpret_cast<volatile uint32_t*>(B + dec::TABLE + item % ntab * 32)[dec::T_KIND] != dec::MOE) continue;
        cb_wait_front(H_P, 1);
        cb_pop_front(H_P, 1);
        tile_regs_acquire();
        load(B + dec::TB, 0);
        BSFPU(topk_weights);
        tile_regs_commit();
        tile_regs_wait();
        wr_at(C_O32, B + dec::TO);
        pack_tile<true>(0, C_O32, 0);
        tile_regs_release();
        cb_reserve_back(H_STATS, 1);
        cb_push_back(H_STATS, 1);
    }
}
