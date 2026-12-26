// latent core, compute: the token's latent (sum over the W cores, norm) and its rotated key part, as the row the K cores keep
#include "bnd_compute.hpp"
#include "att_sfpu.hpp"
#include "dec.hpp"
using namespace bnd;
constexpr uint32_t C_B32 = 13;  // bf16 32x32
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(dec::A_BASE), items = get_common_arg_val<uint32_t>(dec::A_ITEMS), ntab = get_common_arg_val<uint32_t>(dec::A_TABLE);
    invalidate_l1_cache();
    volatile uint32_t* state = reinterpret_cast<volatile uint32_t*>(B + dec::STATE + 32 * dec::TR);
    const uint32_t item0 = state[7];
    compute_kernel_hw_startup(C_DST, C_B32);
    begin_sfpu();
    pack_reconfig_data_format<true>(C_B32);
    for (uint32_t item = item0; item < item0 + items; ++item) {
        volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(B + dec::TABLE + item % ntab * 32);
        if (t[dec::T_KIND] != dec::SWA) continue;
        cb_wait_front(H_P, 1);
        cb_pop_front(H_P, 1);
        tile_regs_acquire();
#define PART(g)                                   \
    load(B + dec::LIN + g * 8192, 0);             \
    load(B + dec::LIN + g * 8192 + T32, 1);       \
    BSFPU(lat_sum<g>)
        PART(0) PART(1) PART(2) PART(3) PART(4) PART(5) PART(6) PART(7) PART(8)
        load(B + dec::ROPE, 0);
        load(B + dec::LNW + t[dec::T_SUB] * 2048, 1);
        BSFPU(lat_norm);
        BSFPU(rope_split_lat);
        tile_regs_commit();
        tile_regs_wait();
        wr_at(C_B32, B + dec::LTOK);
        pack_tile<true>(2, C_B32, 0);
        tile_regs_release();
        cb_reserve_back(H_STATS, 1);
        cb_push_back(H_STATS, 1);
    }
    PACK((state[7] = item0 + items));
}
