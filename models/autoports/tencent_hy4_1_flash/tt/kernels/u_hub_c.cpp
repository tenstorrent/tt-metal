// hub, compute: rotary values of the step for 16 users
#include "u_math.hpp"
using namespace d16;
using bnd::C_O32; using bnd::H_P; using bnd::H_STATS;
inline void next(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(A_BASE), items = get_common_arg_val<uint32_t>(A_ITEMS), ntab = get_common_arg_val<uint32_t>(A_TABLE);
    invalidate_l1_cache();
    volatile uint32_t* state = reinterpret_cast<volatile uint32_t*>(B + STATE + 32 * TR);
    const uint32_t item0 = state[7];
    compute_kernel_hw_startup(bnd::C_DST, C_O32);
    begin_sfpu();
    for (uint32_t item = item0; item < item0 + items; ++item) {
        volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(B + TABLE + item % ntab * 32);
        const uint32_t kind = t[T_KIND];
        if (kind != START) continue;
        next(H_P);
        {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) load(B + RHI + j * T32, j), load(B + RLO + j * T32, 4 + j);
            BSFPU(u_rope);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) { wr_at(C_O32, B + ROPE + j * T32); pack_tile<true>(j, C_O32, 0); }
            tile_regs_release();
        }
        cb_reserve_back(H_STATS, 1);
        cb_push_back(H_STATS, 1);
    }
    PACK((state[7] = item0 + items));
}
