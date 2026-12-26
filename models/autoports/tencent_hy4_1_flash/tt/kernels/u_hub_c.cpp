// hub, compute: rotary values of the step, norm of the attention query, for 16 users
#include "u_math.hpp"
using namespace d16;
using bnd::C_O32; using bnd::H_P; using bnd::H_STATS;
constexpr uint32_t B32 = 13;  // bf16 32x32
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
        if (kind != START && kind != SWA && kind != DSA) continue;
        next(H_P);
        if (kind == START) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) load(B + RHI + j * T32, j), load(B + RLO + j * T32, 4 + j);
            BSFPU(u_rope);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) { wr_at(C_O32, B + ROPE + j * T32); pack_tile<true>(j, C_O32, 0); }
            tile_regs_release();
        } else {
            tile_regs_acquire();
            BSFPU(u_sq_zero);
            for (uint32_t i = 0; i < 16; i += 4) {
                for (uint32_t j = 0; j < 4; ++j) load(B + QIN + (i + j) * T32, j);
                BSFPU(u_sq<4>);
            }
            BSFPU(u_sq_finish);
            tile_regs_commit();
            tile_regs_wait();
            wr_at(C_O32, B + QS);
            pack_tile<true>(7, C_O32, 0);
            tile_regs_release();
            PACK((ckernel::tensix_sync()));
            cb_reserve_back(bnd::H_X, 1); cb_push_back(bnd::H_X, 1); next(bnd::H_X);
            pack_reconfig_data_format<true>(B32);
            for (uint32_t i = 0; i < 16; ++i) {
                tile_regs_acquire();
                load(B + QIN + i * T32, 0);
                load(B + QS, 1);
                load(B + QWS + t[T_SUB] * 4 * T32 + i / 4 * T32, 2);
                if (i % 4 == 0) BSFPU(u_q<0>)
                else if (i % 4 == 1) BSFPU(u_q<4>)
                else if (i % 4 == 2) BSFPU(u_q<8>)
                else BSFPU(u_q<12>)
                tile_regs_commit();
                tile_regs_wait();
                wr_at(B32, B + Q + i * 2 * H16);
                pack_tile<true>(0, B32, 0);
                tile_regs_release();
            }
            pack_reconfig_data_format<true>(C_O32);
        }
        cb_reserve_back(H_STATS, 1);
        cb_push_back(H_STATS, 1);
    }
    PACK((state[7] = item0 + items));
}
