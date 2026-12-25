#include "bnd_compute.hpp"
void kernel_main() {
    using namespace bnd;
    const uint32_t B = get_common_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(C_DST, C_O32);
    begin_sfpu();
    auto out = [&](uint32_t t, uint32_t addr) {
        tile_regs_commit();
        tile_regs_wait();
        wr_at(C_O32, addr);
        pack_tile<true>(t, C_O32, 0);
        tile_regs_release();
    };
    for (uint32_t it = 0, n = get_common_arg_val<uint32_t>(4); it < n; ++it) {
    cb_wait_front(H_P, 1);
    cb_pop_front(H_P, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 3; ++t) load(B + GI + t * T32, t);
    BSFPU(root_sum_g);
    out(3, B + GS);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 3; ++t) load(B + FI + t * T32, t);
    BSFPU(root_sum_f<true>);
    out(3, B + FS);
    cb_reserve_back(H_X, 1);
    cb_push_back(H_X, 1);
    cb_wait_front(H_X, 1);
    cb_pop_front(H_X, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 3; ++t) load(B + FI + (3 + t) * T32, t);
    load(B + FS, 3);
    BSFPU(root_sum_f<false>);
    out(3, B + FS);
    cb_reserve_back(H_STATS, 1);
    cb_push_back(H_STATS, 1);
    cb_wait_front(H_K, 1);  // the RISC has laid the sums out by planes
    cb_pop_front(H_K, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) load(B + T + t * T32, t);
    BSFPU(root_math);
    out(3, B + O);
    cb_reserve_back(H_STATS, 1);
    cb_push_back(H_STATS, 1);
    }
}
