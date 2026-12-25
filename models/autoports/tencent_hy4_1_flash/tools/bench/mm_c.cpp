// cycles per in1 tile: [U x K] @ [K x CT] with in1 resident in L1 (data content irrelevant)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#ifdef CUSTOM
#include "api/compute/experimental/custom_mm.h"
#endif
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0), CT = get_compile_time_arg_val(1), REP = get_compile_time_arg_val(2);
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0));
    constexpr uint32_t I0 = 0, I1 = 1, O = 2;
    cb_reserve_back(I0, KT); cb_push_back(I0, KT);
    cb_reserve_back(I1, KT * CT); cb_push_back(I1, KT * CT);
#ifdef CUSTOM
    constexpr auto L = CustomMmDestLayout::DefaultSplitAcc;
    compute_kernel_hw_startup<SrcOrder::Reverse>(I0, I1, O);
    custom_mm_block_init<false, L>(I0, I1, O, CT);
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(I0, I1, O);
    matmul_block_init(I0, I1, 0, CT, 1, KT);
#endif
    cb_wait_front(I0, KT); cb_wait_front(I1, KT * CT);
    [[maybe_unused]] uint32_t t0 = 0;
    for (uint32_t r = 0; r < REP + 2; ++r) {
        if (r == 2) t0 = now();
        tile_regs_acquire();
#ifdef CUSTOM
        custom_mm_block<L>(I0, I1, 0, 0, 0, KT, CT);
#else
        for (uint32_t k = 0; k < KT; ++k) matmul_block(I0, I1, k, k * CT, 0, 0, CT, 1, KT);
#endif
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(O, CT);
        for (uint32_t c = 0; c < CT; ++c) pack_tile(c, O);
        tile_regs_release();
        cb_push_back(O, CT); 
        cb_wait_front(O, CT); cb_pop_front(O, CT);
    }
    uint32_t t1 = now();
    PACK((out[0] = t1 - t0));
}
