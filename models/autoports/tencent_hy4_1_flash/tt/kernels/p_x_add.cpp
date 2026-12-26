// Bank-side core, compute: adds the rows in its inbox to the sums of its tokens (fp32, a row = three 2-face tiles).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "p_x.hpp"

constexpr uint32_t IN = 1, OUT = 2;

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), total = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(IN, OUT);
    copy_init(IN);
    [[maybe_unused]] uint32_t seen[(PT / NR + 31) / 32 + 1] = {};
    [[maybe_unused]] uint32_t idle = 0;
    for (uint32_t n = 0; n < total; ++n) {
        [[maybe_unused]] volatile uint32_t* tr = W32(B + PTRL + (n % INBOX) * 16);
#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
        [[maybe_unused]] const uint32_t t0 = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        while (tr[1] != n + 1) invalidate_l1_cache();
        UNPACK((idle += *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L) - t0));
#endif
        UNPACK((get_local_cb_interface(IN).fifo_rd_ptr = (B + PINB + (n % INBOX) * ROWB) >> 4));
        tile_regs_acquire();
        for (uint32_t i = 0; i < 3; ++i) copy_tile(IN, i, i);
        tile_regs_commit();
        tile_regs_wait();
#ifdef TRISC_PACK
        const uint32_t row = tr[0];
        const bool again = seen[row >> 5] >> (row & 31) & 1;
        seen[row >> 5] |= 1u << (row & 31);
        get_local_cb_interface(OUT).fifo_wr_ptr = (B + PACC + row * ROWB * 2) >> 4;
        llk_pack_reconfig_l1_acc(again);
#endif
        for (uint32_t i = 0; i < 3; ++i) pack_tile<true>(i, OUT, i);
        tile_regs_release();
#ifdef TRISC_PACK
        ckernel::tensix_sync();
        *W32(B + C_HEAD) = n + 1;
#endif
    }
    pack_reconfig_l1_acc(0);
    UNPACK((W32(B + STAMPS)[19] = idle));
#ifdef TRISC_PACK
    W32(B + STAMPS)[18] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
}
