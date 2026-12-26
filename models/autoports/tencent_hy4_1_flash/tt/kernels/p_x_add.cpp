// Bank-side core, compute: adds the rows in its inbox to the sums of its tokens (fp32, a row = three 2-face tiles).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#include "p_sfpu.hpp"
#include "p_x.hpp"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// three half tiles: every value to the nearest multiple of 2^-20 (the last bit of X_BIG), so that all sums below 16 are exact and do
// not depend on the order in which the rows arrive; as decode's OEX (u.hpp)
constexpr float X_BIG = 12.0f;  // outputs have an rms of 8e-4 (layer 1) to 5e-2
template <int q> struct grid_ { static sfpi_inline void run() {
    constexpr int p = q / 16 * 32 + q % 16;
    vFloat a = dst_reg[p];
    a = a + X_BIG;
    dst_reg[p] = a - X_BIG;
} };
PLANES(grid, 48)
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t IN = 1, OUT = 2;

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), total = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(IN, OUT);
    copy_init(IN);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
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
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, grid, 0, VectorMode::RC_custom)));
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
