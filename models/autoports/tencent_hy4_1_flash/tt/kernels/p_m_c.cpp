// 2D matmul, compute: per step and chunk, [token rows x kn] @ [kn x ct] added to the outputs in L1.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reconfig_data_format.h"
#include "p_m.hpp"
constexpr uint32_t IN0 = 0, IN1 = 1, W8 = 2, W16 = 3, X = 4, OUT = 5;
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), nc = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    uint32_t c[M_NC][8];
    for (uint32_t i = 0; i < nc; ++i)
        for (uint32_t j = 0; j < 8; ++j) c[i][j] = W32(B + LIST)[8 * i + j];
    compute_kernel_hw_startup<SrcOrder::Reverse>(X, W8, OUT);
    uint32_t fmt = 0, ct = 0;
    [[maybe_unused]] uint32_t starved = 0;
    PACK((get_local_cb_interface(OUT).fifo_wr_ptr = (B + M_OUT) >> 4));
    for (uint32_t s = 0; s < M_STEPS; ++s) {
        [[maybe_unused]] const uint32_t t0 = now();
        cb_wait_front(IN0, 1);
        cb_wait_front(IN1, 1);
        UNPACK((starved += now() - t0));
        if (s == 0) UNPACK((W32(B + STAMPS)[2] = now()));
        for (uint32_t i = 0; i < nc; ++i) {
            const uint32_t w = c[i][5] ? W16 : W8;
            if (c[i][5] != fmt) {
                reconfig_full_operand<SrcOrder::Reverse>(X, w);
                fmt = c[i][5];
                ct = 0;
            }
            if (c[i][1] != ct) {
                ct = c[i][1];
                matmul_block_init<true>(X, w, 0, ct, 1, M_KB);
            }
            pack_reconfig_l1_acc(s > 0 || !c[i][6]);
            UNPACK((get_local_cb_interface(w).fifo_rd_ptr = get_local_cb_interface(IN1).fifo_rd_ptr + (c[i][0] >> 4)));
            UNPACK((get_local_cb_interface(X).fifo_rd_ptr = get_local_cb_interface(IN0).fifo_rd_ptr));
            for (uint32_t r = 0; r < rows; ++r) {
                tile_regs_acquire();
                matmul_block_k<true>(X, w, r * M_KB + c[i][3], c[i][7] & 0xff, 0, 0, ct, 1, M_KB, c[i][2], c[i][7] >> 8);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < ct; ++j) pack_tile<true>(j, OUT, r * M_COLS + c[i][4] + j);
                tile_regs_release();
            }
        }
        UNPACK((ckernel::tensix_sync()));
        cb_pop_front(IN0, 1);
        cb_pop_front(IN1, 1);
    }
    pack_reconfig_l1_acc(0);
#ifdef TRISC_PACK
    ckernel::tensix_sync();
    W32(B + STAMPS)[4] = now();
#endif
    UNPACK((W32(B + STAMPS)[3] = starved));
}
