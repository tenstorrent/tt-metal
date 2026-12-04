// jw fused mHC weighted sum, bf16 operands:
//   out_k = sum_{j<NJ} x_j * W[k*NJ + j]          (x_4 = y when NJ == 5)
// Products on the FPU (bf16 srcA x tf32-exact fp32 weight in srcB, HiFi4 -> exact in fp32 DEST),
// sums on the SFPU in fp32 DEST; packed once to bf16.
// rt args: u0, n_units, Wt; ct args: NOUT (4 mix | 1 collapse), NJ (5 mix | 4 collapse)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t Wt = get_arg_val<uint32_t>(2);
    constexpr uint32_t NOUT = get_compile_time_arg_val(0);
    constexpr uint32_t NJ = get_compile_time_arg_val(1);
    constexpr uint32_t NW = NOUT * NJ;
    constexpr uint32_t cb_x = 0, cb_w = 2, cb_out = 16;

    compute_kernel_hw_startup(cb_x, cb_w, cb_out);

    uint32_t prev_r = 0xFFFFFFFF;
    for (uint32_t u = u0; u < u0 + n; ++u) {
        const uint32_t r = u / Wt;
        if (r != prev_r) {
            if (prev_r != 0xFFFFFFFF) {
                cb_pop_front(cb_w, NW);
            }
            cb_wait_front(cb_w, NW);
            prev_r = r;
        }
        cb_wait_front(cb_x, NJ);
        cb_reserve_back(cb_out, NOUT);
        for (uint32_t k = 0; k < NOUT; ++k) {
            const uint32_t w0 = k * NJ;
            tile_regs_acquire();
            // all NJ products first (one FPU init), then the fp32 SFPU sum tree; needs NJ <= 8 dst slots
            // (fp32 DEST + dst_full_sync_en)
            mul_init(cb_x, cb_w, false);
            for (uint32_t j = 0; j < NJ; ++j) {
                mul_tiles(cb_x, cb_w, j, w0 + j, j);
            }
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            add_binary_tile(0, 2, 0);
            if constexpr (NJ == 5) {
                add_binary_tile(0, 4, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, NOUT);
        cb_pop_front(cb_x, NJ);
    }
    if (prev_r != 0xFFFFFFFF) {
        cb_pop_front(cb_w, NW);
    }
}
