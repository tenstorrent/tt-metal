// jw fused mHC mix compute (fp32 DEST, SFPU fp32 math):
//   out_k = sum_{j<4} X_j * W[k*5+j] + y * W[k*5+4]     (W tiles are column-broadcast per row)
// cb_x: 4 fp32 tiles / unit, cb_y: 1 bf16 tile / unit, cb_w: 20 fp32 tiles / tile row, cb_out: 4 bf16 tiles / unit.
// rt args: u0, n_units, Wt
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t Wt = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_x = 0, cb_y = 1, cb_w = 2, cb_out = 16;
    constexpr uint32_t NW = 20, HC = 4;

    compute_kernel_hw_startup(cb_x, cb_out);
    copy_init(cb_x);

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
        cb_wait_front(cb_x, HC);
        cb_wait_front(cb_y, 1);
        cb_reserve_back(cb_out, HC);
        for (uint32_t k = 0; k < HC; ++k) {
            tile_regs_acquire();
            // y * post_k (bf16 operand: reconfigure the unpacker for it, then back to fp32)
            reconfig_data_format_srca(cb_x, cb_y);
            copy_init(cb_y);
            copy_tile(cb_y, 0, 0);
            reconfig_data_format_srca(cb_y, cb_x);
            copy_init(cb_x);
            copy_tile(cb_w, k * 5 + 4, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            for (uint32_t j = 0; j < HC; ++j) {
                copy_tile(cb_x, j, 1);
                copy_tile(cb_w, k * 5 + j, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_push_back(cb_out, HC);
        cb_pop_front(cb_x, HC);
        cb_pop_front(cb_y, 1);
    }
    if (prev_r != 0xFFFFFFFF) {
        cb_pop_front(cb_w, NW);
    }
}
