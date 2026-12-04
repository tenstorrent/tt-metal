// jw in-place partial RoPE compute, the rotary_embedding_llama recipe on R tiles per unit:
//   rot = x @ trans_mat ; rs = rot * sin ; xc = x * cos ; out = xc + rs   (NEG: out = xc - rs, the un-rope)
// ct: R, NEG
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t NEG = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_tm = 3, cb_rot = 24, cb_rs = 25, cb_xc = 26, cb_out = 16;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_tm, cb_out);
    cb_wait_front(cb_tm, 1);
    for (uint32_t u = 0; u < n; ++u) {
        cb_wait_front(cb_x, R);
        cb_wait_front(cb_cos, R);
        cb_wait_front(cb_sin, R);
        // rot = x @ trans_mat
        cb_reserve_back(cb_rot, R);
        matmul_init(cb_x, cb_tm);
        tile_regs_acquire();
        for (uint32_t j = 0; j < R; ++j) {
            matmul_tiles(cb_x, cb_tm, j, 0, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < R; ++j) {
            pack_tile(j, cb_rot, j);
        }
        tile_regs_release();
        cb_push_back(cb_rot, R);
        cb_wait_front(cb_rot, R);
        // rs = rot * sin
        cb_reserve_back(cb_rs, R);
        mul_init(cb_rot, cb_sin, false);
        tile_regs_acquire();
        for (uint32_t j = 0; j < R; ++j) {
            mul_tiles(cb_rot, cb_sin, j, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < R; ++j) {
            pack_tile(j, cb_rs, j);
        }
        tile_regs_release();
        cb_push_back(cb_rs, R);
        cb_pop_front(cb_rot, R);
        // xc = x * cos
        cb_reserve_back(cb_xc, R);
        mul_init(cb_x, cb_cos, false);
        tile_regs_acquire();
        for (uint32_t j = 0; j < R; ++j) {
            mul_tiles(cb_x, cb_cos, j, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < R; ++j) {
            pack_tile(j, cb_xc, j);
        }
        tile_regs_release();
        cb_push_back(cb_xc, R);
        cb_pop_front(cb_x, R);
        cb_pop_front(cb_cos, R);
        cb_pop_front(cb_sin, R);
        // out = xc +/- rs
        cb_wait_front(cb_xc, R);
        cb_wait_front(cb_rs, R);
        cb_reserve_back(cb_out, R);
        if constexpr (NEG) {
            sub_init(cb_xc, cb_rs, false);
        } else {
            add_init(cb_xc, cb_rs, false);
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < R; ++j) {
            if constexpr (NEG) {
                sub_tiles(cb_xc, cb_rs, j, j, j);
            } else {
                add_tiles(cb_xc, cb_rs, j, j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < R; ++j) {
            pack_tile(j, cb_out, j);
        }
        tile_regs_release();
        cb_push_back(cb_out, R);
        cb_pop_front(cb_xc, R);
        cb_pop_front(cb_rs, R);
    }
}
