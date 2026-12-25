// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Consumer of the weight stream: every layer's five matmul phases against fixed activations (CB 0, 208 tiles); the last
// layer's outputs stay in CB 4 (31 tiles: qkvg 3, o 8, gate 6, up 6, down 8). MATH = 0: only frees the ring.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/ring.hpp"
constexpr uint32_t LAYERS = get_compile_time_arg_val(0), MATH = get_compile_time_arg_val(1);
constexpr uint32_t UA = get_compile_time_arg_val(2), UM = get_compile_time_arg_val(3);  // ring units per group
constexpr uint32_t IN = 0, RING = 1, WA = 2, WM = 3, OUT = 4;

template <uint32_t W, uint32_t U, uint32_t K, uint32_t C>
void phase() {
    constexpr uint32_t KG = 24 / C;
    if constexpr (MATH) {
        reconfig_data_format(W, IN);
        matmul_block_init(IN, W, 0, C, 1, KG);
        tile_regs_acquire();
    }
    for (uint32_t k = 0; k < K; k += KG) {
        ring::front<RING>(W, U);
        if constexpr (MATH) {
            for (uint32_t j = 0; j < KG && k + j < K; ++j) {
                matmul_block(IN, W, k + j, j * C, 0, 0, C, 1, KG);
            }
        }
        ring::pop<RING>(U);
    }
    if constexpr (MATH) {
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < C; ++i) {
            pack_tile(i, OUT);
        }
        tile_regs_release();
    }
}
void kernel_main() {
    const uint32_t res = get_arg_val<uint32_t>(0), qkvg = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(IN, WA, OUT);
    cb_reserve_back(IN, 208);
    cb_push_back(IN, 208);
    cb_wait_front(IN, 208);
    PACK((reinterpret_cast<volatile uint32_t*>(res)[2] = (uint32_t)ckernel::read_wall_clock()));
    for (uint32_t l = 0; l < LAYERS; ++l) {
        if (l) {
            cb_wait_front(OUT, 31);
            cb_pop_front(OUT, 31);
        }
        cb_reserve_back(OUT, 31);
        if (qkvg) {
            phase<WA, UA, 208, 3>();
        } else if constexpr (MATH) {  // streams 24, 25 have no qkvg columns: keep the output layout
            tile_regs_acquire();
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 3; ++i) {
                pack_tile(i, OUT);
            }
            tile_regs_release();
        }
        phase<WA, UA, 32, 8>();
        phase<WM, UM, 208, 6>();
        phase<WM, UM, 208, 6>();
        phase<WM, UM, 156, 8>();
        cb_push_back(OUT, 31);
    }
    PACK(({ tensix_sync(); reinterpret_cast<volatile uint32_t*>(res)[3] = (uint32_t)ckernel::read_wall_clock(); }));
}
