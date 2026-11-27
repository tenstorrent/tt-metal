// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// kwalk_issue_rate isolated K-walk bench (compute only, operands resident in L1, no NoC). Mirrors one K-delivery of
// g1_minimal_matmul_split's kw::matmul_accumulate_interm: for every (m, n) subblock pass, acquire DEST, `inner` K
// steps of (unpack ct x rt, math), pack the subblock into the fp32 partials block with packer L1 accumulation. The
// delivery is repeated `reps` times (L1 acc from rep 1 on): out = reps * (A @ B).
// Variant: KV define (see kwalk_variants.hpp).

#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/kwalk_issue_rate/kernels/kwalk_variants.hpp"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t inner = get_compile_time_arg_val(2);
    constexpr uint32_t reps = get_compile_time_arg_val(3);
    constexpr uint32_t sb_h = get_compile_time_arg_val(4);
    constexpr uint32_t sb_w = get_compile_time_arg_val(5);
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_out = 16;
    constexpr uint32_t a_tiles = Mt * inner, b_tiles = inner * Nt, out_tiles = Mt * Nt;

    cb_reserve_back(cb_a, a_tiles);
    cb_push_back(cb_a, a_tiles);
    cb_reserve_back(cb_b, b_tiles);
    cb_push_back(cb_b, b_tiles);
    cb_wait_front(cb_a, a_tiles);
    cb_wait_front(cb_b, b_tiles);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_out);
    if constexpr (kv::variant == 5) {
        matmul_block_init<true>(cb_a, cb_b, 0, sb_w, sb_h, inner);
    } else {
        matmul_block_init(cb_a, cb_b, 0, sb_w, sb_h, inner);
        MATH((kv::rearm<sb_h, sb_w>(cb_a, cb_b)));
    }
    if constexpr (kv::abl_unpack) {
        UNPACK((llk_unpack_AB_matmul_init(cb_a, cb_b, 0, 1, 1, inner)));
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_reserve_back(cb_out, out_tiles);

    for (uint32_t rep = 0; rep < reps; ++rep) {
        if (rep == 1) {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }
        for (uint32_t m = 0; m < Mt / sb_h; ++m) {
            for (uint32_t n = 0; n < Nt / sb_w; ++n) {
                const uint32_t a0 = m * sb_h * inner;
                const uint32_t b0 = n * sb_w;
                tile_regs_acquire();
                if constexpr (kv::variant == 5) {
                    matmul_block_k<true>(cb_a, cb_b, a0, b0, 0, 0, sb_w, sb_h, inner, inner, Nt);
                } else {
                    MATH((kv::pass_begin<sb_h, sb_w>(cb_a, cb_b)));
                    for (uint32_t k = 0; k < inner; ++k) {
                        if constexpr (kv::abl_unpack) {
                            if (rep == 0 && m == 0 && n == 0 && k == 0) {
                                UNPACK((llk_unpack_AB_matmul(cb_a, cb_b, 0, 0, 1, 1, inner)));
                            }
                        } else {
                            UNPACK((llk_unpack_AB_matmul(cb_a, cb_b, a0 + k, b0 + k * Nt, sb_w, sb_h, inner)));
                        }
                        MATH((kv::math_call<sb_h, sb_w>(cb_a, cb_b)));
                    }
                }
                if constexpr (kv::variant == 9) {
                    MATH((kv::commit_nostall()));
                } else {
                    tile_regs_commit();
                }
                tile_regs_wait();
                const uint32_t base = m * sb_h * Nt + n * sb_w;
                for (uint32_t r = 0; r < sb_h; ++r) {
                    for (uint32_t c = 0; c < sb_w; ++c) {
                        pack_tile<true>(r * sb_w + c, cb_out, base + r * Nt + c);
                    }
                }
                tile_regs_release();
            }
        }
    }
    MATH((kv::finish()));
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_push_back(cb_out, out_tiles);
    cb_pop_front(cb_a, a_tiles);
    cb_pop_front(cb_b, b_tiles);
}
