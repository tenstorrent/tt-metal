// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"

namespace ct2_sfpu {
#ifdef TRISC_MATH
// Schraudolph 3-instr exp(-x) + Blackhole 1-instr approx_recip(1+e):
// Direct exp(-x) in uint16 [0, 64512] -> ZERO abs, ZERO copysgn, ZERO +0.5f, 18 instr/pair!
inline void init_gate_poly() {
    sfpi::vConstFloatPrgm0 = -369.329925537109375f;  // -256 / ln(2)
    sfpi::vConstFloatPrgm1 = 32498.0f;               // centered Schraudolph bias
    sfpi::vConstFloatPrgm2 = 0.99609375f;            // centers Blackhole approx_recip truncation bias
}

template <bool IS_GLU>
inline void calculate_gate_act() {
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];

        sfpi::vFloat v0 = sfpi::vConstFloatPrgm0 * x0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat v1 = sfpi::vConstFloatPrgm0 * x1 + sfpi::vConstFloatPrgm1;
        sfpi::vUInt u0 = sfpi::convert<sfpi::vUInt16>(v0, sfpi::RoundMode::Nearest);
        sfpi::vUInt u1 = sfpi::convert<sfpi::vUInt16>(v1, sfpi::RoundMode::Nearest);
        sfpi::vFloat e0 = sfpi::as<sfpi::vFloat>(sfpi::shft(u0, 15));
        sfpi::vFloat e1 = sfpi::as<sfpi::vFloat>(sfpi::shft(u1, 15));

        sfpi::vFloat s0 = sfpi::approx_recip(e0 + sfpi::vConstFloatPrgm2);
        sfpi::vFloat s1 = sfpi::approx_recip(e1 + sfpi::vConstFloatPrgm2);

        if constexpr (!IS_GLU) {
            s0 = s0 * x0;
            s1 = s1 * x1;
        }
        sfpi::dst_reg[0] = s0;
        sfpi::dst_reg[1] = s1;
        sfpi::dst_reg += 2;
    }
}
#endif

ALWI void gate_act_init() {
    MATH((init_gate_poly()));
}

template <bool IS_GLU>
ALWI void gate_act_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(calculate_gate_act<IS_GLU>, idst, VectorMode::RC)));
}
}  // namespace ct2_sfpu

void kernel_main() {
    const uint32_t tile_count = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_g_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_u_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out_id = get_compile_time_arg_val(2);
    constexpr uint32_t blk = get_compile_time_arg_val(3);
    constexpr uint32_t is_glu = get_compile_time_arg_val(4);  // 0 = silu(g)*u, 1 = sigmoid(g)*u
    constexpr uint32_t has_bias = get_compile_time_arg_val(5);
    constexpr uint32_t cb_bg_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_bu_id = get_compile_time_arg_val(7);
    constexpr uint32_t bias_period = get_compile_time_arg_val(8);
    constexpr uint32_t cb_u2_id = get_compile_time_arg_val(9);
    constexpr uint32_t out_bfp8 = get_compile_time_arg_val(10);
    constexpr uint32_t in_bfp8 = get_compile_time_arg_val(11);
    constexpr uint32_t direct_l1 = get_compile_time_arg_val(12);
    constexpr uint32_t in_tile_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(14);

    CircularBuffer cb_g(cb_g_id);
    CircularBuffer cb_u(cb_u_id);
    CircularBuffer cb_out(cb_out_id);

    if constexpr (has_bias == 1) {
        // Single-bias (bg-only) blk=8 path: single acquire, FPU mul_reuse_dest<DEST_TO_SRCA>(cb_u), ZERO pack_reconfig!
        CircularBuffer cb_bg(cb_bg_id);
        compute_kernel_hw_startup(cb_g_id, cb_bg_id, cb_out_id);
        ct2_sfpu::gate_act_init();
        cb_bg.wait_front(bias_period);
        uint32_t bslot = 0;
        uint32_t t = 0;
        while (t < tile_count) {
            const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
            cb_g.wait_front(n);
            cb_u.wait_front(n);
            cb_out.reserve_back(n);

            uint32_t s[8];
            for (uint32_t k = 0; k < n; ++k) {
                s[k] = bslot;
                if (++bslot == bias_period) {
                    bslot = 0;
                }
            }

            tile_regs_acquire();
            if constexpr (in_bfp8 != 0) {
                if (t > 0) {
                    reconfig_data_format_srcb_skip_int8(cb_bg_id);
                }
            }
            add_bcast_rows_init(cb_g_id, cb_bg_id);
            for (uint32_t k = 0; k < n; ++k) {
                add_tiles_bcast_rows(cb_g_id, cb_bg_id, k, s[k], k);
            }
            for (uint32_t k = 0; k < n; ++k) {
                ct2_sfpu::gate_act_tile<is_glu != 0>(k);
            }
            if constexpr (in_bfp8 != 0) {
                reconfig_data_format_srcb_skip_int8(cb_u_id);
            }
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u_id);
            for (uint32_t k = 0; k < n; ++k) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u_id, k, k);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile(k, cb_out_id);
            }
            tile_regs_release();

            cb_out.push_back(n);
            cb_g.pop_front(n);
            cb_u.pop_front(n);
            t += n;
        }
        cb_bg.pop_front(bias_period);
        return;
    }

    if constexpr (has_bias == 2) {
        // Dual-bias blk=8 SyncHalf pipeline:
        //   Bank 0: u2 = u + bu -> packed to Float16_b cb_u2 IN PARALLEL with Bank 1 SFPU!
        //   Bank 1: dst = gate_act(g + bg) * u2 (FPU mul_reuse_dest<DEST_TO_SRCA>) -> cb_out!
        //   SrcA is ALWAYS in_df (Bfp8_b), SrcB is ALWAYS Float16_b (cb_bu/cb_bg/cb_u2) -> ZERO unpacker reconfigs!
        CircularBuffer cb_bg(cb_bg_id);
        CircularBuffer cb_bu(cb_bu_id);
        CircularBuffer cb_u2(cb_u2_id);
        compute_kernel_hw_startup(cb_u_id, cb_bu_id, cb_u2_id);
        ct2_sfpu::gate_act_init();
        cb_bg.wait_front(bias_period);
        cb_bu.wait_front(bias_period);
        uint32_t bslot = 0;
        uint32_t t = 0;
        while (t < tile_count) {
            const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
            cb_g.wait_front(n);
            cb_u.wait_front(n);
            cb_out.reserve_back(n);
            cb_u2.reserve_back(n);

            uint32_t s[8];
            for (uint32_t k = 0; k < n; ++k) {
                s[k] = bslot;
                if (++bslot == bias_period) {
                    bslot = 0;
                }
            }

            // Pass 1 (Bank 0): u2 = u + bu -> cb_u2 (packs concurrently with Pass 2 SFPU!)
            add_bcast_rows_init(cb_u_id, cb_bu_id);
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                add_tiles_bcast_rows(cb_u_id, cb_bu_id, k, s[k], k);
            }
            tile_regs_commit();

            tile_regs_wait();
            if constexpr (out_bfp8 != 0) {
                if (t > 0) {
                    pack_reconfig_data_format(cb_u2_id);
                }
            }
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile(k, cb_u2_id);
            }
            tile_regs_release();
            cb_u2.push_back(n);

            // Pass 2 (Bank 1): dst = gate_act(g + bg) * u2 -> cb_out
            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                add_tiles_bcast_rows(cb_g_id, cb_bg_id, k, s[k], k);
            }
            for (uint32_t k = 0; k < n; ++k) {
                ct2_sfpu::gate_act_tile<is_glu != 0>(k);
            }
            cb_u2.wait_front(n);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u2_id);
            for (uint32_t k = 0; k < n; ++k) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u2_id, k, k);
            }
            tile_regs_commit();

            tile_regs_wait();
            if constexpr (out_bfp8 != 0) {
                pack_reconfig_data_format(cb_out_id);
            }
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile(k, cb_out_id);
            }
            tile_regs_release();

            cb_u2.pop_front(n);
            cb_out.push_back(n);
            cb_g.pop_front(n);
            cb_u.pop_front(n);
            t += n;
        }
        cb_bg.pop_front(bias_period);
        cb_bu.pop_front(bias_period);
        return;
    }

    compute_kernel_hw_startup(cb_g_id, cb_u_id, cb_out_id);
    ct2_sfpu::gate_act_init();

    if constexpr (direct_l1 != 0) {
        // Zero-copy direct L1 path: unpack directly from interleaved L1 banks of g & u,
        // pack directly to interleaved L1 bank of out (safe even in-place because tile_regs_wait()
        // strictly follows UNPACK+MATH completion for the same block!). Zero reader/writer/NoC!
        const uint32_t g_l1_16b = get_arg_val<uint32_t>(1) >> 4;
        const uint32_t u_l1_16b = get_arg_val<uint32_t>(2) >> 4;
        const uint32_t out_l1_16b = get_arg_val<uint32_t>(3) >> 4;
        constexpr uint32_t in_pg_16b = in_tile_bytes >> 4;
        constexpr uint32_t out_pg_16b = out_tile_bytes >> 4;
        UNPACK({
            get_local_cb_interface(get_operand_id(cb_g_id)).fifo_rd_ptr = g_l1_16b;
            get_local_cb_interface(get_operand_id(cb_g_id)).fifo_limit = 0xFFFFFFFFu;
            get_local_cb_interface(get_operand_id(cb_g_id)).fifo_size = 0xFFFFFFF0u;
            get_local_cb_interface(get_operand_id(cb_g_id)).fifo_page_size = in_pg_16b;
            get_local_cb_interface(get_operand_id(cb_u_id)).fifo_rd_ptr = u_l1_16b;
            get_local_cb_interface(get_operand_id(cb_u_id)).fifo_limit = 0xFFFFFFFFu;
            get_local_cb_interface(get_operand_id(cb_u_id)).fifo_size = 0xFFFFFFF0u;
            get_local_cb_interface(get_operand_id(cb_u_id)).fifo_page_size = in_pg_16b;
        });
        PACK({
            get_local_cb_interface(get_output_id(cb_out_id)).fifo_wr_ptr = out_l1_16b;
            get_local_cb_interface(get_output_id(cb_out_id)).fifo_limit = 0xFFFFFFFFu;
            get_local_cb_interface(get_output_id(cb_out_id)).fifo_size = 0xFFFFFFF0u;
            get_local_cb_interface(get_output_id(cb_out_id)).fifo_page_size = out_pg_16b;
        });

        if constexpr (is_glu == 2) {
            mul_init(cb_g_id, cb_u_id);
            uint32_t t = 0;
            while (t < tile_count) {
                const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
                tile_regs_acquire();
                for (uint32_t k = 0; k < n; ++k) {
                    mul_tiles(cb_g_id, cb_u_id, k, k, k);
                }
                tile_regs_commit();
                UNPACK({
                    get_local_cb_interface(get_operand_id(cb_g_id)).fifo_rd_ptr += n * in_pg_16b;
                    get_local_cb_interface(get_operand_id(cb_u_id)).fifo_rd_ptr += n * in_pg_16b;
                });

                tile_regs_wait();
                for (uint32_t k = 0; k < n; ++k) {
                    pack_tile<true>(k, cb_out_id, k);
                }
                PACK({ get_local_cb_interface(get_output_id(cb_out_id)).fifo_wr_ptr += n * out_pg_16b; });
                tile_regs_release();
                t += n;
            }
            return;
        }

        uint32_t t = 0;
        while (t < tile_count) {
            const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
            tile_regs_acquire();
            copy_init(cb_g_id);
            for (uint32_t k = 0; k < n; ++k) {
                copy_tile(cb_g_id, k, k);
            }
            for (uint32_t k = 0; k < n; ++k) {
                ct2_sfpu::gate_act_tile<is_glu != 0>(k);
            }
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u_id);
            for (uint32_t k = 0; k < n; ++k) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u_id, k, k);
            }
            tile_regs_commit();
            UNPACK({
                get_local_cb_interface(get_operand_id(cb_g_id)).fifo_rd_ptr += n * in_pg_16b;
                get_local_cb_interface(get_operand_id(cb_u_id)).fifo_rd_ptr += n * in_pg_16b;
            });

            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile<true>(k, cb_out_id, k);
            }
            PACK({ get_local_cb_interface(get_output_id(cb_out_id)).fifo_wr_ptr += n * out_pg_16b; });
            tile_regs_release();
            t += n;
        }
        return;
    }

    if constexpr (is_glu == 2) {
        mul_init(cb_g_id, cb_u_id);
        uint32_t t = 0;
        while (t < tile_count) {
            const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
            cb_g.wait_front(n);
            cb_u.wait_front(n);
            cb_out.reserve_back(n);

            tile_regs_acquire();
            for (uint32_t k = 0; k < n; ++k) {
                mul_tiles(cb_g_id, cb_u_id, k, k, k);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t k = 0; k < n; ++k) {
                pack_tile(k, cb_out_id);
            }
            tile_regs_release();

            cb_out.push_back(n);
            cb_g.pop_front(n);
            cb_u.pop_front(n);
            t += n;
        }
        return;
    }

    uint32_t t = 0;
    while (t < tile_count) {
        const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
        cb_g.wait_front(n);
        cb_u.wait_front(n);
        cb_out.reserve_back(n);

        // With fp32_dest_acc_en=false, we have 8 BF16 DST regs -> process all n <= 8 tiles in ONE acquire!
        tile_regs_acquire();
        copy_init(cb_g_id);
        for (uint32_t k = 0; k < n; ++k) {
            copy_tile(cb_g_id, k, k);
        }
        for (uint32_t k = 0; k < n; ++k) {
            ct2_sfpu::gate_act_tile<is_glu != 0>(k);
        }
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u_id);
        for (uint32_t k = 0; k < n; ++k) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_u_id, k, k);
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile(k, cb_out_id);
        }
        tile_regs_release();

        cb_out.push_back(n);
        cb_g.pop_front(n);
        cb_u.pop_front(n);
        t += n;
    }
}
