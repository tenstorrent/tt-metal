// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Prefix down matmul split over K (fused_sp_down.py): compute. h stays in its CB (k-major: tile (r, kl) at kl * Mt + r;
// chunks of KX are waited for cumulatively and popped at the end). The weights arrive in reads of UNIT tiles (column
// 2i over kg k tiles, then column 2i + 1), popped as they are consumed. Per column, the Mt output tiles accumulate over
// kg in fp32 DST (full sync: 8 fp32 tiles). Group 0 then adds the other groups' fp32 partials (SFPU) and packs
// bf16 for the writer; groups 1 and 2 pack their fp32 partial. At Mt > 7 (256 rows) group 0 first spills its sums to
// the fp32 partial-out CB (unused there) and adds in blocks of 7 rows (one DST tile left as scratch).
// Compile-time args: Mt, KX, UNIT, NG. Runtime args: kg, is_final
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t KX = get_compile_time_arg_val(1);
    constexpr uint32_t UNIT = get_compile_time_arg_val(2);
    constexpr uint32_t NG = get_compile_time_arg_val(3);
    const uint32_t kg = get_arg_val<uint32_t>(0);
    const uint32_t is_final = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_x = 0, cb_w = 1, cb_p = 3, cb_part = 4, cb_out = 16;
    constexpr bool SPILL = Mt + 1 > 8;  // full-sync fp32 DST holds 8 tiles
    constexpr uint32_t HB = 7;          // rows per add block in the spill path (+ 1 scratch tile)
    const uint32_t cb_dst = is_final ? cb_out : cb_part;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_dst);
    uint32_t x_ready = 0;            // h tiles known to be in
    uint32_t w_front = 0, w_av = 0;  // weight tiles popped, tiles waited for beyond them
    for (uint32_t c = 0; c < 2; ++c) {
        if (c > 0 && is_final) {
            reconfig_data_format(cb_p, cb_w, cb_p, cb_x);  // back from the fp32 partial add
        }
        matmul_block_init(cb_x, cb_w, 0, 1, Mt, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < kg; ++k) {
            const uint32_t t = c * kg + k;
            if (t >= w_front + w_av) {
                w_av += UNIT;
                cb_wait_front(cb_w, w_av);
            }
            if (x_ready < (k + 1) * Mt) {
                x_ready = (k / KX + 1) * KX * Mt;
                cb_wait_front(cb_x, x_ready);
            }
            matmul_block(cb_x, cb_w, k * Mt, t - w_front, 0, false, 1, Mt, 1);
            if (t + 1 - w_front == UNIT) {
                cb_pop_front(cb_w, UNIT);
                w_front += UNIT;
                w_av -= UNIT;
            }
        }
        if (is_final && SPILL) {
            // Mt + 1 > 8 fp32 DST tiles (256 rows): no scratch tile for the adds. Spill the Mt sums to cb_part (fp32,
            // unused by group 0's writer), then add the partials in blocks of HB rows, reloading the sums exactly
            tile_regs_commit();
            pack_reconfig_data_format(cb_part);
            cb_reserve_back(cb_part, Mt);
            tile_regs_wait();
            for (uint32_t r = 0; r < Mt; ++r) {
                pack_tile(r, cb_part);
            }
            tile_regs_release();
            cb_push_back(cb_part, Mt);
            cb_wait_front(cb_part, Mt);
            cb_wait_front(cb_p, (NG - 1) * Mt);
            pack_reconfig_data_format(cb_out);
            for (uint32_t r0 = 0; r0 < Mt; r0 += HB) {
                const uint32_t nb = Mt - r0 < HB ? Mt - r0 : HB;
                tile_regs_acquire();
                reconfig_data_format_srca(cb_part);
                copy_tile_to_dst_init_short(cb_part);
                for (uint32_t r = 0; r < nb; ++r) {
                    copy_tile(cb_part, r0 + r, r);
                }
                reconfig_data_format_srca(cb_p);
                copy_tile_to_dst_init_short(cb_p);
                add_binary_tile_init();
                for (uint32_t s = 0; s < NG - 1; ++s) {
                    for (uint32_t r = 0; r < nb; ++r) {
                        copy_tile(cb_p, s * Mt + r0 + r, HB);
                        add_binary_tile(r, HB, r);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(cb_dst, nb);
                tile_regs_wait();
                for (uint32_t r = 0; r < nb; ++r) {
                    pack_tile(r, cb_dst);
                }
                tile_regs_release();
                cb_push_back(cb_dst, nb);
            }
            cb_pop_front(cb_p, (NG - 1) * Mt);
            cb_pop_front(cb_part, Mt);
            continue;
        }
        if (is_final) {
            // exact fp32 adds on the SFPU (the partial CB unpacks straight to fp32 DST; an FPU add would round
            // both operands through the 19-bit source registers)
            reconfig_data_format_srca(cb_p);
            copy_tile_to_dst_init_short(cb_p);
            add_binary_tile_init();
            cb_wait_front(cb_p, (NG - 1) * Mt);
            for (uint32_t s = 0; s < NG - 1; ++s) {
                for (uint32_t r = 0; r < Mt; ++r) {
                    copy_tile(cb_p, s * Mt + r, Mt);
                    add_binary_tile(r, Mt, r);
                }
            }
            cb_pop_front(cb_p, (NG - 1) * Mt);
        }
        tile_regs_commit();
        pack_reconfig_data_format(cb_dst);
        cb_reserve_back(cb_dst, Mt);
        tile_regs_wait();
        for (uint32_t r = 0; r < Mt; ++r) {
            pack_tile(r, cb_dst);
        }
        tile_regs_release();
        cb_push_back(cb_dst, Mt);
    }
    cb_pop_front(cb_x, x_ready);
}
