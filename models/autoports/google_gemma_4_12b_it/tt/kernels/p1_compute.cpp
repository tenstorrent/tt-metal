// SPDX-License-Identifier: Apache-2.0
// Pre-attention worker compute (TRISC). This worker owns U "units"; a unit is a rope pair of output column tiles
// (a = tile j, b = tile j + head_dim/64) of one head of the per-chip QKV projection.
//   y      = x[TH, 120 tiles] x Wqkv[:, a], [:, b]                (input RMSNorm gamma folded into W; its 1/rms
//                                                                   cancels in the per-head norms below)
//   psum   = per touched head: sum over our tiles of rowsum(y^2)   -> every worker touching that head (fp32);
//   rinv   = per own head: rsqrt(sum of its workers' psums / hd + eps), added in worker order
//   zn     = y * rinv[head]
//   v kind : out = zn                                               (V: RMSNorm without weight)
//   q/k    : z = zn * gamma ; out_a = z_a*cos - z_b*sin ; out_b = z_b*cos + z_a*sin   (HF rotate_half rope)
//   kv     : (global layers, K = V projection) out = zn (as V), then the q/k path (as K)
// rinv tiles hold the row value in every column (sums come from a matmul with a ones tile): no broadcasts.
// Compile-time args: cb_x, cb_w, cb_y, cb_sq, cb_ones, cb_psum, cb_rinv, cb_gam, cb_cos, cb_sin, cb_z, cb_out,
//                    BT (ring block tiles), NH (heads of the layer kind), KTX, cb_slot, INV_HD_BITS, EPS_BITS
// Runtime args: U, NHT (touched heads), per unit: kind (0 q, 1 k, 2 v, 3 kv), head index, touched index; then NSL,
//               2 x (first slot, slots) per touched head
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_y = get_compile_time_arg_val(2);
constexpr uint32_t cb_sq = get_compile_time_arg_val(3);
constexpr uint32_t cb_ones = get_compile_time_arg_val(4);
constexpr uint32_t cb_psum = get_compile_time_arg_val(5);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(6);
constexpr uint32_t cb_gam = get_compile_time_arg_val(7);
constexpr uint32_t cb_cos = get_compile_time_arg_val(8);
constexpr uint32_t cb_sin = get_compile_time_arg_val(9);
constexpr uint32_t cb_z = get_compile_time_arg_val(10);
constexpr uint32_t cb_out = get_compile_time_arg_val(11);
constexpr uint32_t BT = get_compile_time_arg_val(12);
constexpr uint32_t NH = get_compile_time_arg_val(13);
constexpr uint32_t KTX = get_compile_time_arg_val(14);
constexpr uint32_t cb_slot = get_compile_time_arg_val(15);
constexpr uint32_t INV_HD_BITS = get_compile_time_arg_val(16);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(17);
constexpr uint32_t cb_kb = get_compile_time_arg_val(18);
constexpr uint32_t cb_q8 = get_compile_time_arg_val(19);
constexpr bool KVQ8 = get_compile_time_arg_val(20) != 0;
constexpr uint32_t MAXU = 4;

static uint32_t ri = 0;
static bool have = false;

FORCE_INLINE uint32_t wtile() {
    if (!have || ri == BT) {
        if (have) {
            cb_pop_front(cb_w, BT);
        }
        cb_wait_front(cb_w, BT);
        ri = 0;
        have = true;
    }
    return ri++;
}

FORCE_INLINE void pack_one(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t U = get_arg_val<uint32_t>(a++);
    const uint32_t NHT = get_arg_val<uint32_t>(a++);
    uint32_t kind[MAXU], hidx[MAXU], tidx[MAXU];
    for (uint32_t u = 0; u < U; ++u) {
        kind[u] = get_arg_val<uint32_t>(a++);
        hidx[u] = get_arg_val<uint32_t>(a++);
        tidx[u] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t NSL = get_arg_val<uint32_t>(a++);
    uint32_t s0[2], sn[2];  // per touched head: first slot, number of partial sums
    for (uint32_t t = 0; t < 2; ++t) {
        s0[t] = get_arg_val<uint32_t>(a++);
        sn[t] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t NT = 2 * U;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_y);

    // ---- projection: 2 tiles per unit, K = 120
    {
        DeviceZoneScopedN("P1-WX");
        cb_wait_front(cb_x, KTX);
    }
    {
        DeviceZoneScopedN("P1-MM");
        reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
        pack_reconfig_data_format(cb_y);
        matmul_init(cb_x, cb_w);
        for (uint32_t t = 0; t < NT; ++t) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < KTX; ++k) {
                matmul_tiles(cb_x, cb_w, k, wtile(), 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, cb_y);
            tile_regs_release();
        }
        if (have && ri == BT) {
            cb_pop_front(cb_w, BT);
            have = false;
        }
        cb_pop_front(cb_x, KTX);
    }

    // ---- squares and per-head partial sums of squares
    cb_wait_front(cb_y, NT);
    reconfig_data_format_srca(cb_y);
    pack_reconfig_data_format(cb_sq);
    copy_init(cb_y);
    square_tile_init();
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        copy_tile(cb_y, t, 0);
        square_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, cb_sq);
        tile_regs_release();
    }
    cb_wait_front(cb_sq, NT);
    reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
    pack_reconfig_data_format(cb_psum);
    matmul_init(cb_sq, cb_ones);
    for (uint32_t h = 0; h < NHT; ++h) {
        tile_regs_acquire();
        for (uint32_t u = 0; u < U; ++u) {
            if (tidx[u] == h) {
                matmul_tiles(cb_sq, cb_ones, 2 * u, 0, 0);
                matmul_tiles(cb_sq, cb_ones, 2 * u + 1, 0, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, cb_psum);
        tile_regs_release();
    }
    cb_pop_front(cb_sq, NT);

    // ---- normalize, gamma, rope
    {
        // this worker's heads: rinv = rsqrt(sum of the partial sums / head_dim + eps), slots added in worker order
        DeviceZoneScopedN("P1-WRINV");
        cb_wait_front(cb_slot, NSL);
        reconfig_data_format(cb_slot, cb_slot);  // copy (srcA) and add_reuse_dest (srcB) read the fp32 slots
        pack_reconfig_data_format(cb_rinv);
        for (uint32_t t = 0; t < NHT; ++t) {
            tile_regs_acquire();
            copy_init(cb_slot);
            copy_tile(cb_slot, s0[t], 0);
            if (sn[t] > 1) {
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_slot);
                for (uint32_t i = 1; i < sn[t]; ++i) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_slot, s0[t] + i, 0);
                }
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_HD_BITS);
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, cb_rinv);
            tile_regs_release();
        }
        cb_pop_front(cb_slot, NSL);
        cb_wait_front(cb_rinv, NHT);
    }
    DeviceZoneScopedN("P1-ROPE");
    cb_wait_front(cb_gam, NT);
    cb_wait_front(cb_cos, U);
    cb_wait_front(cb_sin, U);
    for (uint32_t u = 0; u < U; ++u) {
        const uint32_t ia = 2 * u, ib = 2 * u + 1, h = tidx[u];  // rinv tile of the unit's head
        tile_regs_acquire();
        reconfig_data_format(cb_y, cb_rinv);
        mul_init(cb_y, cb_rinv);
        mul_tiles(cb_y, cb_rinv, ia, h, 0);
        mul_tiles(cb_y, cb_rinv, ib, h, 1);
        const bool v_out = kind[u] >= 2;
        const bool k_out = kind[u] != 2;
        // k/v tiles go through cb_kb (same bf16 bytes as cb_out) when their bfp8 copies are needed, see below
        const uint32_t ocb = (KVQ8 && kind[u] != 0) ? cb_kb : cb_out;
        if (k_out) {
            if (v_out) {
                // keep the unweighted copy for V before applying gamma
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_one(0, ocb);
                pack_one(1, ocb);
                tile_regs_release();
                tile_regs_acquire();
                mul_tiles(cb_y, cb_rinv, ia, h, 0);
                mul_tiles(cb_y, cb_rinv, ib, h, 1);
            }
            reconfig_data_format_srcb(cb_gam);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gam);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gam, ia, 0);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gam, ib, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_z);
            pack_one(0, cb_z);
            pack_one(1, cb_z);
            tile_regs_release();

            cb_wait_front(cb_z, 2);
            reconfig_data_format(cb_z, cb_cos);
            pack_reconfig_data_format(cb_out);
            // out_a = z_a*cos - z_b*sin
            tile_regs_acquire();
            mul_init(cb_z, cb_cos);
            mul_tiles(cb_z, cb_cos, 0, u, 0);
            mul_tiles(cb_z, cb_sin, 1, u, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, ocb);
            tile_regs_release();
            // out_b = z_b*cos + z_a*sin
            tile_regs_acquire();
            mul_init(cb_z, cb_cos);
            mul_tiles(cb_z, cb_cos, 1, u, 0);
            mul_tiles(cb_z, cb_sin, 0, u, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, ocb);
            tile_regs_release();
            cb_pop_front(cb_z, 2);
        } else {
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            pack_one(0, ocb);
            pack_one(1, ocb);
            tile_regs_release();
        }
        if constexpr (KVQ8) {
            // copy each bf16 k/v tile back into DEST and pack it twice: the bf16 output (identical bytes) and its
            // bfp8_b copy. Quantizing the bf16-rounded values, as paged_update_cache's packer does, keeps the cache
            // rows bit-identical to the stock update.
            if (kind[u] != 0) {
                const uint32_t n = kind[u] == 3 ? 4 : 2;
                cb_wait_front(cb_kb, n);
                reconfig_data_format_srca(cb_kb);
                copy_init(cb_kb);
                for (uint32_t t = 0; t < n; ++t) {
                    tile_regs_acquire();
                    copy_tile(cb_kb, t, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_out);
                    pack_one(0, cb_out);
                    pack_reconfig_data_format(cb_q8);
                    pack_one(0, cb_q8);
                    tile_regs_release();
                }
                cb_pop_front(cb_kb, n);
                pack_reconfig_data_format(cb_out);
            }
        }
    }
    cb_pop_front(cb_y, NT);
    cb_pop_front(cb_rinv, NHT);
    cb_pop_front(cb_gam, NT);
    cb_pop_front(cb_cos, U);
    cb_pop_front(cb_sin, U);
}
