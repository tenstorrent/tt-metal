// SPDX-License-Identifier: Apache-2.0
// Routed-expert decode stage (NemoChonk latent shortcut MoE), reusable inside a fused program.
//
// One "expert worker" core owns one chip-local hidden tile h (32 of the 1024 hidden units of every expert on this
// chip) and runs, for each of the NE selected experts e (ids from the route record):
//   a   = w_e * relu(16 tanh((x @ W1_e[h]^T) / 16))^2        x [1, 768] latent (24 tiles of [1,32])     -> [1, 32]
//   y  += a @ W2_e[:, h]^T                                  y [1, 768] fp32 partial (24 tiles of [1,32])
// The routing weight is folded into a, so y is already the weighted sum over experts; the sum over the 32 hidden
// tiles (32 worker cores) and over the 4 chips is the combine stage's job.
//
// Weight layout (tt/moe/layout.py): bank b holds hidden tiles 4b..4b+3; expert e's unit for hidden tile 4b+j is
// 48 contiguous bfp8_b tiles (24 w1 [N=hidden, K=latent] tiles, then 24 w2 [N=latent, K=hidden] tiles), stored
// [N, K] and multiplied with in1 transpose, at  base + e * expert_stride + j * unit_bytes  in bank b.
//
// Route record (L1, written by the router stage / test reader): uint32 ids[16] then fp32 weights[16] (128 B);
// only the first NE entries are used.
//
// Interfaces (all CB ids explicit):
//   NCRISC  expert_reader<...>(args)    streams the NE units into cb_w (48 tiles per expert, 2 experts in flight)
//   TRISC   expert_compute<...>()       consumes cb_x (24 tiles, not popped), cb_route (1 page, not popped), cb_w;
//                                       pushes cb_y (24 fp32 [1,32] tiles) once, after the last expert
#pragma once

#include <cstdint>

namespace nemo_moe {

constexpr uint32_t UNIT_TILES = 48;
constexpr uint32_t K_TILES = 24;    // latent 768
constexpr uint32_t OUT_TILES = 24;  // latent 768
constexpr uint32_t ROUTE_IDS = 0;   // uint32 offset of ids in the route record
constexpr uint32_t ROUTE_WTS = 16;  // uint32 offset of fp32 weights

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)

// Streams NE expert units from DRAM bank `bank_id` into cb_w. tile_bytes = 1088 (bfp8_b) or 576 (bfp4_b).
// pkt_tiles = tiles per NOC packet (<= 16 KB), must divide 48. cb_w must hold a multiple of 48 tiles, >= 96.
template <uint32_t cb_w, uint32_t tile_bytes, uint32_t pkt_tiles, uint32_t cb_w_tiles, uint32_t U = 1>
FORCE_INLINE void expert_reader(
    uint32_t bank_id, uint32_t w_base, uint32_t unit_offset, uint32_t expert_stride,
    volatile tt_l1_ptr uint32_t* ids, uint32_t ne) {
    constexpr uint32_t BLK = U * UNIT_TILES;  // tiles per expert on this worker
    static_assert(BLK % pkt_tiles == 0, "packet must divide the block");
    static_assert(cb_w_tiles % BLK == 0 && cb_w_tiles >= 2 * BLK, "cb_w: whole blocks, >= 2");
    constexpr uint32_t pkt_bytes = pkt_tiles * tile_bytes;
    constexpr uint32_t n_pkts = BLK / pkt_tiles;
    constexpr uint32_t unit_bytes = BLK * tile_bytes;

    uint64_t bank_noc = get_noc_addr_from_bank_id<true>(bank_id, w_base);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(bank_noc, pkt_bytes, 0);

    cb_reserve_back(cb_w, BLK);
    const uint32_t cb_base = get_write_ptr(cb_w);
    const uint32_t cb_end = cb_base + cb_w_tiles * tile_bytes;
    uint32_t wr = cb_base;
    for (uint32_t i = 0; i < ne; ++i) {
        const uint32_t trid = (i & 1) + 1;
        if (i > 0) {
            // room for unit i-1 (in flight, not yet pushed) and unit i
            cb_reserve_back(cb_w, 2 * BLK);
        }
        uint32_t src = ids[ROUTE_IDS + i] * expert_stride + unit_offset;
        noc_async_read_set_trid(trid);
        uint32_t dst = wr;
        for (uint32_t p = 0; p < n_pkts; ++p) {
            noc_async_read_one_packet_with_state_with_trid((uint32_t)bank_noc, src, dst, trid);
            src += pkt_bytes;
            dst += pkt_bytes;
        }
        wr += unit_bytes;
        if (wr >= cb_end) {
            wr = cb_base;
        }
        if (i > 0) {
            noc_async_read_barrier_with_trid(((i - 1) & 1) + 1);
            cb_push_back(cb_w, BLK);
        }
    }
    if (ne > 0) {
        noc_async_read_barrier_with_trid(((ne - 1) & 1) + 1);
        cb_push_back(cb_w, BLK);
    }
}

#endif  // NCRISC / BRISC

}  // namespace nemo_moe

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/eltwise_unary/softcap.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_tanh.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
// a = scale * relu(16 tanh(x / 16))^2, scale = routing weight (fp32 bits). Same tanh polynomial as softcap_tile.
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_nemo_moe_act(std::uint32_t scale_bits) {
    sfpi::vFloat scale = Converter::as_float(scale_bits);
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat t = _sfpu_tanh_polynomial_(sfpi::dst_reg[0] * 0.0625f) * 16.0f;
        v_if(t < 0.0f) { t = 0.0f; }
        v_endif;
        sfpi::vFloat r = t * t * scale;
#ifdef NEMO_MOE_ACT_RND
        // LoFi feeds srcB with fewer mantissa bits than bf16 and truncates; rounding a (>= 0) to 6 explicit mantissa
        // bits here (round half up) makes that truncation exact and removes its systematic shrink.
        {
            sfpi::vInt b = sfpi::reinterpret<sfpi::vInt>(r);
            b = (b + 0x10000) & sfpi::vInt(-131072);  // 0xFFFE0000
            r = sfpi::reinterpret<sfpi::vFloat>(b);
        }
#endif
        if constexpr (!is_fp32_dest_acc_en) {
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace nemo_moe {
using namespace ckernel;

constexpr auto MM_LAYOUT = CustomMmDestLayout::Compact;  // 16 DEST rows per [1,32] output tile

// cb_x: 24 bf16 [1,32] tiles (latent), cb_w: bfp8_b/bfp4_b [32,32] tiles, cb_route: 1 page (route record),
// cb_a: bf16 [1,32] scratch (>= 1 tile), cb_y: fp32 [1,32], 24 tiles.
template <uint32_t cb_x, uint32_t cb_w, uint32_t cb_route, uint32_t cb_a, uint32_t cb_y, uint32_t U = 1>
ALWI void expert_compute(uint32_t ne) {
    constexpr uint32_t HALF = OUT_TILES / 2;  // 12 fp32 output tiles per DEST half
    constexpr uint32_t BLK = U * UNIT_TILES;
    cb_wait_front(cb_x, K_TILES);
    cb_wait_front(cb_route, 1);
    cb_reserve_back(cb_y, OUT_TILES);
    for (uint32_t i = 0; i < ne; ++i) {
        const uint32_t w_bits = read_tile_value(cb_route, 0, ROUTE_WTS + i);
        cb_wait_front(cb_w, BLK);
        // ---- w1 per unit: [1,768] x W1_h^T -> [1,32], activation, routing weight -> cb_a[u]
        reconfig_data_format(cb_w, cb_x);
        pack_reconfig_data_format(cb_a);
        cb_reserve_back(cb_a, U);
        for (uint32_t u = 0; u < U; ++u) {
            custom_mm_block_init_short<true, MM_LAYOUT>(cb_x, cb_w, cb_a, 1);
            tile_regs_acquire();
            custom_mm_block<MM_LAYOUT>(cb_x, cb_w, 0, u * UNIT_TILES, 0, K_TILES, 1);
            MATH(SFPU_UNARY_INIT(softcap));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::calculate_nemo_moe_act<DST_ACCUM_MODE, 8>, 0, VectorMode::R, w_bits)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_a, u);
            tile_regs_release();
        }
        cb_push_back(cb_a, U);
        // ---- w2: sum_u a_u x W2_u^T -> [1,768] partial (DEST accumulates over units), L1-accumulated over experts
        cb_wait_front(cb_a, U);
        reconfig_data_format(cb_w, cb_a);
        pack_reconfig_data_format(cb_y);
        custom_mm_block_init_short<true, MM_LAYOUT>(cb_a, cb_w, cb_y, HALF);
        pack_reconfig_l1_acc(i > 0 ? 1 : 0);
        for (uint32_t hf = 0; hf < 2; ++hf) {
            tile_regs_acquire();
            for (uint32_t u = 0; u < U; ++u) {
                custom_mm_block<MM_LAYOUT>(cb_a, cb_w, u, u * UNIT_TILES + K_TILES + hf * HALF, 0, 1, HALF);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < HALF; ++t) {
                pack_tile<true>(t, cb_y, hf * HALF + t);
            }
            tile_regs_release();
        }
        pack_reconfig_l1_acc(0);
        cb_pop_front(cb_a, U);
        cb_pop_front(cb_w, BLK);
    }
    cb_push_back(cb_y, OUT_TILES);
}

}  // namespace nemo_moe
#endif  // TRISC
