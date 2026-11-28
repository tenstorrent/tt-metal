// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A-cell reader (NCRISC / NoC0).
//   positions: kv read on device every call -> the k rotation o_t, handed to compute through cb_meta
//   pass 1: this cell's hidden band (R rows x Kt_a, K-blocks of kb_a) from DRAM, wk K-blocks by multicast
//   pass 2: the resident band re-pushed (credit only: capacity == band, so the ring wraps onto the same pages),
//           weights_proj K-blocks by multicast
//   fin-k rows: gamma, beta, the 1/128 reduce scaler; rope_hadamard: the rows' cos / sin table rows (on-device
//               positions) and the multicast rotation + trans_matrix (received by every cell, kept by fin-k cells)
// An idle cell (no rows) only acknowledges the multicast rounds.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "indexer_fused_roles.hpp"
#include "kwp_stream.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#ifdef KWP_ZONES
#define KWP_ZONE(n) MaybeDeviceZoneScope(n)
#else
#define KWP_ZONE(n)
#endif

using namespace dataflow_kernel_lib;
using namespace indexer_fused;

void kernel_main() {
    constexpr uint32_t cb_hidden_band = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wk_block = get_compile_time_arg_val(1);
    constexpr uint32_t cb_wp_block = get_compile_time_arg_val(2);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(3);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(4);
    constexpr uint32_t cb_beta = get_compile_time_arg_val(5);
    constexpr uint32_t cb_reduce_scaler = get_compile_time_arg_val(6);
    constexpr uint32_t R = get_compile_time_arg_val(7);
    constexpr uint32_t Kt_a = get_compile_time_arg_val(8);
    constexpr uint32_t kb_a = get_compile_time_arg_val(9);
    constexpr uint32_t Hw = get_compile_time_arg_val(10);
    constexpr uint32_t S_t = get_compile_time_arg_val(11);
    constexpr uint32_t Rb = get_compile_time_arg_val(12);
    constexpr uint32_t G = get_compile_time_arg_val(13);
    constexpr uint32_t ring = get_compile_time_arg_val(14);
    constexpr uint32_t sp = get_compile_time_arg_val(15);
    constexpr uint32_t S = get_compile_time_arg_val(16);
    constexpr uint32_t hidden_tile_bytes = get_compile_time_arg_val(17);
    constexpr uint32_t affine_tile_bytes = get_compile_time_arg_val(18);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(19);
    constexpr bool rope = get_compile_time_arg_val(20) != 0;
    constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(21);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(22);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(23);
    constexpr uint32_t rope_tile_bytes = get_compile_time_arg_val(24);
    constexpr auto hidden_args = TensorAccessorArgs<25>();
    constexpr auto gamma_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto cos_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
#ifndef KWP_CREDIT
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("kw_ct_offset"), get_named_compile_time_arg_val("kw_rt_offset")>();
#endif
    constexpr uint32_t num_k_blocks = Kt_a / kb_a;
    constexpr uint32_t band_block = R * kb_a;
    constexpr uint32_t rope_rounds = rope ? 2 : 0;  // rotation, trans_matrix

    uint32_t a = 0;
    const uint32_t hidden_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t p = get_common_arg_val<uint32_t>(a++);
    const uint32_t s = get_common_arg_val<uint32_t>(a++);
    [[maybe_unused]] const uint32_t cos_addr = get_common_arg_val<uint32_t>(a++);
    [[maybe_unused]] const uint32_t sin_addr = get_common_arg_val<uint32_t>(a++);
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);

#ifdef IF_ABL_A
    return;
#endif
#if defined(KWP_TWO)
    // wk on channel K (rounds 0 .. num_k_blocks - 1), weights_proj (+ rope constants) on channel P.
    constexpr uint32_t NCP = rope ? 3 : 1;
    struct TwoPipes {
        mcs::Receiver<1> k;
        mcs::Receiver<NCP> p;
        uint32_t nk;
        void receive(uint32_t g) {
            if (g < nk) {
                k.receive(g);
            } else {
                p.receive(g - nk);
            }
        }
        void try_ack(uint32_t n) { k.try_ack(n); }
        void finish() {
            k.finish();
            p.finish();
        }
    } pipe{};
    {
        const bool cells = rows > 0;
        pipe.nk = num_k_blocks;
        pipe.k.cls[0] = mcs::RecvClass{cb_wk_block, kb_a * 4, num_k_blocks, cells};
        pipe.p.cls[0] = mcs::RecvClass{cb_wp_block, kb_a * Hw, num_k_blocks, cells};
        if constexpr (rope) {
            pipe.p.cls[1] = mcs::RecvClass{cb_rot, 16, 1, false};
            pipe.p.cls[2] = mcs::RecvClass{cb_trans, 1, 1, false};
        }
        pipe.k.sender_x = KWP_K_SX;
        pipe.k.sender_y = KWP_K_SY;
        pipe.k.credit_sem0 = KWP_K_CREDIT;
        pipe.k.ring = KWP_K_RING;
        pipe.k.lookahead = KWP_K_RING - 1;
        pipe.k.data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KWP_K_DATA));
        pipe.k.init();
        pipe.p.sender_x = KWP_P_SX;
        pipe.p.sender_y = KWP_P_SY;
        pipe.p.credit_sem0 = KWP_P_CREDIT;
        pipe.p.ring = KWP_P_RING;
        pipe.p.lookahead = KWP_P_RING - 1;
        pipe.p.data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KWP_P_DATA));
        pipe.p.init();
        // weights_proj streams during pass 1: grant its landing slots now.
        pipe.p.try_ack(KWP_P_RING);
    }
#elif defined(KWP_CREDIT)
    constexpr uint32_t NCA = rope ? 4 : 2;
    mcs::Receiver<NCA> pipe{};
    {
        const bool cells = rows > 0;
        pipe.cls[0] = mcs::RecvClass{cb_wk_block, kb_a * 4, num_k_blocks, cells};
        pipe.cls[1] = mcs::RecvClass{cb_wp_block, kb_a * Hw, num_k_blocks, cells};
        if constexpr (rope) {
            // the rotation / trans_matrix CBs are reserved only on cells with a fin-k row (set after the role read)
            pipe.cls[2] = mcs::RecvClass{cb_rot, 16, 1, false};
            pipe.cls[3] = mcs::RecvClass{cb_trans, 1, 1, false};
        }
        pipe.sender_x = KWP_SX;
        pipe.sender_y = KWP_SY;
        pipe.credit_sem0 = KWP_CREDIT_SEM;
        pipe.ring = KWP_RING;
        pipe.lookahead = KWP_RING - 1;
        pipe.data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KWP_DATA_SEM));
        pipe.init();
    }
#else
    Noc noc;
    auto pipe = mc.receiver(noc);
#endif
    if (rows == 0) {
#ifndef IF_ABL_KW
        for (uint32_t round = 0; round < 2 * num_k_blocks + rope_rounds; ++round) {
            pipe.receive(round);
        }
#endif
#ifdef KWP_CREDIT
        pipe.finish();
#endif
        return;
    }

    // Positions: read on device every call (trace replay rewrites the tensor in place).
    cb_reserve_back(cb_meta, 1);
    const uint32_t meta = get_write_ptr(cb_meta);
    const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
    noc_async_read(kv_t.get_noc_addr(0), meta, sizeof(uint32_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* meta_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);
    const uint32_t kv = meta_words[0];
    const Geometry geo{G, p, S_t, Rb, ring != 0, rotation_tiles(kv, S, sp, s)};
    meta_words[0] = geo.o_t;
    cb_push_back(cb_meta, 1);
#ifdef KWP_CREDIT
    if constexpr (rope) {
        bool any_fin = false;
        for (uint32_t i = 0; i < rows; ++i) {
            any_fin |= role_of(geo, PART_K, r0 + i).kind == FIN;
        }
#ifdef KWP_TWO
        pipe.p.cls[1].use_cb = any_fin;
        pipe.p.cls[2].use_cb = any_fin;
#else
        pipe.cls[2].use_cb = any_fin;
        pipe.cls[3].use_cb = any_fin;
#endif
    }
#endif

    // Pass 1: hidden band + wk.
    {
        MaybeDeviceZoneScope("a_rd");
        const auto hidden = TensorAccessor(hidden_args, hidden_addr, hidden_tile_bytes);
        uint32_t round = 0;
#ifdef KWP_HIDALL
        // The whole band's reads are issued at once (one transaction id per K-block), after the first credits are
        // granted; each K-block is pushed when its own reads land.
        static_assert(KWP_CREDIT, "HIDALL acks ahead through the credit channel");
        cb_reserve_back(cb_hidden_band, num_k_blocks * band_block);
        const uint32_t band_base = get_write_ptr(cb_hidden_band);
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            noc_async_read_set_trid(1 + kb % 15);
#ifndef IF_ABL_HIDDEN
            const uint32_t dst = band_base + kb * band_block * hidden_tile_bytes;
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t kk = 0; kk < kb_a; ++kk) {
                    noc_async_read_tile(
                        (r0 + i) * Kt_a + kb * kb_a + kk, hidden, dst + (i * kb_a + kk) * hidden_tile_bytes);
                }
            }
#endif
            if (kb == 0) {
                pipe.try_ack(KWP_RING);
            }
        }
        noc_async_read_set_trid(0);
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb, ++round) {
            {
                KWP_ZONE("kr_rcv");
                pipe.receive(round);
            }
            {
                KWP_ZONE("kr_hid");
                noc_async_read_barrier_with_trid(1 + kb % 15);
            }
            cb_push_back(cb_hidden_band, band_block);
        }
#else
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb, ++round) {
            cb_reserve_back(cb_hidden_band, band_block);
            const uint32_t dst = get_write_ptr(cb_hidden_band);
#ifndef IF_ABL_HIDDEN
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t kk = 0; kk < kb_a; ++kk) {
                    noc_async_read_tile(
                        (r0 + i) * Kt_a + kb * kb_a + kk, hidden, dst + (i * kb_a + kk) * hidden_tile_bytes);
                }
            }
#endif
#ifdef KWP_CREDIT
            {
                KWP_ZONE("kr_rcv");
                pipe.receive(round);
            }
#else
            {
                KWP_ZONE("kr_slot");
                cb_reserve_back(cb_wk_block, kb_a * 4);
            }
#ifndef IF_ABL_KW
            {
                KWP_ZONE("kr_rcv");
                pipe.receive(round);
            }
#endif
            cb_push_back(cb_wk_block, kb_a * 4);
#endif
            {
                KWP_ZONE("kr_hid");
                noc_async_read_barrier();
            }
            cb_push_back(cb_hidden_band, band_block);
        }
#endif
        // Pass 2: the same band again (no DRAM read) + weights_proj.
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb, ++round) {
            cb_reserve_back(cb_hidden_band, band_block);
            cb_push_back(cb_hidden_band, band_block);
#ifdef KWP_CREDIT
            {
                KWP_ZONE("kr_rcv");
                pipe.receive(round);
            }
#else
            {
                KWP_ZONE("kr_slot");
                cb_reserve_back(cb_wp_block, kb_a * Hw);
            }
#ifndef IF_ABL_KW
            {
                KWP_ZONE("kr_rcv");
                pipe.receive(round);
            }
#endif
            cb_push_back(cb_wp_block, kb_a * Hw);
#endif
        }
    }

    uint32_t fin_k = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        fin_k += role_of(geo, PART_K, r0 + i).kind == FIN ? 1 : 0;
    }
    if constexpr (rope) {
        uint32_t round = 2 * num_k_blocks;
#ifdef KWP_CREDIT
        auto receive_const = [&](uint32_t, uint32_t) { pipe.receive(round++); };
#else
        auto receive_const = [&](uint32_t cb, uint32_t n) {
            if (fin_k > 0) {
                cb_reserve_back(cb, n);
            }
            pipe.receive(round++);
            if (fin_k > 0) {
                cb_push_back(cb, n);
            }
        };
#endif
        receive_const(cb_rot, 16);
        receive_const(cb_trans, 1);
    }
    if (fin_k > 0) {
        const auto gamma = TensorAccessor(gamma_args, gamma_addr, affine_tile_bytes);
        const auto beta = TensorAccessor(beta_args, beta_addr, affine_tile_bytes);
        cb_reserve_back(cb_gamma, 4);
        cb_reserve_back(cb_beta, 4);
        const uint32_t gdst = get_write_ptr(cb_gamma);
        const uint32_t bdst = get_write_ptr(cb_beta);
        for (uint32_t j = 0; j < 4; ++j) {
            noc_async_read_tile(j, gamma, gdst + j * affine_tile_bytes);
            noc_async_read_tile(j, beta, bdst + j * affine_tile_bytes);
        }
        if constexpr (rope) {
            // cos rows then sin rows of the fin-k rows, in row order; tile-row m sits at table tile-row u0 + m.
            const auto cos_t = TensorAccessor(cos_args, cos_addr, rope_tile_bytes);
            const auto sin_t = TensorAccessor(sin_args, sin_addr, rope_tile_bytes);
            const uint32_t u0 = update_rows(kv, S, sp, s) / 32;
            cb_reserve_back(cb_rope_cs, 4 * fin_k);
            const uint32_t cdst = get_write_ptr(cb_rope_cs);
            const uint32_t sdst = cdst + 2 * fin_k * rope_tile_bytes;
            uint32_t f = 0;
            for (uint32_t i = 0; i < rows; ++i) {
                if (role_of(geo, PART_K, r0 + i).kind != FIN) {
                    continue;
                }
                for (uint32_t j = 0; j < 2; ++j) {
                    const uint32_t page = (u0 + r0 + i) * 2 + j;
                    noc_async_read_tile(page, cos_t, cdst + (2 * f + j) * rope_tile_bytes);
                    noc_async_read_tile(page, sin_t, sdst + (2 * f + j) * rope_tile_bytes);
                }
                ++f;
            }
        }
        DataflowBuffer scaler(cb_reduce_scaler);
        calculate_and_prepare_reduce_scaler<cb_reduce_scaler, PoolType::AVG, ReduceDim::REDUCE_ROW, 128>(scaler);
        noc_async_read_barrier();
        cb_push_back(cb_gamma, 4);
        cb_push_back(cb_beta, 4);
        if constexpr (rope) {
            cb_push_back(cb_rope_cs, 4 * fin_k);
        }
    }
#ifdef KWP_CREDIT
    pipe.finish();
#endif
}
