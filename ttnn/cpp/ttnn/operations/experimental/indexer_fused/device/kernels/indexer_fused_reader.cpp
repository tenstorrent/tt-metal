// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// A-cell reader (NCRISC / NoC0).
//   positions: kv read on device every call -> the k rotation o_t, handed to compute through cb_meta
//   per row block (the cell's rows in passes of Rp):
//     pass 1: the block's hidden band (Rp rows x Kt_a, K-blocks of kb_a) from DRAM, wk K-blocks by multicast
//     pass 2: the resident band re-pushed (credit only: capacity == band, so the ring wraps onto the same pages),
//             weights_proj K-blocks by multicast
//     rope_hadamard: the block's fin-k rows' cos / sin table rows (on-device positions)
//   once, after block 0's rounds, for a cell with fin-k rows: gamma, beta, a bf16 identity tile; the
//   optional multicast rotation and RoPE transform (received by every cell, kept by fin-k cells)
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
#include "indexer_fused_args.hpp"
#include "indexer_fused_roles.hpp"
#include <api/debug/kernel_profiler.hpp>

using namespace dataflow_kernel_lib;
using namespace indexer_fused;

void kernel_main() {
    namespace ct = a_reader_ct;
    namespace ca = a_reader_common;
    constexpr uint32_t cb_hidden_band = get_compile_time_arg_val(ct::CB_HIDDEN_BAND);
    constexpr uint32_t cb_wk_block = get_compile_time_arg_val(ct::CB_WK_BLOCK);
    constexpr uint32_t cb_wp_block = get_compile_time_arg_val(ct::CB_WP_BLOCK);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(ct::CB_META);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(ct::CB_GAMMA);
    constexpr uint32_t cb_beta = get_compile_time_arg_val(ct::CB_BETA);
    constexpr uint32_t cb_ident = get_compile_time_arg_val(ct::CB_IDENT);
    constexpr uint32_t R = get_compile_time_arg_val(ct::R);
    constexpr uint32_t Kt_a = get_compile_time_arg_val(ct::KT_A);
    constexpr uint32_t kb_a = get_compile_time_arg_val(ct::KB_A);
    constexpr uint32_t Hw = get_compile_time_arg_val(ct::HW);
    constexpr uint32_t S_t = get_compile_time_arg_val(ct::S_T);
    constexpr uint32_t Rb = get_compile_time_arg_val(ct::RB);
    constexpr uint32_t G = get_compile_time_arg_val(ct::G);
    constexpr uint32_t ring = get_compile_time_arg_val(ct::RING);
    constexpr uint32_t sp = get_compile_time_arg_val(ct::SP);
    constexpr uint32_t S = get_compile_time_arg_val(ct::S);
    constexpr uint32_t hidden_tile_bytes = get_compile_time_arg_val(ct::HIDDEN_TILE_BYTES);
    constexpr uint32_t affine_tile_bytes = get_compile_time_arg_val(ct::AFFINE_TILE_BYTES);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(ct::POS_PAGE_BYTES);
    constexpr bool pos_scalar = get_compile_time_arg_val(ct::POS_IS_SCALAR) != 0;
    constexpr bool rope = get_compile_time_arg_val(ct::ROPE) != 0;
    constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(ct::CB_ROPE_CS);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(ct::CB_ROT);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(ct::CB_TRANS);
    constexpr uint32_t rope_tile_bytes = get_compile_time_arg_val(ct::ROPE_TILE_BYTES);
    constexpr uint32_t row_blocks = get_compile_time_arg_val(ct::ROW_BLOCKS);
    constexpr auto hidden_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto gamma_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    constexpr auto beta_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto cos_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t const_rounds = get_compile_time_arg_val(ct::CONST_ROUNDS);
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("kw_ct_offset"), get_named_compile_time_arg_val("kw_rt_offset")>();
    constexpr uint32_t num_k_blocks = Kt_a / kb_a;
    constexpr uint32_t Rp = rows_per_block(R, row_blocks);
    constexpr uint32_t band_block = Rp * kb_a;

    const uint32_t hidden_addr = get_common_arg_val<uint32_t>(ca::HIDDEN_ADDR);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(ca::GAMMA_ADDR);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(ca::BETA_ADDR);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(ca::KV_ADDR);
    const uint32_t p = get_common_arg_val<uint32_t>(ca::P);
    const uint32_t s = get_common_arg_val<uint32_t>(ca::S);
    [[maybe_unused]] const uint32_t cos_addr = get_common_arg_val<uint32_t>(ca::COS_ADDR);
    [[maybe_unused]] const uint32_t sin_addr = get_common_arg_val<uint32_t>(ca::SIN_ADDR);
    const uint32_t r0 = get_arg_val<uint32_t>(a_core_rt::R0);
    const uint32_t rows = get_arg_val<uint32_t>(a_core_rt::ROWS);

    Noc noc;
    auto pipe = mc.receiver(noc);
    if (rows == 0) {
        for (uint32_t round = 0; round < kw_block_base(row_blocks, num_k_blocks, const_rounds); ++round) {
            pipe.receive(round);
        }
        return;
    }

    // Positions: the value itself in scalar mode, else read on device every call (trace replay rewrites the tensor in
    // place).
    cb_reserve_back(cb_meta, 1);
    const uint32_t meta = get_write_ptr(cb_meta);
    volatile tt_l1_ptr uint32_t* meta_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);
    if constexpr (pos_scalar) {
        meta_words[0] = kv_addr;
    } else {
        const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
        noc_async_read(kv_t.get_noc_addr(0), meta, sizeof(uint32_t));
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    const uint32_t kv = meta_words[0];
    const Geometry geo{G, p, S_t, Rb, ring != 0, rotation_tiles(kv, S, sp, s)};
    meta_words[0] = geo.o_t;
    cb_push_back(cb_meta, 1);

    uint32_t fin_k = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        fin_k += role_of(geo, PART_K, r0 + i).kind == FIN ? 1 : 0;
    }
    const auto hidden = TensorAccessor(hidden_args, hidden_addr, hidden_tile_bytes);
    for (uint32_t b = 0; b < row_blocks; ++b) {
        const uint32_t rb0 = r0 + b * Rp;
        const uint32_t rows_b = block_rows(rows, Rp, b);
        const uint32_t base = kw_block_base(b, num_k_blocks, const_rounds);
        {
            // Pass 1: hidden band + wk.
            DeviceZoneScopedN("a_rd");
            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                cb_reserve_back(cb_hidden_band, band_block);
                const uint32_t dst = get_write_ptr(cb_hidden_band);
                for (uint32_t i = 0; i < rows_b; ++i) {
                    for (uint32_t kk = 0; kk < kb_a; ++kk) {
                        noc_async_read_tile(
                            (rb0 + i) * Kt_a + kb * kb_a + kk, hidden, dst + (i * kb_a + kk) * hidden_tile_bytes);
                    }
                }
                cb_reserve_back(cb_wk_block, kb_a * kTileRowTiles);
                pipe.receive(base + kb);
                cb_push_back(cb_wk_block, kb_a * kTileRowTiles);
                noc_async_read_barrier();
                cb_push_back(cb_hidden_band, band_block);
            }
            // Pass 2: the same band again (no DRAM read) + weights_proj.
            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                cb_reserve_back(cb_hidden_band, band_block);
                cb_push_back(cb_hidden_band, band_block);
                cb_reserve_back(cb_wp_block, kb_a * Hw);
                pipe.receive(base + num_k_blocks + kb);
                cb_push_back(cb_wp_block, kb_a * Hw);
            }
        }
        if (b == 0) {
            if constexpr (const_rounds > 0) {
                uint32_t round = 2 * num_k_blocks;
                auto receive_const = [&](uint32_t cb, uint32_t n) {
                    if (fin_k > 0) {
                        cb_reserve_back(cb, n);
                    }
                    pipe.receive(round++);
                    if (fin_k > 0) {
                        cb_push_back(cb, n);
                    }
                };
                receive_const(cb_rot, kRopeTiles);
                if constexpr (rope) {
                    receive_const(cb_trans, 1);
                }
            }
            if (fin_k > 0) {
                const auto gamma = TensorAccessor(gamma_args, gamma_addr, affine_tile_bytes);
                const auto beta = TensorAccessor(beta_args, beta_addr, affine_tile_bytes);
                cb_reserve_back(cb_gamma, kTileRowTiles);
                cb_reserve_back(cb_beta, kTileRowTiles);
                const uint32_t gdst = get_write_ptr(cb_gamma);
                const uint32_t bdst = get_write_ptr(cb_beta);
                for (uint32_t j = 0; j < kTileRowTiles; ++j) {
                    noc_async_read_tile(j, gamma, gdst + j * affine_tile_bytes);
                    noc_async_read_tile(j, beta, bdst + j * affine_tile_bytes);
                }
                // bf16 identity tile (the compute adds each k arrival into its fp32 row in DEST as I @ arrival): 1.0
                // on the diagonals of faces 0 and 3.
                // A tile is four 16 x 16 faces stored face after face, each row-major: face 3 starts 3 faces in, and
                // diagonal element d of a face sits at d * (kFaceDim + 1).
                constexpr uint32_t kFaceDim = 16;
                constexpr uint32_t kFaceElems = kFaceDim * kFaceDim;
                constexpr uint32_t kTileWords = (4 * kFaceElems * sizeof(uint16_t)) / sizeof(uint32_t);  // bf16 tile
                constexpr uint16_t kBf16One = 0x3F80;
                cb_reserve_back(cb_ident, 1);
                volatile tt_l1_ptr uint32_t* ident =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ident));
                for (uint32_t w = 0; w < kTileWords; ++w) {
                    ident[w] = 0;
                }
                volatile tt_l1_ptr uint16_t* ident16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ident);
                for (uint32_t d = 0; d < kFaceDim; ++d) {
                    ident16[d * (kFaceDim + 1)] = kBf16One;
                    ident16[(3 * kFaceElems) + (d * (kFaceDim + 1))] = kBf16One;
                }
                cb_push_back(cb_ident, 1);
                noc_async_read_barrier();
                cb_push_back(cb_gamma, kTileRowTiles);
                cb_push_back(cb_beta, kTileRowTiles);
            }
        }
        if constexpr (rope) {
            // cos rows then sin rows of the block's fin-k rows, in row order; tile-row m sits at table tile-row u0 + m.
            uint32_t fin_b = 0;
            for (uint32_t i = 0; i < rows_b; ++i) {
                fin_b += role_of(geo, PART_K, rb0 + i).kind == FIN ? 1 : 0;
            }
            if (fin_b > 0) {
                const auto cos_t = TensorAccessor(cos_args, cos_addr, rope_tile_bytes);
                const auto sin_t = TensorAccessor(sin_args, sin_addr, rope_tile_bytes);
                const uint32_t u0 = update_rows(kv, S, sp, s) / kTileDim;
                cb_reserve_back(cb_rope_cs, kRopeCsTiles * fin_b);
                const uint32_t cdst = get_write_ptr(cb_rope_cs);
                const uint32_t sdst = cdst + kRopeRotTiles * fin_b * rope_tile_bytes;
                uint32_t f = 0;
                for (uint32_t i = 0; i < rows_b; ++i) {
                    if (role_of(geo, PART_K, rb0 + i).kind != FIN) {
                        continue;
                    }
                    for (uint32_t j = 0; j < kRopeRotTiles; ++j) {
                        const uint32_t page = ((u0 + rb0 + i) * kRopeRotTiles) + j;
                        noc_async_read_tile(page, cos_t, cdst + ((kRopeRotTiles * f) + j) * rope_tile_bytes);
                        noc_async_read_tile(page, sin_t, sdst + ((kRopeRotTiles * f) + j) * rope_tile_bytes);
                    }
                    ++f;
                }
                noc_async_read_barrier();
                cb_push_back(cb_rope_cs, kRopeCsTiles * fin_b);
                if (b + 1 < row_blocks && fin_b < Rp) {
                    // The compute reads the block by index: pad to the end, so the next block starts at the base.
                    cb_reserve_back(cb_rope_cs, kRopeCsTiles * (Rp - fin_b));
                    cb_push_back(cb_rope_cs, kRopeCsTiles * (Rp - fin_b));
                }
            }
        }
    }
}
