// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// qr senders (rotating, indexer_fused_injector.hpp): per row block the (Rb / row_blocks) x kb_q K-blocks of qr, then
// (rope_hadamard) the block's cos / sin table rows (positions read on device) in chunks of rope_rows rows; the rotation
// and trans_matrix go right after block 0's K-blocks (indexer_fused_roles.hpp, qr_block_base). Every sender reads its
// rounds at the start and multicasts each in its turn.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "indexer_fused_args.hpp"
#include "indexer_fused_injector.hpp"
#include "indexer_fused_roles.hpp"
#include <api/debug/kernel_profiler.hpp>

using namespace dataflow_kernel_lib;

void kernel_main() {
    namespace ct = indexer_fused::qr_inj_ct;
    namespace ca = indexer_fused::qr_inj_common;
    constexpr uint32_t cb_qr_block = get_compile_time_arg_val(ct::CB_QR_BLOCK);
    constexpr uint32_t Rb = get_compile_time_arg_val(ct::RB);
    constexpr uint32_t kb_q = get_compile_time_arg_val(ct::KB_Q);
    constexpr uint32_t Kt_q = get_compile_time_arg_val(ct::KT_Q);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t depth = get_compile_time_arg_val(ct::DEPTH);
    constexpr bool rope = get_compile_time_arg_val(ct::ROPE) != 0;
    constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(ct::CB_ROPE_CS);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(ct::CB_ROT);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(ct::CB_TRANS);
    constexpr uint32_t rope_tile_bytes = get_compile_time_arg_val(ct::ROPE_TILE_BYTES);
    constexpr uint32_t S = get_compile_time_arg_val(ct::S);
    constexpr uint32_t sp = get_compile_time_arg_val(ct::SP);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(ct::POS_PAGE_BYTES);
    constexpr bool pos_scalar = get_compile_time_arg_val(ct::POS_IS_SCALAR) != 0;
    constexpr uint32_t rope_rows = get_compile_time_arg_val(ct::ROPE_ROWS);
    constexpr uint32_t cs_depth = get_compile_time_arg_val(ct::CS_DEPTH);
    constexpr uint32_t row_blocks = get_compile_time_arg_val(ct::ROW_BLOCKS);
    constexpr auto qr_args = TensorAccessorArgs<ct::COUNT>();
    [[maybe_unused]] constexpr auto pos_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto cos_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rot_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto trans_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("qr_ct_offset"), get_named_compile_time_arg_val("qr_rt_offset")>();
    constexpr uint32_t Rbp = Rb / row_blocks;  // rows of one row block
    constexpr uint32_t block_tiles = Rbp * kb_q;
    constexpr uint32_t num_k_blocks = Kt_q / kb_q;
    constexpr uint32_t ncs = rope ? Rbp / rope_rows : 0;  // cos / sin chunks per row block

    const uint32_t qr_addr = get_common_arg_val<uint32_t>(ca::QR_ADDR);
    const auto qr = TensorAccessor(qr_args, qr_addr, tile_bytes);

    Noc noc;
    auto pipe = mc.sender(noc);
    [[maybe_unused]] uint32_t u0 = 0, cos_addr = 0, sin_addr = 0, rot_addr = 0, trans_addr = 0;
    if constexpr (rope) {
        const uint32_t kv_addr = get_common_arg_val<uint32_t>(ca::KV_ADDR);
        cos_addr = get_common_arg_val<uint32_t>(ca::COS_ADDR);
        sin_addr = get_common_arg_val<uint32_t>(ca::SIN_ADDR);
        rot_addr = get_common_arg_val<uint32_t>(ca::ROT_ADDR);
        trans_addr = get_common_arg_val<uint32_t>(ca::TRANS_ADDR);
        const uint32_t p = get_common_arg_val<uint32_t>(ca::P);
        const uint32_t s = get_common_arg_val<uint32_t>(ca::S);
        // Positions: the value itself in scalar mode, else read on device every call; the scratch word is the trans
        // slot, overwritten by its round.
        cb_reserve_back(cb_trans, 1);
        const uint32_t scratch = get_write_ptr(cb_trans);
        if constexpr (pos_scalar) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[0] = kv_addr;
        } else {
            const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
            noc_async_read(kv_t.get_noc_addr(0), scratch, sizeof(uint32_t));
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        const uint32_t kv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[0];
        // Rows p * Rb .. of this chip sit at table tile-rows u0 ..
        u0 = (indexer_fused::update_rows(kv, S, sp, s) / indexer_fused::kTileDim) + (p * Rb);
    }
    // Class round c: K-block c % num_k_blocks of row block c / num_k_blocks.
    auto qr_blocks = indexer_fused::round_class(
        [](uint32_t c) {
            return indexer_fused::qr_block_base(c / num_k_blocks, num_k_blocks, ncs, rope) + c % num_k_blocks;
        },
        row_blocks * num_k_blocks,
        cb_qr_block,
        depth,
        block_tiles,
        tile_bytes,
        [&](uint32_t c, uint32_t dst) {
            const uint32_t row0 = (c / num_k_blocks) * Rbp;
            const uint32_t kb = c % num_k_blocks;
            for (uint32_t i = 0; i < Rbp; ++i) {
                for (uint32_t kk = 0; kk < kb_q; ++kk) {
                    noc_async_read_tile((row0 + i) * Kt_q + kb * kb_q + kk, qr, dst + (i * kb_q + kk) * tile_bytes);
                }
            }
        });
    if constexpr (!rope) {
        qr_blocks.prefetch(mc);
        DeviceZoneScopedN("qr_inj");
        qr_blocks.send(mc, pipe);
    } else {
        const auto rot = TensorAccessor(rot_args, rot_addr, rope_tile_bytes);
        const auto trans = TensorAccessor(trans_args, trans_addr, rope_tile_bytes);
        const auto cos_t = TensorAccessor(cos_args, cos_addr, rope_tile_bytes);
        const auto sin_t = TensorAccessor(sin_args, sin_addr, rope_tile_bytes);
        auto rot_round = indexer_fused::round_class(
            indexer_fused::Consecutive{num_k_blocks},
            1,
            cb_rot,
            1,
            indexer_fused::kRopeTiles,
            rope_tile_bytes,
            [&](uint32_t, uint32_t dst) {
                for (uint32_t t = 0; t < indexer_fused::kRopeTiles; ++t) {
                    noc_async_read_tile(t, rot, dst + t * rope_tile_bytes);
                }
            });
        auto trans_round = indexer_fused::round_class(
            indexer_fused::Consecutive{num_k_blocks + 1},
            1,
            cb_trans,
            1,
            1,
            rope_tile_bytes,
            [&](uint32_t, uint32_t dst) { noc_async_read_tile(0, trans, dst); });
        // Chunk c: cos rows then sin rows of rows c * rope_rows .. (chunks run on across the row blocks).
        constexpr uint32_t chunk_tiles = indexer_fused::kRopeCsTiles * rope_rows;
        auto cs_chunks = indexer_fused::round_class(
            [](uint32_t c) {
                constexpr uint32_t per = ncs > 0 ? ncs : 1;  // this branch compiles under nope too
                return indexer_fused::qr_cs_round(c / per, c % per, num_k_blocks, ncs, rope);
            },
            row_blocks * ncs,
            cb_rope_cs,
            cs_depth,
            chunk_tiles,
            rope_tile_bytes,
            [&](uint32_t c, uint32_t dst) {
                constexpr uint32_t rot_tiles = indexer_fused::kRopeRotTiles * rope_rows;  // of cos, and of sin
                const uint32_t page0 = indexer_fused::kRopeRotTiles * (u0 + c * rope_rows);
                for (uint32_t t = 0; t < rot_tiles; ++t) {
                    noc_async_read_tile(page0 + t, cos_t, dst + t * rope_tile_bytes);
                    noc_async_read_tile(page0 + t, sin_t, dst + (rot_tiles + t) * rope_tile_bytes);
                }
            });
        qr_blocks.prefetch(mc);
        rot_round.prefetch(mc);
        trans_round.prefetch(mc);
        cs_chunks.prefetch(mc);
        DeviceZoneScopedN("qr_inj");
        for (uint32_t b = 0; b < row_blocks; ++b) {
            qr_blocks.send(mc, pipe, b * num_k_blocks, (b + 1) * num_k_blocks);
            if (b == 0) {
                rot_round.send(mc, pipe);
                trans_round.send(mc, pipe);
            }
            cs_chunks.send(mc, pipe, b * ncs, (b + 1) * ncs);
        }
    }
    noc_async_read_set_trid(0);
}
