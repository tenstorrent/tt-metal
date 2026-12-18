// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention ring core, writer (BRISC).
//   Phase A: the bf16 copy of the old ring rows (positions [s - 128, s)) -> scratch rows 0..3, write barrier, then
//            RING_OLD += 1 on every worker (workers read only this copy, never the ring itself).
//   Phase B: for each new ring position tile T_j < end: rows [max(lo_w, T_j), min(end, T_j + 32)) of the packed
//            bf8 tile replace the same rows of ring tile (slot, g, (T_j % 128) / 32, c) — read-modify-write in
//            L1, so the other rows stay bit-identical. A bfp8_b tile is 64 B of shared exponents ([face][row],
//            one byte per 16 values) then 4 faces x 16 rows x 16 B of sign | mantissa: row a of the tile is
//            exponent bytes f*16 + a%16 and mantissa bytes 64 + f*256 + (a%16)*16 .. +16 for its two faces f.
//            A write barrier closes every position tile (the first and the last can share a ring tile). A tile whose
//            32 rows are all new is written straight from the packed tile (no read, no merge).
// Runs after phase A in program order, so every ring row the call reads was read before it is overwritten.

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "swa_common.hpp"
#include "ttnn/cpp/ttnn/operations/swa_halo_attention/device/kernels/swa_halo_attention_args.hpp"

namespace {
// Copy rows [a0, a1) of bfp8_b tile src over the same rows of tile dst (both 32-bit aligned L1).
void merge_rows(uint32_t dst, uint32_t src, uint32_t a0, uint32_t a1) {
    uint8_t* d8 = reinterpret_cast<uint8_t*>(dst);
    const uint8_t* s8 = reinterpret_cast<const uint8_t*>(src);
    for (uint32_t a = a0; a < a1; ++a) {
        const uint32_t f0 = a < 16 ? 0 : 2;
        const uint32_t r = a & 15;
        for (uint32_t f = f0; f < f0 + 2; ++f) {
            d8[f * 16 + r] = s8[f * 16 + r];
            uint32_t* dw = reinterpret_cast<uint32_t*>(dst + 64 + f * 256 + r * 16);
            const uint32_t* sw = reinterpret_cast<const uint32_t*>(src + 64 + f * 256 + r * 16);
            dw[0] = sw[0];
            dw[1] = sw[1];
            dw[2] = sw[2];
            dw[3] = sw[3];
        }
    }
}
}  // namespace

void kernel_main() {
    DeviceZoneScopedN("SWA-RING_WRITER");
    using namespace swa_halo_attention;
    constexpr uint32_t G = ring_writer_ct::GEOM;
    [[maybe_unused]] constexpr uint32_t cb_rout = get_compile_time_arg_val(ring_writer_ct::CB_ROUT);
    [[maybe_unused]] constexpr uint32_t cb_nout = get_compile_time_arg_val(ring_writer_ct::CB_NOUT);
    [[maybe_unused]] constexpr uint32_t cb_rmw = get_compile_time_arg_val(ring_writer_ct::CB_RMW);
    [[maybe_unused]] constexpr uint32_t cb_scalar = get_compile_time_arg_val(ring_writer_ct::CB_SCALAR);
    [[maybe_unused]] constexpr uint32_t sem_ring_old_id = get_compile_time_arg_val(ring_writer_ct::SEM_RING_OLD);
    [[maybe_unused]] constexpr uint32_t slots = get_compile_time_arg_val(ring_writer_ct::SLOTS);
    [[maybe_unused]] constexpr uint32_t bf8_bytes = get_compile_time_arg_val(ring_writer_ct::BF8_BYTES);
    [[maybe_unused]] constexpr uint32_t rows = get_compile_time_arg_val(G + geom_ct::ROWS);
    [[maybe_unused]] constexpr uint32_t q_rows_t = get_compile_time_arg_val(G + geom_ct::Q_ROWS_T);
    [[maybe_unused]] constexpr uint32_t d_t = get_compile_time_arg_val(G + geom_ct::D_T);
    [[maybe_unused]] constexpr uint32_t v_t = get_compile_time_arg_val(G + geom_ct::V_T);
    [[maybe_unused]] constexpr uint32_t kv_t = get_compile_time_arg_val(G + geom_ct::KV_T);
    [[maybe_unused]] constexpr uint32_t ring_t = get_compile_time_arg_val(G + geom_ct::RING_T);
    [[maybe_unused]] constexpr uint32_t num_kv_heads = get_compile_time_arg_val(G + geom_ct::NUM_KV_HEADS);
    [[maybe_unused]] constexpr uint32_t nslots = get_compile_time_arg_val(G + geom_ct::NSLOTS);
    [[maybe_unused]] constexpr uint32_t num_links = get_compile_time_arg_val(G + geom_ct::NUM_LINKS);
    constexpr auto kr_args = TensorAccessorArgs<ring_writer_ct::COUNT>();
    constexpr auto vr_args = TensorAccessorArgs<kr_args.next_compile_time_args_offset()>();
    constexpr auto scr_args = TensorAccessorArgs<vr_args.next_compile_time_args_offset()>();
    constexpr auto slot_args = TensorAccessorArgs<scr_args.next_compile_time_args_offset()>();
    constexpr auto start_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();
    constexpr auto end_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
    constexpr uint32_t bf16_bytes = get_tile_size(cb_rout);
    static_assert(get_tile_size(cb_nout) == bf8_bytes, "cb_nout holds bfp8_b tiles");

    const uint32_t kr_addr = get_common_arg_val<uint32_t>(ring_writer_common::KR_ADDR);
    const uint32_t vr_addr = get_common_arg_val<uint32_t>(ring_writer_common::VR_ADDR);
    const uint32_t scr_addr = get_common_arg_val<uint32_t>(ring_writer_common::SCR_ADDR);
    const uint32_t slot_addr = get_common_arg_val<uint32_t>(ring_writer_common::SLOT_ADDR);
    const uint32_t start_addr = get_common_arg_val<uint32_t>(ring_writer_common::START_ADDR);
    const uint32_t end_addr = get_common_arg_val<uint32_t>(ring_writer_common::END_ADDR);
    const uint32_t num_notify = get_common_arg_val<uint32_t>(ring_writer_common::NUM_NOTIFY);
    constexpr uint32_t notify_arg0 = ring_writer_common::COUNT;

    const auto kr_acc = TensorAccessor(kr_args, kr_addr, bf8_bytes);
    const auto vr_acc = TensorAccessor(vr_args, vr_addr, bf8_bytes);
    const auto scr_acc = TensorAccessor(scr_args, scr_addr, bf16_bytes);

    const uint32_t scalar_l1 = get_write_ptr(cb_scalar);
    swa::issue_scalar_read(TensorAccessor(slot_args, slot_addr, 64), scalar_l1);
    swa::issue_scalar_read(TensorAccessor(start_args, start_addr, 64), scalar_l1 + 64);
    swa::issue_scalar_read(TensorAccessor(end_args, end_addr, 64), scalar_l1 + 128);
    noc_async_read_barrier();
    const uint32_t slot = swa::scalar_at(scalar_l1);
    const swa::Chunk ch = swa::make_chunk(swa::scalar_at(scalar_l1 + 64), swa::scalar_at(scalar_l1 + 128), rows);

    // ---- phase A: old ring rows -> scratch rows 0..3 ----
    for (uint32_t j = 0; j < ring_t; ++j) {
        for (uint32_t g = 0; g < num_kv_heads; ++g) {
            cb_wait_front(cb_rout, kv_t);
            const uint32_t l1 = get_read_ptr(cb_rout);
            const uint32_t page0 = (g * nslots + swa::SLOT_RING_OLD + j) * kv_t;
            for (uint32_t c = 0; c < kv_t; ++c) {
                noc_async_write_page(page0 + c, scr_acc, l1 + c * bf16_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_rout, kv_t);
        }
    }
    const uint32_t ring_sem_addr = get_semaphore(sem_ring_old_id);
    for (uint32_t n = 0; n < num_notify; ++n) {
        const uint32_t xy = get_common_arg_val<uint32_t>(notify_arg0 + n);
        noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, ring_sem_addr), 1);
    }

    // ---- phase B: merge the new rows into the ring ----
    cb_reserve_back(cb_rmw, kv_t);
    const uint32_t rmw = get_write_ptr(cb_rmw);
    const int32_t lo = ch.lo_write();
    for (uint32_t j = 0; j < swa::RING_NEW_TILES; ++j) {
        const int32_t t = ch.ring_new_tile(j);
        const bool valid = t < ch.end;
        const int32_t first = lo > t ? lo : t;
        const int32_t last =
            ch.end < t + static_cast<int32_t>(swa::TILE) ? ch.end : t + static_cast<int32_t>(swa::TILE);
        const uint32_t a0 = static_cast<uint32_t>(first - t);
        const uint32_t a1 = static_cast<uint32_t>(last - t);
        const uint32_t rt = (static_cast<uint32_t>(t) % (ring_t * swa::TILE)) / swa::TILE;
        for (uint32_t g = 0; g < num_kv_heads; ++g) {
            cb_wait_front(cb_nout, kv_t);
            if (valid && a0 == 0 && a1 == swa::TILE) {  // the whole ring tile is new: no read-modify-write
                const uint32_t src = get_read_ptr(cb_nout);
                const uint32_t rec = (slot * num_kv_heads + g) * ring_t + rt;
                for (uint32_t c = 0; c < d_t; ++c) {
                    noc_async_write_page(rec * d_t + c, kr_acc, src + c * bf8_bytes);
                }
                for (uint32_t c = 0; c < v_t; ++c) {
                    noc_async_write_page(rec * v_t + c, vr_acc, src + (d_t + c) * bf8_bytes);
                }
                noc_async_write_barrier();
            } else if (valid) {
                const uint32_t src = get_read_ptr(cb_nout);
                const uint32_t rec = (slot * num_kv_heads + g) * ring_t + rt;
                for (uint32_t c = 0; c < d_t; ++c) {
                    noc_async_read_page(rec * d_t + c, kr_acc, rmw + c * bf8_bytes);
                }
                for (uint32_t c = 0; c < v_t; ++c) {
                    noc_async_read_page(rec * v_t + c, vr_acc, rmw + (d_t + c) * bf8_bytes);
                }
                noc_async_read_barrier();
                invalidate_l1_cache();  // the ring tiles just landed by NoC; the packed tiles came from the packer
                for (uint32_t c = 0; c < kv_t; ++c) {
                    merge_rows(rmw + c * bf8_bytes, src + c * bf8_bytes, a0, a1);
                }
                for (uint32_t c = 0; c < d_t; ++c) {
                    noc_async_write_page(rec * d_t + c, kr_acc, rmw + c * bf8_bytes);
                }
                for (uint32_t c = 0; c < v_t; ++c) {
                    noc_async_write_page(rec * v_t + c, vr_acc, rmw + (d_t + c) * bf8_bytes);
                }
                noc_async_write_barrier();
            }
            cb_pop_front(cb_nout, kv_t);
        }
    }
    noc_async_atomic_barrier();
}
