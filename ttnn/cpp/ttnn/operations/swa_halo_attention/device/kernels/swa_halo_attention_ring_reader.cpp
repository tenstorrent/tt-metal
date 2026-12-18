// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention ring core, reader (NCRISC).
//   Phase A: the slot's ring rows of positions [start - 128, start) (all 4 ring tile-rows, bf8, both kv heads) ->
//            cb_rin, one kv tile-row (k: d_t tiles from key_ring, v: v_t tiles from value_ring) at a time. The
//            compute copies them to bf16 and the ring writer stores them in scratch rows 0..3.
//   Phase B: the k | v (bf16) of the new ring position tiles T_j = floor(lo_w / 32) * 32 + 32 j, j = 0..4 ->
//            cb_nin, from this chip's kv or from the peer's rows in scratch (wait HALO). A tile past `end` sends
//            a copy of tile 0 (fixed tile count for the compute; the writer skips it).
// Phase A finishes reading the ring before any ring write (the writer only writes after it drained phase A).

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "swa_common.hpp"
#include "ttnn/cpp/ttnn/operations/swa_halo_attention/device/kernels/swa_halo_attention_args.hpp"

void kernel_main() {
    DeviceZoneScopedN("SWA-RING_READER");
    using namespace swa_halo_attention;
    constexpr uint32_t G = ring_reader_ct::GEOM;
    [[maybe_unused]] constexpr uint32_t cb_rin = get_compile_time_arg_val(ring_reader_ct::CB_RIN);
    [[maybe_unused]] constexpr uint32_t cb_nin = get_compile_time_arg_val(ring_reader_ct::CB_NIN);
    [[maybe_unused]] constexpr uint32_t cb_scalar = get_compile_time_arg_val(ring_reader_ct::CB_SCALAR);
    [[maybe_unused]] constexpr uint32_t sem_halo_id = get_compile_time_arg_val(ring_reader_ct::SEM_HALO);
    [[maybe_unused]] constexpr uint32_t slots = get_compile_time_arg_val(ring_reader_ct::SLOTS);
    [[maybe_unused]] constexpr uint32_t rows = get_compile_time_arg_val(G + geom_ct::ROWS);
    [[maybe_unused]] constexpr uint32_t q_rows_t = get_compile_time_arg_val(G + geom_ct::Q_ROWS_T);
    [[maybe_unused]] constexpr uint32_t d_t = get_compile_time_arg_val(G + geom_ct::D_T);
    [[maybe_unused]] constexpr uint32_t v_t = get_compile_time_arg_val(G + geom_ct::V_T);
    [[maybe_unused]] constexpr uint32_t kv_t = get_compile_time_arg_val(G + geom_ct::KV_T);
    [[maybe_unused]] constexpr uint32_t ring_t = get_compile_time_arg_val(G + geom_ct::RING_T);
    [[maybe_unused]] constexpr uint32_t num_kv_heads = get_compile_time_arg_val(G + geom_ct::NUM_KV_HEADS);
    [[maybe_unused]] constexpr uint32_t nslots = get_compile_time_arg_val(G + geom_ct::NSLOTS);
    [[maybe_unused]] constexpr uint32_t num_links = get_compile_time_arg_val(G + geom_ct::NUM_LINKS);
    constexpr auto kr_args = TensorAccessorArgs<ring_reader_ct::COUNT>();
    constexpr auto vr_args = TensorAccessorArgs<kr_args.next_compile_time_args_offset()>();
    constexpr auto kv_args = TensorAccessorArgs<vr_args.next_compile_time_args_offset()>();
    constexpr auto scr_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto slot_args = TensorAccessorArgs<scr_args.next_compile_time_args_offset()>();
    constexpr auto start_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();
    constexpr auto end_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
    constexpr uint32_t bf8_bytes = get_tile_size(cb_rin);
    constexpr uint32_t bf16_bytes = get_tile_size(cb_nin);

    const uint32_t kr_addr = get_common_arg_val<uint32_t>(ring_reader_common::KR_ADDR);
    const uint32_t vr_addr = get_common_arg_val<uint32_t>(ring_reader_common::VR_ADDR);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(ring_reader_common::KV_ADDR);
    const uint32_t scr_addr = get_common_arg_val<uint32_t>(ring_reader_common::SCR_ADDR);
    const uint32_t slot_addr = get_common_arg_val<uint32_t>(ring_reader_common::SLOT_ADDR);
    const uint32_t start_addr = get_common_arg_val<uint32_t>(ring_reader_common::START_ADDR);
    const uint32_t end_addr = get_common_arg_val<uint32_t>(ring_reader_common::END_ADDR);
    const uint32_t sp_row = get_arg_val<uint32_t>(ring_reader_rt::SP_ROW);

    const auto kr_acc = TensorAccessor(kr_args, kr_addr, bf8_bytes);
    const auto vr_acc = TensorAccessor(vr_args, vr_addr, bf8_bytes);
    const auto kv_acc = TensorAccessor(kv_args, kv_addr, bf16_bytes);
    const auto scr_acc = TensorAccessor(scr_args, scr_addr, bf16_bytes);

    const uint32_t scalar_l1 = get_write_ptr(cb_scalar);
    swa::issue_scalar_read(TensorAccessor(slot_args, slot_addr, 64), scalar_l1);
    swa::issue_scalar_read(TensorAccessor(start_args, start_addr, 64), scalar_l1 + 64);
    swa::issue_scalar_read(TensorAccessor(end_args, end_addr, 64), scalar_l1 + 128);
    noc_async_read_barrier();
    const uint32_t slot = swa::scalar_at(scalar_l1);
    const swa::Chunk ch = swa::make_chunk(swa::scalar_at(scalar_l1 + 64), swa::scalar_at(scalar_l1 + 128), rows);

    // ---- phase A: old ring rows of [s - 128, s), in position order j = 0..3 ----
    for (uint32_t j = 0; j < ring_t; ++j) {
        const uint32_t t = (static_cast<uint32_t>(ch.s) / swa::TILE + j) % ring_t;  // ring tile-row of s - 128 + 32 j
        for (uint32_t g = 0; g < num_kv_heads; ++g) {
            cb_reserve_back(cb_rin, kv_t);
            const uint32_t l1 = get_write_ptr(cb_rin);
            const uint32_t rec = (slot * num_kv_heads + g) * ring_t + t;
            for (uint32_t c = 0; c < d_t; ++c) {
                noc_async_read_page(rec * d_t + c, kr_acc, l1 + c * bf8_bytes);
            }
            for (uint32_t c = 0; c < v_t; ++c) {
                noc_async_read_page(rec * v_t + c, vr_acc, l1 + (d_t + c) * bf8_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_rin, kv_t);
        }
    }

    // ---- phase B: new ring position tiles ----
    volatile tt_l1_ptr uint32_t* halo_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_halo_id));
    bool halo_ready = false;
    for (uint32_t j = 0; j < swa::RING_NEW_TILES; ++j) {
        int32_t t = ch.ring_new_tile(j);
        uint32_t jj = j;
        if (t >= ch.end) {  // nothing to write: send tile 0 again (fixed count)
            t = ch.ring_new_tile(0);
            jj = 0;
        }
        const bool local = ch.row_of_pos(t) == sp_row;
        if (!local && !halo_ready) {
            noc_semaphore_wait_min(halo_sem, num_links);
            halo_ready = true;
        }
        for (uint32_t g = 0; g < num_kv_heads; ++g) {
            cb_reserve_back(cb_nin, kv_t);
            const uint32_t l1 = get_write_ptr(cb_nin);
            if (local) {
                const uint32_t lt = static_cast<uint32_t>(ch.local_row_of_pos(sp_row, t)) / swa::TILE;
                const uint32_t page0 = (g * q_rows_t + lt) * kv_t;
                for (uint32_t c = 0; c < kv_t; ++c) {
                    noc_async_read_page(page0 + c, kv_acc, l1 + c * bf16_bytes);
                }
            } else {
                const uint32_t page0 = (g * nslots + swa::SLOT_RING_NEW + jj) * kv_t;
                for (uint32_t c = 0; c < kv_t; ++c) {
                    noc_async_read_page(page0 + c, scr_acc, l1 + c * bf16_bytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_nin, kv_t);
        }
    }
}
