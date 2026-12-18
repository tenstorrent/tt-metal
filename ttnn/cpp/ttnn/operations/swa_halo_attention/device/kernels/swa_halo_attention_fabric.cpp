// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention fabric core (BRISC), one per link to the SP peer (the same TP column on the other SP row).
//   1. ready   : inc the partner core's `ready` GlobalSemaphore on the peer, wait for its inc here, reset to 0.
//                After it, the peer runs this call: its scratch rows and program semaphores may be written.
//   2. send    : the peer's rows this chip holds, this link's share (candidate n with n % num_links == link):
//                n = 0..7 : the peer's halo, run X = n / 4, k = n % 4: position P_X - 128 + 32k (if >= start);
//                n = 8..12: the new ring tile j = n - 8 (if < end).
//                A row = k | v (bf16) of one 32-position tile, both kv heads: read from kv into cb_stage, then one
//                fabric unicast write per tile into the peer's scratch (same address on every chip).
//   3. arrived : one flushed atomic inc on the partner's ARRIVED (behind the last data packet), close.
//   4. local   : wait ARRIVED (the peer's rows for this link have landed here), then HALO += 1 on every worker
//                and the ring core.
// `ready` is reset right after its wait and before any data leaves: the peer's inc for the next call can only
// come after it received this call's data, i.e. after the reset.
// Helper: dataflow_kernel_lib::ccl FabricStreamSender (open -> arm -> issue -> close).

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/ccl/ccl_helpers_dataflow.hpp"
#include "swa_common.hpp"
#include "ttnn/cpp/ttnn/operations/swa_halo_attention/device/kernels/swa_halo_attention_args.hpp"

using namespace dataflow_kernel_lib::ccl;

void kernel_main() {
    DeviceZoneScopedN("SWA-FABRIC");
    using namespace swa_halo_attention;
    constexpr uint32_t G = fabric_ct::GEOM;
    [[maybe_unused]] constexpr uint32_t cb_stage = get_compile_time_arg_val(fabric_ct::CB_STAGE);
    [[maybe_unused]] constexpr uint32_t cb_scalar = get_compile_time_arg_val(fabric_ct::CB_SCALAR);
    [[maybe_unused]] constexpr uint32_t sem_arrived_id = get_compile_time_arg_val(fabric_ct::SEM_ARRIVED);
    [[maybe_unused]] constexpr uint32_t sem_halo_id = get_compile_time_arg_val(fabric_ct::SEM_HALO);
    [[maybe_unused]] constexpr uint32_t alignment = get_compile_time_arg_val(fabric_ct::ALIGNMENT);
    [[maybe_unused]] constexpr uint32_t rows = get_compile_time_arg_val(G + geom_ct::ROWS);
    [[maybe_unused]] constexpr uint32_t q_rows_t = get_compile_time_arg_val(G + geom_ct::Q_ROWS_T);
    [[maybe_unused]] constexpr uint32_t d_t = get_compile_time_arg_val(G + geom_ct::D_T);
    [[maybe_unused]] constexpr uint32_t v_t = get_compile_time_arg_val(G + geom_ct::V_T);
    [[maybe_unused]] constexpr uint32_t kv_t = get_compile_time_arg_val(G + geom_ct::KV_T);
    [[maybe_unused]] constexpr uint32_t ring_t = get_compile_time_arg_val(G + geom_ct::RING_T);
    [[maybe_unused]] constexpr uint32_t num_kv_heads = get_compile_time_arg_val(G + geom_ct::NUM_KV_HEADS);
    [[maybe_unused]] constexpr uint32_t nslots = get_compile_time_arg_val(G + geom_ct::NSLOTS);
    [[maybe_unused]] constexpr uint32_t num_links = get_compile_time_arg_val(G + geom_ct::NUM_LINKS);
    constexpr auto kv_args = TensorAccessorArgs<fabric_ct::COUNT>();
    constexpr auto scr_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    constexpr auto start_args = TensorAccessorArgs<scr_args.next_compile_time_args_offset()>();
    constexpr auto end_args = TensorAccessorArgs<start_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile_bytes = get_tile_size(cb_stage);
    constexpr uint32_t num_candidates = 2 * swa::HALO_ROWS + swa::RING_NEW_TILES;

    size_t arg_idx = 0;
    const bool is_forward = get_arg_val<uint32_t>(0) != 0;
    FabricStreamSender<> sender(arg_idx, is_forward, alignment);  // fabric block first
    const uint32_t rt0 = arg_idx;  // fabric_rt slots are offsets from the end of the fabric block
    const uint32_t ready_sem_addr = get_arg_val<uint32_t>(rt0 + fabric_rt::READY_SEM_ADDR);
    const uint32_t partner_x = get_arg_val<uint32_t>(rt0 + fabric_rt::PARTNER_X);
    const uint32_t partner_y = get_arg_val<uint32_t>(rt0 + fabric_rt::PARTNER_Y);
    // route: 2D fabric = (dst mesh id, dst chip id); 1D fabric = (0, hops) — chosen on the host per fabric config
    const uint32_t route_mesh = get_arg_val<uint32_t>(rt0 + fabric_rt::ROUTE_MESH);
    const uint32_t route_word = get_arg_val<uint32_t>(rt0 + fabric_rt::ROUTE_WORD);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(fabric_common::KV_ADDR);
    const uint32_t scr_addr = get_common_arg_val<uint32_t>(fabric_common::SCR_ADDR);
    const uint32_t start_addr = get_common_arg_val<uint32_t>(fabric_common::START_ADDR);
    const uint32_t end_addr = get_common_arg_val<uint32_t>(fabric_common::END_ADDR);
    const uint32_t sp_row = get_arg_val<uint32_t>(rt0 + fabric_rt::SP_ROW);
    const uint32_t link = get_arg_val<uint32_t>(rt0 + fabric_rt::LINK);
    const uint32_t num_notify = get_arg_val<uint32_t>(rt0 + fabric_rt::NUM_NOTIFY);
    const uint32_t notify_arg0 = rt0 + fabric_rt::COUNT;

    const auto kv_acc = TensorAccessor(kv_args, kv_addr, tile_bytes);
    const auto scr_acc = TensorAccessor(scr_args, scr_addr, tile_bytes);

    const uint32_t scalar_l1 = get_write_ptr(cb_scalar);
    swa::issue_scalar_read(TensorAccessor(start_args, start_addr, 64), scalar_l1);
    swa::issue_scalar_read(TensorAccessor(end_args, end_addr, 64), scalar_l1 + 64);
    noc_async_read_barrier();
    const swa::Chunk ch = swa::make_chunk(swa::scalar_at(scalar_l1), swa::scalar_at(scalar_l1 + 64), rows);
    const uint32_t peer_row = 1 - sp_row;

    volatile tt_l1_ptr uint32_t* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
    const uint32_t arrived_addr = get_semaphore(sem_arrived_id);
    volatile tt_l1_ptr uint32_t* arrived_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrived_addr);
    const uint64_t partner_ready = safe_get_noc_addr(partner_x, partner_y, ready_sem_addr, edm_to_local_chip_noc);
    const uint64_t partner_arrived = safe_get_noc_addr(partner_x, partner_y, arrived_addr, edm_to_local_chip_noc);

    ccl_routing_utils::line_unicast_route_info_t route{};
    route.dst_mesh_id = static_cast<uint16_t>(route_mesh);
    route.dst_chip_id = static_cast<uint16_t>(route_word);
    auto stream = sender.open(route);
    auto wr = stream.arm_unicast_write(tile_bytes);
    auto inc = stream.arm_inc(1);

    // 1. ready handshake
    inc.inc(partner_ready);
    noc_async_writes_flushed();  // the inc channel's header is reused by the arrived inc
    noc_semaphore_wait_min(ready_sem, 1);
    noc_semaphore_set(ready_sem, 0);

    // 2. this link's share of the peer's rows
    const uint32_t stage = get_write_ptr(cb_stage);
    for (uint32_t n = link; n < num_candidates; n += num_links) {
        int32_t t;
        uint32_t slot;
        bool send;
        if (n < 2 * swa::HALO_ROWS) {
            const uint32_t x = n / swa::HALO_ROWS;
            const uint32_t k = n % swa::HALO_ROWS;
            send = x < ch.num_runs(peer_row);
            const int32_t p_run = ch.run_start(peer_row, x);
            t = p_run - static_cast<int32_t>(swa::WINDOW) + static_cast<int32_t>(k * swa::TILE);
            send = send && t >= ch.s;
            slot = swa::SLOT_HALO + n;
        } else {
            const uint32_t j = n - 2 * swa::HALO_ROWS;
            t = ch.ring_new_tile(j);
            send = t < ch.end;
            slot = swa::SLOT_RING_NEW + j;
        }
        if (!send || ch.row_of_pos(t) != sp_row) {
            continue;
        }
        const uint32_t lt = static_cast<uint32_t>(ch.local_row_of_pos(sp_row, t)) / swa::TILE;
        for (uint32_t g = 0; g < num_kv_heads; ++g) {
            const uint32_t page0 = (g * q_rows_t + lt) * kv_t;
            for (uint32_t c = 0; c < kv_t; ++c) {
                noc_async_read_page(page0 + c, kv_acc, stage + (g * kv_t + c) * tile_bytes);
            }
        }
        noc_async_read_barrier();
        for (uint32_t g = 0; g < num_kv_heads; ++g) {
            const uint32_t dst0 = (g * nslots + slot) * kv_t;
            for (uint32_t c = 0; c < kv_t; ++c) {
                wr.write_page(stage + (g * kv_t + c) * tile_bytes, dst0 + c, scr_acc);
                // The armed channel reuses one packet header: with_state sends it with a non-blocking NoC write
                // (tt-1xx/api_impl.h:110), so it must leave L1 before the next write rewrites its address.
                noc_async_writes_flushed();
            }
        }
    }

    // 3. arrived: flushed inc behind the last data packet of this connection
    inc.inc(partner_arrived);
    stream.close();

    // 4. the peer's rows for this link are here: tell the workers and the ring core
    noc_semaphore_wait_min(arrived_sem, 1);
    const uint32_t halo_addr = get_semaphore(sem_halo_id);
    for (uint32_t i = 0; i < num_notify; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(notify_arg0 + i);
        noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, halo_addr), 1);
    }
    noc_async_atomic_barrier();
}
