// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Gathers the phase-1 row on every core: each of this core's 1x32 results is multicast (64 B, loopback) into slot c
// of every core's `row` buffer -- q_a's columns also into q_a's output row -- then every core's `arrived` semaphore
// is incremented by this core's column count. Then writes the finished q / kv tiles' row 0 (32 B from each of the
// tile's two upper faces) into the q output row and into row cache_pos of the kv cache. q_heads_tiled: into row 0 of
// each head's q_nope / q_rope tile; the indexer query's tiles into the q_idx row; the indexer key's into row cache_pos
// of the paged TILE key cache. IDX_GATHER: the indexer query's tiles go into core 0's replica instead; core 0 sends
// this chip's heads to every other chip on the line over the fabric, waits for theirs and multicasts the replica.
// ROW_GATHER (qkv_a_split): phase 1 computed only this chip's columns; their owners write them into core 0's row only
// (+1 on its row_sem each: 11 owners each multicasting and incrementing all 72 cores at once queue behind each other
// on the NoC). Core 0 (its fabric connection opened while phase 1 runs) sends the chip's run to every other chip's
// core 0, whose flag for this chip it raises; meanwhile it forwards the other chips' runs to its grid as they land, in
// a fixed order per chip (RunOrder: its own first, then nearest first), each one multicast and then `arrived` (the
// count forwarded) set on every core by one multicast. The q cores add q_a to their matmul a run at a time in that same
// order. Absorb: each q_nope tile's row 0 goes to its slot of the root's q_nope buffer (+1 on the root's qn_sem); the
// root multicasts the whole buffer once every row is in and sets every core's qn_flag. q_rope tiles go into row h of
// the MQA query's last tiles; each finished q_lat tile into row h of its tile. tokens T > 1: row tiles are [T, 32] (T *
// 64 B); token t is row t of each finished tile and goes to its own place: row t * heads + h of the MQA query, row
// cache_pos + t of the kv / key caches, the replica's token-t block (one fabric run per token).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/experimental/deepseek/mla/qkv_decode/device/kernels/run_order.hpp"

#if defined(IDX_GATHER) || defined(ROW_GATHER)
#define FABRIC_GATHER 1
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;
using namespace tt::tt_fabric::linear::experimental;
#endif

namespace {
constexpr uint32_t CB_X = 0, CB_P1_OUT = 2, CB_ROW = 3, CB_Q_OUT = 14, CB_KV_OUT = 18, CB_POS = 19, CB_IK_OUT = 26,
                   CB_QN_ROW = 27, CB_A_OUT = 30, CB_PART = 11, CB_SCALE_Q = 6, CB_CS = 12, CB_TRANS = 13,
                   CB_KV_NEW = 21;
constexpr uint32_t kHalfRowBytes = 32;
constexpr uint32_t kFaceBytes = 16 * 16 * 2;  // a bf16 face; face 1's row 0 starts here

// Row `sr` (< 16) of a bf16 32x32 tile at `src` -> 64 B at `byte_offset` of `page`.
template <typename Accessor>
FORCE_INLINE void write_row0(uint32_t src, const Accessor& out, uint32_t page, uint32_t byte_offset, uint32_t sr = 0) {
    noc_async_write(src + sr * kHalfRowBytes, out.get_noc_addr(page, byte_offset), kHalfRowBytes);
    noc_async_write(
        src + kFaceBytes + sr * kHalfRowBytes, out.get_noc_addr(page, byte_offset + kHalfRowBytes), kHalfRowBytes);
}

// Row `sr` (< 16) of a bf16 32x32 tile at `src` -> row `r` of the bf16 32x32 tile `page` (faces 2 * (r / 16) and +1,
// row r % 16).
template <typename Accessor>
FORCE_INLINE void write_tile_row(uint32_t src, const Accessor& out, uint32_t page, uint32_t r, uint32_t sr = 0) {
    const uint32_t off = (r / 16) * 2 * kFaceBytes + (r % 16) * kHalfRowBytes;
    noc_async_write(src + sr * kHalfRowBytes, out.get_noc_addr(page, off), kHalfRowBytes);
    noc_async_write(src + kFaceBytes + sr * kHalfRowBytes, out.get_noc_addr(page, off + kFaceBytes), kHalfRowBytes);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t q_lora_t = get_named_compile_time_arg_val("q_lora_t");
    constexpr uint32_t max_p1 = get_named_compile_time_arg_val("max_p1");
    constexpr uint32_t max_kv = get_named_compile_time_arg_val("max_kv");
    constexpr uint32_t n_cores = get_named_compile_time_arg_val("n_cores");
    constexpr uint32_t arrived_sem = get_named_compile_time_arg_val("arrived_sem");
    constexpr uint32_t q_tiles = get_named_compile_time_arg_val("q_tiles");
    constexpr uint32_t head_t = get_named_compile_time_arg_val("head_t");
    constexpr uint32_t nope_t = get_named_compile_time_arg_val("nope_t");
    constexpr uint32_t rope_t = get_named_compile_time_arg_val("rope_t");
    constexpr uint32_t q_tiled = get_named_compile_time_arg_val("q_tiled");
    constexpr uint32_t ik_t = get_named_compile_time_arg_val("ik_t");
    constexpr uint32_t max_ik = get_named_compile_time_arg_val("max_ik");
    constexpr uint32_t ik_block_t = get_named_compile_time_arg_val("ik_block_t");
    constexpr uint32_t idx_head_t = get_named_compile_time_arg_val("idx_head_t");
    constexpr uint32_t absorb = get_named_compile_time_arg_val("absorb");
    constexpr uint32_t kv_lora_t = get_named_compile_time_arg_val("kv_lora_t");
    constexpr uint32_t qn_tiles = get_named_compile_time_arg_val("qn_tiles");
    constexpr uint32_t mqa_t = get_named_compile_time_arg_val("mqa_t");
    constexpr uint32_t qn_sem = get_named_compile_time_arg_val("qn_sem");
    constexpr uint32_t qn_flag = get_named_compile_time_arg_val("qn_flag");
    constexpr uint32_t qn_root = get_named_compile_time_arg_val("qn_root");
    constexpr uint32_t p1_part_sem = get_named_compile_time_arg_val("p1_part_sem");
    constexpr uint32_t x_sem = get_named_compile_time_arg_val("x_sem");
    constexpr uint32_t x_bytes = get_named_compile_time_arg_val("x_bytes");  // 0: no multicast of x
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t kRowTileBytes = 64 * tokens;  // a [T, 32] bf16 row tile
    constexpr uint32_t norm_core = get_named_compile_time_arg_val("norm_core");  // n_cores: none
    constexpr uint32_t sq_sem = get_named_compile_time_arg_val("sq_sem");
    constexpr uint32_t cs_sem = get_named_compile_time_arg_val("cs_sem");
    constexpr uint32_t cs_root = get_named_compile_time_arg_val("cs_root");

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w1_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wqb_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<wqb_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto trans_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<trans_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto qa_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto iwq_args = TensorAccessorArgs<qa_args.next_compile_time_args_offset()>();
    constexpr auto ikn_args = TensorAccessorArgs<iwq_args.next_compile_time_args_offset()>();
    constexpr auto ikc_args = TensorAccessorArgs<ikn_args.next_compile_time_args_offset()>();
    constexpr auto ipt_args = TensorAccessorArgs<ikc_args.next_compile_time_args_offset()>();
    constexpr auto iwo_args = TensorAccessorArgs<ipt_args.next_compile_time_args_offset()>();
    constexpr auto qr_args = TensorAccessorArgs<iwo_args.next_compile_time_args_offset()>();
    constexpr auto qi_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    constexpr auto wuk_args = TensorAccessorArgs<qi_args.next_compile_time_args_offset()>();

    uint32_t arg = 0;
    const uint32_t num_p1 = get_arg_val<uint32_t>(arg++);
    uint32_t p1[max_p1];
    for (uint32_t s = 0; s < max_p1; ++s) {
        p1[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_q = get_arg_val<uint32_t>(arg++);
    const uint32_t q_first = get_arg_val<uint32_t>(arg++);
    const uint32_t num_kv = get_arg_val<uint32_t>(arg++);
    uint32_t kv[max_kv];
    for (uint32_t s = 0; s < max_kv; ++s) {
        kv[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_ik = get_arg_val<uint32_t>(arg++);
    uint32_t ik[max_ik];
    for (uint32_t s = 0; s < max_ik; ++s) {
        ik[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_a = get_arg_val<uint32_t>(arg++);
    const uint32_t a_first = get_arg_val<uint32_t>(arg++);
    const uint32_t core_index = get_arg_val<uint32_t>(arg++);
    arg += 2;  // K range: compute's / the reader's
    const uint32_t part = get_arg_val<uint32_t>(arg++);
    const uint32_t owner_x = get_arg_val<uint32_t>(arg++);
    const uint32_t owner_y = get_arg_val<uint32_t>(arg++);
    arg += 1;  // this chip's place on the line: below, from col_base
    // a K piece of a column (part > 0) goes to the column's owner, which multicasts the finished column
    const uint32_t num_row_p1 = part > 0 ? 0u : num_p1;
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    arg += 3;  // w_qkv_a, w_q_b, kv_gamma: the reader's
    const uint32_t cos_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sin_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t trans_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t cache_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t pos_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t q_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t qa_addr = get_arg_val<uint32_t>(arg++);
    arg += 2;  // idx_wq_b, idx_k_norm: the reader's
    const uint32_t ikc_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ipt_addr = get_arg_val<uint32_t>(arg++);
    arg += 1;  // idx_w_out: the reader's
    const uint32_t qr_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t qi_addr = get_arg_val<uint32_t>(arg++);
    arg += 1;  // w_uk: the reader's
    arg += 4;  // mqa_picks, mqa_page_table, mqa_rows, this core's index among their cores: the reader's
    const uint32_t mc_start_x = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_start_y = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_end_x = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_end_y = get_arg_val<uint32_t>(arg++);
    const uint32_t core_xy_arg = arg;
    uint32_t col_base = 0;  // this chip's first row slot (ROW_GATHER)
#ifdef FABRIC_GATHER
    constexpr uint32_t iq_sem = get_named_compile_time_arg_val("iq_sem");
    constexpr uint32_t iq_tiles = get_named_compile_time_arg_val("iq_tiles");
    constexpr uint32_t idx_d_bytes = get_named_compile_time_arg_val("idx_d_bytes");
    constexpr uint32_t idx_chip_bytes = get_named_compile_time_arg_val("idx_chip_bytes");
    constexpr uint32_t idx_rep_bytes = get_named_compile_time_arg_val("idx_rep_bytes");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("idx_ring_size");
    constexpr uint32_t row_sem = get_named_compile_time_arg_val("row_sem");
    constexpr uint32_t per_t = get_named_compile_time_arg_val("per_t");
    // a chip's run of per_t row tiles crosses the fabric in row_packets packets (a packet's payload is bounded)
    constexpr uint32_t tiles_per_packet = get_named_compile_time_arg_val("row_tiles_per_packet");
    constexpr uint32_t row_packets = (per_t + tiles_per_packet - 1) / tiles_per_packet;
    size_t garg = core_xy_arg + 2 * n_cores;
    const uint32_t rep_addr = get_arg_val<uint32_t>(garg++);
    const uint32_t head_base = get_arg_val<uint32_t>(garg++);
    const uint32_t chips_sem = get_arg_val<uint32_t>(garg++);
    col_base = get_arg_val<uint32_t>(garg++);
    const uint32_t row_landing = get_arg_val<uint32_t>(garg++);
    const uint32_t row_flags_arg = garg;  // chip r's row flag on core 0, r < ring_size
    garg += ring_size;
    const bool is_root = get_arg_val<uint32_t>(garg++) != 0;
    const uint32_t num_forward = get_arg_val<uint32_t>(garg++);
    const uint32_t num_backward = get_arg_val<uint32_t>(garg++);
    const uint32_t num_connections = get_arg_val<uint32_t>(garg++);
    const uint32_t root_x = get_arg_val<uint32_t>(core_xy_arg);
    const uint32_t root_y = get_arg_val<uint32_t>(core_xy_arg + 1);
    uint32_t my_iq = 0;
    // core 0's fabric connection: opened before the first send, closed after the last
    RoutingPlaneConnectionManager fabric;
    bool fabric_open = false;
    uint8_t starts[2] = {1, 1};
    uint8_t ranges[2] = {static_cast<uint8_t>(num_forward), static_cast<uint8_t>(num_backward)};
    if (ranges[0] == 0) {  // no chip after this one: the one connection is the backward one
        starts[0] = starts[1];
        ranges[0] = ranges[1];
    }
    // this chip's run [src, src + bytes) to `dst` on core 0 of every other chip, + 1 on their `sem`. One route (its
    // headers) for every send: the pool holds 8 headers a RISC, fewer than the sends of a multi-token step; a header is
    // rewritten only after the previous send's NoC writes left L1.
    int route = -1;
    auto send_run = [&](uint32_t src, uint32_t dst, uint32_t bytes, uint32_t sem) {
        if (!fabric_open) {
            size_t fab_arg = garg;
            open_connections(fabric, num_connections, fab_arg);
            fabric_open = true;
        }
        if (route < 0) {
            route = PacketHeaderPool::allocate_header_n(num_connections);
        } else {
            noc_async_writes_flushed();
        }
        fabric_multicast_noc_fused_unicast_with_atomic_inc(
            fabric,
            static_cast<uint8_t>(route),
            src,
            bytes,
            NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(root_x, root_y, dst, 0), safe_get_noc_addr(root_x, root_y, sem, 0), 1, true},
            starts,
            ranges);
    };
#ifdef ROW_GATHER
    // this chip's row run goes out on headers of its own, built before the run is there: only the address and the size
    // of a packet change
    int run_route = -1;
    constexpr auto kPerPacket = static_cast<UnicastFusedAtomicIncUpdateMask>(
        static_cast<uint32_t>(UnicastFusedAtomicIncUpdateMask::WriteDstAddr) |
        static_cast<uint32_t>(UnicastFusedAtomicIncUpdateMask::PayloadSize));
    const auto run_command = [&](uint32_t t0) {
        return NocUnicastAtomicIncFusedCommandHeader{
            safe_get_noc_addr(root_x, root_y, row_landing + (col_base + t0) * kRowTileBytes, 0),
            safe_get_noc_addr(root_x, root_y, get_arg_val<uint32_t>(row_flags_arg + col_base / per_t), 0),
            1,
            true};
    };
    const auto run_bytes = [](uint32_t t0) {
        return (t0 + tiles_per_packet <= per_t ? tiles_per_packet : per_t - t0) * kRowTileBytes;
    };
#endif
    auto wait_chips = [&](uint32_t sem, uint32_t runs_per_chip) {
        auto* chips = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
        noc_semaphore_wait(chips, (ring_size - 1) * runs_per_chip);
        noc_semaphore_set(chips, 0);
    };
#endif

    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto pos_t = TensorAccessor(pos_args, pos_addr);
    const auto q_out = TensorAccessor(q_args, q_addr);
    const auto qa_out = TensorAccessor(qa_args, qa_addr);
    const auto ik_cache = TensorAccessor(ikc_args, ikc_addr);
    const auto ik_pt = TensorAccessor(ipt_args, ipt_addr);
    const auto qr_out = TensorAccessor(qr_args, qr_addr);
    const auto qi_out = TensorAccessor(qi_args, qi_addr);

    CircularBuffer cb_p1(CB_P1_OUT), cb_row(CB_ROW), cb_q(CB_Q_OUT), cb_kv(CB_KV_OUT), cb_pos(CB_POS), cb_ik(CB_IK_OUT);

    // A multicast rectangle is given start-to-end in the direction the NoC routes.
    const uint64_t mc_base = noc_index == 0 ? get_noc_multicast_addr(mc_start_x, mc_start_y, mc_end_x, mc_end_y, 0)
                                            : get_noc_multicast_addr(mc_end_x, mc_end_y, mc_start_x, mc_start_y, 0);
    if (core_index == cs_root) {
        // ---- cos, sin, trans_mat: read once, multicast into every core's CBs (every core reading them queues on
        // the few banks that hold these tiles), then cs_sem ----
        const auto cos_t = TensorAccessor(cos_args, cos_addr);
        const auto sin_t = TensorAccessor(sin_args, sin_addr);
        const auto trans = TensorAccessor(trans_args, trans_addr);
        const uint32_t cs_l1 = CircularBuffer(CB_CS).get_write_ptr();  // this RISC never pushes: the base
        const uint32_t trans_l1 = CircularBuffer(CB_TRANS).get_write_ptr();
        const uint32_t tile_bytes = get_tile_size(CB_CS);
        for (uint32_t r = 0; r < rope_t; ++r) {
            noc_async_read_page(r, cos_t, cs_l1 + r * tile_bytes);
            noc_async_read_page(r, sin_t, cs_l1 + (rope_t + r) * tile_bytes);
        }
        noc_async_read_page(0, trans, trans_l1);
        noc_async_read_barrier();
        const uint32_t sem = get_semaphore(cs_sem);
        if constexpr (n_cores > 1) {
            noc_async_write_multicast(cs_l1, mc_base | cs_l1, 2 * rope_t * tile_bytes, n_cores - 1);
            noc_async_write_multicast(trans_l1, mc_base | trans_l1, get_tile_size(CB_TRANS), n_cores - 1);
            noc_async_write_barrier();
        }
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), 1);
        if constexpr (n_cores > 1) {
            noc_semaphore_set_multicast(sem, mc_base | sem, n_cores - 1);
            noc_async_write_barrier();
        }
    }
    if constexpr (x_bytes > 0) {
        if (core_index == 0) {
            // ---- x: read once, multicast into every core's CB_X (the same address everywhere), then x_sem ----
            const auto x = TensorAccessor(x_args, x_addr);
            const uint32_t x_l1 = CircularBuffer(CB_X).get_write_ptr();  // this RISC never pushes: the base
            noc_async_read(x.get_noc_addr(0), x_l1, x_bytes);
            noc_async_read_barrier();
            noc_async_write_multicast(x_l1, mc_base | x_l1, x_bytes, n_cores - 1);
            noc_async_write_barrier();
            const uint32_t sem = get_semaphore(x_sem);
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), 1);
            noc_semaphore_set_multicast(sem, mc_base | sem, n_cores - 1);
            noc_async_write_barrier();
        }
    }
#ifdef ROW_GATHER
    if constexpr (ring_size > 1) {
        if (is_root) {  // while phase 1 runs (the handshake is ~4 us of the send otherwise)
            size_t fab_arg = garg;
            open_connections(fabric, num_connections, fab_arg);
            fabric_open = true;
            run_route = PacketHeaderPool::allocate_header_n(num_connections);
            fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                fabric, static_cast<uint8_t>(run_route), starts, ranges, run_command(0), run_bytes(0));
        }
    }
#endif

    // ---- gather the phase-1 row on every core ----
    const uint32_t row = cb_row.get_write_ptr();
    if (part > 0) {
        // this core's K piece ([T, 32] fp32: T * 128 B) into slot part - 1 of the owner's CB_PART, + 1 on its semaphore
        CircularBuffer cb_part(CB_PART);
        const uint32_t slot = cb_part.get_write_ptr() + (part - 1) * 128 * tokens;  // this RISC never pushes: the base
        cb_part.wait_front(1);
        noc_async_write(cb_part.get_read_ptr(), get_noc_addr(owner_x, owner_y, slot), 128 * tokens);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(owner_x, owner_y, get_semaphore(p1_part_sem)), 1);
        noc_async_atomic_barrier();
        cb_part.pop_front(1);
    }
    for (uint32_t s = 0; s < num_row_p1; ++s) {
        const uint32_t c = col_base + p1[s];  // the column's row slot
        cb_p1.wait_front(1);
        const uint32_t src = cb_p1.get_read_ptr();
#ifdef ROW_GATHER
        // into the root's row only: the root multicasts the chip's whole run once (11 owners multicasting to every
        // core at the same moment serialize on the NoC)
        noc_async_write(src, get_noc_addr(root_x, root_y, row + c * kRowTileBytes), kRowTileBytes);
#else
        noc_async_write_multicast_loopback_src(src, mc_base | (row + c * kRowTileBytes), kRowTileBytes, n_cores);
#endif
#ifdef ROW_GATHER
        if (false) {  // the q_a output is not written: the row is the projection
#else
        if (c < q_lora_t) {
#endif
            noc_async_write(src, qa_out.get_noc_addr(0, c * kRowTileBytes), kRowTileBytes);
        }
        noc_async_write_barrier();
        cb_p1.pop_front(1);
    }
    if (num_row_p1 > 0) {
#ifdef ROW_GATHER
        // only the root counts this chip's columns; it then raises every core's `arrived` once for all of them (11
        // owners each incrementing all 72 cores at once -- they finish together when the weights are core-local --
        // queue ~800 NoC atomics behind each other)
        noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(row_sem)), num_row_p1);
#else
        const uint32_t sem_addr = get_semaphore(arrived_sem);
        for (uint32_t i = 0; i < n_cores; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(core_xy_arg + 2 * i);
            const uint32_t y = get_arg_val<uint32_t>(core_xy_arg + 2 * i + 1);
            noc_semaphore_inc(get_noc_addr(x, y, sem_addr), num_row_p1);
        }
#endif
        noc_async_atomic_barrier();
    }
#ifdef ROW_GATHER
    // ---- the chips' runs into every core's row: core 0 sends this chip's and forwards each one as it lands ----
    if (is_root) {
        auto* own = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(row_sem));
        const uint32_t arrived_addr = get_semaphore(arrived_sem);
        const uint32_t me = col_base / per_t;
        const RunOrder<ring_size, get_named_compile_time_arg_val("wraps") == 1> order(me);
        constexpr uint32_t kRunBytes = per_t * kRowTileBytes;
        // chip c's run at `src` into every core's row slots, then `arrived` = m on every core, behind the data on the
        // same NoC and VC. Each count is sent from a word of its own (in this chip's landing slot, which no chip
        // writes), so nothing waits for the previous one to leave
        constexpr uint32_t kCountStride = 16;
        static_assert(ring_size * kCountStride <= kRunBytes || ring_size == 1);
        const uint32_t counts = row_landing + me * kRunBytes;
        for (uint32_t m = 0; m < ring_size; ++m) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts + m * kCountStride) = m + 1;
        }
        auto forward = [&](uint32_t src, uint32_t c, uint32_t m) {
            noc_async_write_multicast_loopback_src(src, mc_base | (row + c * kRunBytes), kRunBytes, n_cores);
            noc_semaphore_set_multicast_loopback_src(counts + (m - 1) * kCountStride, mc_base | arrived_addr, n_cores);
        };
        uint32_t m = 0;  // runs forwarded
        while (m < ring_size) {
            invalidate_l1_cache();
            if (m == 0) {
                if (*own < per_t) {
                    continue;
                }
                // this chip's run (contiguous in the root's row: the owners' unicasts landed before their row_sem
                // increments) to every other chip's landing area, + 1 on its flag for this chip there
                for (uint32_t t0 = 0; t0 < per_t && ring_size > 1; t0 += tiles_per_packet) {
                    if (t0 > 0) {
                        noc_async_writes_flushed();  // the headers of the packet before
                    }
                    fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<kPerPacket>(
                        fabric,
                        static_cast<uint8_t>(run_route),
                        row + (col_base + t0) * kRowTileBytes,
                        run_command(t0),
                        run_bytes(t0));
                }
                forward(row + col_base * kRowTileBytes, me, ++m);
                continue;
            }
            const uint32_t c = order.chip[m];
            auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(row_flags_arg + c));
            if (*flag >= row_packets) {
                *flag = 0;
                forward(row_landing + c * kRunBytes, c, ++m);
            }
        }
        noc_async_write_barrier();
    }
#endif

    if constexpr (norm_core < n_cores) {
        if (core_index == norm_core) {  // s_q into every core's CB_SCALE_Q, then sq_sem
            CircularBuffer cb_sq(CB_SCALE_Q);
            cb_sq.wait_front(1);
            const uint32_t sq_l1 = cb_sq.get_read_ptr();
            const uint32_t sem = get_semaphore(sq_sem);
            uint32_t sq_bytes = get_tile_size(CB_SCALE_Q);
            if constexpr (tokens > 1 && tokens <= 16) {
                if (num_a == 0) {  // compute left row r's scale (fp32) at [r][r]: into all of the row, faces 0 and 1
                    invalidate_l1_cache();
                    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sq_l1);
                    for (uint32_t r = 0; r < tokens; ++r) {
                        const uint32_t v = s[r * 16 + r];
                        for (uint32_t c = 0; c < 16; ++c) {
                            s[r * 16 + c] = v;
                            s[256 + r * 16 + c] = v;
                        }
                    }
                    sq_bytes = (256 + tokens * 16) * sizeof(uint32_t);
                }
            }
            noc_async_write_multicast(sq_l1, mc_base | sq_l1, sq_bytes, n_cores - 1);
            noc_async_write_barrier();
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), 1);
            noc_semaphore_set_multicast(sem, mc_base | sem, n_cores - 1);
            noc_async_write_barrier();
            if (num_a == 0) {  // else this core's compute scales its q_lat tiles by it; nothing pops it then
                cb_sq.pop_front(1);
            }
        }
    }

    // ---- q: row 0 of each finished tile into the q row ----
    const uint32_t qn_row = CircularBuffer(CB_QN_ROW).get_write_ptr();  // the same address on every core
    const uint32_t qn_x = get_arg_val<uint32_t>(core_xy_arg + 2 * qn_root);
    const uint32_t qn_y = get_arg_val<uint32_t>(core_xy_arg + 2 * qn_root + 1);
    uint32_t my_qn = 0;
    for (uint32_t j = 0; j < num_q; ++j) {
        cb_q.wait_front(1);
        const uint32_t g = q_first + j;
        if (g >= q_tiles) {  // the indexer query's
#ifdef IDX_GATHER
            const uint32_t l = g - q_tiles;
            // token t's heads: the replica's rows [t * ring * idx_q_heads, ...) (token-major, the select op's Sq rows)
            constexpr uint32_t tok_bytes = idx_rep_bytes / tokens;
            for (uint32_t tok = 0; tok < tokens; ++tok) {
                const uint32_t dst =
                    rep_addr + tok * tok_bytes + (head_base + l / idx_head_t) * idx_d_bytes + (l % idx_head_t) * 64;
                const uint32_t src = cb_q.get_read_ptr() + tok * kHalfRowBytes;
                noc_async_write(src, get_noc_addr(root_x, root_y, dst), kHalfRowBytes);
                noc_async_write(src + kFaceBytes, get_noc_addr(root_x, root_y, dst + kHalfRowBytes), kHalfRowBytes);
            }
            ++my_iq;
#else
            write_row0(cb_q.get_read_ptr(), qi_out, 0, (g - q_tiles) * kRowTileBytes);
#endif
        } else if constexpr (absorb) {
            const uint32_t head = g / head_t, t = g % head_t;
            if (t < nope_t) {  // into the root's q_nope buffer, slot head * nope_t + t: a [T, 32] tile (rows 0..T-1)
                const uint32_t dst = qn_row + (head * nope_t + t) * kRowTileBytes;
                noc_async_write(cb_q.get_read_ptr(), get_noc_addr(qn_x, qn_y, dst), tokens * kHalfRowBytes);
                noc_async_write(
                    cb_q.get_read_ptr() + kFaceBytes,
                    get_noc_addr(qn_x, qn_y, dst + tokens * kHalfRowBytes),
                    tokens * kHalfRowBytes);
                ++my_qn;
            } else {  // row `head` (token t: tok * heads + head) of the MQA query's rope tiles
                for (uint32_t tok = 0; tok < tokens; ++tok) {
                    const uint32_t r = tok * heads + head;
                    write_tile_row(
                        cb_q.get_read_ptr(), q_out, (r / 32) * mqa_t + kv_lora_t + (t - nope_t), r % 32, tok);
                }
            }
        } else if constexpr (q_tiled) {
            const uint32_t head = g / head_t, t = g % head_t;
            if (t < nope_t) {
                write_tile_row(cb_q.get_read_ptr(), q_out, head * nope_t + t, 0);
            } else {
                write_tile_row(cb_q.get_read_ptr(), qr_out, head * rope_t + (t - nope_t), 0);
            }
        } else {
            write_row0(cb_q.get_read_ptr(), q_out, 0, g * kRowTileBytes);
        }
        noc_async_write_barrier();
        cb_q.pop_front(1);
    }

    if constexpr (absorb) {
        // ---- every head's q_nope row into every core: counted on the root, multicast, then the flag ----
        if (my_qn > 0) {
            noc_semaphore_inc(get_noc_addr(qn_x, qn_y, get_semaphore(qn_sem)), my_qn);
            noc_async_atomic_barrier();
        }
        if (core_index == qn_root) {
            const uint32_t sem = get_semaphore(qn_sem);
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), qn_tiles);
            noc_async_write_multicast(qn_row, mc_base | qn_row, qn_tiles * kRowTileBytes, n_cores - 1);
            noc_async_write_barrier();
            // qn_sem now holds qn_tiles (non-zero): it is the flag's value, into every core's qn_flag (this one's too)
            noc_semaphore_set_multicast_loopback_src(sem, mc_base | get_semaphore(qn_flag), n_cores);
            noc_async_write_barrier();
        }
    }

#ifdef IDX_GATHER
    // ---- the indexer query of every chip into every core's replica ----
    if (my_iq > 0) {
        noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(iq_sem)), my_iq);
        noc_async_atomic_barrier();
    }
    if (is_root) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(iq_sem)), iq_tiles);
        if constexpr (ring_size > 1) {
            for (uint32_t tok = 0; tok < tokens; ++tok) {  // this chip's heads of each token: one run each
                const uint32_t run = rep_addr + tok * (idx_rep_bytes / tokens) + head_base * idx_d_bytes;
                send_run(run, run, idx_chip_bytes, chips_sem);
            }
            wait_chips(chips_sem, tokens);
        }
        noc_async_write_multicast(rep_addr, mc_base | rep_addr, idx_rep_bytes, n_cores - 1);
        noc_async_write_barrier();
    }
#endif
#ifdef FABRIC_GATHER
    if (fabric_open) {
        noc_async_writes_flushed();
        close_connections(fabric);
    }
#endif

    // ---- kv: row 0 of each finished tile into row cache_pos of the cache ----
    if (num_kv > 0 || num_ik > 0) {
        cb_pos.reserve_back(2);
        const uint32_t pos_l1 = cb_pos.get_write_ptr();
        noc_async_read(pos_t.get_noc_addr(0), pos_l1, sizeof(uint32_t));
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos_l1);
        if (num_kv > 0) {
#ifdef MQA_ROWS
            constexpr uint32_t kv_t = kv_lora_t + rope_t;
            constexpr uint32_t kv_new_sem = get_named_compile_time_arg_val("kv_new_sem");
            constexpr uint32_t kv_new_flag = get_named_compile_time_arg_val("kv_new_flag");
            const uint32_t kv_new = CircularBuffer(CB_KV_NEW).get_write_ptr();  // the same address on every core
            const uint32_t hub_x = get_arg_val<uint32_t>(core_xy_arg + 2 * (n_cores - 1));
            const uint32_t hub_y = get_arg_val<uint32_t>(core_xy_arg + 2 * (n_cores - 1) + 1);
#endif
            for (uint32_t s = 0; s < num_kv; ++s) {
                cb_kv.wait_front(1);
#ifdef MQA_ROWS
                // to the first kv core too, for flash_mqa_decode's rows: slot v, a [T, 32] tile (rows 0..T-1)
                const uint32_t slot = kv_new + kv[s] * kRowTileBytes, src = cb_kv.get_read_ptr();
                noc_async_write(src, get_noc_addr(hub_x, hub_y, slot), tokens * kHalfRowBytes);
                noc_async_write(
                    src + kFaceBytes,
                    get_noc_addr(hub_x, hub_y, slot + tokens * kHalfRowBytes),
                    tokens * kHalfRowBytes);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_semaphore(kv_new_sem)), 1);
#endif
                for (uint32_t tok = 0; tok < tokens; ++tok) {  // token t's row: cache row pos + t
                    write_row0(cb_kv.get_read_ptr(), cache, pos + tok, kv[s] * 64, tok);
                }
                noc_async_writes_flushed();
                cb_kv.pop_front(1);
            }
#ifdef MQA_ROWS
            if (core_index == n_cores - 1) {  // all of them, and cache_pos, to every core
                const uint32_t sem = get_semaphore(kv_new_sem);
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), kv_t);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kv_new + kv_t * kRowTileBytes) = pos;
                noc_async_write_multicast(kv_new, mc_base | kv_new, kv_t * kRowTileBytes + 16, n_cores - 1);
                noc_async_write_barrier();
                // the count, non-zero, is the flag's value (this core's too)
                noc_semaphore_set_multicast_loopback_src(sem, mc_base | get_semaphore(kv_new_flag), n_cores);
            }
            noc_async_atomic_barrier();
#endif
            noc_async_write_barrier();
        }

        // ---- the indexer key: row 0 of each finished tile into row pos of the paged TILE key cache ----
        if constexpr (ik_t > 0) {
            if (num_ik > 0) {
                constexpr uint32_t kBlockRows = ik_block_t * 32;
                // token t's key at row pos + t: its page-table entry (a 32 B-aligned chunk of the table's row, then
                // the word), its block's tile row
                uint32_t tile_row[tokens], in_tile[tokens];
                const uint32_t chunk_l1 = pos_l1 + 128;  // CB_POS tile 1
                for (uint32_t tok = 0; tok < tokens; ++tok) {
                    const uint32_t p = pos + tok;
                    const uint32_t entry_off = (p / kBlockRows) * sizeof(uint32_t);
                    noc_async_read(ik_pt.get_noc_addr(0, entry_off & ~31u), chunk_l1, 32);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    const uint32_t page =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_l1)[(entry_off & 31u) / sizeof(uint32_t)];
                    const uint32_t in_block = p % kBlockRows;
                    tile_row[tok] = page * ik_block_t + in_block / 32;
                    in_tile[tok] = in_block % 32;
                }
                for (uint32_t s = 0; s < num_ik; ++s) {
                    cb_ik.wait_front(1);
                    for (uint32_t tok = 0; tok < tokens; ++tok) {
                        write_tile_row(cb_ik.get_read_ptr(), ik_cache, tile_row[tok] * ik_t + ik[s], in_tile[tok], tok);
                    }
                    noc_async_write_barrier();
                    cb_ik.pop_front(1);
                }
            }
        }
    }

    // ---- absorb: row 0 of each finished q_lat tile into row `head` of its MQA query tile ----
    if constexpr (absorb) {
        CircularBuffer cb_a(CB_A_OUT);
        for (uint32_t j = 0; j < num_a; ++j) {
            const uint32_t a = a_first + j;
            const uint32_t head = a / kv_lora_t;
            cb_a.wait_front(1);
            for (uint32_t tok = 0; tok < tokens; ++tok) {  // token t's: row t * heads + head
                const uint32_t r = tok * heads + head;
                write_tile_row(cb_a.get_read_ptr(), q_out, (r / 32) * mqa_t + a % kv_lora_t, r % 32, tok);
            }
            noc_async_write_barrier();
            cb_a.pop_front(1);
        }
    }
}
