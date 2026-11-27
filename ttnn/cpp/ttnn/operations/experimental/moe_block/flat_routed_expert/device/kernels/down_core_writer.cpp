// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// down_core_writer: a down core's h receiver / chain forwarder, tile-y writer and (coordinator) go releaser
// Runs on: down cores (p.down, one kernel per column-width group), RISCV_0 (BRISC), NoC 1
// Responsibilities:
//  - receives h: a chain head gathers every gate/up core's slice (GATH), others get pieces from the predecessor
//    (HARR); forwards each piece to the successor's h_all (VC 0, trids) once it freed it (HSFREE)
//  - pushes complete h_all(v) to down_compute; writes y as bfp8 tiles to DRAM from OUT_CB (with row-major y,
//    flat_options::y_row_major, down_weight_reader.cpp writes y)
//  - reports freed h to the predecessor's HSFREE and done counts to the coordinator's words; the coordinator
//    bumps GO on every gate/up core (gate_up_core_reader) once all down cores are done with v
// Note: NoC 1 carries the h chain (and tile y); the down weight reads are on NoC 0 (down_weight_reader).

// Down core writer (BRISC, NOC1): a down core's h receiver and y writer, a non-blocking event loop that
//   * receives h of every virtual expert: a chain head gathers it directly (every gate/up core writes its slice here,
//     GATH counts the slices), other cores get it from their chain predecessor in H_PIECES pieces (HARR counts
//     pieces); each piece is forwarded to the successor as soon as it is here and the successor has freed its h_all
//     (HSFREE, in whole h), up to LINK_DEPTH pieces in flight (NoC transaction ids); h_all(v) goes to compute once
//     complete, and min(consumed, forwarded) h is reported to the predecessor (atomic delta),
//   * writes each output block ([MT x PCD] bf16 tiles of virtual expert v) to y in DRAM (interleaved, tile (row, col) =
//     page row * HT + col), frees its slot once the writes are acknowledged, and reports it to the coordinator,
//   * on the coordinator: counts the virtual experts every down core has finished and releases the gate/up cores'
//     next h ("go": a gate/up core writes its slice of h(v) once every down core is done with down(v - 1), which
//     implies every chain head has consumed and forwarded h(v - 1)).
//
// Named CT args: h_all_cb (H_ALL_CB), h_all_tiles (H_ALL_TILES), h_pieces (H_PIECES), out_cb (OUT_CB), out_tiles
//     (OUT_TILES); flat_options: H_TILE_BYTES = h_tile_bytes, N_SLICES = gate_up_core_count, N_DOWN = down_core_count,
//     HARR_SEM = h_arrived_sem, HSFREE_SEM = h_slot_free_sem, DONE_SEM = down_done_sem, GO_SEM = go_sem, HBUF =
//     h_buffers (h_all buffers: h(v) lives in buffer v % HBUF; a gate/up core writes its slice of h(v) once every down
//     core is done with down(v - HBUF)), MT = row_tiles_per_sub_block (row tiles per virtual expert), PCD =
//     down_columns, HT = hidden_tiles, h_gather_sem_0 .. _2 (the GATH sem ids of h buffers 0..2: slices of h(v) are
//     counted per buffer v % HBUF, one shared count could be completed by a fast core's next slice), the local experts
//     = local_experts
// RT: 0 h_all address, 1 predecessor xy (0: head), 2 successor xy (0: tail), 3 coordinator xy, 4 is coordinator,
//     5 N_GU, 6 y DRAM address, 7 first y tile column, 8 address of the coordinator's per-down-core done words, 9 this
//     core's index, 10.. the expert_schedule.hpp args. Common args: the N_GU gate/up core xy. "go" is released on the
//     minimum of the done words (a summed count would let fast down cores stand in for a slow one); the coordinator
//     zeroes them again at the end.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "flat_accessors.hpp"
#include "flat_options.hpp"
#include "expert_schedule.hpp"
#include "zz_hist.hpp"
#include "y_row_major.hpp"
#include "combine_done.hpp"

// The h exchange's unicast VC (gate/up -> down heads, the down chains): its own, off the default write VC (1)
constexpr uint8_t h_vc = 0;

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t h_all_cb = get_named_compile_time_arg_val("h_all_cb");
    constexpr uint32_t h_all_tiles = get_named_compile_time_arg_val("h_all_tiles");
    constexpr uint32_t h_tile_bytes = flat_options::h_tile_bytes;
    constexpr uint32_t h_pieces = get_named_compile_time_arg_val("h_pieces");
    constexpr uint32_t out_cb = get_named_compile_time_arg_val("out_cb");
    constexpr uint32_t out_tiles = get_named_compile_time_arg_val("out_tiles");
    constexpr uint32_t n_slices = flat_options::gate_up_core_count;
    constexpr uint32_t n_down = flat_options::down_core_count;
    constexpr uint32_t harr_sem_id = flat_options::h_arrived_sem;
    constexpr uint32_t hsfree_sem_id = flat_options::h_slot_free_sem;
    constexpr uint32_t done_sem_id = flat_options::down_done_sem;
    constexpr uint32_t go_sem_id = flat_options::go_sem;
    constexpr uint32_t hbuf = flat_options::h_buffers;
    constexpr uint32_t mt = flat_options::row_tiles_per_sub_block;
    constexpr uint32_t pcd = flat_options::down_columns;
    constexpr uint32_t ht = flat_options::hidden_tiles;
    static_assert(hbuf <= 4);
    const uint32_t gath_ids[4] = {
        flat_options::h_gather_sem_0, flat_options::h_gather_sem_1, flat_options::h_gather_sem_2, 0};
    constexpr uint32_t h_bytes = h_all_tiles * h_tile_bytes;
    constexpr uint32_t piece_bytes = h_bytes / h_pieces;
    constexpr uint32_t link_depth = 3;

    const uint32_t h_all = moe_block_args::arg(0);
    const uint32_t pxy = moe_block_args::arg(1), sxy = moe_block_args::arg(2), cxy = moe_block_args::arg(3);
    const bool is_coord = moe_block_args::arg(4) != 0;
    const uint32_t n_gu = moe_block_args::arg(5);
    // y is the bfp8 tile buffer shaped like the dispatch buffer: sub-block s of an entry writes its row tiles
    // first_row / 32 + s * MT + r, only those below the entry's token count
    constexpr uint32_t out_page = get_tile_size(out_cb);
    const auto y = TensorAccessor(flat_acc::y, moe_block_args::arg(6), out_page);
    // The schedule (RT 10.. its args, the local experts); the compute gets it in CB 6
    constexpr uint32_t local_experts = flat_options::local_experts;
    ExpertSchedule schedule;
    load_schedule<local_experts>(schedule, 10, schedule_scratch(ScratchOwner::Brisc));
    publish_schedule(schedule, tt::CBIndex::c_6);
    const uint32_t num_v = schedule.total_sub_blocks;
    uint32_t y_a = 0, y_s = 0;  // (active expert, sub-block) of output out_done
    const uint32_t sxy_e = sxy;
    constexpr uint32_t n_down_e = n_down;
    const uint32_t col0 = moe_block_args::arg(7);
    const uint32_t done_words = moe_block_args::arg(8);
    const uint32_t my_index = moe_block_args::arg(9);
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };
    volatile tt_l1_ptr uint32_t* harr = sem(harr_sem_id);
    volatile tt_l1_ptr uint32_t* hsfree = sem(hsfree_sem_id);
    volatile tt_l1_ptr uint32_t* gath[4] = {sem(gath_ids[0]), sem(gath_ids[1]), sem(gath_ids[2]), sem(gath_ids[3])};
    volatile tt_l1_ptr uint32_t* done_sem = sem(done_sem_id);
    const uint64_t pred_free = get_noc_addr(pxy >> 16, pxy & 0xFFFF, get_semaphore(hsfree_sem_id));
    const uint64_t succ_harr = get_noc_addr(sxy >> 16, sxy & 0xFFFF, get_semaphore(harr_sem_id));
    const uint64_t succ_hall = get_noc_addr(sxy >> 16, sxy & 0xFFFF, h_all);
    const uint64_t done_noc = get_noc_addr(cxy >> 16, cxy & 0xFFFF, done_words + 4 * my_index);
    volatile tt_l1_ptr uint32_t* dw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_words);
    const bool head = pxy == 0;
    static constexpr uint8_t hn = noc_index;
    auto write_trid = [](uint32_t src, uint64_t dst, uint32_t bytes, uint32_t trid) {
        for (uint32_t o = 0; (zz::iso & 128) == 0 && o < bytes; o += NOC_MAX_BURST_SIZE) {
            const uint32_t n = bytes - o < NOC_MAX_BURST_SIZE ? bytes - o : NOC_MAX_BURST_SIZE;
            noc_async_write_one_packet_with_trid(src + o, dst + o, n, trid, write_cmd_buf, hn, h_vc);
        }
    };

    zz::hist_y.start(0x300);
    // (MEASUREMENT, pseudo tile hand-off: zz_probes.hpp pseudo_tiles. Args from 17: ports P, slots a port S, slot
    // stride, this core's grant words, the ports' ring, their landed counters (L1 addresses alike on every port),
    // then the ports' noc xy. A row tile r of the y buffer goes to port r % P, slot (its rows to that port) % S, this
    // core's columns at col0 x the tile size; landed[my_index] there +1 per row tile once flushed.)
    constexpr uint32_t kPt = 17;
    [[maybe_unused]] const uint32_t pt_ports = zz::pseudo_tiles ? moe_block_args::arg(kPt) : 1;
    [[maybe_unused]] const uint32_t pt_slots = zz::pseudo_tiles ? moe_block_args::arg(kPt + 1) : 1;
    [[maybe_unused]] const uint32_t pt_stride = zz::pseudo_tiles ? moe_block_args::arg(kPt + 2) : 0;
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* pt_grants =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zz::pseudo_tiles ? moe_block_args::arg(kPt + 3) : 0);
    [[maybe_unused]] const uint32_t pt_ring = zz::pseudo_tiles ? moe_block_args::arg(kPt + 4) : 0;
    [[maybe_unused]] const uint32_t pt_landed = zz::pseudo_tiles ? moe_block_args::arg(kPt + 5) : 0;
    [[maybe_unused]] uint32_t pt_issued[32] = {}, pt_pend[32] = {};
    [[maybe_unused]] uint32_t pt_r = 0;
    auto pt_xy = [&](uint32_t d) { return moe_block_args::arg(kPt + 6 + d); };
    if constexpr (zz::pseudo_tiles != 0) {
        for (uint32_t d = 0; d < pt_ports; ++d) {
            pt_grants[d] = 0;
        }
        const uint32_t g = pt_xy(0);
        noc_semaphore_inc(get_noc_addr(g & 0xFFFF, g >> 16, get_semaphore(0)), 1);  // (the gate on port 0)
        noc_async_atomic_barrier();
    }
    // (MEASUREMENT FLAT_Y_BRISC: the row-major y writer here - args 17 (y), 18 (first column), then the writer index /
    // report / hand-off block - instead of on the weight-reading NCRISC)
    constexpr bool y_here = flat_options::y_row_major && zz::y_brisc != 0;
    using YWriter = std::conditional_t<y_here, RowMajorYWriter<tt::CBIndex::c_16, pcd, ht>, NoYWriter>;
    YWriter y_writer(y_here ? moe_block_args::arg(17) : 0, y_here ? moe_block_args::arg(18) : 0);
    CombineProgress<> combine_progress;
    combine_progress.init(schedule, local_experts, true);
    uint32_t y_written = 0;
    uint32_t h_pub = 0, h_cons = 0, h_iss = 0, h_fwd = 0, h_rep = 0, h_done = 0;
    uint32_t out_done = 0, go_sent = 0, done_sent = 0;
    bool y_pending = false;
    while (out_done < num_v || done_sent < num_v || (sxy_e && h_fwd < num_v * h_pieces) ||
           (is_coord && go_sent + 1 < num_v) || (y_here && y_written < num_v)) {
        invalidate_l1_cache();
        if (head) {  // h(v) is complete once all slices of it are in its buffer
            while (h_done < num_v && *gath[h_done % hbuf] >= n_slices * (h_done / hbuf + 1)) {
                ++h_done;
            }
        }
        const uint32_t arrived = head ? h_done * h_pieces : *harr;
        if constexpr (zz::h_noc0 != 0) {  // (the NCRISC forwards: its count)
            h_fwd = *sem(11);
        }
        while (zz::h_noc0 == 0 && sxy_e && h_iss < arrived && h_iss - h_fwd < link_depth &&
               *hsfree + hbuf >= h_iss / h_pieces + 1) {
            const uint32_t off = ((h_iss / h_pieces) % hbuf) * h_bytes + (h_iss % h_pieces) * piece_bytes;
            write_trid(h_all + off, succ_hall + off, piece_bytes, 1 + h_iss % link_depth);
            ++h_iss;
        }
        // (the write command buffer drained first, as gate_up_x_forwarder does: a transaction id's outstanding count
        // only covers requests the NIU has taken - polled right after issuing, the last write can still sit in the
        // command buffer and the id reads "done" before its data has landed, so the successor would read a partial h)
        while (h_fwd < h_iss && !noc_cmd_buf_ready(hn, write_cmd_buf)) {
        }
        while (h_fwd < h_iss && ncrisc_noc_nonposted_write_with_transaction_id_flushed(hn, 1 + h_fwd % link_depth)) {
            noc_semaphore_inc(succ_harr, 1);
            ++h_fwd;
        }
        if (h_pub < num_v && arrived >= (h_pub + 1) * h_pieces && h_pub - h_cons < hbuf) {
            cb_push_back(h_all_cb, h_all_tiles);
            ++h_pub;
        }
        if (h_cons < h_pub && cb_pages_reservable_at_back(h_all_cb, (hbuf - (h_pub - h_cons) + 1) * h_all_tiles)) {
            ++h_cons;
        }
        const uint32_t freed = sxy_e && h_fwd / h_pieces < h_cons ? h_fwd / h_pieces : h_cons;
        if (freed > h_rep) {
            if (!head) {
                noc_semaphore_inc(pred_free, freed - h_rep);
            }
            h_rep = freed;
        }
        // down(v) is done for the coordinator (which releases the gate/up cores' next h, HBUF deep) once this core's
        // compute has popped h(v) and h(v) has gone on down the chain: its h buffer is free. Its y writes need not
        // have landed (each core's final write barrier covers them); waiting for them would put the y write latency
        // on the critical path of every sub-block.
        if (freed > done_sent) {
            noc_semaphore_inc(done_noc, freed - done_sent);
            done_sent = freed;
        }
        if constexpr (y_here) {
            out_done = num_v;
            y_writer.issue(schedule);
            if (y_writer.retire(schedule)) {
                ++y_written;
                combine_progress.wrote(schedule.expert[y_writer.done_entry]);
                combine_progress.report(false);
            }
        } else if constexpr (flat_options::y_row_major) {
            out_done = num_v;  // (the y writes are down_weight_reader.cpp's)
        } else if (
            zz::pseudo_tiles != 0 && !y_pending && out_done < num_v && cb_pages_available_at_front(out_cb, out_tiles)) {
            // (pseudo tile hand-off: the sub-block's row tiles one by one, each once its port has granted a slot)
            const uint32_t src = get_read_ptr(out_cb);
            for (; pt_r < mt; ++pt_r) {
                if ((y_s * mt + pt_r) * kTileRows >= schedule.tokens[y_a]) {
                    continue;
                }
                const uint32_t trow = schedule.first_row[y_a] / kTileRows + y_s * mt + pt_r;
                const uint32_t d = trow % pt_ports;
                if (pt_grants[d] < pt_issued[d] + 1) {
                    break;  // (no slot yet: the rest of the sub-block on a later pass)
                }
                // (the slot's tile size: stride / hidden tiles - 1088 bfp8, or 2048 for the bf16-sized emulation, which
                // reads past this row tile's bfp8 tiles: timing only)
                const uint32_t pt_tile = pt_stride / ht;
                const uint32_t slot = pt_ring + (pt_issued[d] % pt_slots) * pt_stride + col0 * pt_tile;
                const uint32_t xy = pt_xy(d);
                noc_async_write(src + pt_r * pcd * out_page, get_noc_addr(xy & 0xFFFF, xy >> 16, slot), pcd * pt_tile);
                ++pt_issued[d];
                ++pt_pend[d];
            }
            if (pt_r == mt) {
                pt_r = 0;
                y_pending = true;
            }
        } else if (
            zz::pseudo_tiles == 0 && !y_pending && out_done < num_v && cb_pages_available_at_front(out_cb, out_tiles)) {
            const uint32_t src = get_read_ptr(out_cb);
            for (uint32_t r = 0; r < mt; ++r) {
                if ((y_s * mt + r) * kTileRows >= schedule.tokens[y_a]) {
                    continue;
                }
                const uint32_t trow = schedule.first_row[y_a] / kTileRows + y_s * mt + r;
                for (uint32_t c = 0; (zz::iso & 256) == 0 && c < pcd; ++c) {
                    noc_async_write_page(trow * ht + col0 + c, y, src + (r * pcd + c) * out_page);
                }
                zz::hist_y.add(pcd * out_page);
            }
            y_pending = true;
        }
        if (y_pending && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            if constexpr (zz::pseudo_tiles != 0) {
                for (uint32_t d = 0; d < pt_ports; ++d) {
                    if (pt_pend[d] != 0) {
                        const uint32_t xy = pt_xy(d);
                        noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, pt_landed + 4 * my_index), pt_pend[d]);
                        pt_pend[d] = 0;
                    }
                }
            }
            cb_pop_front(out_cb, out_tiles);
            ++out_done;
            if (++y_s == schedule.sub_blocks[y_a]) {
                y_s = 0;
                ++y_a;
            }
            y_pending = false;
        }
        bool all_done = is_coord && go_sent + 1 < num_v;
        for (uint32_t d = 0; all_done && d < n_down_e; ++d) {
            all_done = dw[d] >= go_sent + 1;
        }
        if (all_done) {
            for (uint32_t p = 0; p < n_gu; ++p) {
                const uint32_t xy = get_common_arg_val<uint32_t>(p);
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(go_sem_id)), 1);
            }
            ++go_sent;
        }
    }
    if (is_coord) {  // every core's last report is in once all words reach NUM_V; leave them zeroed for the next run
        for (uint32_t d = 0; d < n_down_e; ++d) {
            while (true) {
                invalidate_l1_cache();
                if (dw[d] >= num_v) {
                    break;
                }
            }
        }
        for (uint32_t d = 0; d < n_down_e; ++d) {
            dw[d] = 0;
        }
    }
    if constexpr (y_here) {
        y_writer.finish();
        noc_async_write_barrier();
        combine_progress.report();  // (the experts this core writes nothing of)
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    if constexpr (zz::pseudo_tiles != 0) {  // (this writer done: port 0's semaphore 2)
        const uint32_t g = pt_xy(0);
        noc_semaphore_inc(get_noc_addr(g & 0xFFFF, g >> 16, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
    }
    // the write command buffer's packet tag back to transaction ID 0: the next program's plain writes (implicit ID
    // 0) would otherwise carry this kernel's last ID and their barriers / flush checks hang (watcher: "write-capable
    // NOC packet tags must be zero")
    noc_async_write_set_trid(0);
    if constexpr (y_here && zz::y_noc0 != 0) {  // (the y writes' NoC too: its tag back to 0, everything retired)
        noc_async_write_set_trid(0, 0);
        noc_async_full_barrier(0);
    }
    zz::hist_y.emit();
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
