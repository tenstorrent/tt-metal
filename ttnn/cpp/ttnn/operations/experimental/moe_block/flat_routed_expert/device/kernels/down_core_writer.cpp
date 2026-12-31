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
//  - with short expert loads, streams the core's down weights from DRAM (down_weight_blocks.hpp)
// Note: NoC 1 carries the h chain, these weight reads and tile y; every NoC 1 transaction of the core is this RISC's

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
//     core's index, 10.. the expert_schedule.hpp args, then (with the K split) the team args from team_arg_base, then the
//     down weights' address, bank pattern and region offset from down_weight_arg_base. Common
//     args: the N_GU gate/up core xy. "go" is released on the minimum of the done words (a summed count would let fast
//     down cores stand in for a slow one); the coordinator zeroes them again at the end.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "flat_accessors.hpp"
#include "flat_options.hpp"
#include "down_weight_blocks.hpp"
#include "expert_schedule.hpp"
#include "down_projection_k_split_reduce.hpp"

// The h exchange's unicast VC (gate/up -> down heads, the down chains): its own, off the default write VC (1)
constexpr uint8_t h_vc = 0;

void kernel_main() {
    // The reads' transaction id is sticky across programs, and an earlier op may have left one set. If it is one of the h
    // chain's ids (1..3), a forwarded h piece only counts as delivered once the weight read in flight has landed too:
    // K3 at 10K was 11-20% slower that way.
    noc_async_read_set_trid(0);
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t h_all_cb = get_named_compile_time_arg_val("h_all_cb");
    constexpr uint32_t h_all_tiles = get_named_compile_time_arg_val("h_all_tiles");
    constexpr uint32_t h_tile_bytes = flat_options::h_tile_bytes;
    constexpr uint32_t h_pieces = get_named_compile_time_arg_val("h_pieces");
    constexpr uint32_t out_cb = get_named_compile_time_arg_val("out_cb");
    constexpr uint32_t out_tiles = get_named_compile_time_arg_val("out_tiles");
    constexpr uint32_t n_slices = flat_options::h_gather_slices;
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
    static_assert(flat_options::down_projection_k_split == 1 || flat_options::y_row_major);
    const uint32_t gath_ids[4] = {
        flat_options::h_gather_sem_0,
        flat_options::h_gather_sem_1,
        flat_options::h_gather_sem_2,
        flat_options::h_gather_sem_3};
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
    auto write_trid = [](uint32_t src, uint64_t dst, uint32_t bytes, uint32_t trid) {
        for (uint32_t o = 0; o < bytes; o += NOC_MAX_BURST_SIZE) {
            const uint32_t n = bytes - o < NOC_MAX_BURST_SIZE ? bytes - o : NOC_MAX_BURST_SIZE;
            noc_async_write_one_packet_with_trid(src + o, dst + o, n, trid, write_cmd_buf, noc_index, h_vc);
        }
    };

    uint32_t h_pub = 0, h_cons = 0, h_iss = 0, h_fwd = 0, h_rep = 0, h_done = 0;
    uint32_t out_done = 0, go_sent = 0, done_sent = 0;
    // (K split: a core that does not write y relays its reduced column to its partner, on this RISC's NoC)
    constexpr bool relays = flat_options::down_relays && !flat_options::down_writes_y;
    TeamReduceScatter<flat_options::down_projection_k_split, mt> team;
    if constexpr (relays) {
        team.init(flat_options::team_arg_base, num_v);
    }
    // The down weights, with short expert loads (down_weight_blocks.hpp). One read at a time: with more in flight the
    // cores of a bank queue on the links to it (at 800 MHz a second read cost GLM-5.3 1-3% and MiniMax-M4 up to 4%).
    DownWeightBlocks weights;
    weights.init(flat_options::down_weight_arg_base, schedule);
    const uint32_t weight_blocks = weights.on_noc1 ? weights.total : 0;
    uint32_t weight_block = 0;
    bool weight_pending = false;
    auto poll_weights = [&]() {
        if (weight_pending && ncrisc_noc_reads_flushed(noc_index)) {
            cb_push_back(weights.cb, weights.block_tiles);
            ++weight_block;
            weight_pending = false;
        }
        if (!weight_pending && weight_block < weight_blocks &&
            cb_pages_reservable_at_back(weights.cb, weights.block_tiles)) {
            noc_async_read(
                weights.source(schedule, weight_block),
                weights.destination(schedule, weight_block, 0),
                weights.block_bytes);
            weight_pending = true;
        }
    };
    bool y_pending = false;
    while (out_done < num_v || done_sent < num_v || (sxy_e && h_fwd < num_v * h_pieces) ||
           (is_coord && go_sent + 1 < num_v) || (relays && !team.relay_done()) ||
           weight_block < weight_blocks) {
        invalidate_l1_cache();
        poll_weights();
        if constexpr (relays) {
            team.poll_relay();
        }
        if (head) {  // h(v) is complete once all slices of it are in its buffer
            while (h_done < num_v && *gath[h_done % hbuf] >= n_slices * (h_done / hbuf + 1)) {
                ++h_done;
            }
        }
        const uint32_t arrived = head ? h_done * h_pieces : *harr;
        while (sxy_e && h_iss < arrived && h_iss - h_fwd < link_depth && *hsfree + hbuf >= h_iss / h_pieces + 1) {
            const uint32_t off = ((h_iss / h_pieces) % hbuf) * h_bytes + (h_iss % h_pieces) * piece_bytes;
            write_trid(h_all + off, succ_hall + off, piece_bytes, 1 + h_iss % link_depth);
            ++h_iss;
        }
        // (the write command buffer drained first, as gate_up_x_forwarder does: a transaction id's outstanding count
        // only covers requests the NIU has taken - polled right after issuing, the last write can still sit in the
        // command buffer and the id reads "done" before its data has landed, so the successor would read a partial h)
        while (h_fwd < h_iss && !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        while (h_fwd < h_iss &&
               ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, 1 + h_fwd % link_depth)) {
            noc_semaphore_inc(succ_harr, 1);
            ++h_fwd;
        }
        // Forward in pieces as before. Publish each contiguous half to the local
        // unpacker as it lands. Only whole buffers consumed and forwarded earn credit.
        constexpr uint32_t parts = get_named_compile_time_arg_val("stream_h_halves") ? 2 : 1;
        constexpr uint32_t part_tiles = h_all_tiles / parts;
        static_assert(h_all_tiles % parts == 0 && h_pieces % parts == 0);
        while (h_pub < num_v * parts && arrived >= (h_pub + 1) * (h_pieces / parts) &&
               h_pub - h_cons * parts < hbuf * parts) {
            cb_push_back(h_all_cb, part_tiles);
            ++h_pub;
        }
        if (h_cons < h_pub / parts &&
            cb_pages_reservable_at_back(h_all_cb, (hbuf * parts - (h_pub - h_cons * parts) + 1) * part_tiles)) {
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
        if constexpr (flat_options::y_row_major) {
            out_done = num_v;  // (the y writes are down_weight_reader.cpp's)
        } else if (!y_pending && out_done < num_v && cb_pages_available_at_front(out_cb, out_tiles)) {
            const uint32_t src = get_read_ptr(out_cb);
            for (uint32_t r = 0; r < mt; ++r) {
                if ((y_s * mt + r) * kTileRows >= schedule.tokens[y_a]) {
                    continue;
                }
                const uint32_t trow = schedule.first_row[y_a] / kTileRows + y_s * mt + r;
                for (uint32_t c = 0; c < pcd; ++c) {
                    noc_async_write_page(trow * ht + col0 + c, y, src + (r * pcd + c) * out_page);
                }
            }
            y_pending = true;
        }
        if (y_pending && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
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
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    // the write command buffer's packet tag back to transaction ID 0: the next program's plain writes (implicit ID
    // 0) would otherwise carry this kernel's last ID and their barriers / flush checks hang (watcher: "write-capable
    // NOC packet tags must be zero")
    noc_async_write_set_trid(0);
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
