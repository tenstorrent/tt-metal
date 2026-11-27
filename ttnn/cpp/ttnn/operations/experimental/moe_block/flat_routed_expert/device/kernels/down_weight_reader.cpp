// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// down_weight_reader: streams a down core's down weights from DRAM; with row-major y, also writes y
// Runs on: down cores (one kernel per column-width group), RISCV_1 (NCRISC), NoC 0
//
// Down weights. This core's slice of every scheduled expert's down weights is a sequence of [K block x columns]
// blocks, one read per block from a contiguous run in one DRAM bank; block k in the bank of its pattern's position
// k % banks (the plan's down_bank_pattern: the bank(s) nearest this core). The
// blocks go into the in1 ring of down_compute.cpp, up to `batch` reads per read barrier. The ring holds about two
// experts' blocks, so the next expert's blocks load while the current one computes.
//
// y. With row-major y (flat_options::y_row_major) the y rows are written from here, on NoC 0, because the BRISC's
// NoC 1 carries the h chain (down_core_writer.cpp); the row-major y writer (y_row_major.hpp) is polled while the
// weight reads wait. When the op runs with the combine, the same writer hands the rows to the combine's cores instead
// of writing DRAM, and this kernel reports each finished expert to the combine (combine_done.hpp).
//
// Named compile-time args: down_weight_cb (the in1 CB), weight_tile_bytes, down_weight_reads_per_barrier; flat_options:
// down_block_tiles (tiles per block), down_blocks_per_expert, local_experts, row_tiles_per_sub_block, down_columns (y
// tile columns this core writes), hidden_tiles (y tile columns in all)
// Runtime args: 0 down weights address, 1 this core's bank pattern (4 bits a position), 2 byte offset of this core's
// run in its banks,
// 3.. the schedule args (expert_schedule.hpp); with row-major y then the y address and this core's first y tile
// column; running with the combine then this core's writer index, report and hand-off args (flat_program.hpp)
#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "combine_done.hpp"
#include "expert_schedule.hpp"
#include "flat_options.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "y_row_major.hpp"
#include "zz_probes.hpp"
#include "zz_hist.hpp"

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t in1_cb = get_named_compile_time_arg_val("down_weight_cb");
    constexpr uint32_t block_tiles = flat_options::down_block_tiles;
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
    constexpr uint32_t batch = get_named_compile_time_arg_val("down_weight_reads_per_barrier");
    constexpr uint32_t local_experts = flat_options::local_experts;
    static_assert(flat_options::row_tiles_per_sub_block == kSubBlockRowTiles);
    constexpr uint32_t y_columns = flat_options::down_columns;
    constexpr uint32_t y_hidden_tiles = flat_options::hidden_tiles;
    constexpr uint32_t block_bytes = block_tiles * tile_bytes;
    constexpr uint32_t blocks_per_expert = flat_options::down_blocks_per_expert;
    constexpr uint32_t banks = flat_options::down_weight_banks;
    constexpr uint32_t ring_blocks = flat_options::down_weight_ring_blocks;
    constexpr bool reads_per_load = flat_options::down_weights_per_load;
    constexpr bool writes_y = flat_options::y_row_major && zz::y_brisc == 0;  // (FLAT_Y_BRISC: the BRISC's)

    // block k of this core's sequence sits at position j = k % banks of its bank pattern (arg 1: position j's bank in
    // bits 4 j ..), in that bank (k / banks) x (the pattern's positions of the bank) + (its positions before j) blocks
    // into the core's run there (the host packs it so: flat_weight_regions)
    const uint32_t pattern = moe_block_args::arg(1);
    const uint32_t run_address = moe_block_args::arg(0) + moe_block_args::arg(2);
    uint32_t pos_bank[banks], pos_count[banks], pos_rank[banks];
    for (uint32_t j = 0; j < banks; ++j) {
        pos_bank[j] = (pattern >> (4 * j)) & 0xF;
        pos_count[j] = 0;
        pos_rank[j] = 0;
        for (uint32_t i = 0; i < banks; ++i) {
            const uint32_t b = (pattern >> (4 * i)) & 0xF;
            pos_count[j] += b == pos_bank[j];
            pos_rank[j] += (b == pos_bank[j] && i < j);
        }
    }
    auto block_source = [&](uint32_t block) {
        const uint32_t j = block % banks;
        return get_noc_addr_from_bank_id<true>(
            pos_bank[j], run_address + ((block / banks) * pos_count[j] + pos_rank[j]) * block_bytes);
    };

    constexpr uint32_t schedule_args = 3;
    ExpertSchedule schedule;
    load_schedule<local_experts>(schedule, schedule_args, schedule_scratch(ScratchOwner::Ncrisc));
    // The blocks this core reads, in order. With down_weights_per_load (a pinned schedule) a load's blocks are read
    // once, into the load's ring region, and the compute frees them after the load's last use; otherwise each entry's
    // blocks are read in turn (a pinned expert's chunks each read its blocks again), into the next ring slots.
    const uint32_t total = (reads_per_load ? schedule.loads : schedule.entries) * blocks_per_expert;
    const uint32_t ring_base = get_write_ptr(in1_cb);  // (nothing pushed yet)
    auto destination = [&](uint32_t block, uint32_t in_batch) {
        if constexpr (reads_per_load) {
            const uint32_t region = schedule.load_region[block / blocks_per_expert];
            return ring_base + (region * blocks_per_expert + block % blocks_per_expert) * block_bytes;
        } else {
            return get_write_ptr(in1_cb) + in_batch * block_bytes;
        }
    };
    auto expert_block = [&](uint32_t block) {
        const uint32_t expert = reads_per_load ? schedule.load_expert[block / blocks_per_expert]
                                               : schedule.expert[block / blocks_per_expert];
        return expert * blocks_per_expert + block % blocks_per_expert;
    };

    // the y writer (row-major y), and its progress reports when running with the combine
    using YWriter =
        std::conditional_t<writes_y, RowMajorYWriter<tt::CBIndex::c_16, y_columns, y_hidden_tiles>, NoYWriter>;
    constexpr uint32_t y_args = schedule_args + kScheduleArgs;
    YWriter y_writer(writes_y ? moe_block_args::arg(y_args) : 0, writes_y ? moe_block_args::arg(y_args + 1) : 0);
    CombineProgress<> combine_progress;
    combine_progress.init(schedule, local_experts, true);
    uint32_t sub_blocks_written = 0;
    auto poll_y = [&]() {
        if constexpr (writes_y) {
            y_writer.issue(schedule);
            if (y_writer.retire(schedule)) {
                ++sub_blocks_written;
                combine_progress.wrote(schedule.expert[y_writer.done_entry]);
                combine_progress.report(false);
            }
        }
    };

    // (MEASUREMENT zz::h_noc0: this RISC - NOC0, dedicated - forwards the h chain instead of the BRISC; the forwarded
    // pieces published in semaphore 11 for the BRISC. Args at zz_h_args: h_all, predecessor xy (0: a chain head),
    // successor xy (0: the chain's tail))
    [[maybe_unused]] uint32_t h_iss = 0, h_fwd = 0, h_done = 0;
    constexpr uint32_t h_pieces = get_named_compile_time_arg_val("h_pieces");
    constexpr uint32_t hbuf = flat_options::h_buffers;
    constexpr uint32_t h_bytes = get_named_compile_time_arg_val("h_all_tiles") * flat_options::h_tile_bytes;
    constexpr uint32_t piece_bytes = h_bytes / h_pieces;
    constexpr uint32_t link_depth = 3;
    const uint32_t ha = zz::h_noc0 ? get_named_compile_time_arg_val("zz_h_args") : 0;
    const uint32_t h_all = zz::h_noc0 ? moe_block_args::arg(ha) : 0;
    const uint32_t h_pxy = zz::h_noc0 ? moe_block_args::arg(ha + 1) : 0;
    const uint32_t h_sxy = zz::h_noc0 ? moe_block_args::arg(ha + 2) : 0;
    const uint64_t succ_harr = get_noc_addr(h_sxy >> 16, h_sxy & 0xFFFF, get_semaphore(flat_options::h_arrived_sem));
    const uint64_t succ_hall = get_noc_addr(h_sxy >> 16, h_sxy & 0xFFFF, h_all);
    const uint32_t h_total = schedule.total_sub_blocks * h_pieces;
    auto hsem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };
    auto h_step = [&]() {
        if constexpr (zz::h_noc0 != 0) {
            if (h_sxy == 0) {
                return;
            }
            invalidate_l1_cache();
            const uint32_t num_v = schedule.total_sub_blocks;
            if (h_pxy == 0) {  // (a head: h(v) complete once every gate/up slice of it is in its buffer)
                const uint32_t gids[3] = {
                    flat_options::h_gather_sem_0, flat_options::h_gather_sem_1, flat_options::h_gather_sem_2};
                while (h_done < num_v &&
                       *hsem(gids[h_done % hbuf]) >= flat_options::gate_up_core_count * (h_done / hbuf + 1)) {
                    ++h_done;
                }
            }
            const uint32_t arrived = h_pxy == 0 ? h_done * h_pieces : *hsem(flat_options::h_arrived_sem);
            while (h_iss < arrived && h_iss - h_fwd < link_depth &&
                   *hsem(flat_options::h_slot_free_sem) + hbuf >= h_iss / h_pieces + 1) {
                const uint32_t off = ((h_iss / h_pieces) % hbuf) * h_bytes + (h_iss % h_pieces) * piece_bytes;
                for (uint32_t o = 0; (zz::iso & 128) == 0 && o < piece_bytes; o += NOC_MAX_BURST_SIZE) {
                    const uint32_t n = piece_bytes - o < NOC_MAX_BURST_SIZE ? piece_bytes - o : NOC_MAX_BURST_SIZE;
                    noc_async_write_one_packet_with_trid(
                        h_all + off + o, succ_hall + off + o, n, 1 + h_iss % link_depth, write_cmd_buf, noc_index, 0);
                }
                ++h_iss;
            }
            while (h_fwd < h_iss && !noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            }
            bool moved = false;
            while (h_fwd < h_iss &&
                   ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, 1 + h_fwd % link_depth)) {
                noc_semaphore_inc(succ_harr, 1);
                ++h_fwd;
                moved = true;
            }
            if (moved) {
                *hsem(11) = h_fwd;
            }
        }
    };
    zz::hist.start(0x100);
    [[maybe_unused]] uint32_t zz_bank_bytes[16] = {};
    [[maybe_unused]] const uint32_t zz_t0 = get_timestamp_32b();
    for (uint32_t block = 0; block < total;) {
        if constexpr (zz::dn_d0 != 0 || zz::dn_d1 != 0) {  // (MEASUREMENT: held-back start, us at 1.35 GHz)
            const uint32_t hold =
                block < blocks_per_expert ? zz::dn_d0 : (block < 2 * blocks_per_expert ? zz::dn_d1 : 0);
            while (get_timestamp_32b() - zz_t0 < hold * 1350u) {
                poll_y();
                h_step();
            }
        }
        uint32_t count = total - block < batch ? total - block : batch;
        if constexpr (reads_per_load) {
            // a batch must not straddle a load boundary: its reservation could need slots of the next load, which a
            // pinned schedule frees only once a later load retires (a deadlock)
            const uint32_t load_left = blocks_per_expert - block % blocks_per_expert;
            count = count < load_left ? count : load_left;
        } else {
            // a batch must not straddle the ring's end either: block b sits in ring slot b % ring_blocks (as the
            // compute reads it), while a batch's reads land linearly from the write pointer, past the ring's end
            const uint32_t ring_left = ring_blocks - block % ring_blocks;
            count = count < ring_left ? count : ring_left;
        }
        uint32_t landing[batch];
        for (uint32_t i = 0; i < count; ++i) {
            while (!cb_pages_reservable_at_back(in1_cb, (i + 1) * block_tiles)) {
                poll_y();
                h_step();
            }
            cb_reserve_back(in1_cb, (i + 1) * block_tiles);
            landing[i] = destination(block + i, i);
        }
        for (uint32_t i = 0; i < count; ++i) {
            if ((zz::iso & 2) == 0 && (block + i) / blocks_per_expert >= zz::pre_w) {
                noc_async_read(block_source(expert_block(block + i)), landing[i], block_bytes);
            }
            if constexpr (zz::on) {
                zz_bank_bytes[pos_bank[expert_block(block + i) % banks]] += block_bytes >> 8;
            }
        }
        if constexpr (noc_mode != DM_DYNAMIC_NOC) {  // (dynamic NoC mode: no such counter; the barrier below)
            while (!ncrisc_noc_reads_flushed(noc_index)) {
                poll_y();
                h_step();
            }
        }
        noc_async_read_barrier();
        zz::hist.add(count * block_bytes);
        cb_push_back(in1_cb, count * block_tiles);
        block += count;
    }
    if constexpr (zz::h_noc0 != 0) {  // (the rest of the h chain)
        while (h_sxy != 0 && h_fwd < h_total) {
            h_step();
            poll_y();
        }
        noc_async_write_set_trid(0);
    }
    if constexpr (writes_y) {
        while (sub_blocks_written < schedule.total_sub_blocks) {
            invalidate_l1_cache();
            poll_y();
            h_step();
        }
        y_writer.finish();
        noc_async_write_barrier();
        combine_progress.report();    // the experts this core writes nothing of
        noc_async_write_set_trid(0);  // (the next program's plain writes carry ID 0)
    }
    zz::hist.emit();
    if constexpr (zz::on) {
        for (uint32_t b = 0; b < 8; ++b) {
            DeviceTimestampedData("ZZ-DBK", (uint64_t(b) << 32) | zz_bank_bytes[b]);
        }
    }
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
