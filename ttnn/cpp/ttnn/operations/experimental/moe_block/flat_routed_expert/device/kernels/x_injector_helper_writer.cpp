// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// x_injector_helper_writer: ships a helper relay's tilized x super-blocks into both primaries' landing rings
// Runs on: x helper relays (p.relays[NR..], one kernel per helper), RISCV_1 (NCRISC), NoC 0
// Responsibilities:
//  - reads tilized super-blocks (L1, CB SB_CB) from x_injector_tilize_compute; no DRAM reads
//  - unicasts each into slot b % LAND_SLOTS of its landing ring on both primary relays (x_injector_writer)
//  - waits for free slots on its CREDIT semaphores (5: primary 0, 6: primary 1, bumped by x_injector_writer),
//    then after the write barrier bumps DATA_SEM (4 or 7) on both primaries

// Flat expert x injector helper writer (an x helper relay's NCRISC). The helper core reads and tilizes every other
// super-block of its rectangle (x_injector_reader.cpp / x_injector_tilize_compute.cpp, stride 2 offset 1) so the
// rectangle's one multicaster (its primary relay, x_injector_writer.cpp) does not have to read all of x
// from DRAM itself: each tilized super-block goes into slot b % LAND_SLOTS of the primary's landing ring once the
// primary freed it (CREDIT_SEM here counts freed slots), then the primary's DATA_SEM is bumped after the write is
// acknowledged. Named CT args: x_super_block_cb, x_landing_slots (LAND_SLOTS), x_primary_data_sem (DATA_SEM, on the
// primary), x_helper_credit_sem (CREDIT_SEM, here); flat_options: MT = row_tiles_per_sub_block, x_tile_bytes,
// local_experts, super_blocks_per_sub_block (NSB)
// RT: 0 primary xy, 1 landing ring address, 2 super-blocks, 3 round, 4 place, 5.. expert_schedule.hpp args
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "flat_options.hpp"
#include "zz_probes.hpp"
#include "expert_schedule.hpp"

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t sb_cb = get_named_compile_time_arg_val("x_super_block_cb");
    constexpr uint32_t mt = flat_options::x_row_tiles;
    constexpr uint32_t tb = flat_options::x_tile_bytes;
    constexpr uint32_t land_slots = get_named_compile_time_arg_val("x_landing_slots");
    constexpr uint32_t data_sem = get_named_compile_time_arg_val("x_primary_data_sem");
    constexpr uint32_t credit_sem = get_named_compile_time_arg_val("x_helper_credit_sem");
    constexpr uint32_t sbt = flat_options::super_block_tiles;
    constexpr uint32_t sb_tiles = mt * sbt, sb_bytes = sb_tiles * tb;
    const uint32_t pxy = moe_block_args::arg(0), land = moe_block_args::arg(1);
    // The schedule: the odd super-blocks of the active experts' stream (the local experts, the super-blocks of a
    // sub-block; RT 3.. expert_schedule.hpp args, CB 7's upper half this RISC's scratch)
    ExpertSchedule schedule;
    // RT 3 / 4: the primary's round (1 + helpers) and this helper's place in it (its super-blocks b % round == place)
    load_schedule<flat_options::local_experts>(schedule, 5, schedule_scratch(ScratchOwner::Ncrisc));
    to_x_schedule(schedule);
    const uint32_t tot_all = schedule.total_sub_blocks * flat_options::super_blocks_per_sub_block,
                   x2s = moe_block_args::arg(5 + kScheduleArgs), x2k = moe_block_args::arg(6 + kScheduleArgs);
    const uint32_t tot_sb = tot_all > x2k ? (tot_all - x2k + x2s - 1) / x2s : 0;
    const uint32_t round_ = moe_block_args::arg(3), place = moe_block_args::arg(4);
    const uint32_t num_sb = tot_sb <= place ? 0 : (tot_sb - place + round_ - 1) / round_;
    const uint64_t prim_land = get_noc_addr(pxy >> 16, pxy & 0xFFFF, land);
    const uint64_t prim_data = get_noc_addr(pxy >> 16, pxy & 0xFFFF, get_semaphore(data_sem));
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(credit_sem));
    // x read once by the helpers: every super-block also goes into the second primary's landing ring (same ring, same
    // arrival semaphore there; RT after the X2 args: its xy), its freed slots counted on semaphore 6 here
    const uint32_t p2xy = moe_block_args::arg(7 + kScheduleArgs);
    const uint64_t prim2_land = get_noc_addr(p2xy >> 16, p2xy & 0xFFFF, land);
    const uint64_t prim2_data = get_noc_addr(p2xy >> 16, p2xy & 0xFFFF, get_semaphore(data_sem));
    volatile tt_l1_ptr uint32_t* credit2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    constexpr uint32_t nsb = flat_options::super_blocks_per_sub_block;
    ZZ_COUNTER(zz_tiles);
    ZZ_COUNTER(zz_credit);
    ZZ_COUNTER(zz_wbar);
    [[maybe_unused]] const uint32_t zz_start = ZZ_NOW();
    // (preload emulation: this helper's super-blocks of the preloaded x sub-blocks are skipped; rb counts the rest)
    const uint32_t p0 = zz::pre_x * nsb, b0 = p0 > x2k ? (p0 - x2k + x2s - 1) / x2s : 0;
    if constexpr (zz::x_hmcast != 0) {
        // (MEASUREMENT: multicast this helper's super-blocks into both rectangles' x rings. Args at 8 + the schedule
        // args: the x ring (gate/up L1), rectangle 0's / 1's NOC0 corners (8 bits each: x0 y0 x1 y1), the freed words
        // here (word i: gate/up core i's freed blocks), the gate/up cores, the arrival semaphore id there)
        constexpr uint32_t kblk = flat_options::x_block_k_tiles, per_sb = sbt / kblk;
        constexpr uint32_t x_slots = flat_options::x_ring_blocks, blk_bytes = mt * kblk * tb, piece = kblk * tb;
        constexpr uint32_t a0 = 8 + kScheduleArgs;
        const uint32_t ring = moe_block_args::arg(a0);
        uint32_t rc[2][4];
        uint32_t ndst[2];
        for (uint32_t r = 0; r < 2; ++r) {
            const uint32_t c = moe_block_args::arg(a0 + 1 + r);
            rc[r][0] = c >> 24;
            rc[r][1] = (c >> 16) & 0xFF;
            rc[r][2] = (c >> 8) & 0xFF;
            rc[r][3] = c & 0xFF;
            ndst[r] = (rc[r][2] - rc[r][0] + 1) * (rc[r][3] - rc[r][1] + 1);
        }
        volatile tt_l1_ptr uint32_t* freed =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(moe_block_args::arg(a0 + 3));
        const uint32_t ngu = moe_block_args::arg(a0 + 4), arr_sem = moe_block_args::arg(a0 + 5);
        for (uint32_t i = 0; i < ngu; ++i) {
            freed[i] = 0;
        }
        volatile tt_l1_ptr uint32_t* xarr_word = freed + 64;  // (16-byte aligned, as the semaphore it lands in)
        uint32_t xarr_val = 0;
        auto freed_min = [&]() {
            invalidate_l1_cache();
            uint32_t m = freed[0];
            for (uint32_t i = 1; i < ngu; ++i) {
                m = freed[i] < m ? freed[i] : m;
            }
            return m;
        };
        auto mc = [&](uint32_t r, uint32_t src, uint32_t dst_l1, uint32_t len) {
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            }
            ncrisc_noc_fast_write_any_len<noc_mode>(
                noc_index,
                write_cmd_buf,
                src,
                get_noc_multicast_addr(rc[r][0], rc[r][1], rc[r][2], rc[r][3], dst_l1),
                len,
                NOC_MULTICAST_WRITE_VC,
                true,
                false,
                ndst[r],
                true,
                zz::x_hmcast == 2);  // (2: posted)
        };
        // batches in flight: each retires (its arrivals multicast) once its writes are acknowledged, in order
        constexpr uint32_t kDepth = 4;
        uint32_t ack_target[kDepth] = {0};
        uint32_t iss = 0, done = 0;
        auto retire = [&](uint32_t keep) {
            auto acked = [&](uint32_t i) {
                return int32_t(NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED) - ack_target[i % kDepth]) >= 0;
            };
            while (done < iss && (iss - done > keep || acked(done))) {
                while (!acked(done)) {
                }
                xarr_val += per_sb * flat_options::x_chain_pieces;
                *xarr_word = xarr_val;
                for (uint32_t r = 0; r < 2; ++r) {
                    mc(r, reinterpret_cast<uint32_t>(xarr_word), get_semaphore(arr_sem), 4);
                }
                ++done;
            }
        };
        for (uint32_t b = b0; b < num_sb; ++b) {
            const uint32_t g = x2k + (place + b * round_) * x2s;  // the super-block's place in the x stream
            ZZ_WAIT(zz_tiles, while (!cb_pages_available_at_front(sb_cb, sb_tiles)) { retire(kDepth); });
            ZZ_WAIT(zz_credit, while (g * per_sb + per_sb > freed_min() + x_slots) { retire(kDepth); });
            retire(kDepth - 1);
            const uint32_t lr = sub_block_row_tiles(schedule, g / nsb);
            const uint32_t src = get_read_ptr(sb_cb);
            for (uint32_t r = 0; r < 2; ++r) {
                for (uint32_t k = 0; k < per_sb; ++k) {
                    const uint32_t dst = ring + ((g * per_sb + k) % x_slots) * blk_bytes;
                    for (uint32_t m = 0; m < lr; ++m) {
                        mc(r, src + (m * sbt + k * kblk) * tb, dst + m * piece, piece);
                    }
                }
            }
            if constexpr (zz::x_hmcast == 2) {  // (posted: the arrivals right behind the data, same VC and paths)
                xarr_val += per_sb * flat_options::x_chain_pieces;
                *xarr_word = xarr_val;
                for (uint32_t r = 0; r < 2; ++r) {
                    mc(r, reinterpret_cast<uint32_t>(xarr_word), get_semaphore(arr_sem), 4);
                }
                ZZ_WAIT(zz_wbar, noc_async_posted_writes_flushed());  // (the word and the super-block read out)
                cb_pop_front(sb_cb, sb_tiles);
                continue;
            }
            ack_target[iss % kDepth] = noc_nonposted_writes_acked[noc_index];
            ++iss;
            ZZ_WAIT(zz_wbar, noc_async_writes_flushed());  // (the super-block read out of L1)
            cb_pop_front(sb_cb, sb_tiles);
        }
        retire(0);
        ZZ_EMIT("ZZ-XH-TILEWAIT", zz_tiles);
        ZZ_EMIT("ZZ-XH-CREDIT", zz_credit);
        ZZ_EMIT("ZZ-XH-WBAR", zz_wbar);
        ZZ_EMIT("ZZ-XH-SPAN", ZZ_NOW() - zz_start);
        noc_async_write_barrier();
        noc_async_full_barrier();
        return;
    }
    for (uint32_t b = b0; b < num_sb; ++b) {
        const uint32_t rb = b - b0;
        ZZ_WAIT(zz_tiles, cb_wait_front(sb_cb, sb_tiles));
        if (rb >= land_slots) {
            ZZ_WAIT(zz_credit, noc_semaphore_wait_min(credit, rb + 1 - land_slots);  // the slot's previous super-block
                    noc_semaphore_wait_min(credit2, rb + 1 - land_slots));
        }
        // (row tile major: a short last sub-block's rows are the super-block's first bytes - only those go)
        const uint32_t g = x2k + (place + b * round_) * x2s;
        const uint32_t bytes = sub_block_row_tiles(schedule, g / nsb) * sbt * tb;
        ASSERT(bytes <= sb_bytes);  // (within its landing slot: the schedule and mt are both the x path's)
        if constexpr ((zz::iso & 8) == 0) {
            noc_async_write(get_read_ptr(sb_cb), prim_land + (rb % land_slots) * sb_bytes, bytes);
            noc_async_write(get_read_ptr(sb_cb), prim2_land + (rb % land_slots) * sb_bytes, bytes);
        }
        ZZ_WAIT(zz_wbar, noc_async_write_barrier());
        noc_semaphore_inc(prim_data, 1);
        noc_semaphore_inc(prim2_data, 1);
        cb_pop_front(sb_cb, sb_tiles);
    }
    ZZ_EMIT("ZZ-XH-TILEWAIT", zz_tiles);
    ZZ_EMIT("ZZ-XH-CREDIT", zz_credit);
    ZZ_EMIT("ZZ-XH-WBAR", zz_wbar);
    ZZ_EMIT("ZZ-XH-SPAN", ZZ_NOW() - zz_start);
    noc_async_atomic_barrier();
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
