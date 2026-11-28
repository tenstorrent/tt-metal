// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Expert weight streamer of the Hy4 decode MoE program (NCRISC, NOC0), for the gate|up and the down cores alike
// (fused/moe/program.py). Derived from models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_union_reader.cpp.
//
// A DRAM bank holds, per expert, `pb` items of item_bytes for the cores of that bank (layout.py). The union of picked
// experts ([U, ids] in the meta page) makes the work list v = slot * pb + t; this core streams the items with
// v % modulus == residue, in order, each as item_blocks blocks of block_bytes (n_pk equal NOC packets per block)
// into a ring of ring_blocks blocks, extra_in_flight + 1 blocks outstanding (one transaction id per block).
// With PLAIN_TERMS = 2 a plain slot (ctl[1] = the first one) is stored as two consecutive entries (the weight as
// two BFP4 terms, layout.py two_terms): its item is followed by the same item of the next entry.
// With HY4_GATE_UP_SHARED the gate|up stream is in the shared order (layout.py order "shared": an entry is its gate
// tiles K-major, then its up tiles): the gate|up reader (the one whose residue is its index; the define reaches every
// kernel of the program) takes each block's first half of packets from the gate tiles and the second half from the
// up tiles item_bytes / 2 further on, so a block lands as [kb gate tiles][kb up tiles] (gate_up_compute.cpp reads it
// column-major). Same bank, same bytes, same packets.
// With HY4_DOWN_SHARED the down stream is in the shared order (layout.py: an entry is its K tile rows, each the bank's
// 24 output tile columns): the down reader (not a fixed stream, its residue not its index) takes a block as one run
// per K tile row, the core's `cols` adjacent tiles of that row (block_bytes / rows bytes, a bank row apart), so the
// block lands K-major (down_compute.cpp reads it row by row). Same bank, same bytes; `rows` packets instead of n_pk.
//
// The core's constants (stream address, bank, virtual channel, index) are its sync words (moe_common.hpp CFG_*).
// compile-time args: [cb_w, cb_ctl, cb_meta, pb, item_bytes, item_blocks, block_tiles, block_bytes, n_pk, ring_blocks,
//                     extra_in_flight, expert_stride_bytes, modulus, residue_is_index, offset_per_index]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"
#if defined(STREAM_THEN_CUT) || defined(STREAM_THEN_SCAN)
#include "router_pick.hpp"
#endif

#ifndef PLAIN_TERMS
#define PLAIN_TERMS 1
#endif

void kernel_main() {
#ifdef HY4_LAUNCH_ONLY  // measurement only: what launching this program costs
    return;
#endif
    constexpr uint32_t modulus = get_compile_time_arg_val(12);
    constexpr uint32_t residue_is_index = get_compile_time_arg_val(13);  // gate|up: the core's share of the items
    constexpr uint32_t offset_per_index = get_compile_time_arg_val(14);  // down: the core's columns in the bank
    invalidate_l1_cache();
#ifdef HY4_STREAM_RT  // the stream's address is this launch's common runtime argument 0 (one program for many layers)
    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
#else
    const uint32_t w_addr = hy4moe::cfg(hy4moe::CFG_W_ADDR) << 5;  // (stored >> 5)
#endif
    const uint32_t bank_id = hy4moe::cfg(hy4moe::CFG_BANK);
    const uint32_t vc = hy4moe::cfg(hy4moe::CFG_VC);
    const uint32_t index = hy4moe::cfg(hy4moe::CFG_INDEX);
    const uint32_t residue = residue_is_index ? index : 0;
#if defined(HY4_GATE_UP_SHARED) && !defined(STREAM_FIXED)
    constexpr bool split_block = residue_is_index != 0;  // the gate|up reader on the shared order
#else
    constexpr bool split_block = false;
#endif
#if defined(HY4_DOWN_SHARED) && !defined(STREAM_FIXED)
    constexpr bool row_runs = residue_is_index == 0;  // the down reader on the shared order
#else
    constexpr bool row_runs = false;
#endif
    // row_runs: K tile rows of an entry (its bytes in a bank / the bank's 24 tiles of 576 B a row)
    constexpr uint32_t k_rows = row_runs ? get_compile_time_arg_val(11) / (24 * 576) : 1;
    const uint32_t core_offset = index * (offset_per_index / k_rows);

    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ctl = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t pb = get_compile_time_arg_val(3);
    constexpr uint32_t item_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t item_blocks = get_compile_time_arg_val(5);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t block_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t n_pk = get_compile_time_arg_val(8);
    constexpr uint32_t ring_blocks = get_compile_time_arg_val(9);
    constexpr uint32_t extra_in_flight = get_compile_time_arg_val(10);
    constexpr uint32_t expert_stride = get_compile_time_arg_val(11);

    constexpr uint32_t n_reads = row_runs ? k_rows : n_pk;  // packets of a block
    constexpr uint32_t pkt = block_bytes / n_reads;
    static_assert(pkt * n_reads == block_bytes && pkt <= NOC_MAX_BURST_SIZE, "a block is n_reads equal packets");
    static_assert(!row_runs || (pb == 1 && item_blocks == 1 && k_rows >= 1), "shared down: one block an entry");
    constexpr uint32_t row_stride = expert_stride / k_rows;  // row_runs: from a K tile row to the next in the bank
    static_assert(!split_block || (pb == 1 && n_pk % 2 == 0), "shared order: one item an entry, two halves a block");
    // bytes the item's read position moves per block, and to the same item of the next entry after an item
    constexpr uint32_t block_step = split_block ? block_bytes / 2 : block_bytes;
    constexpr uint32_t up_offset = item_bytes / 2;  // split_block: the up tiles of the item
    static_assert(ring_blocks >= extra_in_flight + 2 && ring_blocks <= 15, "ring size (one transaction id per block)");

    const uint32_t cb_base = get_write_ptr(cb_w);  // the ring's first block (nothing reserved yet)
    const uint32_t cb_end = cb_base + ring_blocks * block_bytes;
    volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl));
    [[maybe_unused]] volatile tt_l1_ptr uint16_t* ids =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_meta) + hy4moe::META_IDS);

#if defined(HY4_PLAIN_EARLY) && !defined(STREAM_FIXED) && !defined(STREAM_EARLY)
#define HY4_EARLY_ITEM 1
    // (program.py plain_early; an expert core's streamer) The plain slots are the union's first HY4_PLAIN_EARLY
    // slots (entries HY4_PLAIN_ID0 ..), whatever the router picks: this core's plain item (at most one) is read
    // from the kernel's start. The first ring_blocks - 1 blocks need no room that the compute kernel has to make;
    // before any further block the core's BRISC must have said that x is on the chip (SEM_PRE = 1: the compute
    // kernel takes the item's blocks then, gate_up_compute_hifi.cpp), else the item stops there (the BRISC ends the
    // launch for this core). A down core's plain item is PLAIN_TERMS blocks, fewer than that: it never waits.
    // Every block issued here is pushed before the release is waited for.
    // HY4_PRE_SLOTS (moe_common.hpp): a gate|up core's early item may also be a GUESSED routed expert (its local id
    // a common runtime argument): one item of item_blocks blocks, the same way. The down cores read only the plain
    // item early; after the release they leave out the guesses that no row picked (ctl[2], down_writer.cpp).
    // early_total: the work items known before the release, for this role
    constexpr uint32_t early_total = (residue_is_index ? HY4_PRE_SLOTS : HY4_PLAIN_EARLY) * pb;
    static_assert(PLAIN_TERMS > 1 && early_total <= modulus, "plain_early: one early item a core at most");
    static_assert(extra_in_flight >= 1, "plain_early: the ring's bookkeeping");
    static_assert(
        residue_is_index || PLAIN_TERMS * item_blocks < ring_blocks,
        "plain_early: a down core's plain item fits the ring's free start (it has no go to wait for)");
    uint32_t early_blocks = 0;
    uint32_t v0 = residue;  // the core's first item after the release
    if (index != hy4moe::CFG_IDLE && residue + 1 <= early_total) {
        v0 = residue + modulus;
        const uint32_t e_slot = residue / pb;
        const bool e_plain = e_slot + 1 <= HY4_PLAIN_EARLY;
#ifdef HY4_PRE_ARG  // (the gate|up streamer of a chip with guessed slots)
        const uint32_t e_id =
            e_plain ? HY4_PLAIN_ID0 + e_slot : get_common_arg_val<uint32_t>(HY4_PRE_ARG + e_slot - HY4_PLAIN_EARLY);
#else
        const uint32_t e_id = HY4_PLAIN_ID0 + e_slot;
#endif
        const uint32_t e_blocks = e_plain ? PLAIN_TERMS * item_blocks : item_blocks;
        uint32_t src = e_id * expert_stride + (residue - e_slot * pb) * item_bytes + core_offset;
        const uint64_t e_base = get_noc_addr_from_bank_id<true>(bank_id, w_addr);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        noc_async_read_one_packet_set_state<true>(e_base, pkt, vc);
        cb_reserve_back(cb_w, block_tiles * (extra_in_flight + 1));  // (the ring is empty)
        uint32_t e_write = cb_base;
        uint32_t e_pushed = 0;
        uint32_t e_trid = 1;
        uint32_t e_wait = 1;
        HY4_MARK(4, 0xC0E1);  // the plain item
#ifdef HY4_EARLY_DELAY
        // (program.py early_delay: the layer program's root) this core's wall clock: the first read waits until
        // other cores of the chip have fetched what they read from DRAM at the launch (as STREAM_EARLY_DELAY)
        {
            const uint32_t delay_t0 = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
            while (*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L) - delay_t0 <
                   HY4_EARLY_DELAY) {
            }
        }
#endif
        // A block is issued into room that is already reserved; behind it the oldest block in flight is pushed and
        // room for the next one reserved. Up to ring_blocks - 1 issued blocks that reservation is there at once
        // (nothing has to be taken from the ring); from the ring_blocks-th on the compute kernel must take blocks:
        // the BRISC's SEM_PRE is waited for there (bounded), once.
        for (uint32_t blk = 0; blk < e_blocks; ++blk) {
            if (blk > 0 && blk % item_blocks == 0) {
                src += expert_stride - item_blocks * block_step;  // the same item of the next entry
            }
            noc_async_read_set_trid(e_trid);
            uint32_t at = src;
            for (uint32_t p = 0; p < n_reads; ++p) {
                if (split_block && p == n_pk / 2) {
                    at = src + up_offset;  // the block's up tiles
                }
                noc_async_read_one_packet_with_state_with_trid(e_base, at, e_write, e_trid);
                at += row_runs ? row_stride : pkt;
                e_write += pkt;
            }
            src += block_step;
            ++early_blocks;
            e_trid = e_trid == ring_blocks ? 1 : e_trid + 1;
            if (e_write >= cb_end) {
                e_write = cb_base;
            }
            if (early_blocks - e_pushed > extra_in_flight) {
                if (early_blocks == ring_blocks) {
                    volatile tt_l1_ptr uint32_t* pre =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_PRE));
                    uint32_t seen = 0;
                    for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT && seen == 0; ++spin) {
                        invalidate_l1_cache();
                        seen = pre[0];
                    }
                    pre[0] = 0;  // seen (or given up): cleared for the next launch
                    HY4_MARK(4, 0xC0E2 | (seen << 16));
                    if (seen != 1) {
                        break;  // (x never came: the blocks in flight are pushed below, nothing more is read)
                    }
                }
                noc_async_read_barrier_with_trid(e_wait);
                cb_push_back(cb_w, block_tiles);
                ++e_pushed;
                e_wait = e_wait == ring_blocks ? 1 : e_wait + 1;
                if (blk + 1 < e_blocks) {
                    cb_reserve_back(cb_w, block_tiles * (extra_in_flight + 1));
                }
            }
        }
        while (e_pushed < early_blocks) {  // blocks issued but not yet pushed
            noc_async_read_barrier_with_trid(e_wait);
            cb_push_back(cb_w, block_tiles);
            ++e_pushed;
            e_wait = e_wait == ring_blocks ? 1 : e_wait + 1;
        }
        HY4_MARK(4, 0xC0E3 | (early_blocks << 16));  // the plain item's blocks are pushed
    }
#endif
#ifdef STREAM_EARLY
    // (program.py router_prefetch: the router's weights) The one item is streamed whatever happens and from the
    // kernel's start: nothing here depends on the layer's input, and the compute kernel takes every block.
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* unused_ctl = ctl;
#ifdef STREAM_EARLY_DELAY
    // (program.py router_prefetch_delay) this core's wall clock: the first read waits until other cores of the chip
    // have fetched what they read from DRAM at the launch (the layer program's root: the iHC site's fn pages)
    {
        const uint32_t delay_t0 = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        while (*reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L) - delay_t0 <
               STREAM_EARLY_DELAY) {
        }
    }
#endif
#ifdef HY4_PROBE_CTL_ZERO  // (test only, probe "ctl_zero": the worst leftover in the control words nobody writes here)
    ctl[0] = 0;
    ctl[1] = 0;
#endif
    const uint32_t total = pb;
#else
    // BRISC saw the hub's release (or gave up): ctl[0] = U
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_LOCAL)), 1);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_LOCAL)), 0);
    invalidate_l1_cache();
    const uint32_t total = ctl[0] * pb;
#endif
#ifdef HY4_EARLY_ITEM
    // (the BRISC wrote SEM_PRE before SEM_LOCAL: a core that did not wait for it clears it here)
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_PRE))[0] = 0;
#else
    const uint32_t v0 = residue;
#endif
    HY4_MARK(4, 0xC001);  // the reader has its work list
    if (v0 >= total || index == hy4moe::CFG_IDLE) {
        HY4_MARK(4, 0xC0FE);  // nothing to stream
        return;
    }
#if PLAIN_TERMS > 1
#if (defined(STREAM_FIXED) && !defined(HY4_PROBE_PLAIN_CTL)) || defined(HY4_EARLY_ITEM)
    // (HY4_EARLY_ITEM: the plain slots are the first ones and were streamed above: none from v0 on)
    // A fixed item (the router's weights) has no plain form. Its count used to come from the control word like the
    // experts': in the prefetch form (STREAM_EARLY) the core's BRISC writes no control words, so the word was what
    // an earlier program had left at that address. A zero made the one item a plain slot: twice the blocks, which
    // the compute kernel never takes, and this reader waited for room in its ring for ever (the stall of the
    // layer program's root on 2026-11-20 and 2026-11-26; a non-zero leftover, such as the 0xFFFFFFFF of a launch
    // without the prefetch, passed).
    constexpr uint32_t first_plain = 0xFFFFFFFFu;
#else
    const uint32_t first_plain = ctl[1];  // slots from here on are stored as PLAIN_TERMS consecutive entries
#endif
#endif

    const uint64_t w_base = get_noc_addr_from_bank_id<true>(bank_id, w_addr);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(w_base, pkt, vc);

    cb_reserve_back(cb_w, block_tiles * (extra_in_flight + 1));
    uint32_t l1_write = cb_base;
#ifdef HY4_EARLY_ITEM
    l1_write += (early_blocks % ring_blocks) * block_bytes;  // (the ring goes on behind the plain item's blocks)
#endif
    uint32_t free_blocks = ring_blocks;
    uint32_t trid = 1;
    uint32_t trid_to_wait = 1;
    uint32_t issued = 0;
#if defined(HY4_EARLY_ITEM) && HY4_PRE_SLOTS > HY4_PLAIN_EARLY
    // (a down core: the early slots that are guesses no row picked: nothing is read for them)
    const uint32_t dead = residue_is_index ? 0 : ctl[2];
#endif
    for (uint32_t v = v0; v < total; v += modulus) {
        const uint32_t slot = v / pb;
        const uint32_t t = v - slot * pb;
#if defined(HY4_EARLY_ITEM) && HY4_PRE_SLOTS > HY4_PLAIN_EARLY
        if (slot < HY4_PRE_SLOTS && ((dead >> slot) & 1)) {
            continue;
        }
#endif
#ifdef STREAM_FIXED  // one fixed item per unit of ctl[0] (the router's weights): no union ids
        uint32_t src = slot * expert_stride + t * item_bytes + core_offset;
#else
        uint32_t src = static_cast<uint32_t>(ids[slot]) * expert_stride + t * item_bytes + core_offset;
#endif
#if PLAIN_TERMS > 1
        // a plain slot's further terms are the same item of the next entries
        const uint32_t n_blocks = slot >= first_plain ? PLAIN_TERMS * item_blocks : item_blocks;
#else
        constexpr uint32_t n_blocks = item_blocks;
#endif
        for (uint32_t blk = 0; blk < n_blocks; ++blk) {
#if PLAIN_TERMS > 1
            if (blk > 0 && blk % item_blocks == 0) {
                src += expert_stride - item_blocks * block_step;  // the same item of the next entry
            }
#endif
#ifndef HY4_NO_READ
            noc_async_read_set_trid(trid);
            uint32_t at = src;
            for (uint32_t p = 0; p < n_reads; ++p) {
                if (split_block && p == n_pk / 2) {
                    at = src + up_offset;  // the block's up tiles
                }
                noc_async_read_one_packet_with_state_with_trid(w_base, at, l1_write, trid);
                at += row_runs ? row_stride : pkt;  // (row_runs: the core's tiles of the next K tile row)
                l1_write += pkt;
            }
            src += block_step;
#else  // measurement only: hand compute whatever the ring holds
            l1_write += block_bytes;
#endif
            ++issued;
            HY4_MARK(5, issued);
            if (free_blocks == ring_blocks - extra_in_flight) {
                HY4_MARK(4, 0xC002);  // waiting for a block's packets
#ifndef HY4_NO_READ
                noc_async_read_barrier_with_trid(trid_to_wait);
#endif
                cb_push_back(cb_w, block_tiles);
                HY4_MARK(6, issued - extra_in_flight);  // blocks pushed
                trid_to_wait = trid_to_wait == ring_blocks ? 1 : trid_to_wait + 1;
                HY4_MARK(4, 0xC003);  // waiting for room in the ring
                cb_reserve_back(cb_w, block_tiles * (extra_in_flight + 1));
                HY4_MARK(4, 0xC004);  // streaming
            } else {
                free_blocks -= 1;
            }
            trid = trid == ring_blocks ? 1 : trid + 1;
            if (l1_write >= cb_end) {
                l1_write = cb_base;
            }
        }
    }
    HY4_MARK(4, 0xC005);  // every block issued; the last ones are pushed as they land
    // blocks issued but not yet pushed
    const uint32_t pending = issued < extra_in_flight ? issued : extra_in_flight;
    for (uint32_t i = 0; i < pending; ++i) {
#ifndef HY4_NO_READ
        noc_async_read_barrier_with_trid(trid_to_wait);
#endif
        cb_push_back(cb_w, block_tiles);
        trid_to_wait = trid_to_wait == ring_blocks ? 1 : trid_to_wait + 1;
    }
#if defined(STREAM_STAMPS) && defined(HY4_TIMING)
    // Measurement only (probe "router_stamps", a router core, data movement side): the core's wall clock when the
    // last weight block was pushed (sync word 5) and when the compute kernel has taken every block (word 6: the
    // ring is empty again; a bounded wait). With the BRISC's clock at x (word 7) and its stamp of the score tile
    // this brackets the compute kernel's phases from outside.
    {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(5))[0] =
            *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT; ++spin) {
            if (cb_pages_reservable_at_back(cb_w, ring_blocks * block_tiles)) {
                break;
            }
        }
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(6))[0] =
            *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
#endif
    HY4_MARK(4, 0xC006);  // every block pushed
#ifdef STREAM_THEN_SCAN
    // (program.py router_scan: a router core) With the weights in, this RISC does half of the core's work on its
    // row (router_writer.cpp ROUTER_SCAN): once the BRISC has given it the score tile's address (the tile and all
    // biases are in L1 then; 0xFFFFFFFF: there is none) it sends the tile to the router cores 4..7 over its own NoC,
    // takes the 8 best of the core's row over the columns 4..7 and hands them to the BRISC. Bounded. Compile-time
    // args from 15: the router cores' NoC x, y in column order.
    {
        volatile tt_l1_ptr uint32_t* cut_go =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_GO));
        uint32_t tile = 0;
        for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT && tile == 0; ++spin) {
            invalidate_l1_cache();
            tile = cut_go[0];
        }
        cut_go[0] = 0;        // seen (or given up): cleared for the next launch
        HY4_MARK(4, 0xC007);  // asked to scan (or given up)
        HY4_MARK(7, tile);
        if (tile != 0 && tile != 0xFFFFFFFFu) {
            invalidate_l1_cache();
            constexpr uint32_t peers_ct = 15;
            constexpr uint32_t K = 8;
            const uint32_t scan = get_write_ptr(HY4_SCAN_CB);  // (never pushed: the buffer's base)
            const uint32_t rowbuf = HY4_ROWBUF;
            const int32_t* bias = reinterpret_cast<const int32_t*>(scan + hy4moe::SCAN_BIAS);
            const uint32_t tag = hy4moe::scan_tag(rowbuf, index);  // (set by the BRISC: the tag writes' source)
            bool sending = true;
#if ROWS == 16  // (program.py rows=16: still 8 router cores; this core's rows are index and index + 8)
            constexpr uint32_t COLS = hy4moe::ROUTER_COLS;
            constexpr uint32_t NR = hy4moe::ROWS_PER_CORE;
#else
            constexpr uint32_t COLS = ROWS;
#endif
            for (uint32_t p = COLS / 2; p < COLS; ++p) {
                if (p == index || !sending) {
                    continue;
                }
                const uint32_t px = kernel_compile_time_args[peers_ct + 2 * p];
                const uint32_t py = kernel_compile_time_args[peers_ct + 2 * p + 1];
                sending = hy4moe::write_buf_free();
                if (sending) {
                    noc_async_write(
                        tile,
                        get_noc_addr(px, py, scan + hy4moe::SCAN_TILES + index * hy4moe::SCAN_TILE_BYTES),
                        hy4moe::SCAN_TILE_BYTES);
                    sending = hy4moe::write_buf_free();
                }
                if (sending) {
                    noc_async_write(tag, get_noc_addr(px, py, tag), 4);
                }
            }
#if ROWS == 16
            // the K best of both rows over the columns 4..7 (a column's tag is waited for and cleared once, with the
            // first row); the two half lists go into the first two send slots of the row buffer
            hy4moe::Candidate best[NR][K];
            for (uint32_t i = 0; i < NR; ++i) {
                for (uint32_t j = 0; j < K; ++j) {
                    best[i][j].key = INT32_MIN;
                    best[i][j].score = 0;
                    best[i][j].id = 0;
                }
            }
            for (uint32_t c = COLS / 2; c < COLS; ++c) {
                for (uint32_t i = 0; i < NR; ++i) {
                    hy4moe::scan_column<K>(
                        best[i],
                        c,
                        index + i * COLS,
                        reinterpret_cast<const uint32_t*>(
                            c == index ? tile : scan + hy4moe::SCAN_TILES + c * hy4moe::SCAN_TILE_BYTES),
                        bias,
                        (c == index || i > 0)
                            ? nullptr
                            : reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::scan_tag(rowbuf, c)));
                }
            }
            for (uint32_t i = 0; i < NR; ++i) {
                volatile tt_l1_ptr uint32_t* half = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    hy4moe::scan_half(rowbuf) + i * hy4moe::ROW_SLOT);
                for (uint32_t j = 0; j < K; ++j) {
                    half[3 * j] = static_cast<uint32_t>(best[i][j].key);
                    half[3 * j + 1] = static_cast<uint32_t>(best[i][j].score);
                    half[3 * j + 2] = best[i][j].id;
                }
            }
#else
            hy4moe::Candidate best[K];
            for (uint32_t j = 0; j < K; ++j) {
                best[j].key = INT32_MIN;
                best[j].score = 0;
                best[j].id = 0;
            }
            for (uint32_t c = COLS / 2; c < COLS; ++c) {
                hy4moe::scan_column<K>(
                    best,
                    c,
                    index,
                    reinterpret_cast<const uint32_t*>(
                        c == index ? tile : scan + hy4moe::SCAN_TILES + c * hy4moe::SCAN_TILE_BYTES),
                    bias,
                    c == index ? nullptr : reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::scan_tag(rowbuf, c)));
            }
            volatile tt_l1_ptr uint32_t* half =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::scan_half(rowbuf));
            for (uint32_t j = 0; j < K; ++j) {
                half[3 * j] = static_cast<uint32_t>(best[j].key);
                half[3 * j + 1] = static_cast<uint32_t>(best[j].score);
                half[3 * j + 2] = best[j].id;
            }
#endif
            hy4moe::writes_flushed();  // (the tile's bytes have left this core's L1: the BRISC may pop it)
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_DONE))[0] = 1;
        }
    }
#endif
#ifdef STREAM_THEN_CUT
    // (program.py router_cut2: a router core) With the weights in, this RISC has nothing left to do: it cuts the
    // upper half of the rows of this core's score tile for the BRISC (router_writer.cpp ROUTER_CUT2), which gives it
    // the tile's address once the tile and the bias are in L1, or 0xFFFFFFFF when there is none. Bounded.
    {
        volatile tt_l1_ptr uint32_t* cut_go =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_GO));
        uint32_t tile = 0;
        for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT && tile == 0; ++spin) {
            invalidate_l1_cache();
            tile = cut_go[0];
        }
        cut_go[0] = 0;        // seen (or given up): cleared for the next launch
        HY4_MARK(4, 0xC007);  // asked to cut (or given up)
        HY4_MARK(7, tile);
        if (tile != 0 && tile != 0xFFFFFFFFu) {
            invalidate_l1_cache();
            hy4moe::cut_rows<8>(
                reinterpret_cast<const uint32_t*>(tile),
                reinterpret_cast<const int32_t*>(get_write_ptr(cb_ctl) + 16),
                index,
                HY4_ROWBUF,
                ROWS / 2,
                ROWS);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(hy4moe::SEM_CUT_DONE))[0] = 1;
        }
    }
#endif
    HY4_MARK(4, 0xC0FF);  // ended
#ifdef HY4_END_MARKS      // (test only) this kernel ended, after this many blocks: the core's sync word 12
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(12))[0] = 0xE0D00000u | issued;
#endif
}
