// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul weight stream (NCRISC, NOC0). One weight strip (w tiles wide, K-major, contiguous in one DRAM channel) per
// group of P cores; group member i computes M-slice i. The group's reader streams the strip in K-blocks of kb rows
// (blk = kb * w tiles) into its own ring and forwards every block to its P-1 partners (same L1 address, unicast;
// partners sit in other bands, so they are not a rectangle). Flow control, P > 1:
//   partner: cb_reserve_back(block b) -> credit +1 at the reader -> wait valid >= b+1 -> cb_push_back
//   reader : read block b (up to D blocks in flight, one trid each) -> wait credits >= (b+1)*(P-1)
//            -> write block to partners -> set their valid = b+1 (a plain write on the same path, so it lands
//            after the data) -> cb_push_back
// D == nb means the whole strip is resident: no slot is reused, so no credits are needed.
// Runtime args: 0 role (0 idle, 1 reader, 2 partner), 1 nb, 2 blk (tiles per block),
//   reader : 3 src_mode (0 bank id, 1 explicit endpoint xy), 4 bank or (x<<16|y), 5 strip address, 6 npartner,
//            7..13 up to 7 partners (x<<16|y), 14 Gw (blocks per forward)
//   partner: 3 reader (x<<16|y), 14 Gw
//   both: 15 D (ring slots of this strip's width; cb_in1 = D * blk tiles exactly)
//   reader: 16 NoC VC, 17 blocks in flight, 18 unused (was the stateful-issue flag: the issue is always stateful),
//   19 row bytes, 20 row stride (0: contiguous strip)
// Semaphores: sem_valid, sem_credit (ids from compile args).
// AMM_OUT_NOCW (ISR-5, host define = the mailbox CB id; AMM_OW_SEM = its two semaphores): after its stream, every
// member issues the output writes l1s_astream.cpp posts (on this kernel's NoC0; see there) until the last batch.
// AMM_WSLOT (host define, VOC 2026-11-26): ring slot in tiles when the program's two strip widths have no common ring
// (_bands.width_rings: the vocabulary head's 60 / 61 tiles): every slot is AMM_WSLOT tiles, this strip's block (blk
// tiles) fills its front, pushes / pops / forwards count slots, and no 16 KB piece crosses a block end. Absent (or a
// resident strip): slot = blk, the code below is the unpadded stream.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef AMM_OUT_NOCW
// ISR-5: issue the output writes l1s_astream.cpp (BRISC) posts, batch by batch, until its last batch.
inline void amm_ow_drain() {
    volatile tt_l1_ptr uint32_t* post = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_OW_SEM));
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_OW_SEM + 1));
    volatile tt_l1_ptr uint32_t* ent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(AMM_OUT_NOCW));
    while (true) {
        uint32_t v;
        do {
            invalidate_l1_cache();
            v = *post;
        } while (v == 0);
        *post = 0;
        const uint32_t n = v & 0x3FFF;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t xy = ent[4 * i + 1];
            noc_async_write(ent[4 * i], get_noc_addr(xy >> 16, xy & 0xFFFF, ent[4 * i + 2]), ent[4 * i + 3]);
        }
        noc_async_write_barrier();
        *done = 1;
        if (v & 0x4000) {
            return;
        }
    }
}
#endif

void kernel_main() {
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(0);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t sem_valid_id = get_compile_time_arg_val(3);
    constexpr uint32_t sem_credit_id = get_compile_time_arg_val(4);
    constexpr uint32_t skip_read = get_compile_time_arg_val(5);  // experiment: no DRAM traffic

    const uint32_t role = get_arg_val<uint32_t>(0);
    if (role == 0) {
        return;
    }
    const uint32_t nb = get_arg_val<uint32_t>(1);
    const uint32_t D = get_arg_val<uint32_t>(15);  // ring slots (blocks of this strip's width), <= 15; per core so
                                                   // one cb_in1 serves both strip widths
    const uint32_t blk = get_arg_val<uint32_t>(2);
    const uint32_t blk_bytes = blk * tile_bytes;
    const bool resident = nb <= D;
#ifdef AMM_WSLOT
    const uint32_t slot = resident ? blk : AMM_WSLOT;  // CB pages per ring slot (>= blk)
#else
    const uint32_t slot = blk;
#endif
    const uint32_t slot_bytes = slot * tile_bytes;
    const bool padded = slot != blk;
    const uint32_t valid_addr = get_semaphore(sem_valid_id);
    const uint32_t credit_addr = get_semaphore(sem_credit_id);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);

    if (role == 2) {
        DeviceZoneScopedN("W_PART");
        const uint32_t rxy = get_arg_val<uint32_t>(3);
        const uint64_t credit_noc = get_noc_addr(rxy >> 16, rxy & 0xFFFF, credit_addr);
        // Chunk-granular flow control, matching the reader (Gw blocks per forward): credit chunk c (its slots are
        // free) only after chunk c-1 arrived. The credit word is a sum over partners, so no partner may run more
        // than one chunk ahead of the reader, or its extra credits would stand in for a slow partner's.
        const uint32_t Gw = get_arg_val<uint32_t>(14);
        if (resident) {
            cb_reserve_back(cb_in1, nb * blk);
        }
        for (uint32_t b0 = 0; b0 < nb; b0 += Gw) {
            const uint32_t n = b0 + Gw <= nb ? Gw : nb - b0;
            if (!resident) {
                cb_reserve_back(cb_in1, n * slot);
                noc_semaphore_inc(credit_noc, n);
            }
            noc_semaphore_wait_min(valid, b0 + n);
            cb_push_back(cb_in1, n * slot);
        }
        noc_async_atomic_barrier();
#ifdef AMM_OUT_NOCW
        amm_ow_drain();
#endif
        return;
    }

    // ---------------- reader
    DeviceZoneScopedN("W_READ");
    const uint32_t src_mode = get_arg_val<uint32_t>(3);
    const uint32_t src_a = get_arg_val<uint32_t>(4);
    const uint32_t strip_addr = get_arg_val<uint32_t>(5);
    const uint32_t npart = get_arg_val<uint32_t>(6);
    const uint32_t Gw = get_arg_val<uint32_t>(14);  // blocks per forward (divides D in ring mode); P = 1: unused
    uint64_t part_noc[7];                           // P <= 8
    for (uint32_t i = 0; i < npart; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(7 + i);
        part_noc[i] = get_noc_addr(xy >> 16, xy & 0xFFFF, 0);
    }
    const uint64_t src = src_mode == 0 ? get_noc_addr_from_bank_id<true>(src_a, strip_addr)
                                       : get_noc_addr(src_a >> 16, src_a & 0xFFFF, strip_addr);
    const uint32_t ring = get_write_ptr(cb_in1);
    const uint32_t slots = resident ? nb : D;
    const uint32_t vc = get_arg_val<uint32_t>(16);     // NoC virtual channel for this reader's requests
    const uint32_t depth = get_arg_val<uint32_t>(17);  // blocks in flight; trids 1..15 must stay unique among them
    const uint32_t inflight = slots < depth ? slots : depth;

    if (resident) {
        cb_reserve_back(cb_in1, nb * blk);
    }
    uint32_t issued = 0, done = 0, pushed = 0;  // pushed < done: read, waiting for its chunk to be forwarded
    // DRAM requests are 16 KB pieces of the contiguous strip, independent of the compute block size (a block of a
    // 4- or 8-tile strip is 4.4-8.7 KB, and requests below 16 KB lose 10-25 % of the channel). A piece
    // never crosses the ring end (L1 contiguity) or the free part of the ring. Each piece is tagged with the
    // transaction id of the block it starts in; blocks complete in order, so block b's barrier covers every piece that
    // carries any of its bytes (pieces that start in an earlier block were waited for by that block's barrier).
    const uint32_t total = nb * blk_bytes;
    const uint32_t lap = slots * blk_bytes;
    uint32_t rd = 0;  // strip bytes requested so far
    uint32_t cur_pkt = 16384;
    // row-strided source (a standard DRAM-sharded weight): strip row k is row_bytes at strip_addr + k * row_stride.
    // 0 = the strip is one contiguous range. A piece never crosses a row in strided mode.
    const uint32_t row_bytes = get_arg_val<uint32_t>(19);
    const uint32_t row_stride = get_arg_val<uint32_t>(20);
    auto src_off = [&](uint32_t p) -> uint32_t {
        return row_stride ? (p / row_bytes) * row_stride + p % row_bytes : p;
    };
    if (!skip_read) {
        noc_async_read_one_packet_set_state<true>(
            src, cur_pkt, vc);  // stateful issue: one command-buffer write per piece
    }
    auto piece_end = [&](uint32_t p) -> uint32_t {
        uint32_t q = p + 16384;
        const uint32_t lap_end = (p / lap + 1) * lap;
        const uint32_t free_end = resident ? total : (pushed + slots) * blk_bytes;
        q = q < lap_end ? q : lap_end;
        q = q < total ? q : total;
        q = q < free_end ? q : free_end;
        if (row_stride) {
            const uint32_t row_end = (p / row_bytes + 1) * row_bytes;
            q = q < row_end ? q : row_end;
        }
        if (padded) {  // a slot's tail past its block is not this strip's: no piece crosses a block end
            const uint32_t blk_end = (p / blk_bytes + 1) * blk_bytes;
            q = q < blk_end ? q : blk_end;
        }
        return q;
    };
    // L1 address of strip byte p: block p / blk_bytes sits at the front of ring slot (block % slots)
    auto l1_of = [&](uint32_t p) -> uint32_t {
        return padded ? ring + ((p / blk_bytes) % slots) * slot_bytes + p % blk_bytes : ring + p % lap;
    };
    // ISR (2026-12-04): row-strided fast path (an in-place DRAM-sharded / interleaved weight, a column-split slice).
    // A block is kb whole rows (blk_bytes = kb * row_bytes) and never crosses a ring lap, so its requests are the
    // rows at src_blk + r * row_stride -> l1_blk + r * row_bytes, kept as running offsets: no division in the issue
    // loop. The generic path below spends 6-7 divu / remu per piece (piece_end twice, src_off, l1_of; 6-33 cycles each
    // on the BH baby RISC-V, ISA BabyRISCV README "EX1"), which made a 1-5 tile row request cost its reader ~175-240
    // cycles: with 4 readers per bank the bank ran at 4 x row bytes per ~238 cycles (DESIGN 2.3 "ISR").
    const bool fast_rows = row_stride != 0 && !padded && row_bytes <= 16384 && blk_bytes % row_bytes == 0;
    const uint32_t kb_rows = fast_rows ? blk_bytes / row_bytes : 0;
    const uint32_t blk_src_step = kb_rows * row_stride;
    uint32_t src_blk = 0, slot_i = 0;  // fast path: source offset and ring slot of block `issued`
    while (done < nb) {
        // issue reads while ring slots are free (never block here: a completed block may be waiting to go out)
        if (npart && !resident) {
            // forwards must have left a slot before a read refills it; a resident strip never reuses a slot, so there
            // the flush would only make every read wait for the previous forward (profile gdn_out M=64 P=2: reader
            // 13.2 us for 9.9 us of DRAM)
            noc_async_writes_flushed();
        }
        while (fast_rows && issued < nb && issued - done < inflight) {
            // block `issued` = rows [issued * kb_rows, +kb_rows): ring room iff its slot is free (issued < pushed +
            // slots; a resident strip never reuses a slot) and the CB can reserve up to it (the generic path's test)
            if (!resident &&
                (issued - pushed >= slots || !cb_pages_reservable_at_back(cb_in1, (issued - pushed + 1) * slot))) {
                break;
            }
            if constexpr (!skip_read) {
                const uint32_t trid = (issued % 15) + 1;
                noc_async_read_set_trid(trid);
                if (cur_pkt != row_bytes) {
                    cur_pkt = row_bytes;
                    noc_async_read_one_packet_set_state<true>(src, cur_pkt, vc);
                    noc_async_read_set_trid(trid);
                }
                uint32_t s = src_blk, d = ring + slot_i * blk_bytes;
                for (uint32_t r = 0; r < kb_rows; ++r) {
                    noc_async_read_one_packet_with_state_with_trid(static_cast<uint32_t>(src), s, d, trid);
                    s += row_stride;
                    d += row_bytes;
                }
            }
            src_blk += blk_src_step;
            slot_i = slot_i + 1 == slots ? 0 : slot_i + 1;
            rd += blk_bytes;
            ++issued;
        }
        while (!fast_rows && issued < nb && issued - done < inflight) {
            const uint32_t bend = (issued + 1) * blk_bytes;
            uint32_t e = rd;  // end of the last piece starting in block `issued`
            bool ok = true;
            for (uint32_t p = rd; p < bend;) {
                const uint32_t q = piece_end(p);
                if (q <= p) {
                    ok = false;
                    break;
                }
                e = q;
                p = q;
            }
            const uint32_t last = e > rd ? (e - 1) / blk_bytes : issued;
            if (!ok || (!resident && !cb_pages_reservable_at_back(cb_in1, (last - pushed + 1) * slot))) {
                break;
            }
            if constexpr (!skip_read) {
                const uint32_t trid = (issued % 15) + 1;
                // the *_with_state_with_trid issue does not write the transaction id (it only writes the addresses
                // and fires): set it explicitly, or the barrier below waits on the wrong id and compute reads stale L1
                noc_async_read_set_trid(trid);
                for (uint32_t p = rd; p < bend;) {
                    const uint32_t q = piece_end(p);
                    if (q - p != cur_pkt) {
                        cur_pkt = q - p;
                        noc_async_read_one_packet_set_state<true>(src, cur_pkt, vc);
                        noc_async_read_set_trid(trid);
                    }
                    noc_async_read_one_packet_with_state_with_trid(
                        static_cast<uint32_t>(src), src_off(p), l1_of(p), trid);
                    p = q;
                }
            }
            rd = e > rd ? e : rd;
            ++issued;
        }
        if (issued == done) {
            // ring full and nothing in flight: wait for the compute to free the next slot
            cb_reserve_back(cb_in1, slot);
            continue;
        }
        if constexpr (!skip_read) {
            noc_async_read_barrier_with_trid((done % 15) + 1);
        }
        ++done;
        if (npart) {
            // forward a chunk of Gw blocks per handshake (each credit / write / valid round costs ~0.5 us of latency);
            // the reader's own copy is pushed only once forwarded, so its compute cannot free the slot early
            if (done % Gw == 0 || done == nb) {
                const uint32_t n = done - pushed;
                if (!resident) {
                    noc_semaphore_wait_min(credit, done * npart);
                }
                const uint32_t a = ring + (resident ? pushed : pushed % D) * slot_bytes;
                noc_async_writes_flushed();  // the previous valid word must be read out before it changes
                *valid = done;
                for (uint32_t i = 0; i < npart; ++i) {
                    noc_async_write(a, part_noc[i] | a, n * slot_bytes);  // padded: whole slots (tails unused)
                    noc_semaphore_set_remote(valid_addr, part_noc[i] | valid_addr);
                }
                cb_push_back(cb_in1, n * slot);
                pushed = done;
            }
        } else {
            cb_push_back(cb_in1, slot);
            pushed = done;
        }
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
#ifdef AMM_OUT_NOCW
    amm_ow_drain();
#endif
    // MAIN-1: give the read command buffer back with the firmware's static request VC (noc_init: VC 1). In dedicated
    // NoC mode a plain noc_async_read never rewrites NOC_CTRL, so the per-bank VC set above outlives this kernel and
    // every later program's reads on this core / NoC go out on it (exabox / p11t03 2026-11-26: a 2D in0 sender then
    // reads 2-6 % slower at qsa_kv / mtp_fc / k16k prefill).
    NOC_CMD_BUF_WRITE_REG(
        noc_index, read_cmd_buf, NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
}
