// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul PIPE (GCB3, DESIGN.md 2.74): the weight side of a matmul whose weight arrives over tt-metal PrefetcherPipes
// (ttnn.dram_prefetcher(prefetcher_pipes=...) or the tensor prefetcher, worker or DRAM senders). Metal 2.0 kernel: the
// pipe is bound as accessor "in1" (one accessor over every pipe; the one whose receiver this core is), and in1 is the
// host-declared relay DFB over the pipe's ring (one entry = one K block of this core's columns, [KB][W] tiles, which
// never straddles the ring's wrap: the pipe skips the trailing gap). Blocks are consumed in arrival order (the
// producer's: K order, or tt-metal's stream_in1 ring order; compute walks the same order).
// Per block b: reserve the relay slot, wait until the entry has landed, publish it to compute; once WIN blocks are
// published and unacked, hand the oldest back to the sender (pop_front: waits until compute has popped that block's
// tiles, i.e. the unpacker has read it, then the credit atomic). WIN (GCB5, DESIGN.md 2.74 "Window"; the host picks
// it by price): 2 = tt-metal's (block b goes back once b + 1 has landed, so compute never waits on this kernel);
// 1 = block b goes back as soon as compute drained it, before b + 1 lands: the sender refills a slot one credit loop
// earlier (on a short ring the stream's period nearly halves), while compute waits for each hand-off. tt-metal's gathered K-order consumer keeps the whole
// layer until compute is done; here each entry goes back as soon as compute has drained it, so the producer refills it
// while this matmul still runs. At the end the rest go back once drained, and this kernel waits for compute's output
// (the output DFB's consumer: the output is written in place by the packer), then retires its acks.
// No DRAM traffic: the acks are atomics to the sender core's L1 (worker sender) or to the DRAM tile's L1 (DRAM sender),
// never a DRAM read or write (DESIGN.md 2.41's audit lists this kernel as DRAM-free). RISCV_0 on NoC0 (the activation
// side is RISCV_1 on NoC1: K1).
// AMM_PIPE_OUT_IL (host define; the mcast_in0 form with an interleaved output): the out DFB is this core's [MR][W]
// block in L1 (not the output tensor), and this kernel writes its real columns as the output's tile pages once compute
// has packed them: DRAM pages posted through the bank-id addresses built for NoC0 (the door rule's MRISC door) and
// completed by amm_ow_fence.h's fence (no acked DRAM write: the response-VC lock's rule (b)); L1 pages as plain writes
// and a write barrier.
// AMM_PIPE_BIAS (host define; mcast_in0 with a bias, as tt-metal's): before the stream, this core's bias tiles (row
// tile 0 of the bias, its real columns) are read into the bias DFB (W tiles, compute.cpp AMM_BIAS adds them after all
// of K): bank-id reads built for this kernel's NoC (NoC0: the MRISC door), whole tiles.
// Compile-time varargs: 0 NB (blocks), 1 tiles per block (KB x W), 2 WIN (1 or 2: published unacked blocks), 3 output
// tiles of this core (the out DFB's wait), 4 the in1 relay's DFB id, 5 the out DFB's id, 6 OUT_DRAM, 7 the output's
// row pitch in tiles (Nt), 8 output tile bytes, 9 W (the block's row width in tiles), 10 the bias DFB's id, 11 BIAS_DRAM,
// 12 bias tile bytes (6-12 used under AMM_PIPE_OUT_IL / AMM_PIPE_BIAS only).
// AMM_IN0_PACE (host define, GCB7): block b's landing sets the paced gather's semaphore "pace" to b + 1.
// AMM_PIPE_RKO (host define = the ring's entries past the layer, GCB8, DESIGN.md 2.95 round 3; gather_in0 K order,
// a ring that holds the layer): tt-metal's gathered K-order consumer (reader_bmm_tile_layout_in1_prefetcher_pipe_metal2,
// in1_in_ring_order false). Compute walks the layer in ring order (compute.cpp AMM_RKO), so the entries are not
// consumed in arrival order: every block is published as it lands, then (ring core i > 0) the AMM_PIPE_RKO entries
// past the layer and the layer's first i again (published without waiting: they are the same ring slots, which
// compute reaches by coming back round), and the whole layer is handed back once compute is done with it.
// AMM_PIPE_AVO (host define = the ring's entries past the layer, GCB10, DESIGN.md 2.95 round 5; gather_in0 K order, a
// ring that holds the layer): availability order. At the start this core looks once at its pipe (amm_pipe_peek.h): if
// the whole layer has already landed it consumes in ring order (as AMM_PIPE_RKO: its own K block first, no gather wait,
// the layer handed back at once when compute is done), else in K order (the loop below: one block of tail after the
// last landing). The choice goes to compute as one word in the 1-entry DFB "ord" (1 ring order, 2 K order), written
// before anything is published. AMM_AVO_MODE (A/B hook PIPE_AVO=ring / k) forces one order on every core.
// AMM_AVO_WPLANT (race hook PIPE_AVOPLANT=w, with every core in ring order): each block is published before its landing
// is waited for (then waited for before any ack, so the credits stay whole): compute may read a block that has not
// landed (the check must fail).
// Runtime varargs: 0 1 = a receiver of the pipes (0: a core outside them, which returns at once), 1 the first output
// column tile of this core, 2 its real columns (<= W), 3 the output's address, 4 the first page of row 0, 5 the bias's
// address.
#include <stdint.h>

#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/prefetcher_pipe.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef AMM_PIPE_OUT_IL
#include "amm_ow_fence.h"
#endif
#ifdef AMM_IN0_PACE
#include "api/semaphore.h"
#endif
#ifdef AMM_PIPE_AVO
#include "amm_pipe_peek.h"
#endif
#if defined(AMM_PIPE_AVO) && defined(AMM_PIPE_RKO)
#error "pipe_in1: availability order chooses ring order per core (no AMM_PIPE_RKO with it)"
#endif

void kernel_main() {
    constexpr uint32_t NB = get_compile_time_arg_val(0);
    constexpr uint32_t wblk = get_compile_time_arg_val(1);
    constexpr uint32_t WIN = get_compile_time_arg_val(2);
    constexpr uint32_t out_tiles = get_compile_time_arg_val(3);
    static_assert(WIN >= 1, "pipe_in1: the window holds at least the published block");
    static_assert(uint32_t(dfb::in1) == get_compile_time_arg_val(4) && uint32_t(dfb::out) == get_compile_time_arg_val(5),
                  "pipe_in1: DFB ids differ from the host's");
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
    DeviceZoneScopedN("P_IN1");
#ifdef AMM_PIPE_BIAS
    {
        constexpr uint32_t cb_bias = get_compile_time_arg_val(10);
        constexpr uint32_t BIAS_DRAM = get_compile_time_arg_val(11);
        constexpr uint32_t btb = get_compile_time_arg_val(12);
        constexpr uint32_t Wb = get_compile_time_arg_val(9);
        constexpr uint32_t NBB = BIAS_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
        const uint32_t col0 = get_arg_val<uint32_t>(1);
        const uint32_t wreal = get_arg_val<uint32_t>(2);
        const uint32_t b_addr = get_arg_val<uint32_t>(5);
        cb_reserve_back(cb_bias, Wb);
        const uint32_t dst = get_write_ptr(cb_bias);
        for (uint32_t c = 0; c < wreal; ++c) {
            const uint32_t page = col0 + c;
            noc_async_read(get_noc_addr_from_bank_id<BIAS_DRAM == 1>(page % NBB, b_addr + (page / NBB) * btb),
                           dst + c * btb, btb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_bias, Wb);
    }
#endif
    const Noc noc;
    experimental::PrefetcherPipe pipe(pipe::in1);
    auto relay = pipe.bind_relay();
    uint32_t acked = 0;
#ifdef AMM_IN0_PACE
    // GCB7 (DESIGN.md 2.95): the paced gather (gcb_in0.cpp, RISCV_1 of this core) reads its next shard behind this
    // core's landed blocks: the count of landed entries in a program semaphore of this core (0 at every launch), a
    // local L1 store, no NoC
    Semaphore<> pace(sem::pace);
#endif
#if defined(AMM_PIPE_RKO) || defined(AMM_PIPE_AVO)
#ifdef AMM_PIPE_AVO
    constexpr uint32_t past = AMM_PIPE_AVO;  // the ring's entries past the layer
#if defined(AMM_AVO_MODE)
    const bool ro = AMM_AVO_MODE == 1;
#else
    const bool ro = amm_pipe_landed(pipe::in1, NB);  // the layer landed before this call: ring order
#endif
    {
        DataflowBuffer ord(dfb::ord);
        ord.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ord.get_write_ptr()) = ro ? 1u : 2u;
        ord.push_back(1);
    }
    if (ro) {
#else
    constexpr uint32_t past = AMM_PIPE_RKO;
    {
#endif
        const uint32_t ring = get_arg_val<uint32_t>(1) / get_compile_time_arg_val(9);  // (first column / W)
        for (uint32_t b = 0; b < NB; ++b) {
            relay.reserve_back(static_cast<uint16_t>(wblk));
#ifdef AMM_AVO_WPLANT
            relay.push_back(static_cast<uint16_t>(wblk));
            pipe.wait_front(b + 1);
#else
            pipe.wait_front(b + 1);
#ifdef AMM_PIPE_ZACK
            DeviceTimestampedData("PZ_LAND", b);
#endif
            relay.push_back(static_cast<uint16_t>(wblk));
#endif
        }
        if (ring > 0) {
            for (uint32_t b = 0; b < past + ring; ++b) {
                relay.reserve_back(static_cast<uint16_t>(wblk));
                relay.push_back(static_cast<uint16_t>(wblk));
            }
        }
        DataflowBuffer out(dfb::out);
        out.wait_front(out_tiles);
        pipe.pop_front(NB, noc);  // compute has read the whole layer: hand it back
#ifdef AMM_PIPE_ZACK
        DeviceTimestampedData("PZ_ACK", NB - 1);
#endif
        (void)acked;
        noc.async_atomic_barrier();
        return;
    }
#endif
    for (uint32_t b = 0; b < NB; ++b) {
        relay.reserve_back(static_cast<uint16_t>(wblk));
        pipe.wait_front(b + 1 - acked);  // cumulative from the oldest unacked entry
#if defined(AMM_IN0_PACE) && !defined(AMM_PACE_POST)
        pace.set(b + 1);
#endif
#ifdef AMM_PIPE_ZACK  // (GCB6 probe hook PIPE_ZACK: block b landed, timestamped)
        DeviceTimestampedData("PZ_LAND", b);
#endif
        relay.push_back(static_cast<uint16_t>(wblk));
        if (b + 1 - acked >= WIN) {
            pipe.pop_front(1, noc);  // waits for compute to drain it
#ifdef AMM_PIPE_ZACK  // (block `acked` handed back to the sender, timestamped)
            DeviceTimestampedData("PZ_ACK", acked);
#endif
            ++acked;
        }
#if defined(AMM_IN0_PACE) && defined(AMM_PACE_POST)
        pace.set(b + 1);  // (GCB8 A/B hook PIPE_PACEPOST: the paced gather's count behind the ack, off its path)
#endif
    }
#ifdef AMM_PIPE_HOLD
    // (GCB9 A/B hook PIPE_HOLD=h / PIPE_HOLDR=h: the layer's last ack held h cycles per ring position (ring index, or
    // R - 1 - it): the producer's layer-end barriers released in ring order, timing only)
    {
        const uint32_t ri = get_arg_val<uint32_t>(1) / get_compile_time_arg_val(9);
#ifdef AMM_PIPE_HOLD_REV
        riscv_wait((AMM_PIPE_HOLD_REV - 1 - ri) * AMM_PIPE_HOLD);
#else
        riscv_wait(ri * AMM_PIPE_HOLD);
#endif
    }
#endif
    if (acked < NB) {
        pipe.pop_front(NB - acked, noc);
    }
    DataflowBuffer out(dfb::out);
    out.wait_front(out_tiles);
#ifdef AMM_PIPE_OUT_IL
    {
        DeviceZoneScopedN("P_OUT");
        constexpr uint32_t OUT_DRAM = get_compile_time_arg_val(6);
        constexpr uint32_t Nt = get_compile_time_arg_val(7);
        constexpr uint32_t otb = get_compile_time_arg_val(8);
        constexpr uint32_t W = get_compile_time_arg_val(9);
        constexpr uint32_t MR = out_tiles / W;
        constexpr uint32_t NBK = OUT_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
        const uint32_t col0 = get_arg_val<uint32_t>(1);
        const uint32_t wreal = get_arg_val<uint32_t>(2);
        const uint32_t o_addr = get_arg_val<uint32_t>(3);
        const uint32_t page0 = get_arg_val<uint32_t>(4);
        const uint32_t src0 = get_read_ptr(get_compile_time_arg_val(5));
#ifdef AMM_OUT_RM
        // GCB4 untilize_out: the out DFB holds MR x 32 rows of W x 32 datums (compute's untilize pass); page = one row
        // of the output (aligned bytes OROW), this worker's columns at byte col0 x 32 datums; rows past the output's
        // MROWS (tile padding) are not written. Same doors / posted + fence as the tile pages.
        {
            constexpr uint32_t OROW = get_compile_time_arg_val(13);
            constexpr uint32_t MROWS = get_compile_time_arg_val(14);
            constexpr uint32_t cb = otb / 32;  // bytes of one tile column in a row (32 datums)
            const uint32_t rows = MR * 32 < MROWS ? MR * 32 : MROWS;
            const uint32_t seg = wreal * cb;
            if constexpr (OUT_DRAM) {
                AmmOwFence fence;
                for (uint32_t r = 0; r < rows; ++r) {
                    fence.write(src0 + r * W * cb,
                                get_noc_addr_from_bank_id<true>(r % NBK, o_addr + (r / NBK) * OROW + col0 * cb), seg,
                                r % NBK, NOC_UNICAST_WRITE_VC);
                }
                fence.finish(src0);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    noc_async_write(src0 + r * W * cb,
                                    get_noc_addr_from_bank_id<false>(r % NBK, o_addr + (r / NBK) * OROW + col0 * cb), seg);
                }
                noc_async_write_barrier();
            }
        }
        (void)page0;
        (void)Nt;
#else
        if constexpr (OUT_DRAM) {
            AmmOwFence fence;
            for (uint32_t t = 0; t < MR; ++t) {
                for (uint32_t c = 0; c < wreal; ++c) {
                    const uint32_t page = page0 + t * Nt + col0 + c;
                    fence.write(src0 + (t * W + c) * otb,
                                get_noc_addr_from_bank_id<true>(page % NBK, o_addr + (page / NBK) * otb), otb,
                                page % NBK, NOC_UNICAST_WRITE_VC);
                }
            }
            fence.finish(src0);
        } else {
            for (uint32_t t = 0; t < MR; ++t) {
                for (uint32_t c = 0; c < wreal; ++c) {
                    const uint32_t page = page0 + t * Nt + col0 + c;
                    noc_async_write(src0 + (t * W + c) * otb,
                                    get_noc_addr_from_bank_id<false>(page % NBK, o_addr + (page / NBK) * otb), otb);
                }
            }
            noc_async_write_barrier();
        }
#endif
    }
#endif
    // pop_front acks the sender with non-posted NoC atomics: retire them before the kernel exits
    noc.async_atomic_barrier();
}
