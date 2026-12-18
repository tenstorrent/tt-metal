// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul PIPE (GCB3, DESIGN.md 2.74), mcast_in0 form: every worker computes all of M for its own columns, so every
// worker needs the whole activation, [MR][Kt] tiles, resident in its in0 DFB as NB blocks of [MR][KB] tiles (block b =
// K tiles b KB .. b KB + KB - 1, rows row-major inside the block: compute.cpp's A_RES layout). tt-metal multicasts it
// from sender cores; here every worker reads it directly, so no core waits on another's credit.
// MODE 0 (an L1 WIDTH_SHARDED activation on S shard cores, shard s = K tiles s SW .. s SW + SW - 1, [MR][SW] tiles
//   row-major): every (block, row) is read straight out of the owners' L1 (a run per shard it crosses). Every worker
//   reads in K order from block 0 (GCB4: the prefix compute needs first; GCB3 started worker i at block i NB / R); up to
//   WIN blocks in flight, a transaction id
//   per block; blocks are pushed to compute in K order as the prefix lands (compute and the weight go in K order).
// MODE 1 (an interleaved activation, DRAM or L1): two phases. Phase 1: worker i reads its own blocks (b % R == i) and
//   block 0 (GCB5: compute's first block straight from the banks, not through owner 0), tile by tile through the bank-id addresses built for this kernel's NoC (DRAM: the door rule's NoC1 door; AMM_RD1 splits
//   them to 1 KiB under the fabric bit), into the same offsets every worker's in0 DFB uses (the DFB sits at one address
//   on all of them); after its read barrier it sets its bit (1 << (i % 32)) in semaphore i / 32 of every other worker
//   (an atomic increment). Phase 2: for owners w = 0, 1, ... (not i; K order,
//   GCB4) it waits for w's bit, then reads w's blocks out of
//   w's L1, one transaction id per owner; blocks are pushed in K order as the prefix lands. The next program on these
//   cores starts only after all of them finish (dispatch waits for the workers), so the blocks stay put while read.
// DIRECT (ct arg 13, GCB5, MODE 1 resident; the host picks it by price): no phases: every worker reads every block from
//   the banks itself in K order, up to IN0_WIN blocks in flight, and pushes the K-order prefix as it lands (QB2 293438:
//   the owners' peer path landed blocks 1-2 at ~4.2-4.7 k cycles, behind each owner's NIU serving 15 copies).
// MCAST (ct arg 13 == 2, GCB6, DESIGN.md 2.88; MODE 1 resident, the workers one rectangle; the host picks it by price):
//   one worker (the sender: the rectangle's corner its NoC leaves from) reads every block from the banks once, K
//   order, IN0_WIN blocks in flight, and multicasts each landed block to the workers' rectangle (one non-linked,
//   path-reserving multicast write to the same in0 offset on every worker, sender excluded: R - 1 destinations;
//   block 0 alone, then IN0_MC_G contiguous landed blocks per write), lets it leave L1 (writes flushed), then
//   multicasts the landed count b + 1 into semaphore SEM0 of every other worker (a 4 B multicast write from its own
//   SEM0 word, same NoC, VC and tree as the data, so it lands after the block). The others read nothing: they wait
//   for their landed count and push the K-order prefix. One broadcasting chain per program (K6 holds by construction:
//   no second broadcaster on this NoC), no atomics, no reads inside a linked run (none is opened). The count is a
//   semaphore the dispatcher re-initializes (0) with every launch, before the go, and the next launch's go waits
//   for every worker of this one to finish, so no count or block of another call can reach a worker mid-call.
//   Common runtime args 2R .. 2R + 3: the rectangle's corners for this kernel's NoC (x0, y0, x1, y1: the sender's
//   corner first, the one this NoC leaves from towards the others), 2R + 4: the sender's worker index.
//   AMM_IN0_MCPLANT (race hook PIPE_MCPLANT=1): the sender sets every count to NB before reading, waits
//   AMM_IN0_MCPLANT cycles, then sends the blocks: the others compute on whatever their in0 held (the check must fail).
// STREAM (ct arg 11, GCB4: the resident M x K does not fit L1 next to the program's other CBs, large-M prefill): the in0
//   DFB is a ring of two blocks; worker i reads every block itself in K order (MODE 0: the (block, row) runs from the
//   owners' L1; MODE 1: the tile pages from the banks, as phase 1), one block at a time, and pushes it; compute pops each
//   block after its tiles (A_RES 0). No semaphores, no peer reads: R x the activation's bytes are read in all.
// TR (ct arg 12, GCB4: transpose_a, MODE 1 only): the activation tensor is [K, M] (tile pages row-major over its M
//   tiles, MR of them); (row t, K tile k) is its page k MR + t, a transposed tile, written to the same in0 slot as
//   MODE 1 writes (t, k) (compute.cpp AMM_IN0_TR transposes each block's tiles before its matmul).
// RISCV_1 on NoC1 (the pipe consumer is RISCV_0 on NoC0: K1). L1 reads, plus (MODE 1, DRAM) DRAM reads on NoC1; no DRAM
// writes. Compile-time varargs: 0 cb_in0 (the in0 DFB's id), 1 MR, 2 KB, 3 NB, 4 tile bytes, 5 MODE, 6 R, 7 the first
// semaphore id, 8 IN0_DRAM (MODE 1), 9 row pitch in tiles (MODE 0: SW; MODE 1: the tensor's K tiles), 10 S (MODE 0).
// Runtime varargs: 0 1 = a worker (0: return), 1 worker index i, 2 the activation's address (MODE 0: the same on every
// shard core; MODE 1: the buffer address), 3 .. : NoC x, y pairs (MODE 0: of the S shard cores; MODE 1: of the R workers)
// in this kernel's NoC coordinates; MODE 1 page base: 3 + 2R: the first page (tile) of row 0.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/semaphore.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef AMM_RD1
#include "amm_rd1.h"
#endif

// GCB5 (DESIGN.md 2.74 "Dispatch"): the NoC x / y list (shard owners or workers) is the same on every worker: common
// runtime varargs (AMM_IN0_COMMON, set by every pipe program), each worker's own args 0 .. 3 (3: MODE 1's page 0)
#ifdef AMM_IN0_COMMON
#define IN0_X(k) get_common_vararg(2 * (k))
#define IN0_Y(k) get_common_vararg(2 * (k) + 1)
#define IN0_PAGE0() get_arg_val<uint32_t>(3)
#else
#define IN0_X(k) get_arg_val<uint32_t>(3 + 2 * (k))
#define IN0_Y(k) get_arg_val<uint32_t>(4 + 2 * (k))
#define IN0_PAGE0() get_arg_val<uint32_t>(3 + 2 * R)
#endif

#ifndef IN0_WIN
#define IN0_WIN 8  // blocks / owners in flight (transaction ids 1 .. IN0_WIN)
#endif
#ifndef IN0_MC_G
#define IN0_MC_G 1  // MCAST: landed blocks per multicast after block 0 (the host's price: a packet's worth)
#endif

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t MR = get_compile_time_arg_val(1);
    constexpr uint32_t KB = get_compile_time_arg_val(2);
    constexpr uint32_t NB = get_compile_time_arg_val(3);
    constexpr uint32_t tb = get_compile_time_arg_val(4);
    constexpr uint32_t MODE = get_compile_time_arg_val(5);
    constexpr uint32_t R = get_compile_time_arg_val(6);
    constexpr uint32_t SEM0 = get_compile_time_arg_val(7);
    constexpr uint32_t IN0_DRAM = get_compile_time_arg_val(8);
    constexpr uint32_t PITCH = get_compile_time_arg_val(9);
    constexpr uint32_t S = get_compile_time_arg_val(10);
    constexpr uint32_t STREAM = get_compile_time_arg_val(11);
    constexpr uint32_t TR = get_compile_time_arg_val(12);
    constexpr uint32_t DIRECT = get_compile_time_arg_val(13);
    static_assert(!DIRECT || (MODE == 1 && !STREAM), "pipe_in0: DIRECT / MCAST read a resident interleaved activation");
    static_assert(DIRECT <= 2, "pipe_in0: ct 13 is 0 (peers), 1 (DIRECT) or 2 (MCAST)");
    static_assert(!TR || MODE == 1, "pipe_in0: transpose_a reads an interleaved activation");
    // the interleaved activation's page of (row tile t, K tile k)
    auto page_of = [](uint32_t page0, uint32_t t, uint32_t k) -> uint32_t {
        return TR ? page0 + k * MR + t : page0 + t * PITCH + k;
    };
    constexpr uint32_t ablk = MR * KB;
    constexpr uint32_t ablk_b = ablk * tb;
    static_assert(IN0_WIN >= 1 && IN0_WIN <= 15, "pipe_in0: transaction ids 1..15");
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
    const uint32_t me = get_arg_val<uint32_t>(1);
    const uint32_t a_addr = get_arg_val<uint32_t>(2);
    DeviceZoneScopedN("P_IN0");
    if constexpr (STREAM) {
        const uint32_t page0 = MODE == 1 ? IN0_PAGE0() : 0u;
        const uint32_t pg = IN0_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
        for (uint32_t b = 0; b < NB; ++b) {
            cb_reserve_back(cb_in0, ablk);
            const uint32_t dst0 = get_write_ptr(cb_in0);
            for (uint32_t t = 0; t < MR; ++t) {
                if constexpr (MODE == 0) {
                    uint32_t k = b * KB;
                    const uint32_t kend = k + KB;
                    while (k < kend) {
                        const uint32_t s = k / PITCH, c = k % PITCH;
                        const uint32_t run = (PITCH - c) < (kend - k) ? (PITCH - c) : (kend - k);
                        const uint32_t x = IN0_X(s), y = IN0_Y(s);
                        noc_async_read(get_noc_addr(x, y, a_addr + (t * PITCH + c) * tb),
                                       dst0 + (t * KB + (k - b * KB)) * tb, run * tb);
                        k += run;
                    }
                } else {
                    for (uint32_t kk = 0; kk < KB; ++kk) {
                        const uint32_t page = page_of(page0, t, b * KB + kk);
                        const uint32_t dst = dst0 + (t * KB + kk) * tb;
                        const uint64_t src =
                            get_noc_addr_from_bank_id<IN0_DRAM == 1>(page % pg, a_addr + (page / pg) * tb);
#ifdef AMM_RD1
                        amm_read<IN0_DRAM == 1>(src, dst, tb);
#else
                        noc_async_read(src, dst, tb);
#endif
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_in0, ablk);
        }
        return;
    }
    cb_reserve_back(cb_in0, NB * ablk);
    const uint32_t base = get_write_ptr(cb_in0);
    bool landed[NB];
    for (uint32_t b = 0; b < NB; ++b) {
        landed[b] = false;
    }
    uint32_t prefix = 0;
    auto push_prefix = [&]() {
        uint32_t p = prefix;
        while (p < NB && landed[p]) {
            ++p;
        }
        if (p > prefix) {
            cb_push_back(cb_in0, (p - prefix) * ablk);
            prefix = p;
        }
    };

    if constexpr (MODE == 0) {
        constexpr uint32_t WIN = IN0_WIN < NB ? IN0_WIN : NB;
        // GCB4 (Galaxy 292361: tp_mcast_pcn2 1.010 x tt): every worker reads in K order from block 0, so compute's
        // K-order prefix (block 0 first, as the weight entries arrive) lands first; the old start at block i NB / R
        // spread the owners but left worker 1's block 0 for last
        const uint32_t start = 0;
        (void)me;
        // block b's rows, each split at the shard boundaries it crosses (a contiguous run inside one shard)
        auto issue = [&](uint32_t j) {
            const uint32_t b = (start + j) % NB;
            noc_async_read_set_trid((j % WIN) + 1);
            for (uint32_t t = 0; t < MR; ++t) {
                uint32_t k = b * KB;
                const uint32_t kend = k + KB;
                while (k < kend) {
                    const uint32_t s = k / PITCH, c = k % PITCH;
                    const uint32_t run = (PITCH - c) < (kend - k) ? (PITCH - c) : (kend - k);
                    const uint32_t x = IN0_X(s), y = IN0_Y(s);
                    noc_async_read(get_noc_addr(x, y, a_addr + (t * PITCH + c) * tb),
                                   base + b * ablk_b + (t * KB + (k - b * KB)) * tb, run * tb);
                    k += run;
                }
            }
        };
        static_assert(S >= 1, "pipe_in0: no shard");
        for (uint32_t j = 0; j < WIN; ++j) {
            issue(j);
        }
        for (uint32_t j = 0; j < NB; ++j) {
            noc_async_read_barrier_with_trid((j % WIN) + 1);
            landed[(start + j) % NB] = true;
            if (j + WIN < NB) {
                issue(j + WIN);
            }
            push_prefix();
        }
        noc_async_read_set_trid(0);
    } else if constexpr (DIRECT == 2) {
        // GCB6 MCAST (see the file comment): the sender reads and multicasts, the others wait for their landed count
        static_assert(R >= 2, "pipe_in0: MCAST needs a destination other than the sender (K7)");
        Semaphore<> cnt(SEM0);
        volatile tt_l1_ptr uint32_t* cnt_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM0));
        const uint32_t snd = IN0_X(R + 2);
        if (me != snd) {
            while (prefix < NB) {
                uint32_t v = cnt.value();
                if (v > NB) {
                    v = NB;
                }
                if (v > prefix) {
                    cb_push_back(cb_in0, (v - prefix) * ablk);
                    prefix = v;
                } else {
                    invalidate_l1_cache();
                }
            }
        } else {
            constexpr uint32_t WIN = IN0_WIN < NB ? IN0_WIN : NB;
            const uint32_t page0 = IN0_PAGE0();
            const uint32_t pg = IN0_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
            const uint32_t mx0 = IN0_X(R), my0 = IN0_Y(R), mx1 = IN0_X(R + 1), my1 = IN0_Y(R + 1);
            const uint32_t cnt_addr = get_semaphore(SEM0);
            const uint64_t mc_cnt = get_noc_multicast_addr(mx0, my0, mx1, my1, cnt_addr);
            auto issue = [&](uint32_t b) {
                noc_async_read_set_trid((b % WIN) + 1);
                for (uint32_t t = 0; t < MR; ++t) {
                    for (uint32_t kk = 0; kk < KB; ++kk) {
                        const uint32_t page = page_of(page0, t, b * KB + kk);
                        const uint32_t dst = base + b * ablk_b + (t * KB + kk) * tb;
                        const uint64_t src =
                            get_noc_addr_from_bank_id<IN0_DRAM == 1>(page % pg, a_addr + (page / pg) * tb);
#ifdef AMM_RD1
                        amm_read<IN0_DRAM == 1>(src, dst, tb);
#else
                        noc_async_read(src, dst, tb);
#endif
                    }
                }
            };
#ifdef AMM_IN0_MCPLANT  // race plant: every count up before any block is read (the race check must catch it)
            *cnt_p = NB;
            noc_semaphore_set_multicast(cnt_addr, mc_cnt, R - 1);
            noc_async_writes_flushed();
            riscv_wait(AMM_IN0_MCPLANT);
#endif
            for (uint32_t b = 0; b < WIN; ++b) {
                issue(b);
            }
            static_assert(IN0_MC_G >= 1, "pipe_in0: MCAST group");
            uint32_t sent = 0;  // blocks multicast so far (a K-order prefix)
            for (uint32_t b = 0; b < NB; ++b) {
                noc_async_read_barrier_with_trid((b % WIN) + 1);
                landed[b] = true;
                if (b + WIN < NB) {
                    issue(b + WIN);
                }
                // block 0 alone (the first ack waits for it), then IN0_MC_G landed blocks per multicast (contiguous in
                // the in0 DFB: one write and one count per group, the path reservation paid once per group)
                if (b == 0 || b + 1 - sent >= IN0_MC_G || b + 1 == NB) {
                    const uint32_t src = base + sent * ablk_b;
                    noc_async_write_multicast(
                        src, get_noc_multicast_addr(mx0, my0, mx1, my1, src), (b + 1 - sent) * ablk_b, R - 1, false);
                    // the blocks (and the previous count) leave L1 before the count word changes and is multicast
                    // behind them on the same NoC / VC / tree (in0d_mc.cpp's order)
                    noc_async_writes_flushed();
                    *cnt_p = b + 1;
                    noc_semaphore_set_multicast(cnt_addr, mc_cnt, R - 1);
                    sent = b + 1;
                }
                push_prefix();
            }
            noc_async_read_set_trid(0);
            noc_async_write_barrier();
        }
    } else if constexpr (DIRECT) {
        // GCB5 DIRECT: every block from the banks, K order, WIN blocks in flight (a transaction id each), pushed as the
        // K-order prefix lands; no owners, no bits
        constexpr uint32_t WIN = IN0_WIN < NB ? IN0_WIN : NB;
        const uint32_t page0 = IN0_PAGE0();
        const uint32_t pg = IN0_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
        (void)me;
        auto issue = [&](uint32_t b) {
            noc_async_read_set_trid((b % WIN) + 1);
            for (uint32_t t = 0; t < MR; ++t) {
                for (uint32_t kk = 0; kk < KB; ++kk) {
                    const uint32_t page = page_of(page0, t, b * KB + kk);
                    const uint32_t dst = base + b * ablk_b + (t * KB + kk) * tb;
                    const uint64_t src = get_noc_addr_from_bank_id<IN0_DRAM == 1>(page % pg, a_addr + (page / pg) * tb);
#ifdef AMM_RD1
                    amm_read<IN0_DRAM == 1>(src, dst, tb);
#else
                    noc_async_read(src, dst, tb);
#endif
                }
            }
        };
#ifdef AMM_IN0_B0FIRST  // (GCB5 A/B hook PIPE_B0FIRST: block 0 alone on the banks first, then WIN in flight)
        issue(0);
        noc_async_read_barrier_with_trid(1);
        landed[0] = true;
        push_prefix();
        for (uint32_t b = 1; b <= WIN && b < NB; ++b) {
            issue(b);
        }
        for (uint32_t b = 1; b < NB; ++b) {
#else
        for (uint32_t b = 0; b < WIN; ++b) {
            issue(b);
        }
        for (uint32_t b = 0; b < NB; ++b) {
#endif
            noc_async_read_barrier_with_trid((b % WIN) + 1);
            landed[b] = true;
            if (b + WIN < NB) {
                issue(b + WIN);
            }
            push_prefix();
        }
        noc_async_read_set_trid(0);
    } else {
        // phase 1: this worker's blocks, tile pages of the interleaved activation
        {
            DeviceZoneScopedN("P_IN0_OWN");
            const uint32_t page0 = IN0_PAGE0();
            const uint32_t pg = IN0_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
            // GCB5 (DESIGN.md 2.74 "Block 0 direct"): block 0 too, when another worker owns it: compute's first block
            // then lands one bank read after the start instead of after its owner's read, bit and the peers' reads
            // through one owner's NIU (QB2 292977 / 292978: ~3.3 k cycles, every pipe entry stalled behind it)
            for (uint32_t b = 0; b < NB; b = (b == 0 && me != 0) ? me : b + R) {
                for (uint32_t t = 0; t < MR; ++t) {
                    for (uint32_t kk = 0; kk < KB; ++kk) {
                        const uint32_t page = page_of(page0, t, b * KB + kk);
                        const uint32_t dst = base + b * ablk_b + (t * KB + kk) * tb;
                        const uint64_t src =
                            get_noc_addr_from_bank_id<IN0_DRAM == 1>(page % pg, a_addr + (page / pg) * tb);
#ifdef AMM_RD1
                        amm_read<IN0_DRAM == 1>(src, dst, tb);
#else
                        noc_async_read(src, dst, tb);
#endif
                    }
                }
            }
            noc_async_read_barrier();
            landed[0] = true;
            for (uint32_t b = me; b < NB; b += R) {
                landed[b] = true;
            }
            push_prefix();
        }
        // tell every other worker this one's blocks are in place: bit me % 32 of semaphore me / 32
        Semaphore<> mine(SEM0 + me / 32);
        for (uint32_t w = 0; w < R; ++w) {
            if (w != me) {
                mine.up(Noc{}, IN0_X(w), IN0_Y(w), 1u << (me % 32));
            }
        }
        // phase 2: the other workers' blocks out of their L1, owners in K order (owner w holds blocks w, w + R, ...: owner
        // order 0, 1, .. is the K-order prefix compute needs first; GCB4, Galaxy 292361 wk_mcast_r2 1.116 x tt with the
        // rotated order me + 1, me + 2, .., which left block 0 for last on worker 1)
        constexpr uint32_t NO = R - 1;
        constexpr uint32_t WIN = IN0_WIN < (NO > 0 ? NO : 1) ? IN0_WIN : (NO > 0 ? NO : 1);
        auto issue = [&](uint32_t j) {
            const uint32_t w = j < me ? j : j + 1;
            const uint32_t b0 = w == 0 ? R : w;  // owner 0's block 0 was read directly (phase 1)
            if (b0 >= NB) {
                return;  // nothing of w's left to read: no wait for its bit
            }
            Semaphore<> theirs(SEM0 + w / 32);
            while ((theirs.value() & (1u << (w % 32))) == 0) {
                invalidate_l1_cache();
            }
            const uint32_t x = IN0_X(w), y = IN0_Y(w);
            noc_async_read_set_trid((j % WIN) + 1);
            for (uint32_t b = b0; b < NB; b += R) {
                noc_async_read(get_noc_addr(x, y, base + b * ablk_b), base + b * ablk_b, ablk_b);
            }
        };
        for (uint32_t j = 0; j < WIN && j < NO; ++j) {
            issue(j);
        }
        for (uint32_t j = 0; j < NO; ++j) {
            noc_async_read_barrier_with_trid((j % WIN) + 1);
            for (uint32_t w = (j < me ? j : j + 1), b = (w == 0 ? R : w); b < NB; b += R) {
                landed[b] = true;
            }
            if (j + WIN < NO) {
                issue(j + WIN);
            }
            push_prefix();
        }
        noc_async_read_set_trid(0);
        noc_async_atomic_barrier();
    }
}
