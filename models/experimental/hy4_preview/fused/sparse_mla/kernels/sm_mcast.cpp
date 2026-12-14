// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Sparse-MLA K sender (data movement, on every reader / converter core): multicasts the slabs this core
// converted to the S-block's 8 attention cores, into their cb_k. A chunk occupies SLABS slabs of cb_k on the
// receivers, at cb_k's base + (chunk index % 2) * chunk bytes: cb_k has the same L1 address on every core (it is
// one CB over the readers and the attention cores; the readers use it for its address only) and the receivers
// reserve and publish it one chunk at a time. Slabs past the valid ones of a chunk are never converted: a
// converter sends its first slab in their place, which is finite data under the mask.
//
// Per chunk of the S-block: wait for this core's own slabs, wait until all receivers have reserved the chunk
// (`sem_ready`, counted up by them on every converter), send, wait for the writes to land, count the chunk up on
// the receivers (`sem_data`, one increment per converter).
//
// The semaphores are global semaphores (persistent L1 words, their addresses compile-time arguments), not program
// semaphores: a program semaphore is initialised by the dispatcher on every core at every launch, about 4 us of
// launch time each on these cores (tests/test_latency.py test_launch_shapes). They are zero between launches:
// whoever waits on one sets it back to zero when it has seen every increment.

//
// SM_STAMP_R (measurement, as sm_reader.cpp's: the address of persistent words of this core): wall clock, low word:
// 3 this core's first converted slab is there, 7 its last chunk's slabs have landed on the attention cores.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#include "sm_dm.hpp"

void kernel_main() {
#ifdef SM_NOP
    return;
#endif
#ifdef SM_STAMP_R
    volatile tt_l1_ptr uint32_t* stamps_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_STAMP_R);
    stamps_r[3] = 0;
    stamps_r[7] = 0;
#endif
#ifdef SM_RSTAMP
    // (measurement, sm_reader.cpp SM_RSTAMP: this kernel's words: 15 the receivers' reservations seen for the first
    // chunk; for its first two slabs k: 10 + 2 k the converted slab is there, 11 + 2 k its multicast has left the
    // core; 14 the last chunk's writes have landed)
    volatile tt_l1_ptr uint32_t* rs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_RSTAMP);
    for (uint32_t i = 10; i < 16; ++i) {
        rs[i] = 0;
    }
    uint32_t rs_slab = 0;
#endif
    constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
    constexpr uint32_t cb_kout = get_named_compile_time_arg_val("cb_kout");
    constexpr uint32_t cb_hdr = get_named_compile_time_arg_val("cb_hdr");
    constexpr uint32_t USERS = get_named_compile_time_arg_val("users");
    constexpr uint32_t GROUPS = get_named_compile_time_arg_val("groups");
    constexpr uint32_t NCONV = get_named_compile_time_arg_val("converters");
    constexpr uint32_t CHUNK = get_named_compile_time_arg_val("chunk_rows");
    constexpr uint32_t DHt = get_named_compile_time_arg_val("dht");
    constexpr uint32_t DESTS = get_named_compile_time_arg_val("head_groups");
    constexpr uint32_t sem_ready = get_named_compile_time_arg_val("sem_ready");
    constexpr uint32_t sem_data = get_named_compile_time_arg_val("sem_data");
    constexpr uint32_t sem_err = get_named_compile_time_arg_val("sem_err");
    constexpr uint32_t TBL = get_named_compile_time_arg_val("tbl_mcast");
    constexpr uint32_t SLABS = CHUNK / sm::TILE_ROWS;
    static_assert(DESTS == 8, "the attention cores of an S-block are a 4 x 2 rectangle");

    constexpr auto sel_args = TensorAccessorArgs<0>();

    const sm::Role role =
        sm::role_from_position<get_named_compile_time_arg_val("x0_left"), get_named_compile_time_arg_val("x0_right")>();
    const uint32_t conv = role.slot;
    if (conv >= NCONV) {
        return;  // a core of the reader columns that holds no converter
    }
    const sm::Coords at = sm::block_coords(TBL, role.block);
    const uint32_t sel_addr = get_common_arg_val<uint32_t>(0);

    const auto sel = TensorAccessor(sel_args, sel_addr);
    uint32_t counts[sm::MAX_USERS];
    sm::read_counts<USERS>(sel, cb_hdr, counts);

    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready);
    const uint64_t rect = get_noc_multicast_addr(at.att_x, at.att_y, at.att_x + 3, at.att_y + 1, 0);
#ifdef SM_FWD_COUNTS
    // (sm_dm.hpp read_counts: the S-block's first K sender hands its counts to the block's attention cores; words
    // 0..7 the counts, 8 and 9 the two kernels' words; the bytes land in address order, the counts before the words)
    if (conv == 0) {
        static_assert(USERS <= 8, "the forwarded count page holds 8 counts");
        volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_FWD_COUNTS);
        for (uint32_t u = 0; u < 8; ++u) {
            page[u] = u < USERS ? counts[u] : 0;
        }
        page[8] = 1;
        page[9] = 1;
        noc_async_write_multicast(SM_FWD_COUNTS, rect | SM_FWD_COUNTS, 48, DESTS);
    }
#endif
    const uint32_t slab_bytes = DHt * get_tile_size(cb_kout);
    const uint32_t k_base = get_write_ptr(cb_k);  // nothing is ever pushed to cb_k on this core

#ifdef SM_MCAST_TIMING
    // Measurement only (the define is the L1 address of 16 words per reader core): per chunk, the clock at the first
    // slab's multicast, when the last slab has left this core, when every slab's write is acknowledged, after the
    // call of the counter multicast and when that one is acknowledged (the timing build waits for it per chunk).
    // Words: chunks | sum, max of: write issue -> left | left -> acknowledged | the atomic's call | call ->
    // acknowledged | kernel start, first issue, end.
    uint32_t tm_sum[4] = {0, 0, 0, 0}, tm_max[4] = {0, 0, 0, 0}, tm_first = 0;
    const uint32_t tm_start = get_timestamp_32b();
#endif
#ifdef SM_K_RELAY
    // SM_K_RELAY (op.py SparseMla / HY4_SM_K_RELAY=1 with two converters an S-block; the define's value: the L1
    // address, the same on every reader core, of RELAY_SLABS x 2 slabs of persistent memory): the block's SECOND
    // converter core reads and converts its slabs (the odd ones of a chunk) beside the first, but does not multicast
    // them (its own multicast wraps around the chip: layout.py). It writes each into the first converter core's
    // relay memory (a unicast to the core next to it) and counts the chunk in that core's copy of sem_data (a word
    // of the readers that nothing else uses: the receivers' copies are the K sender's). The first core's sender
    // multicasts its own slabs as they come, every missing slab as a copy of ITS first slab (what the one-converter
    // form sends: the receivers' K buffer is the same in every byte), then the second core's slabs out of the relay
    // memory, tells the receivers for both converters (sem_data + NCONV) and counts the chunk back in the second
    // core's copy of sem_data: the relay slot of a chunk's parity is written again only after that count.
    // Every wait on the other core is bounded; on expiry the receivers get the error flag and the kernel goes on.
    static_assert(NCONV == 2 && SLABS % 2 == 0, "the relay form: two converters an S-block");
    constexpr uint32_t RELAY_SLABS = SLABS / 2;
    volatile tt_l1_ptr uint32_t* peer_count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_data);
    const uint64_t peer = get_noc_addr(at.reader_x, at.reader_y + (1 - conv), 0);
    uint32_t chunks = 0, relayed = 0;  // relayed: chunks so far in which the second converter has a slab
    sm::for_each_chunk<USERS, GROUPS, CHUNK>(counts, role.block, [&](uint32_t, uint32_t, uint32_t valid) {
        const uint32_t slabs = sm::ceil_div(valid, sm::TILE_ROWS);
        const uint32_t own = sm::own_slabs<NCONV>(slabs, conv);
        const uint32_t own1 = sm::own_slabs<NCONV>(slabs, 1);
        const uint32_t dst = k_base + (chunks % 2) * SLABS * slab_bytes;
        const uint32_t slot = SM_K_RELAY + (relayed % 2) * RELAY_SLABS * slab_bytes;
        ++chunks;
        relayed += own1 ? 1 : 0;
        if (conv == 1) {
            if (own == 0) {
                return;
            }
            if (relayed > 2 && !sm::wait_min_bounded(peer_count, relayed - 2)) {
                noc_semaphore_inc_multicast(rect | sem_err, 16u, DESTS);
            }
            for (uint32_t i = 0; i < own; ++i) {
                cb_wait_front(cb_kout, DHt);
#ifdef SM_RSTAMP
                if (rs_slab < 2) {
                    rs[10 + 2 * rs_slab] = get_timestamp_32b();
                }
#endif
                noc_async_write(get_read_ptr(cb_kout), peer | (slot + i * slab_bytes), slab_bytes);
                noc_async_writes_flushed();  // the slab has left this core: the converter may reuse its memory
#ifdef SM_RSTAMP
                if (rs_slab < 2) {
                    rs[11 + 2 * rs_slab] = get_timestamp_32b();
                }
                ++rs_slab;
#endif
                cb_pop_front(cb_kout, DHt);
            }
            noc_async_write_barrier();  // the slabs are in the first core's relay memory before it is told
            noc_semaphore_inc(peer | sem_data, 1);
            return;
        }
        if (!sm::wait_min_bounded(ready, chunks * DESTS)) {
            noc_semaphore_inc_multicast(rect | sem_err, 16u, DESTS);
        }
#ifdef SM_RSTAMP
        if (chunks == 1) {
            rs[15] = get_timestamp_32b();
        }
#endif
        // This core's own slabs (the even ones) as its converter delivers them, and the second core's (out of the
        // relay memory) as soon as that core has counted the chunk: whichever is there first goes first, so that the
        // other core's slab does not wait behind this core's second one. While both are outstanding the two are
        // polled (bounded); what is left then is waited for as before (the own slab without a bound, as every K
        // sender waits for its converter; the other core's count bounded).
        uint32_t i = 0;
        bool relay_left = own1 != 0;
        auto send_own = [&]() {
            const uint32_t src = get_read_ptr(cb_kout);
#ifdef SM_RSTAMP
            if (rs_slab < 2) {
                rs[10 + 2 * rs_slab] = get_timestamp_32b();
            }
#endif
#ifdef SM_STAMP_R
            if (stamps_r[3] == 0) {
                stamps_r[3] = get_timestamp_32b();
            }
#endif
            noc_async_write_multicast(src, rect | (dst + i * NCONV * slab_bytes), slab_bytes, DESTS);
            if (i == 0) {
                for (uint32_t slab = slabs; slab < SLABS; ++slab) {
                    noc_async_write_multicast(src, rect | (dst + slab * slab_bytes), slab_bytes, DESTS);
                }
            }
            noc_async_writes_flushed();
#ifdef SM_RSTAMP
            if (rs_slab < 2) {
                rs[11 + 2 * rs_slab] = get_timestamp_32b();
            }
            ++rs_slab;
#endif
            cb_pop_front(cb_kout, DHt);
            ++i;
        };
        auto send_relay = [&]() {
#ifdef SM_RSTAMP
            rs[12] = get_timestamp_32b();  // (the second core's slabs of the chunk are in the relay memory)
#endif
            for (uint32_t k = 0; k < own1; ++k) {
                noc_async_write_multicast(
                    slot + k * slab_bytes, rect | (dst + (1 + k * NCONV) * slab_bytes), slab_bytes, DESTS);
            }
            relay_left = false;
        };
        for (uint32_t spins = 0; i < own && relay_left && spins < sm::POLL_SPINS; ++spins) {
            invalidate_l1_cache();
            if (peer_count[0] >= relayed) {
                send_relay();
            } else if (cb_pages_available_at_front(cb_kout, DHt)) {
                send_own();
                spins = 0;
            }
        }
        while (i < own) {
            cb_wait_front(cb_kout, DHt);
            send_own();
        }
        if (relay_left) {
            if (sm::wait_min_bounded(peer_count, relayed)) {
                send_relay();
            } else {
                noc_semaphore_inc_multicast(rect | sem_err, 16u, DESTS);
            }
        }
        noc_async_write_barrier();  // every slab has landed before the receivers are told
#ifdef SM_STAMP_R
        if (own) {
            stamps_r[7] = get_timestamp_32b();
        }
#endif
#ifdef SM_RSTAMP
        if (own) {
            rs[14] = get_timestamp_32b();
        }
#endif
        noc_semaphore_inc_multicast(rect | sem_data, NCONV, DESTS);
        if (own1) {
            noc_semaphore_inc(peer | sem_data, 1);
        }
    });
    if (conv == 1) {
        // the first core has taken every chunk (so nothing of this launch is still to come into this core's
        // words), and the receivers' reservations, which this core does not wait for chunk by chunk, are all in
        sm::wait_min_bounded(peer_count, relayed);
        sm::wait_min_bounded(ready, chunks * DESTS);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_semaphore_set(ready, 0);
    noc_semaphore_set(peer_count, 0);
#else
    uint32_t chunks = 0;
    sm::for_each_chunk<USERS, GROUPS, CHUNK>(counts, role.block, [&](uint32_t, uint32_t, uint32_t valid) {
        const uint32_t slabs = sm::ceil_div(valid, sm::TILE_ROWS);
        const uint32_t own = sm::own_slabs<NCONV>(slabs, conv);
        const uint32_t dst = k_base + (chunks % 2) * SLABS * slab_bytes;
        ++chunks;
        if (!sm::wait_min_bounded(ready, chunks * DESTS)) {
            // the receivers' I/O kernels report it in their status pages
            noc_semaphore_inc_multicast(rect | sem_err, 16u, DESTS);
        }
#ifdef SM_RSTAMP
        if (chunks == 1) {
            rs[15] = get_timestamp_32b();
        }
#endif
        // One slab at a time, as the converter delivers them: cb_kout is a FIFO of slabs, and the slabs of one
        // chunk need not be contiguous in it (they may straddle its wrap).
#ifdef SM_MCAST_TIMING
        uint32_t tm[5] = {0, 0, 0, 0, 0};
#endif
        for (uint32_t i = 0; i < own; ++i) {
            cb_wait_front(cb_kout, DHt);
            const uint32_t src = get_read_ptr(cb_kout);
#ifdef SM_RSTAMP
            if (rs_slab < 2) {
                rs[10 + 2 * rs_slab] = get_timestamp_32b();
            }
#endif
#ifdef SM_STAMP_R
            if (stamps_r[3] == 0) {
                stamps_r[3] = get_timestamp_32b();
            }
#endif
#ifdef SM_MCAST_TIMING
            if (i == 0) {
                tm[0] = get_timestamp_32b();
                if (chunks == 1) {
                    tm_first = tm[0];
                }
            }
#endif
            noc_async_write_multicast(src, rect | (dst + (conv + i * NCONV) * slab_bytes), slab_bytes, DESTS);
            if (i == 0) {
                for (uint32_t slab = slabs; slab < SLABS; ++slab) {
                    // a slab nobody converted: filled by the converter it would belong to, or by converter 0
                    // when that one has no slab of this chunk, with the sender's first slab
                    const uint32_t filler = sm::own_slabs<NCONV>(slabs, slab % NCONV) ? slab % NCONV : 0;
                    if (filler == conv) {
                        noc_async_write_multicast(src, rect | (dst + slab * slab_bytes), slab_bytes, DESTS);
                    }
                }
            }
            noc_async_writes_flushed();  // the slab has left this core: the converter may reuse its memory
#ifdef SM_RSTAMP
            if (rs_slab < 2) {
                rs[11 + 2 * rs_slab] = get_timestamp_32b();
            }
            ++rs_slab;
#endif
            cb_pop_front(cb_kout, DHt);
        }
#ifdef SM_MCAST_TIMING
        tm[1] = get_timestamp_32b();
#endif
        noc_async_write_barrier();  // every slab has landed before the receivers are told
#ifdef SM_RSTAMP
        if (own) {
            rs[14] = get_timestamp_32b();
        }
#endif
#ifdef SM_STAMP_R
        if (own) {
            stamps_r[7] = get_timestamp_32b();
        }
#endif
#ifdef SM_MCAST_TIMING
        tm[2] = get_timestamp_32b();
#endif
        noc_semaphore_inc_multicast(rect | sem_data, 1u, DESTS);
#ifdef SM_MCAST_TIMING
        tm[3] = get_timestamp_32b();
        noc_async_atomic_barrier();
        tm[4] = get_timestamp_32b();
        if (own) {
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t d = tm[k + 1] - tm[k];
                tm_sum[k] += d;
                tm_max[k] = d > tm_max[k] ? d : tm_max[k];
            }
        }
#endif
    });
#ifdef SM_FWD_COUNTS
    noc_async_write_barrier();  // (the count page's write, when the S-block had no chunk to send behind it)
#endif
    noc_async_atomic_barrier();
    noc_semaphore_set(ready, 0);  // every increment has been waited for: zero again for the next launch
#endif
#ifdef SM_MCAST_TIMING
    {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_MCAST_TIMING);
        w[0] = chunks;
        for (uint32_t k = 0; k < 4; ++k) {
            w[1 + 2 * k] = tm_sum[k];
            w[2 + 2 * k] = tm_max[k];
        }
        w[9] = tm_start;
        w[10] = tm_first;
        w[11] = get_timestamp_32b();
    }
#endif
}
