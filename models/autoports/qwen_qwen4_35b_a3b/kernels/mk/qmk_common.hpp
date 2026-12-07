// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk: common helpers of the fused decode-layer program (tt/mk/builder.py inlines this header into every generated
// kernel source, before the stage headers). Contract: doc/MK_DESIGN.md "Composition contract".
//
// Weight rings (reader cores): one CB per weight format; the producer (BRISC weight streamer) pushes chunks of tiles,
// the consumer (TRISC) pops them in the same order. A chunk is contiguous in the ring: when a chunk would cross the
// ring's end, both sides skip the remaining pages (the producer pushes them unread, the consumer pops them unused), so
// pushes over one ring cycle always sum to its capacity. Both sides keep the ring position (tiles) in g_ring_pos.
#pragma once

#include <cstdint>

namespace qmk {

// ring position (tiles from the ring base) per CB index, per RISC (each RISC / TRISC thread its own copy)
inline uint32_t g_ring_pos[64];

// a chunk of `tiles` tiles in ring `cb` of `cap` tiles: returns the pages skipped before it (0 unless the chunk would
// cross the ring's end), sets slot = the chunk's first tile (from the ring base), advances the position past it
FORCE_INLINE uint32_t ring_take(uint32_t cb, uint32_t cap, uint32_t tiles, uint32_t& slot) {
    uint32_t pos = g_ring_pos[cb];
    uint32_t skip = 0;
    if (pos + tiles > cap) {
        skip = cap - pos;
        pos = 0;
    }
    slot = pos;
    pos += tiles;
    g_ring_pos[cb] = pos == cap ? 0 : pos;
    return skip;
}

}  // namespace qmk

#if !defined(COMPILE_FOR_TRISC)
// ---------------------------------------------------------------------------------------------------------------
// data-movement RISCs
// ---------------------------------------------------------------------------------------------------------------
namespace qmk {

FORCE_INLINE volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t sem_id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
}

// wait until this core's semaphore reaches target (semaphores only grow inside one launch; the program re-initialises
// them at every launch)
FORCE_INLINE void sem_wait_ge(uint32_t sem_id, uint32_t target) {
    volatile tt_l1_ptr uint32_t* s = sem_ptr(sem_id);
    while (*s < target) {
        invalidate_l1_cache();
    }
}

// semaphore sem_id += n on core (noc x, y) (the caller's data writes to that core are flushed first)
FORCE_INLINE void sem_inc(uint32_t x, uint32_t y, uint32_t sem_id, uint32_t n = 1) {
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem_id)), n);
}

// probe marks: QMK_PROBE_ADDR is a per-core L1 array of 512 uint32 (the builder's probe tensor, same address on every
// core). Legacy words 0-127: BRISC 0-31, NCRISC 32-63, TRISC (pack thread) 64-95 = low 32 bits of the wall clock at
// mark i for i < 32; word 96 / 97 = BRISC / NCRISC kernel start; word 127 = this core's NoC (x << 16 | y).
// Wide words (every i < 128, a whole layer's stage indices): BRISC 128 + i, NCRISC 256 + i, TRISC 384 + i
// (host: MkProgram.mark_word(risc, i)).
#if defined(QMK_PROBE_ADDR)
FORCE_INLINE void mark(uint32_t i) {
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t R = 0;
#else
    constexpr uint32_t R = 1;
#endif
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(QMK_PROBE_ADDR);
    const uint32_t t = static_cast<uint32_t>(get_timestamp());
    p[128 + 128 * R + (i & 127)] = t;
    if (i < 32) {
        p[32 * R + i] = t;
    }
}
FORCE_INLINE void probe_id() {  // + the kernel start time: word 96 (BRISC) / 97 (NCRISC)
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(QMK_PROBE_ADDR);
    p[127] = (my_x[0] << 16) | my_y[0];
#if defined(COMPILE_FOR_BRISC)
    p[96] = static_cast<uint32_t>(get_timestamp());
#else
    p[97] = static_cast<uint32_t>(get_timestamp());
#endif
}
#else
FORCE_INLINE void mark(uint32_t) {}
FORCE_INLINE void probe_id() {}
#endif

// ---- weight streamer (BRISC of a reader core) ----
// At most two chunks are in flight: chunk i is issued, then chunk i - 1 is waited for and pushed. The pending chunk
// carries over from one stage to the next (and between rings): the stream never drains at a stage boundary.
struct StreamState {
    uint32_t cb;     // ring CB of the pending chunk
    uint32_t tiles;  // pages to push for it (skip + chunk)
    uint32_t trid;   // its transaction id (1 / 2)
    bool pending;
    uint32_t next_trid;
    uint32_t cur_size;  // the read command buffer's programmed transaction size
};
inline StreamState g_stream;

FORCE_INLINE void stream_init() {
    g_stream.pending = false;
    g_stream.next_trid = 1;
    g_stream.cur_size = 0;
}

// push the pending chunk once its reads have landed
FORCE_INLINE void stream_flush() {
    if (g_stream.pending) {
        noc_async_read_barrier_with_trid(g_stream.trid);
        cb_push_back(g_stream.cb, g_stream.tiles);
        g_stream.pending = false;
    }
}

// one chunk of `tiles` tiles of TB bytes from DRAM (bank noc address `dram`, bank-local byte address src) into ring
// CB (capacity CAP tiles); transactions of at most MAXTX bytes
template <uint32_t CB, uint32_t TB, uint32_t CAP, uint32_t MAXTX>
FORCE_INLINE void stream_chunk(uint64_t dram, uint32_t src, uint32_t tiles, uint32_t vc) {
    uint32_t slot;
    const uint32_t skip = ring_take(CB, CAP, tiles, slot);
    // room for the pending chunk (same ring: not yet pushed, it still sits at the write pointer) + skip + this one
    const uint32_t pend = (g_stream.pending && g_stream.cb == CB) ? g_stream.tiles : 0;
    cb_reserve_back(CB, pend + skip + tiles);
    const uint32_t base = get_local_cb_interface(CB).fifo_limit - get_local_cb_interface(CB).fifo_size;
    uint32_t dst = base + slot * TB;
    const uint32_t trid = g_stream.next_trid;
    noc_async_read_set_trid(trid);
    uint32_t bytes = tiles * TB;
    while (bytes > 0) {
        const uint32_t sz = bytes > MAXTX ? MAXTX : bytes;
        if (sz != g_stream.cur_size) {
            noc_async_read_one_packet_set_state<true>(dram, sz, vc);
            g_stream.cur_size = sz;
        }
        noc_async_read_one_packet_with_state_with_trid<false, false>(dram, src, dst, trid);
        src += sz;
        dst += sz;
        bytes -= sz;
    }
    stream_flush();  // the previous chunk
    g_stream.cb = CB;
    g_stream.tiles = skip + tiles;
    g_stream.trid = trid;
    g_stream.pending = true;
    g_stream.next_trid = trid == 1 ? 2 : 1;
}

// end of the program's stream: push the last chunk, restore the read command buffer's firmware defaults
FORCE_INLINE void stream_end(uint64_t any_dram) {
    stream_flush();
    noc_async_read_set_trid(0);
    noc_async_read_one_packet_set_state<true>(any_dram, 64, 1);
}

// ---- multicast to rectangles (x broadcast) ----
// rects: runtime args at arg0: n, then per rect (x0, y0, x1, y1, ncores) in NoC coordinates (x0 <= x1, y0 <= y1 for
// NOC 0; the helper swaps for NOC 1)
FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

// Path-reservation-safe multicast (QMK_MCAST_SAFE; the pattern of tt-metal's dispatcher, cq_dispatch.cpp: "Workaround
// mcast path reservation hangs by always waiting for a write barrier before doing an mcast that isn't linked to a
// previous mcast"): wait until every earlier write of this RISC's NoC is acked, then issue the packets of the multicast
// as one linked chain (every packet but the last linked), so an unlinked multicast never starts while another is in
// flight. (Plain noc_async_write_multicast splits > NOC_MAX_BURST_SIZE into back-to-back unlinked packets.)
FORCE_INLINE void mcast_write_safe(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t n) {
    noc_async_write_barrier();
    while (bytes > NOC_MAX_BURST_SIZE) {
        noc_async_write_multicast(src, dst, NOC_MAX_BURST_SIZE, n, true);
        src += NOC_MAX_BURST_SIZE;
        dst += NOC_MAX_BURST_SIZE;
        bytes -= NOC_MAX_BURST_SIZE;
    }
    noc_async_write_multicast(src, dst, bytes, n, false);
}
FORCE_INLINE void mcast_sem_set_safe(uint32_t src, uint64_t dst, uint32_t n) {
    noc_async_write_barrier();
    noc_semaphore_set_multicast(src, dst, n, false);
}

}  // namespace qmk
#else
// ---------------------------------------------------------------------------------------------------------------
// compute RISCs
// ---------------------------------------------------------------------------------------------------------------
namespace qmk {
#if defined(QMK_PROBE_ADDR)
FORCE_INLINE void mark(uint32_t i) {  // TRISC pack thread: word 64 + i (i < 32) and 384 + i
    PACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(QMK_PROBE_ADDR);
        const uint32_t t = static_cast<uint32_t>(get_timestamp());
        p[384 + (i & 127)] = t;
        if (i < 32) {
            p[64 + i] = t;
        }
    }));
}
#else
FORCE_INLINE void mark(uint32_t) {}
#endif
FORCE_INLINE void probe_id() {}
}  // namespace qmk
#endif
