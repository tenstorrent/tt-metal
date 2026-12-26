// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// halfprog: device-side building blocks of a fused decode program that runs a whole layer half (ttnn/fused/halfprog).
//
// Sync model.  On chip, phases hand off through program semaphores used as monotonic counters (a launch re-initialises
// them; inside the program nothing resets them): a consumer waits for producers x posts, a producer posts with a NoC
// atomic increment, and a multicast payload is followed by a flag set on the same NoC (ordered).  No grid barrier.
// The first on-chip multicast of a program needs every receiving core to have started: each raises the multicaster's
// `ready` flag once at start (Ready below); without it a multicast can reach a core whose launch has not happened.
//
// Cross chip, a Round is one exchange over the TP group: every device writes its chunk into the same landing slot on
// each peer with a fused write + atomic increment of that peer's arrival counter, a global semaphore that is never
// reset.  Program instance e of a round uses slot e & 1 and waits for (e + 1) x (devices - 1) arrivals; the instance
// count lives in a word of the landing buffer that only one RISC writes.  A peer cannot run two instances ahead,
// because every round is all-to-all, so a slot is never written while it is read.  Each round of a program has its own
// counter and landing buffer (counts of two rounds would mix).
//
// Topology.  Line (FABRIC_1D): BRISC sends forward to the ranks above, NCRISC backward to the ranks below (up to
// devices - 1 hops).  Torus (FABRIC_2D_TORUS_X over a RING mesh dimension; tt-metal's 1D fabrics expose no wrap-around
// worker connection, #22524): each peer leaves through the connection its forwarding direction names, at most
// devices / 2 hops (4 devices: 2), one 2D unicast per peer.  The host passes each RISC its peers (Sender's route
// block).
//
// Stamps: per-core wall-clock marks (AICLK ticks), flushed as one 64 B row per core to a DRAM tensor at the end.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"
#if defined(HALFPROG_FABRIC)
// Fabric headers only for the exchange kernels (the host's halfprog.Group.defines()): the linear API compiles only
// against a 1D fabric's packet header and the 2D API only against a 2D one (HALFPROG_TORUS).
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#if defined(HALFPROG_TORUS)
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#else
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif
#endif

namespace halfprog {

constexpr uint32_t TOPOLOGY_LINE = 0;
constexpr uint32_t TOPOLOGY_TORUS = 2;

FORCE_INLINE volatile tt_l1_ptr uint32_t* word(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// A NoC rectangle in virtual coordinates; NoC 1 multicasts run from the far corner to the near one.
struct Rect {
    uint32_t x0, y0, x1, y1, cores;
    FORCE_INLINE uint64_t mcast(uint32_t addr) const {
        return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                              : get_noc_multicast_addr(x1, y1, x0, y0, addr);
    }
};

// Five runtime words starting at `first`: x0, y0, x1, y1, cores.
FORCE_INLINE Rect rect_arg(uint32_t first) {
    return Rect{
        get_arg_val<uint32_t>(first),
        get_arg_val<uint32_t>(first + 1),
        get_arg_val<uint32_t>(first + 2),
        get_arg_val<uint32_t>(first + 3),
        get_arg_val<uint32_t>(first + 4)};
}

// A program semaphore used as a monotonic counter.
struct Flag {
    uint32_t addr;
    explicit Flag(uint32_t semaphore_id) : addr(get_semaphore(semaphore_id)) {}
    FORCE_INLINE void wait(uint32_t target) const { noc_semaphore_wait_min(word(addr), target); }
    FORCE_INLINE uint32_t value() const { return *word(addr); }
    // +n on the same semaphore of core (x, y) (NoC virtual coordinates).
    FORCE_INLINE void post(uint32_t x, uint32_t y, uint32_t n = 1) const {
        noc_semaphore_inc(get_noc_addr(x, y, addr), n);
    }
    // Set this flag to `v` on every core of `r` (including this one) after the payloads already issued on this NoC.
    FORCE_INLINE void cast(const Rect& r, uint32_t v) const {
        *word(addr) = v;
        settle(addr);
        noc_async_write_barrier();
        noc_semaphore_set_multicast_loopback_src(addr, r.mcast(addr), r.cores);
    }
};

// Multicast `bytes` from local `src` to `dst` on every core of `r` (including this one).
FORCE_INLINE void cast_bytes(const Rect& r, uint32_t src, uint32_t dst, uint32_t bytes) {
    noc_async_write_barrier();
    noc_async_write_multicast_loopback_src(src, r.mcast(dst), bytes, r.cores);
}

// Every core of a multicast rectangle raises the multicaster's `ready` once at start; the multicaster waits for all.
// With HALFPROG_READY_STARTED / HALFPROG_READY_CALLS (global semaphore addresses, persistent and monotonic) the raise
// lands on the caster's started count and the caster's own call count n says how many it needs (n x others): a raise
// on a program semaphore can arrive before the caster's launch writes the semaphore's initial value and be lost.
#if defined(HALFPROG_READY_STARTED)
struct Ready {
    static FORCE_INLINE void arrive(uint32_t, uint32_t caster_x, uint32_t caster_y) {
        noc_semaphore_inc(get_noc_addr(caster_x, caster_y, HALFPROG_READY_STARTED), 1);
    }
    // At most one call per kernel invocation with others > 0.
    static FORCE_INLINE void wait_all(uint32_t, uint32_t others) {
        if (others == 0) {
            return;
        }
        volatile tt_l1_ptr uint32_t* calls = word(HALFPROG_READY_CALLS);
        const uint32_t call = *calls + 1;
        *calls = call;
        noc_semaphore_wait_min(word(HALFPROG_READY_STARTED), call * others);
    }
};
#else
struct Ready {
    static FORCE_INLINE void arrive(uint32_t semaphore_id, uint32_t caster_x, uint32_t caster_y) {
        Flag(semaphore_id).post(caster_x, caster_y);
    }
    static FORCE_INLINE void wait_all(uint32_t semaphore_id, uint32_t others) { Flag(semaphore_id).wait(others); }
};
#endif

#if defined(HALFPROG_FABRIC)
// One RISC's fabric connection in the TP group and the peers it serves: forward neighbour on BRISC, backward on NCRISC.
// The route block (runtime args at `route_arg`): mesh id, peer count n, then n x (rank, fabric device id): the peers
// whose packets leave through this RISC's connection, nearest first (the host takes them from the fabric's forwarding
// table).  Line: peer i is i + 1 hops away and `gather` is one multicast over them; torus (FABRIC_2D_TORUS_X with a
// RING mesh dimension, the wrap link usable): one 2D unicast per peer.
template <uint32_t devices, uint32_t topology>
struct Sender {
    tt::tt_fabric::WorkerToFabricEdmSender connection;
    volatile PACKET_HEADER_TYPE* header;
    uint32_t rank;
    uint32_t range;  // peers served by this RISC
    uint32_t mesh_id;
    uint32_t peer_ranks[devices];
    uint32_t peer_devs[devices];

    FORCE_INLINE void open(uint32_t my_rank, uint32_t route_arg, size_t& connection_arg) {
        rank = my_rank;
        mesh_id = get_arg_val<uint32_t>(route_arg);
        range = get_arg_val<uint32_t>(route_arg + 1);
        for (uint32_t i = 0; i < range; ++i) {
            peer_ranks[i] = get_arg_val<uint32_t>(route_arg + 2 + 2 * i);
            peer_devs[i] = get_arg_val<uint32_t>(route_arg + 3 + 2 * i);
        }
        if (range != 0) {
            connection =
                tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(connection_arg);
            connection.open();
        }
        PacketHeaderPool::reset();
        header = PacketHeaderPool::allocate_header();
    }
    FORCE_INLINE void close() {
        if (range != 0) {
            connection.close();
        }
    }
    FORCE_INLINE tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader command(uint32_t dst, uint32_t counter) const {
        return tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
            safe_get_noc_addr(my_x[0], my_y[0], dst, 0), safe_get_noc_addr(my_x[0], my_y[0], counter, 0), 1, true};
    }
    // The chunk at local `src` to the i-th peer's `dst` (same L1 address, same core), then +1 on its `counter`; the
    // payload lands before the increment.
    FORCE_INLINE void send(uint32_t i, uint32_t src, uint32_t bytes, uint32_t dst, uint32_t counter) {
        noc_async_writes_flushed();
#if defined(HALFPROG_TORUS)
        static_assert(topology == TOPOLOGY_TORUS, "HALFPROG_TORUS builds take the torus topology");
        tt::tt_fabric::mesh::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
            &connection, header, peer_devs[i], mesh_id, src, bytes, command(dst, counter));
#else
        static_assert(topology == TOPOLOGY_LINE, "a torus group needs HALFPROG_TORUS (halfprog.Group.defines)");
        tt::tt_fabric::linear::experimental::fabric_unicast_noc_fused_unicast_with_atomic_inc(
            &connection, header, src, bytes, command(dst, counter), static_cast<uint8_t>(i + 1));
#endif
    }
    // The chunk to every peer this RISC serves.
    FORCE_INLINE void gather(uint32_t src, uint32_t bytes, uint32_t dst, uint32_t counter) {
        if (range == 0) {
            return;
        }
#if defined(HALFPROG_TORUS)
        for (uint32_t i = 0; i < range; ++i) {
            send(i, src, bytes, dst, counter);
        }
#else
        noc_async_writes_flushed();
        tt::tt_fabric::linear::experimental::fabric_multicast_noc_fused_unicast_with_atomic_inc(
            &connection, header, src, bytes, command(dst, counter), 1, static_cast<uint8_t>(range));
#endif
    }
};

#endif

// One exchange round: landing buffer of two slots of `slot_bytes` at `land`, then one instance word per RISC at
// land + 2 x slot_bytes (+0 BRISC, +16 NCRISC); `counter` = the round's arrival counter (global semaphore).
struct Round {
    uint32_t land, slot_bytes, counter, instance_addr, e;
    FORCE_INLINE void begin(uint32_t land_, uint32_t slot_bytes_, uint32_t counter_) {
        land = land_;
        slot_bytes = slot_bytes_;
        counter = counter_;
#if defined(COMPILE_FOR_BRISC)
        instance_addr = land + 2 * slot_bytes;
#else
        instance_addr = land + 2 * slot_bytes + 16;
#endif
        e = *word(instance_addr);
    }
    FORCE_INLINE uint32_t slot() const { return land + (e & 1) * slot_bytes; }
    // Every peer's chunk of this instance has landed (`expected` arrivals per instance: devices - 1 for a gather).
    FORCE_INLINE void wait(uint32_t expected) const { noc_semaphore_wait_min(word(counter), (e + 1) * expected); }
    FORCE_INLINE void end() { *word(instance_addr) = e + 1; }
};

// Stage stamps: up to 15 marks; row word 15 holds the mark count.
struct Stamps {
    uint32_t marks[15];
    uint32_t n = 0;
    FORCE_INLINE void mark() {
        if (n < 15) {
            marks[n++] = get_timestamp_32b();
        }
    }
    // Append `count` marks another RISC of this core left at local `addr` (e.g. the reader's, in the stamp CB's second
    // 64 B; they are final before this RISC flushes).
    FORCE_INLINE void merge(uint32_t addr, uint32_t count) {
        for (uint32_t i = 0; i < count && n < 15; ++i) {
            marks[n++] = word(addr)[i];
        }
    }
    // `scratch` = 64 B of local L1 (16 B aligned); `dst` = this core's row in the stamps tensor.
    FORCE_INLINE void flush(uint32_t scratch, uint64_t dst) {
        volatile tt_l1_ptr uint32_t* s = word(scratch);
        for (uint32_t i = 0; i < 15; ++i) {
            s[i] = i < n ? marks[i] : 0;
        }
        s[15] = n;
        noc_async_write(scratch, dst, 64);
        noc_async_write_barrier();
    }
};

// Row 0 of `tiles` BF16 tiles of `src` as a packed row (2 x 32 B per tile) at local `row_addr`: one 576 B read per
// tile (face 0 row 0 at byte 0, face 1 row 0 at byte 512; 64 B aligned, so a DRAM source is safe) into `scratch`
// (tiles x 576 B), then the two halves copied out.
template <typename Accessor>
FORCE_INLINE void read_row0(const Accessor& src, uint32_t tiles, uint32_t scratch, uint32_t row_addr) {
    constexpr uint32_t piece = 576;
    for (uint32_t j = 0; j < tiles; ++j) {
        noc_async_read(src.get_noc_addr(j, 0), scratch + j * piece, piece);
    }
    noc_async_read_barrier();
    const uint32_t* in = reinterpret_cast<const uint32_t*>(scratch);
    uint32_t* out = reinterpret_cast<uint32_t*>(row_addr);
    for (uint32_t j = 0; j < tiles; ++j) {
        const uint32_t* t = in + j * (piece / 4);
#pragma GCC unroll 8
        for (uint32_t w = 0; w < 8; ++w) {
            out[j * 16 + w] = t[w];
            out[j * 16 + 8 + w] = t[128 + w];
        }
    }
}

// Rows 0..rows-1 (rows <= 16) of `tiles` BF16 tiles of `src` packed tile-major at local `dst`: per tile rows x 32 B of
// face 0 then rows x 32 B of face 1 (rows x 64 B per tile; rows = 1 is read_row0's packed row). One read per tile of
// face 0 and the 64 B aligned head of face 1 (DRAM safe) into `scratch` (tiles x rows_piece(rows) B), then copied out.
constexpr uint32_t rows_piece(uint32_t rows) { return 512 + (rows * 32 + 63) / 64 * 64; }

template <typename Accessor>
FORCE_INLINE void read_rows(const Accessor& src, uint32_t tiles, uint32_t rows, uint32_t scratch, uint32_t dst) {
    const uint32_t piece = rows_piece(rows);
    for (uint32_t j = 0; j < tiles; ++j) {
        noc_async_read(src.get_noc_addr(j, 0), scratch + j * piece, piece);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();  // the RISC loads below read what the NoC just wrote
    const uint32_t face_words = rows * 8;
    uint32_t* out = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t j = 0; j < tiles; ++j) {
        const uint32_t* t = reinterpret_cast<const uint32_t*>(scratch + j * piece);
        for (uint32_t w = 0; w < face_words; ++w) {
            out[w] = t[w];
            out[face_words + w] = t[128 + w];
        }
        out += 2 * face_words;
    }
}

// The inverse for a consumer: tile-major packed rows (rows x 64 B per tile) into rows 0..rows-1 of `tiles` BF16 tiles
// at `tiles_addr` with local NoC writes (rows past them untouched).
FORCE_INLINE void expand_rows(uint32_t packed_addr, uint32_t tiles, uint32_t rows, uint32_t tiles_addr) {
    const uint32_t face_bytes = rows * 32;
    for (uint32_t j = 0; j < tiles; ++j) {
        const uint32_t src = packed_addr + j * 2 * face_bytes;
        noc_async_write(src, get_noc_addr(my_x[0], my_y[0], tiles_addr + j * 2048), face_bytes);
        noc_async_write(src + face_bytes, get_noc_addr(my_x[0], my_y[0], tiles_addr + j * 2048 + 512), face_bytes);
    }
    noc_async_write_barrier();
}

// The inverse for a consumer: packed row (2 x 32 B per tile) into row 0 of `tiles` BF16 tiles at `tiles_addr` with
// local NoC writes (rows 1-31 untouched).
FORCE_INLINE void expand_row0(uint32_t row_addr, uint32_t tiles, uint32_t tiles_addr) {
    for (uint32_t j = 0; j < tiles; ++j) {
        noc_async_write(row_addr + j * 64, get_noc_addr(my_x[0], my_y[0], tiles_addr + j * 2048), 32);
        noc_async_write(row_addr + j * 64 + 32, get_noc_addr(my_x[0], my_y[0], tiles_addr + j * 2048 + 512), 32);
    }
    noc_async_write_barrier();
}

// Zero `bytes` (a multiple of 16) of local L1 with word stores.
FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = word(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        p[i] = 0;
    }
}

// Row 0 of the BF16 tile at local `src` into the tile at local `dst` (its face-0 and face-1 row-0 halves), local NoC
// writes; the caller barriers.  With `dst` zeroed once, the result is a tile whose rows 1-31 are zero, as the chain's
// output of a zero-padded row.
FORCE_INLINE void row0_into(uint32_t src, uint32_t dst) {
    noc_async_write(src, get_noc_addr(my_x[0], my_y[0], dst), 32);
    noc_async_write(src + 512, get_noc_addr(my_x[0], my_y[0], dst + 512), 32);
}

// Rows 0..rows-1 (rows <= 16) of the BF16 tile at local `src` into the tile at local `dst` (face 0 and face 1),
// local NoC writes; the caller barriers. row0_into's form for several rows.
// `src_face1`: where face 1 starts in the source tile.
FORCE_INLINE void rows_into(uint32_t src, uint32_t dst, uint32_t rows, uint32_t src_face1 = 512) {
    noc_async_write(src, get_noc_addr(my_x[0], my_y[0], dst), rows * 32);
    noc_async_write(src + src_face1, get_noc_addr(my_x[0], my_y[0], dst + 512), rows * 32);
}

}  // namespace halfprog
