// SPDX-License-Identifier: Apache-2.0
// Common pieces of the NemoChonk fused decode programs (see tt/fused/README.md).
//
// Every role kernel is ONE source compiled three times (NCRISC = reader config, BRISC = writer config, TRISC =
// compute config); COMPILE_FOR_{NCRISC,BRISC,TRISC} selects the RISC. A stage is a set of functions in a header
// (one per RISC) taking its CB ids and args explicitly; a role kernel calls its stages in order.
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#define NC_DM 1
#else
#define NC_DM 0
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#endif

namespace ncf {

// ---------------------------------------------------------------- runtime-arg cursor
// Common runtime args hold tables shared by all cores of a role (job tables); per-core runtime args hold the
// per-core parts (weight addresses, destinations, slice offsets). Both are read with a cursor.
struct ArgCursor {
    uint32_t i;
    bool common;
    FORCE_INLINE uint32_t next() { return common ? get_common_arg_val<uint32_t>(i++) : get_arg_val<uint32_t>(i++); }
    FORCE_INLINE uint32_t peek(uint32_t k) const {
        return common ? get_common_arg_val<uint32_t>(i + k) : get_arg_val<uint32_t>(i + k);
    }
};

// ---------------------------------------------------------------- per-core timestamps
// Stage-boundary timestamps (the device profiler drops zones in big programs). Enabled with the NCF_TRACE define:
// each RISC writes (event id, wall clock low 32 bits) pairs into its region of the core's trace shard, an L1 buffer
// whose address is the named compile-time arg "trace_addr" (0 = off). Region per RISC: 64 words
// (32 events); layout [ncrisc | brisc | trisc0 | trisc1 | trisc2], 320 words per core.
constexpr uint32_t TRACE_WORDS_PER_RISC = 64;
constexpr uint32_t TRACE_WORDS_PER_CORE = 5 * TRACE_WORDS_PER_RISC;

FORCE_INLINE uint32_t wall_clock_lo() {
    return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}

#if defined(COMPILE_FOR_NCRISC)
constexpr uint32_t TRACE_RISC = 0;
#elif defined(COMPILE_FOR_BRISC)
constexpr uint32_t TRACE_RISC = 1;
#elif defined(TRISC_UNPACK)
constexpr uint32_t TRACE_RISC = 2;
#elif defined(TRISC_MATH)
constexpr uint32_t TRACE_RISC = 3;
#else
constexpr uint32_t TRACE_RISC = 4;
#endif

struct Tracer {
    volatile uint32_t* p = nullptr;
    uint32_t n = 0;
    FORCE_INLINE void init(uint32_t trace_addr) {
        if (trace_addr) {
            p = reinterpret_cast<volatile uint32_t*>(trace_addr) + TRACE_RISC * TRACE_WORDS_PER_RISC;
            for (uint32_t k = 0; k < TRACE_WORDS_PER_RISC; ++k) {
                p[k] = 0;
            }
        }
    }
    FORCE_INLINE void mark(uint32_t event) {
        if (p != nullptr && n < TRACE_WORDS_PER_RISC / 2) {
            p[2 * n] = event;
            p[2 * n + 1] = wall_clock_lo();
            ++n;
        }
    }
};

// ---------------------------------------------------------------- semaphores (data-movement RISCs)
#if NC_DM
FORCE_INLINE volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t l1_addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr);
}

// A semaphore field below SEM_ID_LIMIT is a program semaphore id (same L1 address on every core of the program),
// otherwise an L1 address (global semaphore).
constexpr uint32_t SEM_ID_LIMIT = 1024;
constexpr uint32_t NO_SEM = 0xFFFFFFFF;
FORCE_INLINE uint32_t resolve_sem(uint32_t v) { return v < SEM_ID_LIMIT ? (uint32_t)get_semaphore(v) : v; }

// An address field with bit 31 set names a CB of this program: bits 24..29 the CB id, bits 0..23 a byte offset into
// it. One CB descriptor has one L1 address on all its cores, so a producer that holds the CB too resolves the
// consumer's address locally. Otherwise the field is an L1 address (an L1 tensor).
constexpr uint32_t CB_ADDR_FLAG = 0x80000000u;
FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    auto& f = get_local_cb_interface(cb);
    return f.fifo_limit - f.fifo_size;
}
FORCE_INLINE uint32_t resolve_addr(uint32_t v) {
    return (v & CB_ADDR_FLAG) ? cb_base((v >> 24) & 0x3F) + (v & 0xFFFFFF) : v;
}

// Multicast NoC address of a rectangle given in NOC0 (start = top-left) virtual coordinates.
FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

// Destination entry of a producer's output (per-core runtime args, DEST_WORDS words):
//   0 kind (0 unicast, 1 multicast rectangle incl. or excl. this core, see 7), 1 x0, 2 y0, 3 x1, 4 y1 (virtual,
//   NOC0 order; unicast uses x0,y0), 5 data address (resolve_addr; already offset to this producer's slice),
//   6 semaphore on the destination(s) (resolve_sem), 7 number of destinations (multicast) | (loopback << 16), 8 first tile (of this
//   producer's output) the entry covers, 9 tile count, 10 row-tile stride on the destination in bytes,
//   11 row-tile mask (bit rt: the entry takes row tile rt; 0 = all row tiles).
// Kind 2 (KIND_DRAM_TILES, streamer only): the output goes to a DRAM-interleaved TILE tensor of 32x32 tiles
// (fp32/bf16 as the producer's out CB): addr = the tensor's base, x0 = the global tile index of the entry's first tile,
// y0 = number of DRAM banks, x1 = page (tile) bytes; batch row rt*R + r lands on row rt*R + r of the 32x32 tile
// (B <= 16); no semaphore (the consumer is a later program).
constexpr uint32_t DEST_WORDS = 12;
constexpr uint32_t KIND_DRAM_TILES = 2;
struct Dest {
    uint32_t kind, x0, y0, x1, y1, addr, sem, ndest, first, count, row_stride, rt_mask;
    FORCE_INLINE void load(ArgCursor& c) {
        kind = c.next();
        x0 = c.next();
        y0 = c.next();
        x1 = c.next();
        y1 = c.next();
        addr = c.next();
        if (kind != KIND_DRAM_TILES) {
            addr = resolve_addr(addr);
        }
        sem = resolve_sem(c.next());
        ndest = c.next();
        first = c.next();
        count = c.next();
        row_stride = c.next();
        rt_mask = c.next();
    }
    FORCE_INLINE bool takes_rt(uint32_t rt) const { return rt_mask == 0 || ((rt_mask >> rt) & 1); }
    FORCE_INLINE bool loopback() const { return (ndest >> 16) != 0; }
    FORCE_INLINE uint32_t num() const { return ndest & 0xFFFF; }
    // Write `bytes` from local L1 `src` to offset `off` of the destination buffer (no completion wait).
    FORCE_INLINE void write(uint32_t src, uint32_t off, uint32_t bytes) const {
        if (kind == 0) {
            noc_async_write(src, get_noc_addr(x0, y0, addr + off), bytes);
        } else if (loopback()) {
            noc_async_write_multicast_loopback_src(src, mcast_addr(x0, y0, x1, y1, addr + off), bytes, num());
        } else {
            noc_async_write_multicast(src, mcast_addr(x0, y0, x1, y1, addr + off), bytes, num());
        }
    }
    // Raise the destination semaphore(s) by one, after this producer's writes to it have landed.
    FORCE_INLINE void signal() const {
        noc_async_write_barrier();
        if (kind == 0) {
            noc_semaphore_inc(get_noc_addr(x0, y0, sem), 1);
        } else {
            // A loopback multicast atomic is not available; the sender inside the rectangle raises its own copy.
            noc_semaphore_inc_multicast(mcast_addr(x0, y0, x1, y1, sem), 1, num() - (loopback() ? 1 : 0));
            if (loopback()) {
                noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], sem), 1);
            }
        }
        noc_async_atomic_barrier();
    }
};
#endif

}  // namespace ncf
