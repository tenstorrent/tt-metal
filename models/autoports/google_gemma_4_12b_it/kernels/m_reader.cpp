// SPDX-License-Identifier: Apache-2.0
// M-core reader (NCRISC, NOC0): streams this core's weight columns for the whole layer into the ring CB_W, never
// waiting on anything but ring space, so weights prefetch through every dependency stall of the layer. Also loads the
// small per-layer inputs (norm weight vectors, ones tile, optional x / attn from DRAM for tests and layer 0).
#include "api/dataflow/dataflow_api.h"
#include "m_common.hpp"

using namespace g4;

constexpr uint32_t RING = get_named_compile_time_arg_val("ring_tiles");
constexpr uint32_t WTB = get_named_compile_time_arg_val("w_tile_bytes");
constexpr uint32_t ATB = get_named_compile_time_arg_val("act_tile_bytes");
constexpr uint32_t X_FROM_DRAM = get_named_compile_time_arg_val("x_from_dram");  // 1: x tiles in DRAM, 2: embedding
constexpr uint32_t TH = get_named_compile_time_arg_val("th");                    // activation tile rows
constexpr uint32_t EMB_PAGE = 3840 * 2;  // row-major embedding row (bf16, sqrt(hidden) folded)
constexpr uint32_t ATTN_FROM_DRAM = get_named_compile_time_arg_val("attn_from_dram");
constexpr uint32_t LMHEAD = get_named_compile_time_arg_val("lmhead");
constexpr uint32_t MAX_IF = 4;  // groups in flight
constexpr uint32_t TS = get_named_compile_time_arg_val("ts");
#define TSMARK(i)                                                                       \
    do {                                                                                \
        if constexpr (TS) {                                                             \
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_TS))[(i)] = \
                *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);    \
        }                                                                               \
    } while (0)

struct Ring {
    uint32_t pos = 0;      // ring position (tiles) of the next group's first tile
    uint32_t pending = 0;  // tiles reserved and in flight, not yet pushed
    uint32_t q_tiles[MAX_IF];
    uint32_t q_trid[MAX_IF];
    uint32_t q_head = 0, q_n = 0;
    uint32_t next_trid = 1;
    uint32_t base = 0;  // L1 address of ring tile 0

    void pop_oldest() {
        noc_async_read_barrier_with_trid(q_trid[q_head]);
        cb_push_back(CB_W, q_tiles[q_head]);
        pending -= q_tiles[q_head];
        q_head = (q_head + 1) % MAX_IF;
        q_n--;
    }
    void drain() {
        while (q_n) {
            pop_oldest();
        }
    }
    // Returns the L1 address of a fresh group of g tiles; the caller issues reads with trid() then commit().
    uint32_t begin(uint32_t g) {
        if (pos + g > RING) {
            drain();
            uint32_t skip = RING - pos;
            cb_reserve_back(CB_W, skip);
            cb_push_back(CB_W, skip);
            pos = 0;
        }
        if (q_n == MAX_IF) {
            pop_oldest();
        }
        cb_reserve_back(CB_W, pending + g);
        uint32_t addr = base + pos * WTB;
        noc_async_read_set_trid(next_trid);
        return addr;
    }
    uint32_t trid() const { return next_trid; }
    // A group already in L1 (prefetched by the previous layer's program at this ring position): push without reads.
    void ghost(uint32_t g) {
        drain();
        if (pos + g > RING) {
            uint32_t skip = RING - pos;
            cb_reserve_back(CB_W, skip);
            cb_push_back(CB_W, skip);
            pos = 0;
        }
        cb_reserve_back(CB_W, g);
        cb_push_back(CB_W, g);
        pos += g;
        if (pos == RING) {
            pos = 0;
        }
    }
    void commit(uint32_t g) {
        uint32_t slot = (q_head + q_n) % MAX_IF;
        q_tiles[slot] = g;
        q_trid[slot] = next_trid;
        q_n++;
        pending += g;
        pos += g;
        if (pos == RING) {
            pos = 0;
        }
        next_trid = next_trid == 15 ? 1 : next_trid + 1;
    }
};

// Streams segment s: the first `ghost` groups are already in L1 (pushed without reads); stops after `limit` groups.
static void stream_segment(Ring& ring, const Seg& s, uint32_t bank, uint32_t ghost = 0, uint32_t limit = 0xFFFFFFFF) {
    const uint32_t per_bank = s.nt / 8;
    const uint32_t nblocks = (s.ncols + s.ct - 1) / s.ct;
    const uint64_t bank_base = get_noc_addr_from_bank_id<true>(bank, 0);
    for (uint32_t blk = 0; blk < nblocks; ++blk) {
        const uint32_t c0 = blk * s.ct;
        const uint32_t w = (s.ncols - c0) < s.ct ? (s.ncols - c0) : s.ct;
        const uint32_t tpr = s.kind == 1 ? 2 * w : w;
        const uint32_t rpg = rows_per_group(tpr);
        const uint32_t g = tpr * rpg;
        const uint32_t run_bytes = w * WTB;
        noc_async_read_one_packet_set_state<true>(bank_base, run_bytes, 0);
        for (uint32_t k0 = 0; k0 < s.kt; k0 += rpg) {
            if (limit == 0) {
                return;
            }
            limit--;
            if (ghost) {
                ghost--;
                ring.ghost(g);
                continue;
            }
            uint32_t l1 = ring.begin(g);
            const uint32_t t = ring.trid();
            for (uint32_t r = 0; r < rpg; ++r) {
                const uint32_t k = k0 + r;
                const uint32_t off = (k * per_bank + s.j0 + c0) * WTB;
                noc_async_read_one_packet_with_state_with_trid((uint32_t)bank_base, s.addr_a + off, l1, t);
                l1 += run_bytes;
                if (s.kind == 1) {
                    noc_async_read_one_packet_with_state_with_trid((uint32_t)bank_base, s.addr_b + off, l1, t);
                    l1 += run_bytes;
                }
            }
            ring.commit(g);
        }
    }
}

// Reads n tiles of an interleaved DRAM tensor (page size pb) at logical pages first + 8*i into cb.
static void read_strided_tiles(uint32_t cb, uint32_t addr, uint32_t pb, uint32_t first, uint32_t n) {
    const InterleavedAddrGen<true> gen = {.bank_base_address = addr, .page_size = pb};
    cb_reserve_back(cb, n);
    uint32_t l1 = get_write_ptr(cb);
    for (uint32_t i = 0; i < n; ++i) {
        noc_async_read(get_noc_addr(first + 8 * i, gen), l1, pb);
        l1 += pb;
    }
    noc_async_read_barrier();
    cb_push_back(cb, n);
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t half = get_arg_val<uint32_t>(a++);
    const uint32_t ones_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wv_addr = get_arg_val<uint32_t>(a++);  // [16 rows, 2*3840] post_attn | post_ff, tiles [TH,32]
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);   // x_from_dram 1: [TH, 3840] bf16 tiles; 2: embedding table
    const uint32_t tok_addr = get_arg_val<uint32_t>(a++);  // x_from_dram 2: tokens uint32 [32] row-major (one page)
    const uint32_t attn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t n_attn = get_arg_val<uint32_t>(a++);
    const uint32_t n_seg = get_arg_val<uint32_t>(a++);
    Seg segs[8];
    for (uint32_t i = 0; i < n_seg; ++i) {
        uint32_t* p = reinterpret_cast<uint32_t*>(&segs[i]);
        for (uint32_t j = 0; j < 8; ++j) {
            p[j] = get_arg_val<uint32_t>(a++);
        }
    }
    const uint32_t start_pos = get_arg_val<uint32_t>(a++);  // ring position the previous layer's carry ended at
    const uint32_t n_ghost = get_arg_val<uint32_t>(a++);    // leading groups of segment 0 already in L1
    const uint32_t n_carry = get_arg_val<uint32_t>(a++);    // groups of the next layer's first segment to prefetch
    Seg next;
    {
        uint32_t* p = reinterpret_cast<uint32_t*>(&next);
        for (uint32_t j = 0; j < 8; ++j) {
            p[j] = get_arg_val<uint32_t>(a++);
        }
    }
    // first own logical hidden tile: n = bank + 8 * (half * NSL); own tiles n + 8i
    const uint32_t first_hid = bank + 8 * (half * NSL);

    if constexpr (!LMHEAD) {
        // ones tile (32x32 bf16, 2048 B)
        cb_reserve_back(CB_ONES, 1);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, ones_addr), get_write_ptr(CB_ONES), 2048);
        noc_async_read_barrier();
        cb_push_back(CB_ONES, 1);
        // norm weight vectors: post_attn tiles at pages first_hid + 8i, post_ff at 120 + first_hid + 8i
        read_strided_tiles(CB_WV, wv_addr, ATB, first_hid, NSL);
        read_strided_tiles(CB_WV, wv_addr, ATB, 128 + first_hid, NSL);
        if constexpr (X_FROM_DRAM == 1) {
            read_strided_tiles(CB_XIN, x_addr, ATB, first_hid, NSL);
        } else if constexpr (X_FROM_DRAM == 2) {
            // embedding gather: for each user row r and own hidden tile n, the 32 values (64 B) at columns 32n..32n+31
            // of row tokens[r]; written into the [16,32] tile faces (face0 = cols 0..15, face1 = cols 16..31).
            const uint32_t scratch = get_write_ptr(CB_SQ);  // reader is not a CB_SQ producer; free until compute starts
            const InterleavedAddrGen<true> tg = {.bank_base_address = tok_addr, .page_size = 128};
            noc_async_read(get_noc_addr(0, tg), scratch, 128);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
            const InterleavedAddrGen<true> eg = {.bank_base_address = x_addr, .page_size = EMB_PAGE};
            const uint32_t chunk = scratch + 128;  // 16 rows x 8 tiles x 64 B
            for (uint32_t r = 0; r < TH; ++r) {
                const uint32_t row = tok[r];
                for (uint32_t i = 0; i < NSL; ++i) {
                    noc_async_read(get_noc_addr(row, eg, (first_hid + 8 * i) * 64), chunk + (r * NSL + i) * 64, 64);
                }
            }
            cb_reserve_back(CB_XIN, NSL);
            noc_async_read_barrier();
            const uint32_t xin = get_write_ptr(CB_XIN);
            for (uint32_t r = 0; r < TH; ++r) {
                for (uint32_t i = 0; i < NSL; ++i) {
                    volatile tt_l1_ptr uint32_t* src =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk + (r * NSL + i) * 64);
                    volatile tt_l1_ptr uint32_t* f0 =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xin + i * ATB + r * 32);
                    volatile tt_l1_ptr uint32_t* f1 =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xin + i * ATB + TH * 32 + r * 32);
                    for (uint32_t w = 0; w < 8; ++w) {
                        f0[w] = src[w];
                        f1[w] = src[8 + w];
                    }
                }
            }
            cb_push_back(CB_XIN, NSL);
        } else {
            cb_reserve_back(CB_XIN, NSL);  // residual already in the persistent buffer
            cb_push_back(CB_XIN, NSL);
        }
    }

    TSMARK(0);
    Ring ring;
    ring.base = get_write_ptr(CB_W);
    if (start_pos) {
        cb_reserve_back(CB_W, start_pos);
        cb_push_back(CB_W, start_pos);
        ring.pos = start_pos;
    }
    for (uint32_t i = 0; i < n_seg; ++i) {
        if constexpr (ATTN_FROM_DRAM) {
            // the attention output of a test comes from DRAM, loaded right before the O segment (index n_seg-3)
            if (!LMHEAD && i == n_seg - 3) {
                const InterleavedAddrGen<true> gen = {.bank_base_address = attn_addr, .page_size = ATB};
                cb_reserve_back(CB_ATTN, n_attn);
                uint32_t l1 = get_write_ptr(CB_ATTN);
                for (uint32_t t = 0; t < n_attn; ++t) {
                    noc_async_read(get_noc_addr(t, gen), l1, ATB);
                    l1 += ATB;
                }
                noc_async_read_barrier();
                cb_push_back(CB_ATTN, n_attn);
            }
        }
        stream_segment(ring, segs[i], bank, i == 0 ? n_ghost : 0);
        TSMARK(1 + i);
    }
    ring.drain();
    TSMARK(15);
    if (n_carry) {
        stream_segment(ring, next, bank, 0, n_carry);
        ring.drain();
        TSMARK(14);
    }
}
