// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// SDPA core P, NCRISC (NoC1): hands the queries over (the owner of the tail block first inserts the new K, V row, in L1 and
// in DRAM), sends this core's partial sums to the user's leader in its group of 8, and, as leader, the group's sum to the
// user's prep core. An event loop: nothing waits behind another user.
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"
namespace {
FORCE_INLINE volatile tt_l1_ptr uint32_t* at(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
FORCE_INLINE bool ready(uint32_t w, uint32_t n) { return static_cast<int32_t>(*d::word(SYNC, w) - n) >= 0; }
FORCE_INLINE void token(uint32_t t) {
    cb_reserve_back(t, 1);
    cb_push_back(t, 1);
}
// the queries of rows q .. e - 1, tiles of 8 rows, as tiles of 32 rows in QU, 4 tiles for every 4 rows
void tile_of_rows(uint32_t q, uint32_t e) {
    const uint32_t to = get_write_ptr(d::QU), x = my_x[noc_index], y = my_y[noc_index];
    for (uint32_t v = 0; v < e - q; ++v) {
        uint32_t from = A_Q + (q + v) * 5 * d::H16;
        for (uint32_t f = 0; f < 8; ++f, from += 256) {  // tile f / 2, its left or right face
            noc_async_write(from, get_noc_addr(x, y, to + (v / 4 * 4 + f / 2) * 2048 + v % 4 / 2 * 1024 + f % 2 * 512 + v % 2 * 256), 256);
        }
    }
    // a word behind them on the same path: when it is here, they are
    volatile tt_l1_ptr uint32_t *out = d::word(SYNC, d::P_STATE + 6), *back = d::word(SYNC, d::P_STATE + 7);
    noc_async_writes_flushed();
    const uint32_t n = *back + 1;
    *out = n;
    noc_async_write(reinterpret_cast<uint32_t>(out), get_noc_addr(x, y, reinterpret_cast<uint32_t>(back)), 4);
    d::wait_ge(back, n);
    cb_reserve_back(d::QU, d::SHARE);
    cb_push_back(d::QU, d::SHARE);
}
FORCE_INLINE uint32_t st0() { return *(d::word(SYNC, d::STATE) + 16); }  // gathers of the collector before this launch
}  // namespace
void kernel_main() {
    uint32_t a = 0;
    const uint32_t P = get_arg_val<uint32_t>(a++);
    const uint32_t kv = a;
    a += LAYERS;
    const uint32_t cores = a;  // NoC (x, y) of the SDPA cores
    a += 2 * d::SDPA;
    const uint32_t prep = a;  // of the users' prep cores
    a += 2 * NV;
    // helper: its part, the stream core's NoC address
    const uint32_t part = HELP ? get_arg_val<uint32_t>(a++) : 2, sx = part < 2 ? get_arg_val<uint32_t>(a++) : 0;
    const uint32_t sy = part < 2 ? get_arg_val<uint32_t>(a++) : 0, gathers = st0();
    const uint32_t me = P % 8, grp = P / 8;  // as leader: users u % 8 == me, logical cores 8 grp .. 8 grp + 7
    d::check(d::Q, A_Q);
    d::check(d::R1, A_R1);
    d::check(d::R1_S, A_R1_S);
    volatile tt_l1_ptr uint32_t* st = d::word(SYNC, d::STATE);
    uint32_t n = st[0];
    cb_wait_front(d::PT, 1);
    d::await_inputs();
    d::place();
    const uint32_t pt = get_read_ptr(d::PT);
    const LocalCBInterface& k = get_local_cb_interface(d::KRING);
    const uint32_t ring = k.fifo_limit - k.fifo_size, slots = k.fifo_size / d::KVB;
    uint32_t seq = 0;  // blocks of this core before the current user
    // units landed in the ring in this launch: the CB's counter has 16 bits, and the reads may be more than 32K units (60 blocks)
    // behind the user looked at; between two looks it moves by a ring at most
    uint32_t landed = 0;
    uint16_t landed16 = 0;
    for (uint32_t l = 0; l < LAYERS; ++l) {
        d::mark_layer(l);
        const bool global = d::is_global(l);
        ++n;
        uint32_t q = 0, o = 0, li = me, lo = me;  // next user to: get its query, send its sum, reduce, send the reduction
        bool marked = false;
        bool given = false;  // user q's query is with the compute kernel, its tail block is not
        auto mine = [&](uint32_t u) { return d::n_blocks(d::range(l, d::position(u)), d::logical(P, global, u)); };
        auto any = [&](uint32_t u) {
            const d::Range r = d::range(l, d::position(u));
            bool x = false;
            for (uint32_t m = 0; m < 8; ++m) {
                x |= d::n_blocks(r, 8 * grp + m) > 0;
            }
            return x;
        };
        while (q < NV || o < NV || li < NV || lo < NV) {
            invalidate_l1_cache();
            const uint16_t now = static_cast<uint16_t>(*get_cb_tiles_received_ptr(d::KRING));
            landed += static_cast<uint16_t>(now - landed16);
            landed16 = now;
            if (q < NV) {
                // the rows q .. e - 1 share their blocks; usually it is one row
                const uint32_t e = d::unit_end(global, q), z = e - 1;
                const bool unit = d::shares(global, q);
                const uint32_t C = d::logical(P, global, q);
                const d::Range r = d::span(global, q, e);
                const uint32_t nb = d::n_blocks(r, C);
                const bool last = r.hi % d::SDPA == C, tail = last || d::straddles(r, q, C);
                // never block here: the compute kernel may itself wait for this loop to drain its output
                if (!nb) {
                    q = e;
                } else if (!given) {
                    bool in = true;
                    for (uint32_t i = tail ? d::leader(q) : q; i < e; ++i) {
                        in &= ready(d::F_Q + i, n);
                    }
                    const bool joint = d::joint(global, q, e);
                    // the attention's activations are in: until all of its output is out ACT_H's place is free for EACCU
                    in &= !joint || ready(d::F_COL, (gathers + 3 * l + 1) * d::STREAMS);
                    if (in && cb_pages_reservable_at_back(d::T_Q, 1) && (!joint || cb_pages_reservable_at_back(d::QU, d::SHARE))) {
                        if (joint) {
                            tile_of_rows(q, e);
                        }
                        token(d::T_Q);
                        given = true;
                        if (!marked) {
                            d::mark(SYNC, 0);
                            marked = true;
                        }
                        d::mark(SYNC, 1);
                    }
                } else if (!tail) {
                    seq += nb;
                    q = e;
                    given = false;
                } else if (cb_pages_reservable_at_back(d::T_TAIL, 1) &&
                           landed >= (seq + nb) * (d::KVB / 64)) {
                    // the tail block, the last of this core's, has landed (the ring may be shorter than the user's blocks)
                    const uint32_t blk = ring + (seq + nb - 1) % slots * d::KVB;
                    const uint32_t block = last ? r.hi : r.hi - 1;
                    const uint32_t p = at(pt)[d::entry(global, q, block)];  // not r.hi's: the block before a multiple of 64 has another entry
                    const uint64_t dram = get_noc_addr_from_bank_id<true>(p % 8, get_arg_val<uint32_t>(kv + l) + p / 8 * d::KVB);
                    // the last row with a token in the block writes the tiles back, whole: another row's core may hold them too
                    const bool store = unit ? d::position(q) / d::BLOCK <= block && (d::last_of_group(z) || d::position(e) / d::BLOCK != block) : (last && !d::idle(q) && (d::last_of_group(q) || d::position(q + 1) / d::BLOCK != block));
                    for (uint32_t g = d::leader(q); g < e; ++g) {
                        const uint32_t s = d::position(g), row = s % 32, jt = s % d::BLOCK / 32;
                        if (s / d::BLOCK != block) {
                            continue;
                        }
                        const uint32_t rec = A_Q + g * 5 * d::H16 + 4 * d::H16;
                        const bool full = g == z || d::position(g + 1) / 32 != s / 32;  // the tiles have all their new rows
                        for (uint32_t i = 0; i < 8; ++i) {
                            const uint32_t off = (i < 4 ? 4 * i + jt : 16 + 4 * jt + i - 4) * 1088;
                            for (uint32_t f = 0; f < 2; ++f) {
                                const uint32_t face = row / 16 * 2 + f;
                                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(blk + off)[face * 16 + row % 16] =
                                    reinterpret_cast<volatile tt_l1_ptr uint8_t*>(rec)[2 * i + f];
                                for (uint32_t w = 0; w < 4; ++w) {
                                    at(blk + off + 64 + face * 256 + row % 16 * 16)[w] = at(rec + 16 + 16 * (2 * i + f))[w];
                                }
                            }
                            if (store && full) {
                                noc_async_write(blk + off, dram + off, 1088);
                            }
                        }
                    }
                    noc_async_writes_flushed();  // the block's L1 is reused once the compute kernel frees it
                    token(d::T_TAIL);
                    seq += nb;
                    q = e;
                    given = false;
                }
            }
            if (o < NV) {
                if (!mine(o)) {
                    ++o;
                } else if (cb_pages_available_at_front(d::R_OUT, 2)) {
                    const uint32_t C = d::logical(P, global, o), to = cores + 2 * (C / 8 * 8 + o % 8);
                    const uint32_t x = get_arg_val<uint32_t>(to), y = get_arg_val<uint32_t>(to + 1);
                    const uint32_t slot = o / 8 * 8 + C % 8;
                    noc_async_write(get_read_ptr(d::R_OUT), get_noc_addr(x, y, A_R1 + (d::R1_AT + slot) * d::VSUMS), d::VSUMS);
                    noc_async_write(get_read_ptr(d::R_OUT) + d::VSUMS, get_noc_addr(x, y, A_R1_S + d::S1_AT * d::VSUMS + slot * d::STRIP), d::STRIP);
                    // a word of my own as the source: F_R1 + slot is another member's landing place on a leader
                    volatile tt_l1_ptr uint32_t* f = d::word(SYNC, d::P_STATE + 2);
                    noc_async_writes_flushed();
                    *f = n;
                    noc_async_write(reinterpret_cast<uint32_t>(f), get_noc_addr(x, y, SYNC + 16 * (d::F_R1 + slot)), 4);
                    noc_async_writes_flushed();
                    cb_pop_front(d::R_OUT, 2);
                    ++o;
                    d::mark(SYNC, 2);
                }
            }
            if (li < NV) {
                bool all = true;
                const d::Range r = d::range(l, d::position(li));
                for (uint32_t m = 0; m < 8; ++m) {
                    all &= d::n_blocks(r, 8 * grp + m) == 0 || ready(d::F_R1 + li / 8 * 8 + m, n);
                }
                if (all) {
                    if (any(li)) {
                        token(d::T_R1);
                        d::mark(SYNC, 3);
                    }
                    li += 8;
                }
            }
            if (lo < NV) {
                if (!any(lo)) {
                    lo += 8;
                } else if (cb_pages_available_at_front(d::R1_OUT, 2)) {
                    const uint32_t x = get_arg_val<uint32_t>(prep + 2 * lo), y = get_arg_val<uint32_t>(prep + 2 * lo + 1);
                    const uint32_t part2 = (d::TWO ? lo / 16 * 8 : 0) + grp;
                    noc_async_write(get_read_ptr(d::R1_OUT), get_noc_addr(x, y, A_P_R2 + part2 * d::VSUMS), d::VSUMS);
                    noc_async_write(get_read_ptr(d::R1_OUT) + d::VSUMS, get_noc_addr(x, y, A_P_S2 + part2 * d::STRIP), d::STRIP);
                    volatile tt_l1_ptr uint32_t* f = d::word(SYNC, d::P_STATE + 3);
                    noc_async_writes_flushed();
                    *f = n;
                    noc_async_write(reinterpret_cast<uint32_t>(f), get_noc_addr(x, y, SYNC + 16 * (d::F_R2 + part2)), 4);
                    noc_async_writes_flushed();
                    cb_pop_front(d::R1_OUT, 2);
                    d::mark(SYNC, 4);
                    lo += 8;
                }
            }
        }
        if (part < 2) {  // the weights' activations are in; the partial sums go to the stream core
            d::wait_ge(d::word(SYNC, d::F_COL), (gathers + 3 * l + 2) * d::STREAMS);
            d::mark(SYNC, 6);
            token(d::T_AH);
            cb_wait_front(d::HP, 12);
            noc_async_write(get_local_cb_interface(d::HP).fifo_limit - get_local_cb_interface(d::HP).fifo_size, get_noc_addr(sx, sy, A_GH + (d::GH_AT + part * 12) * d::TB32), 12 * d::TB32);
            volatile tt_l1_ptr uint32_t* f = d::word(SYNC, d::P_STATE + 5);
            noc_async_writes_flushed();
            *f = n;
            noc_async_write(reinterpret_cast<uint32_t>(f), get_noc_addr(sx, sy, SYNC + 16 * (d::F_GH + part)), 4);
            noc_async_writes_flushed();
            cb_pop_front(d::HP, 12);
            d::mark(SYNC, 7);
        }
    }
    noc_async_write_barrier();  // not the reads: this NoC's are sdpa_b.cpp's
    st[0] = n;
    st[16] = gathers + 3 * LAYERS + HEAD;
}
