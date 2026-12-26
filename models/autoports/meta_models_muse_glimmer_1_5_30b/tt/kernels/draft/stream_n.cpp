// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Stream core NCRISC (NoC1): the launch's constants, embedding rows and every movement of activations of its 256 channels.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
namespace {
uint32_t me, col_x, col_y, hub_x, hub_y, hub_slot, root_x, root_y, sum_addr, prep_xy, sdpa_xy, owner_xy;
uint32_t n_act, n_inv, n_ar, n_colo, n_q, n_sum = 0;
constexpr uint32_t GATHERS_B = STAGE_B * (5 * LAYERS - 3 * (HALVES == 1) + HEAD), INVS_B = STAGE_B * (2 * LAYERS - (HALVES == 1) + HEAD);

// my slice of c bf16 tiles, packed at arena unit `to` + me * c, to the same place on the collector
void exchange(uint32_t to, uint32_t c) {
    d::take(d::T_OUT);
    const uint32_t a = d::addr(to + me * c);
    noc_async_write(a, get_noc_addr(col_x, col_y, a), c * d::TB16);
    ++n_act;
    d::flag(col_x, col_y, d::F_ACT + me, n_act);
}
// every stream's slice, in order, to the compute kernel
void collect(uint32_t c) {
    for (uint32_t s = 0; s < d::STREAMS; ++s) {
        d::wait_ge(d::F_COL, (n_act - 1) * d::STREAMS + s + 1);
        d::push(d::T_ACT, c);
    }
}
// column 0 of the SQ tile -> my column of the root's tile (sources aligned like the target)
void send_sums() {
    d::take(d::T_OUT);
    invalidate_l1_cache();
    const uint32_t src = d::addr(d::SQ), dst = sum_addr + (n_sum & 1) * d::TB32 + me % 16 * 4;
    for (uint32_t r = 0; r < ROWS; ++r) {
        volatile tt_l1_ptr uint32_t* p = d::at(src + d::cell(r, 0, 4));
        const uint32_t v = p[0];
        p[4 + (me & 3)] = v == 0xFFFFFFFF ? 0x7FC00000 : v;
        noc_async_write(src + d::cell(r, 0, 4) + 16 + 4 * (me & 3), get_noc_addr(root_x, root_y, dst + d::cell(r, me / 16, 4)), 4);
    }
    noc_async_writes_flushed();
    ++n_sum;
}
void recv_inv() {
    d::wait_ge(d::F_INV, ++n_inv);
    d::push(d::T_EV);
}
// my partial (packed in LAND) to my hub, then wait for the three other chips' partials
void all_reduce() {
    d::take(d::T_OUT);
    const uint32_t gen = n_ar & 1;
    ++n_ar;
    noc_async_write(d::addr(d::LAND + gen * 32 + CHIP * 8), get_noc_addr(hub_x, hub_y, d::addr(d::HUBIN + (gen * 13 + hub_slot) * 8)), 8 * d::TB16);
    d::flag(hub_x, hub_y, d::F_PROD + hub_slot, n_ar);
    for (uint32_t c = 0; c < 4; ++c) {
        if (c != CHIP) {
            d::wait_ge(d::F_LAND + c, n_ar);
        }
    }
    d::push(d::T_EV);
}
// one-hot columns (0 on the group leaders' rows for tap 1), the leaders' mask, zero pads
void constants() {
    volatile tt_l1_ptr uint32_t* z = d::at(d::addr(d::S));
    for (uint32_t i = 0; i < d::NSEL * d::TB16 / 4; ++i) {
        z[i] = 0;
    }
    for (uint32_t i = 0; i < d::TB32 / 4; ++i) {
        d::at(d::addr(d::Y))[i] = 0;
    }
    for (uint32_t i = 0; i < d::TB16 / 4; ++i) {
        d::at(d::addr(d::HN))[i] = 0;
    }
    for (uint32_t r = 0; r < ROWS; ++r) {
        const bool lead = d::is_leader(r);
        for (uint32_t j = 0; j < d::NSEL; ++j) {
            const bool tap1 = j < d::ROW_GAIN && (j & 1);
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(d::addr(d::S + j) + d::cell(r, 0, 2))[j] = tap1 && lead ? 0 : 0x3F80;
        }
        *d::at(d::addr(d::M1) + d::cell(r, 0, 4)) = lead ? 0 : 0x3F800000;
    }
}
// this core's 256 values of every row's embedding as 8 bf16 tiles at EMB; rows of the raw table
void embed(uint32_t rows_addr) {
    const auto te = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), rows_addr, 13312);
    const uint32_t out = d::addr(d::EMB), tmp = out + 8 * d::TB16;
    for (uint32_t r = 0; r < ROWS; ++r) {
        noc_async_read(te.get_noc_addr(d::token_of(r)) + me * 512, tmp + 512 * r, 512);
    }
    noc_async_read_barrier();
    for (uint32_t r = 0; r < ROWS; ++r) {
        for (uint32_t i = 0; i < 2 * d::HC; ++i) {
            noc_async_read(get_noc_addr(tmp + 512 * r + 32 * i), out + i / 2 * d::TB16 + d::cell(r, i % 2, 2), 32);
        }
    }
    noc_async_read_barrier();
}
// layer l's 8 tiles of base kernels and gains
void read_b(uint32_t b_addr, uint32_t l) {
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), b_addr, 2048);
    for (uint32_t i = 0; i < d::HC; ++i) {
        noc_async_read(t.get_noc_addr((l * d::STREAMS + me) * d::HC + i), d::addr(d::B) + ((l & 1) * 8 + i) * 2048, 2048);
    }
}
// my two q | k | v columns (bf16, packed at MX) to the prep core(s) of their head
void send_qkv() {
    ++n_q;
    if (me >= 24) {
        return;
    }
    d::take(d::T_OUT);
    const uint32_t src = d::addr(d::MX), k = me % 2 * 2, x = me < 20 ? (me - 16) / 2 : (me - 20) / 2;  // first dims tile, KV head
    for (uint32_t h = me < 16 ? me / 2 : 4 * x, e = me < 16 ? h + 1 : h + 4; h < e; ++h) {
        const uint32_t px = get_arg_val<uint32_t>(prep_xy + 2 * h), py = get_arg_val<uint32_t>(prep_xy + 2 * h + 1);
        if (me < 20) {
            noc_async_write(src, get_noc_addr(px, py, d::addrp((me < 16 ? d::P_Q : d::P_K) + d::PIECES * k)), 2 * d::TB16);
        } else {  // v: the upper halves of 32-row tiles
            for (uint32_t f = 0; f < 4 * d::PIECES; ++f) {  // [2 tiles][piece][half]
                const uint32_t p = f / 2 % d::PIECES, t = f / (2 * d::PIECES);
                noc_async_write(src + f * d::TP16 / 2, get_noc_addr(px, py, d::addrp(d::P_V32) + (4 * p + k + t) * 2048 + f % 2 * 512), d::TP16 / 2);
            }
        }
        d::flag(px, py, d::F_QK + me, n_q);
    }
}
// context k or v of one layer and KV head to the SDPA cores that hold the stored rows' blocks
void send_context(uint32_t n) {
    d::take(d::T_OUT);
    const uint32_t l = me / 4, kind = me % 4, x = kind & 1, v = kind >> 1, slot = 2 * l + v, src = get_write_ptr(d::P8);
    if constexpr (ROWS < 16) {  // tiles of 16 rows -> of ROWS rows (exponents, then values), in place: every row moves down
        invalidate_l1_cache();
        for (uint32_t t = 0; t < 4; ++t) {
            const uint32_t a = src + t * 544, b = src + t * d::P8B;
            for (uint32_t i = 0; i < 2 * ROWS; ++i) {
                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(b)[i] = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(a)[i / ROWS * 16 + i % ROWS];
            }
            for (uint32_t i = 0; i < 8 * ROWS; ++i) {
                d::at(b + 2 * ROWS)[i] = d::at(a + 32 + i / (4 * ROWS) * 256)[i % (4 * ROWS)];
            }
        }
    }
    uint32_t done = 0;
    for (uint32_t r = 0; r < ROWS; ++r) {
        if (!d::stored(r)) {
            continue;
        }
        const uint32_t g = d::leader(r), i = d::sdpa_of(d::context(g), g, d::vpos(r) / d::BLOCK);
        if (done >> i & 1) {
            continue;
        }
        done |= 1u << i;
        const uint32_t to = sdpa_xy + 2 * (x * d::NS + i), px = get_arg_val<uint32_t>(to), py = get_arg_val<uint32_t>(to + 1);
        noc_async_write(src, get_noc_addr(px, py, d::addrp(d::S_CTX) + slot * 4 * d::P8B), 4 * d::P8B);
        d::flag(px, py, d::F_CTX + slot, n);
    }
}
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    for (uint32_t* v : {&me, &col_x, &col_y, &hub_x, &hub_y, &hub_slot, &root_x, &root_y, &sum_addr}) {
        *v = get_arg_val<uint32_t>(a++);
    }
    const uint32_t b_addr = get_arg_val<uint32_t>(a++), e_addr = get_arg_val<uint32_t>(a++), kg_addr = get_arg_val<uint32_t>(a++);
    const uint32_t taps = get_arg_val<uint32_t>(a++), rows_addr = get_arg_val<uint32_t>(a++), valid = get_arg_val<uint32_t>(a++);
    (void)valid;
    prep_xy = a;
    a += 16;
    sdpa_xy = a;
    a += 4 * d::NS;
    owner_xy = a;
    const uint32_t n = d::launch(), before = n - 1;
    n_act = d::counted(n, GATHERS_B, 2), n_inv = d::counted(n, INVS_B, 1), n_ar = d::counted(n, d::NAR_B, 1), n_colo = n_q = before * LAYERS * STAGE_B;
    *d::word(d::F_BASE) = d::addr(0);
    d::mark(0);
    d::await_inputs(n);
    if constexpr (STAGE_A) {  // this chip's quarter of every tap: tiles 2 c, 2 c + 1 of my 8
        if constexpr (d::TWO) {  // they are in DRAM (tt/decode.py)
            const auto s = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), taps, d::HC * d::TB16);
            for (uint32_t t = 0; t < 5; ++t) {
                noc_async_read(s.get_noc_addr(t * d::STREAMS + me) + 2 * CHIP * d::TB16, d::addr(me * d::TC + 2 * t), 2 * d::TB16);
            }
            noc_async_read_barrier();
        }
        for (uint32_t t = 0; t < 5; ++t) {
            const uint32_t to = d::addr(me * d::TC + 2 * t);
            noc_async_write(d::TWO ? to : taps + (t * 8 + 2 * CHIP) * d::TB16, get_noc_addr(col_x, col_y, to), 2 * d::TB16);
        }
        d::flag(col_x, col_y, d::F_ACT + me, ++n_act);
    }
    constants();
    {
        const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), e_addr, 576);
        for (uint32_t i = 0; i < 16; ++i) {
            noc_async_read(t.get_noc_addr(i), get_write_ptr(d::E4) + 576 * i, 576);
        }
        read_b(b_addr, 0);
        if (STAGE_A && me < 20 && me % 4 < 2) {
            const auto g = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), kg_addr, d::TB32);
            for (uint32_t i = 0; i < 4; ++i) {
                noc_async_read(g.get_noc_addr(8 * (me / 4) + 4 + i), d::addr(d::KG + 2 * i), d::TB32);
            }
        }
        noc_async_read_barrier();
    }
    if constexpr (STAGE_B) {
        embed(rows_addr);
    }
    d::push(d::T_EV);  // the constants are in
    if constexpr (STAGE_A) {
        collect(d::TC);
        d::mark(1);
        all_reduce();
        d::mark(2);
        if constexpr (d::TWO) {
            d::wait_ge(d::F_ROPE, n);  // X will lie there
        }
        exchange(d::ACT_H, d::HC);
        send_sums();
        collect(d::HC);
        recv_inv();
        if (me < 20) {
            if (me % 4 < 2) {
                d::wait_ge(d::F_ROPE, n);
                d::push(d::T_EV);
            }
            send_context(n);
        }
        d::mark(3);
    }
    if constexpr (STAGE_B) {
        for (uint32_t l = 0; l < LAYERS; ++l) {
            const uint32_t m = 4 + 8 * l;
            exchange(d::ACT_H, d::HC);
            d::mark(m);
            if (l + 1 < LAYERS) {
                read_b(b_addr, l + 1);
            }
            send_sums();
            collect(d::HC);
            recv_inv();
            exchange(d::ACT_H, d::HC);
            d::mark(m + 1);
            collect(d::HC);
            send_qkv();
            d::mark(m + 2);
            d::wait_ge(d::F_COLO, ++n_colo);
            d::push(d::T_EV);
            d::mark(m + 3);
            all_reduce();
            if (HALVES == 1 && l + 1 == LAYERS) {
                break;
            }
            exchange(d::ACT_H, d::HC);
            d::mark(m + 4);
            send_sums();
            collect(d::HC);
            recv_inv();
            exchange(d::ACT_H, d::HC);
            collect(d::HC);
            exchange(d::ACT_F, d::FC);
            d::mark(m + 5);
            collect(d::FC);
            all_reduce();
            d::mark(m + 6);
            noc_async_read_barrier();
        }
    }
    if constexpr (HEAD) {
        exchange(d::ACT_H, d::HC);
        d::mark(44);
        send_sums();
        collect(d::HC);
        recv_inv();
        if (me < 8) {  // selector projection: column tile `me`, row r to owner r as row 0 of its tile
            d::take(d::T_OUT);
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t x = get_arg_val<uint32_t>(owner_xy + 2 * r), y = get_arg_val<uint32_t>(owner_xy + 2 * r + 1);
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(d::addr(d::MX) + d::cell(r, f, 4), get_noc_addr(x, y, d::addr(0) + d::own(r) + d::OWN_G + me * 2048 + f * 1024), 64);
                }
                if (d::own_last(r)) {
                    d::flag(x, y, d::F_GP + me, n);
                }
            }
            d::push(d::T_EV);
        }
        const uint32_t blocks = me < 24 ? 8 : 4;
        for (uint32_t c = 0; c < blocks; ++c) {
            d::take(d::T_OUT);
            const uint32_t src = d::addr(d::MX) + (c & 1) * d::TB32;
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t x = get_arg_val<uint32_t>(owner_xy + 2 * r), y = get_arg_val<uint32_t>(owner_xy + 2 * r + 1);
                noc_async_write(src + d::cell(r, 0, 4), get_noc_addr(x, y, d::addr(0) + d::own(r) + d::OWN_MX + (c * d::STREAMS + me) * 64), 64);
                if (d::own_last(r)) {
                    d::flag(x, y, d::F_MX + me, before * blocks + c + 1);
                }
            }
            if (c + 2 < blocks) {
                d::push(d::T_EV);  // the buffer is free again
            }
        }
        d::mark(45);
    }
    noc_async_full_barrier();
    d::mark(46);
}
