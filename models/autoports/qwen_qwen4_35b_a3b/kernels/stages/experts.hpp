// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk stage: routed experts (expert-TP slice of this chip) on the reader cores (tt/mk/experts.py is the host side).
//
// y[B, 2048] = sum_{b, k} w[b, k] * act_e(x_b) @ D_e  with  act_e = silu(x @ G_e) * (x @ U_e), e = ids[b, k],
// G_e, U_e: [2048, 128] (this chip's gate / up columns), D_e: [128, 2048] (this chip's down rows).
//
// Readers form RPB groups of 8 (group = reader index in its bank, one reader per bank). The union of the selected
// experts (ascending id, the same on every reader and every chip) is dealt round robin to the groups. Per expert
// a group reads, on reader (group, bank b), from its own bank only (the expert's slice is split over the 8 banks):
//   GU: x[:, 256 b : 256 b + 256] @ [G|U][256 b : 256 b + 256, :]  -> 8 fp32 partial tiles (gate 0-3, up 0-3)  (64
//   tiles) D:  act[:, 0:128] @ D[:, 256 b : 256 b + 256]                    -> 8 fp32 tiles accumulated over the
//   group's experts
//                                                                      (packer L1 accumulation)          (32 tiles)
// Owners (banks 0..3 of the group) reduce act tile j = b: pull the 8 gate-j / up-j partials of the group (HP_READY /
// HP_DONE), sum (exact fp32), silu(gate) * up, * the routing weight of each row (column broadcast), pack bf16; every
// group reader pulls the 4 act tiles (ACT_READY / ACT_DONE) for its D. Software pipeline per step s:
// GU(s); RED(s - L1) (owners); D(s - L2), so the exchanges of an expert overlap the next experts' weight stream.
// At the end, groups 1.. send their 8 accumulated tiles to group 0 of the same bank, which adds them and writes
// y[:, 256 b : 256 b + 256].
// Weight layout per bank (per expert, 96 tiles): GU = 4 chunks of 16 tiles (gate k-rows 0-3, gate 4-7, up 0-3, up 4-7;
// 4 tiles per k-row), D = 2 chunks of 16 (columns 0-3 then 4-7; 4 k-rows x 4). Expert e at table[e] (bank-local
// address, a DRAM table read once).
#pragma once

#include <cstdint>

namespace qmkx {
constexpr uint32_t GU_TILES = 64, D_TILES = 32, CHUNK = 16, NGRP = 8;
}

#if defined(COMPILE_FOR_BRISC)
// ---------------------------------------------------------------------------------------------------------------
// C: CB_W, TB, CAP, MAXTX, CB_WL (address list from NCRISC), L2. runtime args at RT: bank, vc
template <class C>
FORCE_INLINE void xp_stream() {
    const uint32_t bank = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t vc = get_arg_val<uint32_t>(C::RT + 1);
    const uint64_t dram = get_noc_addr_from_bank_id<true>(bank, 0);
    // the expert list depends on the router: push every pending weight chunk first (the compute may need it to produce
    // the router's output)
    qmk::stream_flush();
    cb_wait_front(C::CB_WL, 1);
    volatile tt_l1_ptr uint32_t* wl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(C::CB_WL));
    const uint32_t m = wl[0];
    for (uint32_t s = 0; s < m + C::L2; ++s) {
        if (s < m) {
            const uint32_t a = wl[1 + s];
            for (uint32_t c = 0; c < qmkx::GU_TILES / qmkx::CHUNK; ++c) {
                qmk::stream_chunk<C::CB_W, C::TB, C::CAP, C::MAXTX>(dram, a + c * qmkx::CHUNK * C::TB, qmkx::CHUNK, vc);
            }
        }
        if (s >= C::L2) {
            const uint32_t a = wl[1 + s - C::L2] + qmkx::GU_TILES * C::TB;
            for (uint32_t c = 0; c < qmkx::D_TILES / qmkx::CHUNK; ++c) {
                qmk::stream_chunk<C::CB_W, C::TB, C::CAP, C::MAXTX>(dram, a + c * qmkx::CHUNK * C::TB, qmkx::CHUNK, vc);
            }
        }
    }
    cb_pop_front(C::CB_WL, 1);
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_NCRISC)
// ---------------------------------------------------------------------------------------------------------------
// C: BATCH, TOPK, RPB, L1, L2, DH (hp slots), DA (act-out slots), TR, PTB (fp32 tile bytes), ATB (act tile bytes),
// OUT_TB, CB_TAB, CB_META, CB_WL, CB_HP, CB_IN, CB_WT, CB_AO, CB_ACT, CB_Y, CB_YG, CB_OUT, S_TOPK, TOPK_EPOCH, S_HPR,
// S_HPD, S_ACR, S_ACD, S_YG, OUT_MODE, NDEST, DEST_SEM, X_WAIT, X_SEM, X_EPOCH, CB_X, XCAP, CT (TensorAccessorArgs:
// table, then out (mode 0)).
// runtime args at RT: group, bank, topk landing address, table address, group members' noc (x, y) x 8 (bank order),
// group-0 reader of this bank (x, y), then the out args (as matvec).
namespace qmkx {
FORCE_INLINE uint32_t fp32_offset(uint32_t r, uint32_t c, uint32_t tr) {
    // word offset of element (r, c) in a [tr, 32] fp32 tile (faces of fr = min(tr, 16) rows x 16 columns, row-major)
    const uint32_t fr = tr < 16 ? tr : 16;
    const uint32_t f = (r / fr) * 2 + (c >> 4);
    return f * fr * 16 + (r % fr) * 16 + (c & 15);
}
}  // namespace qmkx

template <class C>
FORCE_INLINE void xp_io() {
    const uint32_t grp = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t bank = get_arg_val<uint32_t>(C::RT + 1);
    const uint32_t topk = get_arg_val<uint32_t>(C::RT + 2);
    const uint32_t tab_addr = get_arg_val<uint32_t>(C::RT + 3);
    constexpr uint32_t MEM = C::RT + 4;  // 8 x (x, y)
    const uint32_t g0x = get_arg_val<uint32_t>(C::RT + 20), g0y = get_arg_val<uint32_t>(C::RT + 21);
    constexpr uint32_t D0 = C::RT + 22;
    const bool owner = bank < 4;
    auto mx = [&](uint32_t i) { return get_arg_val<uint32_t>(MEM + 2 * i); };
    auto my = [&](uint32_t i) { return get_arg_val<uint32_t>(MEM + 2 * i + 1); };

    // 0. the expert address table (independent of the router)
    cb_reserve_back(C::CB_TAB, 1);
    const uint32_t tab = get_write_ptr(C::CB_TAB);
    {
        constexpr auto targs = TensorAccessorArgs<C::CT>();
        const auto t = TensorAccessor(targs, tab_addr, 1024);
        noc_async_read_page(0, t, tab);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tab);
    if constexpr (C::X_WAIT) {  // first stage of the x epoch: hand x to the compute
        qmk::sem_wait_ge(C::X_SEM, C::X_EPOCH);
        cb_reserve_back(C::CB_X, C::XCAP);
        cb_push_back(C::CB_X, C::XCAP);
    }
    // 1. the router's top-k (ids uint32 [B][TOPK] at word 0, weights fp32 [B][TOPK] at word 256)
    qmk::sem_wait_ge(C::S_TOPK, C::TOPK_EPOCH);
    volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(topk);
    volatile tt_l1_ptr uint32_t* wts = ids + 256;
    uint32_t bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < C::BATCH * C::TOPK; ++i) {
        const uint32_t e = ids[i] & 255;
        bits[e >> 5] |= 1u << (e & 31);
    }
    // 2. this group's experts: union positions p with p % RPB == grp (ascending id), and the groups with experts
    cb_reserve_back(C::CB_WL, 1);
    volatile tt_l1_ptr uint32_t* wl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_WL));
    uint32_t n = 0, m = 0;
    for (uint32_t w = 0; w < 8; ++w) {
        uint32_t v = bits[w];
        while (v) {
            const uint32_t b = __builtin_ctz(v);
            v &= v - 1;
            const uint32_t e = (w << 5) | b;
            if (n % C::RPB == grp) {
                wl[1 + m] = table[e];
                wl[1 + 256 + m] = e;  // the ids (routing weights below)
                ++m;
            }
            ++n;
        }
    }
    wl[0] = m;
    const uint32_t groups = n < C::RPB ? n : C::RPB;
    cb_push_back(C::CB_WL, 1);  // -> the weight streamer
    cb_reserve_back(C::CB_META, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_META));
    meta[0] = m;
    meta[1] = groups;
    cb_push_back(C::CB_META, 1);  // -> the compute

    const uint32_t hp_base = get_local_cb_interface(C::CB_HP).fifo_limit - get_local_cb_interface(C::CB_HP).fifo_size;
    const uint32_t ao_base = get_local_cb_interface(C::CB_AO).fifo_limit - get_local_cb_interface(C::CB_AO).fifo_size;
    uint32_t hp_front = 0, hp_popped = 0;  // hp slots pushed by the compute and not yet popped
    uint32_t ao_front = 0, ao_popped = 0;
    for (uint32_t s = 0; s < m + C::L2; ++s) {
        // (a) GU(s) partials ready -> the 4 owners
        if (s < m) {
            cb_wait_front(C::CB_HP, 8 * (hp_front + 1));
            ++hp_front;
            for (uint32_t j = 0; j < 4; ++j) {
                qmk::sem_inc(mx(j), my(j), C::S_HPR);
            }
            // free the oldest hp slot once every owner pulled it
            if (s + 1 >= C::DH) {
                const uint32_t old = s + 1 - C::DH;
                qmk::sem_wait_ge(C::S_HPD, 4 * (old + 1));
                cb_pop_front(C::CB_HP, 8);
                --hp_front;
                ++hp_popped;
            }
        }
        // (b) owners: RED(i), i = s - L1
        if (owner && s >= C::L1 && s - C::L1 < m) {
            const uint32_t i = s - C::L1;
            // routing weight column (fp32 [TR, 32], column 0) of expert i for the compute
            cb_reserve_back(C::CB_WT, 1);
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_WT));
            const uint32_t e = wl[1 + 256 + i];
            for (uint32_t r = 0; r < C::TR; ++r) {
                uint32_t v = 0;
                if (r < C::BATCH) {
                    for (uint32_t k = 0; k < C::TOPK; ++k) {
                        if ((ids[r * C::TOPK + k] & 255) == e) {
                            v = wts[r * C::TOPK + k];
                        }
                    }
                }
                // column 0 of both column faces: the column broadcast reads it whichever DST face layout the
                // unpacker uses for a tiny tile
                wt[qmkx::fp32_offset(r, 0, C::TR)] = v;
                wt[qmkx::fp32_offset(r, 16, C::TR)] = v;
            }
            cb_push_back(C::CB_WT, 1);
            // the group's gate-j / up-j partials of expert i (j = bank)
            qmk::sem_wait_ge(C::S_HPR, 8 * (i + 1));
            cb_reserve_back(C::CB_IN, 16);
            const uint32_t dst = get_write_ptr(C::CB_IN);
            const uint32_t slot = hp_base + (i % C::DH) * 8 * C::PTB;
            for (uint32_t r = 0; r < qmkx::NGRP; ++r) {
                noc_async_read(get_noc_addr(mx(r), my(r), slot + bank * C::PTB), dst + r * C::PTB, C::PTB);
                noc_async_read(get_noc_addr(mx(r), my(r), slot + (4 + bank) * C::PTB), dst + (8 + r) * C::PTB, C::PTB);
            }
            noc_async_read_barrier();
            cb_push_back(C::CB_IN, 16);
            for (uint32_t r = 0; r < qmkx::NGRP; ++r) {
                qmk::sem_inc(mx(r), my(r), C::S_HPD);
            }
            // the act tile from the compute -> ready for the group
            cb_wait_front(C::CB_AO, ao_front + 1);
            ++ao_front;
            for (uint32_t r = 0; r < qmkx::NGRP; ++r) {
                qmk::sem_inc(mx(r), my(r), C::S_ACR);
            }
            if (i + 1 >= C::DA) {  // free the oldest act slot once every group reader pulled it
                const uint32_t old = i + 1 - C::DA;
                qmk::sem_wait_ge(C::S_ACD, 8 * (old + 1));
                cb_pop_front(C::CB_AO, 1);
                --ao_front;
                ++ao_popped;
            }
        }
        // (c) D(i), i = s - L2: pull the 4 act tiles of expert i from the owners
        if (s >= C::L2) {
            const uint32_t i = s - C::L2;
            qmk::sem_wait_ge(C::S_ACR, 4 * (i + 1));
            cb_reserve_back(C::CB_ACT, 4);
            const uint32_t dst = get_write_ptr(C::CB_ACT);
            for (uint32_t j = 0; j < 4; ++j) {
                noc_async_read(get_noc_addr(mx(j), my(j), ao_base + (i % C::DA) * C::ATB), dst + j * C::ATB, C::ATB);
            }
            noc_async_read_barrier();
            cb_push_back(C::CB_ACT, 4);
            for (uint32_t j = 0; j < 4; ++j) {
                qmk::sem_inc(mx(j), my(j), C::S_ACD);
            }
        }
    }
    if (owner) {  // the remaining act slots: every group reader pulled them before our own last D
        if (ao_front > 0) {
            qmk::sem_wait_ge(C::S_ACD, 8 * m);
            cb_pop_front(C::CB_AO, ao_front);
        }
    }
    if (hp_front > 0) {
        qmk::sem_wait_ge(C::S_HPD, 4 * m);
        cb_pop_front(C::CB_HP, 8 * hp_front);
    }
    // group reduction -> output (groups >= `groups` got no expert: nothing to send)
    if (grp >= groups) {
    } else if (grp > 0) {
        cb_wait_front(C::CB_Y, 8);
        const uint32_t yg = get_local_cb_interface(C::CB_YG).fifo_limit - get_local_cb_interface(C::CB_YG).fifo_size;
        noc_async_write(get_read_ptr(C::CB_Y), get_noc_addr(g0x, g0y, yg + (grp - 1) * 8 * C::PTB), 8 * C::PTB);
        noc_async_write_barrier();
        qmk::sem_inc(g0x, g0y, C::S_YG);
        cb_pop_front(C::CB_Y, 8);
    } else {
        if (groups > 1) {
            qmk::sem_wait_ge(C::S_YG, groups - 1);
            cb_reserve_back(C::CB_YG, 8 * (groups - 1));
            cb_push_back(C::CB_YG, 8 * (groups - 1));
        }
        cb_wait_front(C::CB_OUT, 8);
        const uint32_t src = get_read_ptr(C::CB_OUT);
        if constexpr (C::OUT_MODE == 0) {
            constexpr auto targs = TensorAccessorArgs<C::CT>();
            constexpr auto oargs = TensorAccessorArgs<targs.next_compile_time_args_offset()>();
            const auto out = TensorAccessor(oargs, get_arg_val<uint32_t>(D0), C::OUT_TB);
            for (uint32_t c = 0; c < 8; ++c) {
                noc_async_write_page(8 * bank + c, out, src + c * C::OUT_TB);
            }
        } else {
            for (uint32_t d = 0; d < C::NDEST; ++d) {
                const uint32_t x = get_arg_val<uint32_t>(D0 + 5 * d), y = get_arg_val<uint32_t>(D0 + 5 * d + 1);
                const uint32_t a = get_arg_val<uint32_t>(D0 + 5 * d + 2);
                const uint32_t n0 = get_arg_val<uint32_t>(D0 + 5 * d + 3), n1 = get_arg_val<uint32_t>(D0 + 5 * d + 4);
                for (uint32_t c = 0; c < 8; ++c) {
                    const uint32_t col = 8 * bank + c;
                    if (col >= n0 && col < n1) {
                        noc_async_write(src + c * C::OUT_TB, get_noc_addr(x, y, a + (col - n0) * C::OUT_TB), C::OUT_TB);
                    }
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(C::CB_OUT, 8);
    }
    if constexpr (C::OUT_MODE == 1) {  // every reader signals every destination once
        noc_async_write_barrier();
        for (uint32_t d = 0; d < C::NDEST; ++d) {
            qmk::sem_inc(get_arg_val<uint32_t>(D0 + 5 * d), get_arg_val<uint32_t>(D0 + 5 * d + 1), C::DEST_SEM);
        }
    }
    cb_pop_front(C::CB_TAB, 1);
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_TRISC)
// ---------------------------------------------------------------------------------------------------------------
// C: CB_X, XCAP, X_POP, CB_W, CAP, FID, CB_META, CB_HP, CB_IN, CB_WT, CB_AO, CB_ACT, CB_Y, CB_YG, CB_OUT, L1, L2,
// RPB. runtime args at RT: group, bank
namespace qmkx {
template <class C>
FORCE_INLINE uint32_t take(uint32_t tiles) {  // wait for the next weight chunk; returns its first tile's index (0)
    uint32_t slot;
    const uint32_t skip = qmk::ring_take(C::CB_W, C::CAP, tiles, slot);
    cb_wait_front(C::CB_W, skip + tiles);
    if (skip) {  // the read pointer wraps to the ring base (tile indices never wrap)
        cb_pop_front(C::CB_W, skip);
    }
    return 0;
}
template <class C>
FORCE_INLINE void give(uint32_t, uint32_t tiles) {
    cb_pop_front(C::CB_W, tiles);
}

template <class C>
FORCE_INLINE void gu(uint32_t bank) {
    constexpr auto F = static_cast<MathFidelity>(C::FID);
    reconfig_data_format<SrcOrder::Reverse>(C::CB_X, C::CB_W);
    qmk_mv::mm_init<F>(C::CB_X, C::CB_W, 4);
    cb_reserve_back(C::CB_HP, 8);
    pack_reconfig_data_format(C::CB_HP);
    for (uint32_t half = 0; half < 2; ++half) {  // gate, up
        tile_regs_acquire();
        for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t sk = take<C>(CHUNK);
            for (uint32_t r = 0; r < 4; ++r) {
                qmk_mv::mm_block<F>(C::CB_X, C::CB_W, 8 * bank + 4 * c + r, sk + 4 * r, 4);
            }
            give<C>(sk, CHUNK);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) {
            pack_tile<true>(t, C::CB_HP, 4 * half + t);
        }
        tile_regs_release();
    }
    cb_push_back(C::CB_HP, 8);
}

template <class C>
FORCE_INLINE void red() {
    cb_wait_front(C::CB_IN, 16);
    cb_wait_front(C::CB_WT, 1);
    reconfig_data_format_srca(C::CB_IN);
    tile_regs_acquire();
    for (uint32_t h = 0; h < 2; ++h) {  // gate sum -> dst 0, up sum -> dst 1 (exact fp32)
        copy_init(C::CB_IN);
        copy_tile(C::CB_IN, 8 * h, h);
        for (uint32_t r = 1; r < NGRP; ++r) {
            copy_init(C::CB_IN);
            copy_tile(C::CB_IN, 8 * h + r, 2);
            add_binary_tile_init();
            add_binary_tile(h, 2, h);
        }
    }
    silu_tile_init();
    silu_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    copy_init(C::CB_WT);
    copy_tile(C::CB_WT, 0, 2);
    sfpu_mul_bcast_col_init();
    sfpu_mul_bcast_col(0, 2);
    tile_regs_commit();
    cb_reserve_back(C::CB_AO, 1);
    tile_regs_wait();
    pack_reconfig_data_format(C::CB_AO);
    pack_tile(0, C::CB_AO);
    tile_regs_release();
    cb_push_back(C::CB_AO, 1);
    cb_pop_front(C::CB_IN, 16);
    cb_pop_front(C::CB_WT, 1);
}

template <class C>
FORCE_INLINE void down(uint32_t i, bool last) {
    constexpr auto F = static_cast<MathFidelity>(C::FID);
    cb_wait_front(C::CB_ACT, 4);
    reconfig_data_format<SrcOrder::Reverse>(C::CB_ACT, C::CB_W);
    qmk_mv::mm_init<F>(C::CB_ACT, C::CB_W, 4);
    if (i == 0) {  // the 8 accumulators stay reserved over the group's experts (pushed once, after the last)
        cb_reserve_back(C::CB_Y, 8);
    }
    pack_reconfig_data_format(C::CB_Y);
    PACK((llk_pack_reconfig_l1_acc(i > 0 ? 1 : 0)));
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t sk = take<C>(CHUNK);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            qmk_mv::mm_block<F>(C::CB_ACT, C::CB_W, k, sk + 4 * k, 4);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) {
            pack_tile<true>(t, C::CB_Y, 4 * half + t);
        }
        tile_regs_release();
        give<C>(sk, CHUNK);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_pop_front(C::CB_ACT, 4);
    if (last) {
        cb_push_back(C::CB_Y, 8);
    }
}
}  // namespace qmkx

template <class C>
FORCE_INLINE void xp_compute() {
    const uint32_t grp = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t bank = get_arg_val<uint32_t>(C::RT + 1);
    const bool owner = bank < 4;
    cb_wait_front(C::CB_X, C::XCAP);
    cb_wait_front(C::CB_META, 1);
    const uint32_t m = read_tile_value(C::CB_META, 0, 0);
    const uint32_t groups = read_tile_value(C::CB_META, 0, 1);
    cb_pop_front(C::CB_META, 1);
    for (uint32_t s = 0; s < m + C::L2; ++s) {
        if (s < m) {
            qmkx::gu<C>(bank);
        }
        if (owner && s >= C::L1 && s - C::L1 < m) {
            qmkx::red<C>();
        }
        if (s >= C::L2) {
            qmkx::down<C>(s - C::L2, s - C::L2 == m - 1);
        }
    }
    if (C::X_POP) {
        cb_pop_front(C::CB_X, C::XCAP);
    }
    if (grp == 0 && m > 0) {  // + the other groups' partials -> the output tiles
        const uint32_t ng = groups - 1;
        cb_wait_front(C::CB_Y, 8);
        if (ng > 0) {
            cb_wait_front(C::CB_YG, 8 * ng);
        }
        reconfig_data_format_srca(C::CB_Y);
        pack_reconfig_data_format(C::CB_OUT);
        cb_reserve_back(C::CB_OUT, 8);
        for (uint32_t c = 0; c < 8; ++c) {
            tile_regs_acquire();
            copy_init(C::CB_Y);
            copy_tile(C::CB_Y, c, 0);
            for (uint32_t g = 0; g < ng; ++g) {
                copy_init(C::CB_YG);
                copy_tile(C::CB_YG, 8 * g + c, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, C::CB_OUT);
            tile_regs_release();
        }
        cb_push_back(C::CB_OUT, 8);
        cb_pop_front(C::CB_Y, 8);
        if (ng > 0) {
            cb_pop_front(C::CB_YG, 8 * ng);
        }
    }
    qmk::mark(C::MARK);
}
#endif
