// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk stage: routed experts (expert-TP slice of this chip) on the reader cores (tt/mk/experts.py is the host side).
//
// y[B, 2048] = sum_{b, k} w[b, k] * act_e(x_b) @ D_e  with  act_e = silu(x @ G_e) * (x @ U_e), e = ids[b, k],
// G_e, U_e: [2048, 128] (this chip's gate / up columns, 4 column tiles each), D_e: [128, 2048] (this chip's down rows).
//
// Readers form RPB groups of 8 (group = reader index in its bank, one reader per bank). The union of the selected
// experts (ascending id, the same on every reader and every chip) is dealt round robin to the groups. Per expert every
// reader of the group reads 96 tiles from its own bank: 64 GU tiles, 32 D tiles.
//   GU, KS = 8 ("k8"): bank b holds K tiles 8b..8b+7 of all 4 gate and 4 up columns -> 8 fp32 partials; the owner of
//          column j (bank j < 4) sums the 8 banks' gate-j / up-j partials.
//   GU, KS = 2 ("pair"): bank b holds column pair j = b % 4 (gate j, up j) over K half h = b / 4 (32 K tiles) -> 2
//          fp32 partials; the owner (bank j) sums its own and bank j + 4's.
//   Owner: silu(gate) * up * routing weight (per row, column broadcast) -> the act tile j (bf16, [TR, 32]).
//   D: bank b holds output columns 8b..8b+7 (4 K rows x 8 = 32 tiles), needs the 4 act tiles; accumulated over the
//      group's experts in L1 (packer accumulation).
// Exchanges are per BLOCK of M experts (one semaphore round per block for the partials and one for the act tiles).
// Software pipeline per block s: GU(s); RED(s - L1) (owners); D(s - L2). At the end, groups 1.. send their 8
// accumulated partials reduce-scatter over the bank's groups (tile c summed by group c % groups), the sums are gathered
// on group 0, which writes y[:, 256 b : 256 b + 256].
// fp32 tiles unpacked to DST (partials, accumulators) are [PTR >= 16, 32]; the activations are [TR, 32] (tiny ok).
#pragma once

#include <cstdint>

namespace qmkx {
constexpr uint32_t GU_TILES = 64, D_TILES = 32, CHUNK = 16, NGRP = 8;
}

#if defined(COMPILE_FOR_BRISC)
// ---------------------------------------------------------------------------------------------------------------
// C: CB_W, TB, CAP, MAXTX, CB_WL (address list from NCRISC), L2, M. runtime args at RT: bank, vc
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
    const uint32_t nb = (m + C::M - 1) / C::M;
    for (uint32_t s = 0; s < nb + C::L2; ++s) {
        if (s < nb) {
            const uint32_t e1 = (s + 1) * C::M < m ? (s + 1) * C::M : m;
            for (uint32_t e = s * C::M; e < e1; ++e) {
                const uint32_t a = wl[1 + e];
                for (uint32_t c = 0; c < qmkx::GU_TILES / qmkx::CHUNK; ++c) {
                    qmk::stream_chunk<C::CB_W, C::TB, C::CAP, C::MAXTX>(
                        dram, a + c * qmkx::CHUNK * C::TB, qmkx::CHUNK, vc);
                }
            }
        }
        if (s >= C::L2) {
            const uint32_t i = s - C::L2;
            const uint32_t e1 = (i + 1) * C::M < m ? (i + 1) * C::M : m;
            for (uint32_t e = i * C::M; e < e1; ++e) {
                const uint32_t a = wl[1 + e] + qmkx::GU_TILES * C::TB;
                for (uint32_t c = 0; c < qmkx::D_TILES / qmkx::CHUNK; ++c) {
                    qmk::stream_chunk<C::CB_W, C::TB, C::CAP, C::MAXTX>(
                        dram, a + c * qmkx::CHUNK * C::TB, qmkx::CHUNK, vc);
                }
            }
        }
    }
    cb_pop_front(C::CB_WL, 1);
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_NCRISC)
// ---------------------------------------------------------------------------------------------------------------
// C: BATCH, TOPK, RPB, L1, L2, M, KS, NP (partials per expert per reader), NS (partial sources per owner), DH (hp
// block slots), DA (act block slots), PTR, PTB (fp32 [PTR, 32] tile bytes), ATB
// (act tile bytes), OUT_TB, CB_TAB, CB_META, CB_WL, CB_HP, CB_IN, CB_WT, CB_AO, CB_ACT, CB_Y, CB_YG, CB_OUT, S_TOPK,
// TOPK_EPOCH, S_HPR, S_HPD, S_ACR, S_ACD, S_YG, S_YO, OUT_MODE, NDEST, DEST_SEM, X_WAIT, X_SEM, X_EPOCH, CB_X, XCAP, CT
// (TensorAccessorArgs: table, then out (mode 0)). runtime args at RT: group, bank, topk landing address, table address,
// group members' noc (x, y) x 8 (bank order), this bank's reader of group 0..3 (x, y) x 4, then the out args.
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
    auto gx = [&](uint32_t g) { return get_arg_val<uint32_t>(C::RT + 20 + 2 * g); };  // this bank's reader of group g
    auto gy = [&](uint32_t g) { return get_arg_val<uint32_t>(C::RT + 21 + 2 * g); };
    constexpr uint32_t D0 = C::RT + 28;
    const bool owner = (C::KS == 2 && C::M % 2 == 0) || bank < 4;
    auto mx = [&](uint32_t i) { return get_arg_val<uint32_t>(MEM + 2 * i); };
    auto my = [&](uint32_t i) { return get_arg_val<uint32_t>(MEM + 2 * i + 1); };
    // partial sources of an owner (bank j): k8: the 8 members, tiles j / 4 + j; pair: banks j and j + 4, tiles 0 / 1
    auto src_bank = [&](uint32_t r) { return C::KS == 8 ? r : (bank & 3) + 4 * r; };
    constexpr uint32_t NPH = C::NP / 2;
    const uint32_t gi = C::KS == 8 ? (bank & 3) : 0;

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
    bool w_ready = !C::TOPK_W;  // TOPK_W: the weights land after the ids, at epoch TOPK_EPOCH + 1
    uint32_t bits[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < C::BATCH * C::TOPK; ++i) {
        const uint32_t e = ids[i] & 255;
        bits[e >> 5] |= 1u << (e & 31);
    }
    // IDDEAL 2 (row-rank dealing): row r's k-th smallest expert id goes to group k % RPB. A row's experts are summed
    // in groups and an order fixed by its own ids (batch invariant, as IDDEAL 1), and one row's 8 experts are evenly
    // dealt (= union-position dealing at one row: bitwise the B 1 default). An expert two rows rank differently is
    // streamed by both groups. rk[i]: rank of ids[i] in its row; gm[e]: the groups that need expert e (bit g).
    uint8_t rk[C::IDDEAL == 2 ? C::BATCH * C::TOPK : 1];
    uint8_t gm[C::IDDEAL == 2 ? 256 : 1];
    if constexpr (C::IDDEAL == 2) {
        for (uint32_t w = 0; w < 8; ++w) {
            uint32_t v = bits[w];
            while (v) {
                gm[(w << 5) | __builtin_ctz(v)] = 0;
                v &= v - 1;
            }
        }
        for (uint32_t r = 0; r < C::BATCH; ++r) {
            for (uint32_t k = 0; k < C::TOPK; ++k) {
                const uint32_t e = ids[r * C::TOPK + k] & 255;
                uint32_t q = 0;
                for (uint32_t j = 0; j < C::TOPK; ++j) {
                    q += (ids[r * C::TOPK + j] & 255) < e;
                }
                rk[r * C::TOPK + k] = q;
                gm[e] |= 1u << (q % C::RPB);
            }
        }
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
            // IDDEAL: expert e goes to group e % RPB (a fixed group per expert: a row's experts are summed in the same
            // groups and order whatever the other rows selected -> batch invariant); else union position n % RPB
            bool mine;
            if constexpr (C::IDDEAL == 2) {
                mine = (gm[e] >> grp) & 1;
            } else {
                mine = (C::IDDEAL ? e % C::RPB : n % C::RPB) == grp;
            }
            if (mine) {
                wl[1 + m] = table[e];
                wl[1 + 256 + m] = e;  // the ids (routing weights below)
                ++m;
            }
            ++n;
        }
    }
    wl[0] = m;
    // IDDEAL: every group takes part in the reduction (a fixed summation order; a group without experts sends zeros)
    const uint32_t groups = C::IDDEAL ? C::RPB : (n < C::RPB ? n : C::RPB);
    cb_push_back(C::CB_WL, 1);  // -> the weight streamer
    cb_reserve_back(C::CB_META, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_META));
    meta[0] = m;
    meta[1] = groups;
    cb_push_back(C::CB_META, 1);  // -> the compute

    const uint32_t hp_base = get_local_cb_interface(C::CB_HP).fifo_limit - get_local_cb_interface(C::CB_HP).fifo_size;
    const uint32_t ao_base = get_local_cb_interface(C::CB_AO).fifo_limit - get_local_cb_interface(C::CB_AO).fifo_size;
    const uint32_t nb = (m + C::M - 1) / C::M;
    auto bsize = [&](uint32_t s) { return (s + 1) * C::M < m ? C::M : m - s * C::M; };
    uint32_t hp_front = 0, ao_front = 0;  // tiles pushed by the compute and not yet popped
    qmk::mark(29);                        // the mover enters the block loop
    qmk::mark(29);                        // the mover enters the block loop
    // owners: SH (pair split, M even): expert el of a block is owned by bank (el & 1) * 4 + j (8 owners), else by
    // bank j (4 owners). OJ(mb): owners per column pair j in a block of mb experts.
    constexpr uint32_t SH = (C::KS == 2 && C::M % 2 == 0) ? 1 : 0;
    const uint32_t h = SH ? bank >> 2 : 0;
    auto owns = [&](uint32_t el) { return (el & SH) == h; };
    auto oj = [&](uint32_t mb) { return SH ? (mb < 2 ? mb : 2) : 1; };
    auto obank = [&](uint32_t j, uint32_t el) { return j + 4 * (el & SH); };
    constexpr uint32_t OPB = SH ? C::M / 2 : C::M;  // act tiles an owner pushes per full block
    uint32_t hpd_need = 0, hpr_need = 0, acr_need = 0, acd_need = 0, own_blocks = 0;
    for (uint32_t s = 0; s < nb + C::L2; ++s) {
        // (a) GU(s) partials ready -> the owners
        if (s < nb) {
            hp_front += bsize(s) * C::NP;
            cb_wait_front(C::CB_HP, hp_front);
            qmk::mark(28);  // the block's GU partials packed (seen by the mover)
            if constexpr (C::KS == 8) {
                for (uint32_t j = 0; j < 4; ++j) {
                    qmk::sem_inc(mx(j), my(j), C::S_HPR);
                }
            } else {
                for (uint32_t o = 0; o < oj(bsize(s)); ++o) {
                    qmk::sem_inc(mx((bank & 3) + 4 * o), my((bank & 3) + 4 * o), C::S_HPR);
                }
            }
            // free the oldest block once its owners pulled it (blocks before the last are full)
            if (s + 1 >= C::DH) {
                hpd_need += C::KS == 8 ? 4 : oj(C::M);
                qmk::sem_wait_ge(C::S_HPD, hpd_need);
                cb_pop_front(C::CB_HP, C::M * C::NP);
                hp_front -= C::M * C::NP;
            }
        }
        // mover: (c) before (b), as in the compute (D before RED): the owner's (b) waits for the compute's act tiles of
        // RED(s - L1), which the compute produces after D(s - L2), which needs (c)'s act tiles
        // (c) D(i), i = s - L2: pull the block's act tiles from the owners (expert el, tile j -> el * 4 + j)
        if (s >= C::L2) {
            const uint32_t i = s - C::L2;
            const uint32_t mb = bsize(i);
            acr_need += 4 * oj(mb);
            qmk::sem_wait_ge(C::S_ACR, acr_need);
            qmk::mark(25);  // the block's act tiles ready
            cb_reserve_back(C::CB_ACT, 4 * mb);
            const uint32_t dst = get_write_ptr(C::CB_ACT);
            const uint32_t src = ao_base + (i % C::DA) * OPB * C::ATB;
            for (uint32_t j = 0; j < 4; ++j) {
                for (uint32_t el = 0; el < mb; ++el) {
                    const uint32_t ob = obank(j, el);
                    noc_async_read(
                        get_noc_addr(mx(ob), my(ob), src + (el >> SH) * C::ATB), dst + (el * 4 + j) * C::ATB, C::ATB);
                }
            }
            noc_async_read_barrier();
            cb_push_back(C::CB_ACT, 4 * mb);
            for (uint32_t j = 0; j < 4; ++j) {
                for (uint32_t o = 0; o < oj(mb); ++o) {
                    qmk::sem_inc(mx(j + 4 * o), my(j + 4 * o), C::S_ACD);
                }
            }
        }
        // (b) owners: RED(i), i = s - L1, of the block's experts this bank owns
        if (owner && s >= C::L1 && s - C::L1 < nb && owns(0) | (bsize(s - C::L1) > 1)) {
            const uint32_t i = s - C::L1;
            const uint32_t mb = bsize(i);
            hpr_need += C::NS;
            qmk::sem_wait_ge(C::S_HPR, hpr_need);
            qmk::mark(24);  // owner: the block's partials ready
            const uint32_t blk = hp_base + (i % C::DH) * C::M * C::NP * C::PTB;
            uint32_t nown = 0;
            for (uint32_t el = 0; el < mb; ++el) {
                if (!owns(el)) {
                    continue;
                }
                ++nown;
                // the gate-j / up-j partials of the expert: gate at [0, NS), up at [NS, 2 NS)
                cb_reserve_back(C::CB_IN, 2 * C::NS);
                const uint32_t dst = get_write_ptr(C::CB_IN);
                const uint32_t slot = blk + el * C::NP * C::PTB;
                for (uint32_t r = 0; r < C::NS; ++r) {
                    const uint32_t sb = src_bank(r);
                    noc_async_read(get_noc_addr(mx(sb), my(sb), slot + gi * C::PTB), dst + r * C::PTB, C::PTB);
                    noc_async_read(
                        get_noc_addr(mx(sb), my(sb), slot + (gi + NPH) * C::PTB), dst + (C::NS + r) * C::PTB, C::PTB);
                }
                // routing weight column (fp32 [PTR, 32], column 0 of both column faces) of the expert
                if (!w_ready) {  // TOPK_W: wait for the weights' own epoch (the ids came with TOPK_EPOCH)
                    qmk::sem_wait_ge(C::S_TOPK, C::TOPK_EPOCH + 1);
                    invalidate_l1_cache();
                    w_ready = true;
                }
                cb_reserve_back(C::CB_WT, 1);
                volatile tt_l1_ptr uint32_t* wt =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_WT));
                const uint32_t e = wl[1 + 256 + i * C::M + el];
                for (uint32_t r = 0; r < C::PTR; ++r) {
                    uint32_t v = 0;
                    if (r < C::BATCH) {
                        for (uint32_t k = 0; k < C::TOPK; ++k) {
                            // IDDEAL 2: only the rows whose rank of e falls on this group (else exact zeros)
                            if ((ids[r * C::TOPK + k] & 255) == e &&
                                (C::IDDEAL != 2 || rk[r * C::TOPK + k] % C::RPB == grp)) {
                                v = wts[r * C::TOPK + k];
                            }
                        }
                    }
                    wt[qmkx::fp32_offset(r, 0, C::PTR)] = v;
                    wt[qmkx::fp32_offset(r, 16, C::PTR)] = v;
                }
                cb_push_back(C::CB_WT, 1);
                noc_async_read_barrier();
                cb_push_back(C::CB_IN, 2 * C::NS);
            }
            for (uint32_t r = 0; r < C::NS; ++r) {
                qmk::sem_inc(mx(src_bank(r)), my(src_bank(r)), C::S_HPD);
            }
            // the block's act tiles from the compute -> ready for the group
            ao_front += nown;
            cb_wait_front(C::CB_AO, ao_front);
            for (uint32_t r = 0; r < qmkx::NGRP; ++r) {
                qmk::sem_inc(mx(r), my(r), C::S_ACR);
            }
            ++own_blocks;
            if (own_blocks >= C::DA) {  // free the oldest act block once every group reader pulled it (full)
                qmk::sem_wait_ge(C::S_ACD, qmkx::NGRP * (own_blocks + 1 - C::DA));
                cb_pop_front(C::CB_AO, OPB);
                ao_front -= OPB;
            }
        }
    }
    if (owner && ao_front > 0) {  // the remaining act blocks: every group reader pulled them before its own last D
        qmk::sem_wait_ge(C::S_ACD, qmkx::NGRP * own_blocks);
        cb_pop_front(C::CB_AO, ao_front);
    }
    if (hp_front > 0) {
        uint32_t need = 0;
        for (uint32_t b2 = 0; b2 < nb; ++b2) {
            need += C::KS == 8 ? 4 : oj(bsize(b2));
        }
        qmk::sem_wait_ge(C::S_HPD, need);
        cb_pop_front(C::CB_HP, hp_front);
    }
    if (m == 0 && grp < groups) {  // (IDDEAL) a group without experts: zero partials (its D accumulators)
        cb_reserve_back(C::CB_Y, 8);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::CB_Y));
        for (uint32_t i = 0; i < 8 * C::PTB / 4; ++i) {
            z[i] = 0;
        }
        __asm__ volatile("fence" ::: "memory");  // the stores land before the NoC reads them (sent to other groups)
        cb_push_back(C::CB_Y, 8);
    }
    // group reduction (reduce-scatter): output tile c belongs to group c % groups; every group sends its partials of
    // the other groups' tiles (YG slot k * 8 + c, k = the sender's rank among the others), sums its own tiles and
    // groups > 0 write them (packed) into group 0's CB_OUT, which writes the output. groups >= `groups`: no expert.
    if (grp < groups) {
        if (groups > 1) {
            cb_wait_front(C::CB_Y, 8);
            const uint32_t yg =
                get_local_cb_interface(C::CB_YG).fifo_limit - get_local_cb_interface(C::CB_YG).fifo_size;
            const uint32_t ysrc = get_read_ptr(C::CB_Y);
            for (uint32_t c = 0; c < 8; ++c) {
                const uint32_t d = c % groups;
                if (d != grp) {
                    const uint32_t k = grp < d ? grp : grp - 1;
                    noc_async_write(ysrc + c * C::PTB, get_noc_addr(gx(d), gy(d), yg + (k * 8 + c) * C::PTB), C::PTB);
                }
            }
            noc_async_write_barrier();
            for (uint32_t d = 0; d < groups; ++d) {
                if (d != grp) {
                    qmk::sem_inc(gx(d), gy(d), C::S_YG);
                }
            }
            qmk::sem_wait_ge(C::S_YG, groups - 1);
            cb_reserve_back(C::CB_YG, 8 * (groups - 1));
            cb_push_back(C::CB_YG, 8 * (groups - 1));
        }
        qmk::mark(26);  // the other groups' partials arrived
    }
    // every group writes its own summed tiles (c % groups == grp) straight to the output (no hop through group 0)
    if (grp < groups) {
        cb_wait_front(C::CB_OUT, 8);
        qmk::mark(27);  // output tiles packed
        const uint32_t src = get_read_ptr(C::CB_OUT);
        if constexpr (C::OUT_MODE == 0) {
            constexpr auto targs = TensorAccessorArgs<C::CT>();
            constexpr auto oargs = TensorAccessorArgs<targs.next_compile_time_args_offset()>();
            const auto out = TensorAccessor(oargs, get_arg_val<uint32_t>(D0), C::OUT_TB);
            for (uint32_t c = grp; c < 8; c += groups) {
                noc_async_write_page(8 * bank + c, out, src + c * C::OUT_TB);
            }
        } else {
            for (uint32_t d = 0; d < C::NDEST; ++d) {
                const uint32_t x = get_arg_val<uint32_t>(D0 + 5 * d), y = get_arg_val<uint32_t>(D0 + 5 * d + 1);
                const uint32_t a = get_arg_val<uint32_t>(D0 + 5 * d + 2);
                const uint32_t n0 = get_arg_val<uint32_t>(D0 + 5 * d + 3), n1 = get_arg_val<uint32_t>(D0 + 5 * d + 4);
                for (uint32_t c = grp; c < 8; c += groups) {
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
// C: CB_X, XCAP, X_POP, CB_W, CAP, FID, CB_META, CB_HP, CB_IN, CB_WT, CB_AO, CB_ACT, CB_Y, CB_YG, CB_OUT, L1, L2, M,
// KS, NP, NS, RPB. runtime args at RT: group, bank
namespace qmkx {
template <class C>
FORCE_INLINE void take(uint32_t tiles) {  // wait for the next weight chunk (its first tile = index 0)
    uint32_t slot;
    const uint32_t skip = qmk::ring_take(C::CB_W, C::CAP, tiles, slot);
    cb_wait_front(C::CB_W, skip + tiles);
    if (skip) {  // the read pointer wraps to the ring base (tile indices never wrap)
        cb_pop_front(C::CB_W, skip);
    }
}

// GU partials of one expert: NP fp32 tiles (gate [0, NP/2), up [NP/2, NP))
template <class C>
FORCE_INLINE void gu(uint32_t bank) {
    constexpr auto F = static_cast<MathFidelity>(C::FID);
    constexpr uint32_t NPH = C::NP / 2;   // column tiles per half (k8: 4, pair: 1)
    constexpr uint32_t KR = CHUNK / NPH;  // K rows per chunk
    const uint32_t kb = C::KS == 8 ? 8 * bank : 32 * (bank >> 2);
    cb_reserve_back(C::CB_HP, C::NP);
    for (uint32_t half = 0; half < 2; ++half) {  // gate, up
        tile_regs_acquire();
        for (uint32_t c = 0; c < 2; ++c) {
            take<C>(CHUNK);
            for (uint32_t r = 0; r < KR; ++r) {
                qmk_mv::mm_block<F>(C::CB_X, C::CB_W, kb + KR * c + r, NPH * r, NPH);
            }
            cb_pop_front(C::CB_W, CHUNK);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < NPH; ++t) {
            pack_tile<true>(t, C::CB_HP, NPH * half + t);
        }
        tile_regs_release();
    }
    cb_push_back(C::CB_HP, C::NP);
}

FORCE_INLINE void mmark(uint32_t i) {  // probe: MATH-thread wall clock (word 64 + i)
#if defined(QMK_PROBE_ADDR)
    MATH(({
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(QMK_PROBE_ADDR)[64 + (i & 31)] =
            static_cast<uint32_t>(get_timestamp());
    }));
#endif
}

template <VectorMode VM>
FORCE_INLINE void silu_vm(uint32_t idst) {  // silu_tile with a vector mode (rows 0-15 only: half the SFPU passes)
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 8), idst, VM));
}

template <class C>
FORCE_INLINE void red() {
    // SFPU work on the top 16 rows only when the fp32 tiles are [16, 32] (TR <= 16: rows >= 16 are junk)
    constexpr VectorMode VM = C::PTR == 16 ? VectorMode::R : VectorMode::RC;
    cb_wait_front(C::CB_IN, 2 * C::NS);
    cb_wait_front(C::CB_WT, 1);
    reconfig_full_operand_srca(C::CB_IN);
    tile_regs_acquire();
    if constexpr (C::NS == 2) {  // gate 0 / 1 -> dst 0 / 1, up 0 / 1 -> dst 2 / 3: one init per op
        copy_init(C::CB_IN);
        for (uint32_t t = 0; t < 4; ++t) {
            copy_tile(C::CB_IN, t, t);
        }
        mmark(28);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0, VM);
        add_binary_tile(2, 3, 2, VM);
        silu_tile_init();
        silu_vm<VM>(0);
        mmark(29);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0, VM);
        copy_init(C::CB_WT);
        copy_tile(C::CB_WT, 0, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1, VM);
        mmark(30);
    } else {
        for (uint32_t h = 0; h < 2; ++h) {  // gate sum -> dst 0, up sum -> dst 1 (exact fp32)
            copy_init(C::CB_IN);
            copy_tile(C::CB_IN, C::NS * h, h);
            for (uint32_t r = 1; r < C::NS; ++r) {
                copy_init(C::CB_IN);
                copy_tile(C::CB_IN, C::NS * h + r, 2);
                add_binary_tile_init();
                add_binary_tile(h, 2, h, VM);
            }
        }
        silu_tile_init();
        silu_vm<VM>(0);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0, VM);
        copy_init(C::CB_WT);
        copy_tile(C::CB_WT, 0, 2);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 2, VM);
    }
    tile_regs_commit();
    cb_reserve_back(C::CB_AO, 1);
    tile_regs_wait();
    pack_reconfig_data_format<true>(C::CB_AO);
    pack_tile(0, C::CB_AO);
    tile_regs_release();
    cb_push_back(C::CB_AO, 1);
    cb_pop_front(C::CB_IN, 2 * C::NS);
    cb_pop_front(C::CB_WT, 1);
}

// D of one expert (act tiles a0..a0+3 of CB_ACT), accumulated onto CB_Y (reserved once, pushed after the last)
template <class C>
FORCE_INLINE void down(uint32_t a0, bool first, bool last) {
    constexpr auto F = static_cast<MathFidelity>(C::FID);
    if (first) {
        cb_reserve_back(C::CB_Y, 8);
    }
    PACK((llk_pack_reconfig_l1_acc(first ? 0 : 1)));
    for (uint32_t half = 0; half < 2; ++half) {
        take<C>(CHUNK);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            qmk_mv::mm_block<F>(C::CB_ACT, C::CB_W, a0 + k, 4 * k, 4);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) {
            pack_tile<true>(t, C::CB_Y, 4 * half + t);
        }
        tile_regs_release();
        cb_pop_front(C::CB_W, CHUNK);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    if (last) {
        cb_push_back(C::CB_Y, 8);
    }
}
}  // namespace qmkx

template <class C>
FORCE_INLINE void xp_compute() {
    constexpr auto F = static_cast<MathFidelity>(C::FID);
    const uint32_t grp = get_arg_val<uint32_t>(C::RT + 0);
    const uint32_t bank = get_arg_val<uint32_t>(C::RT + 1);
    constexpr uint32_t SH = (C::KS == 2 && C::M % 2 == 0) ? 1 : 0;  // as xp_io: 8 owners by expert parity
    const bool owner = SH || bank < 4;
    const uint32_t h = SH ? bank >> 2 : 0;
    cb_wait_front(C::CB_X, C::XCAP);
    cb_wait_front(C::CB_META, 1);
    const uint32_t m = read_tile_value(C::CB_META, 0, 0);
    const uint32_t groups = read_tile_value(C::CB_META, 0, 1);
    cb_pop_front(C::CB_META, 1);
    const uint32_t nb = (m + C::M - 1) / C::M;
    auto bsize = [&](uint32_t s) { return (s + 1) * C::M < m ? C::M : m - s * C::M; };
    for (uint32_t s = 0; s < nb + C::L2; ++s) {
        if (s < nb) {
            reconfig_full_operand<SrcOrder::Reverse>(C::CB_X, C::CB_W);
            qmk_mv::mm_init<F>(C::CB_X, C::CB_W, C::NP / 2);
            pack_reconfig_data_format<true>(C::CB_HP);
            for (uint32_t el = 0; el < bsize(s); ++el) {
                qmkx::gu<C>(bank);
            }
            qmk::mark(20);  // phase marks (probe): last GU block done
        }
        if (s >= C::L2) {
            const uint32_t i = s - C::L2;
            const uint32_t mb = bsize(i);
            cb_wait_front(C::CB_ACT, 4 * mb);
            reconfig_full_operand<SrcOrder::Reverse>(C::CB_ACT, C::CB_W);
            qmk_mv::mm_init<F>(C::CB_ACT, C::CB_W, 4);
            pack_reconfig_data_format<true>(C::CB_Y);
            for (uint32_t el = 0; el < mb; ++el) {
                const uint32_t e = i * C::M + el;
                qmkx::down<C>(4 * el, e == 0, e == m - 1);
            }
            cb_pop_front(C::CB_ACT, 4 * mb);
            qmk::mark(22);  // last D block done
        }
        // D before RED within a step: D(s - L2) needs only the earlier block's activations, while RED(s - L1) waits
        // for the partner's partial of the block just computed: D hides that wait
        if (owner && s >= C::L1 && s - C::L1 < nb) {
            for (uint32_t el = 0; el < bsize(s - C::L1); ++el) {
                if ((el & SH) == h) {
                    qmkx::red<C>();
                }
            }
            qmk::mark(21);  // last RED block done
        }
    }
    if (C::X_POP) {
        cb_pop_front(C::CB_X, C::XCAP);
    }
    if (grp < groups) {  // this group's output tiles (c % groups == grp): Y + the other groups' partials (YG k * 8 + c)
        const uint32_t ng = groups - 1;
        cb_wait_front(C::CB_Y, 8);
        if (ng > 0) {
            cb_wait_front(C::CB_YG, 8 * ng);
        }
        reconfig_full_operand_srca(C::CB_Y);
        pack_reconfig_data_format<true>(C::CB_OUT);
        cb_reserve_back(C::CB_OUT, 8);
        constexpr VectorMode VM = C::PTR == 16 ? VectorMode::R : VectorMode::RC;
        for (uint32_t c = grp; c < 8; c += groups) {  // ng <= 3: Y in dst 0, the partials in dst 1..ng
            tile_regs_acquire();
            copy_init(C::CB_Y);
            copy_tile(C::CB_Y, c, 0);
            if (ng > 0) {
                copy_init(C::CB_YG);
                for (uint32_t k = 0; k < ng; ++k) {
                    copy_tile(C::CB_YG, 8 * k + c, 1 + k);
                }
                add_binary_tile_init();
                for (uint32_t k = 0; k < ng; ++k) {
                    add_binary_tile(0, 1 + k, 0, VM);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, C::CB_OUT, c);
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
