// SPDX-License-Identifier: Apache-2.0
// Standalone test program for the MoE stage (see moe.hpp, docs/MOE_STAGE.md). Runs on all 110 cores.
// Roles (compile-time flags): is_router (36), is_hub (1), is_exp (8 banks x R), is_hc (64: output tile j).
// xm (microtest only): column leaders read xm from DRAM and multicast it down their column (expert columns: all 64
// tiles; router column q: tiles of K quarter q).
#include "moe.hpp"

using namespace q4;

struct Role {
    static constexpr bool router = NCT("is_router") == 1;
    static constexpr bool hub = NCT("is_hub") == 1;
    static constexpr bool exp = NCT("is_exp") == 1;
    static constexpr bool hc = NCT("is_hc") == 1;
};

struct C {
    static constexpr uint32_t cb_xm = NCT("cb_xm"), cb_cst = NCT("cb_cst"), cb_W = NCT("cb_W"), cb_rt = NCT("cb_rt"),
                              cb_pin = NCT("cb_pin"), cb_out = NCT("cb_out"), cb_ts = NCT("cb_ts"),
                              cb_rq = NCT("cb_rq"), cb_wr = NCT("cb_wr"), cb_rpo = NCT("cb_rpo"), cb_lg = NCT("cb_lg"),
                              cb_sel = NCT("cb_sel"), cb_ws = NCT("cb_ws"), cb_p = NCT("cb_p"), cb_s = NCT("cb_s"),
                              cb_fid = NCT("cb_fid"), cb_tok = NCT("cb_tok"), cb_tok2 = NCT("cb_tok2"),
                              cb_ido = NCT("cb_ido"), cb_tk = NCT("cb_tk"), cb_tks = NCT("cb_tks"),
                              cb_gu = NCT("cb_gu"), cb_dn = NCT("cb_dn"), cb_h = NCT("cb_h"), cb_hx = NCT("cb_hx"),
                              cb_acc = NCT("cb_acc"), cb_po = NCT("cb_po");
};
constexpr uint32_t SEM_XM = NCT("sem_xm"), SEM_RP = NCT("sem_rp"), SEM_RL = NCT("sem_rl"), SEM_RW = NCT("sem_rw"),
                   SEM_PO = NCT("sem_po"), SEM_CNT0 = NCT("sem_cnt0"), SEM_CRD0 = NCT("sem_crd0"),
                   SEM_RQ = NCT("sem_rq"), SEM_TK = NCT("sem_tk");
constexpr uint32_t KB = NCT("gu_kb");           // k-steps per gate/up block (block = 2*KB tiles)
constexpr uint32_t GU_NBLK = NCT("gu_nblk");    // gate/up ring blocks
constexpr uint32_t GU_DEPTH = NCT("gu_depth");  // gate/up blocks in flight

void kernel_main() {
#if defined(DM)
    // common args
    uint32_t ci = 0;
    const uint32_t a_xm = get_common_arg_val<uint32_t>(ci++), a_wr = get_common_arg_val<uint32_t>(ci++),
                   a_sgu = get_common_arg_val<uint32_t>(ci++), a_sd = get_common_arg_val<uint32_t>(ci++),
                   a_egu = get_common_arg_val<uint32_t>(ci++), a_ed = get_common_arg_val<uint32_t>(ci++),
                   a_cst = get_common_arg_val<uint32_t>(ci++), a_fid = get_common_arg_val<uint32_t>(ci++),
                   a_out = get_common_arg_val<uint32_t>(ci++), a_ids = get_common_arg_val<uint32_t>(ci++),
                   a_lg = get_common_arg_val<uint32_t>(ci++), a_ts = get_common_arg_val<uint32_t>(ci++),
                   B = get_common_arg_val<uint32_t>(ci++), forced = get_common_arg_val<uint32_t>(ci++),
                   R = get_common_arg_val<uint32_t>(ci++), hub_x = get_common_arg_val<uint32_t>(ci++),
                   hub_y = get_common_arg_val<uint32_t>(ci++);
    uint32_t exp_rects[10];  // 2 rectangles covering the expert cores (W / routing / cst multicast)
    for (uint32_t i = 0; i < 10; i++) {
        exp_rects[i] = get_common_arg_val<uint32_t>(ci++);
    }
    // per-core args
    uint32_t pi = 0;
    const uint32_t core_idx = get_arg_val<uint32_t>(pi++), j = get_arg_val<uint32_t>(pi++),
                   ridx = get_arg_val<uint32_t>(pi++), b = get_arg_val<uint32_t>(pi++), r = get_arg_val<uint32_t>(pi++);
    uint32_t peer[16], hct[16], xrect[20];
    for (uint32_t i = 0; i < 16; i++) {
        peer[i] = get_arg_val<uint32_t>(pi++);
    }
    for (uint32_t i = 0; i < 16; i++) {
        hct[i] = get_arg_val<uint32_t>(pi++);
    }
    for (uint32_t i = 0; i < 20; i++) {
        xrect[i] = get_arg_val<uint32_t>(pi++);
    }
    const uint32_t s_xm = get_semaphore(SEM_XM), s_rp = get_semaphore(SEM_RP), s_rl = get_semaphore(SEM_RL),
                   s_rw = get_semaphore(SEM_RW), s_po = get_semaphore(SEM_PO), s_rq = get_semaphore(SEM_RQ),
                   s_tk = get_semaphore(SEM_TK);
    stamp<C::cb_ts>(0);
#endif

#if defined(COMPILE_FOR_NCRISC)
    const uint32_t hx_base = get_write_ptr(C::cb_hx);
    // ------------------------------------------------------------------ prefetch (activation independent)
    if constexpr (Role::router) {
        const uint32_t n = ridx / 4, q = ridx % 4;
        cb_reserve_back(C::cb_wr, moe::RT_KQ);
        read_pages(a_wr, C::cb_wr, 0, q * moe::RT_KQ * 9 + n, moe::RT_KQ, 9);
    }
    if constexpr (Role::hub) {
        cb_reserve_back(C::cb_cst, moe::N_CST);
        read_pages(a_cst, C::cb_cst, 0, 0, 1, 1);    // E0
        read_pages(a_cst, C::cb_cst, 1, 12, 32, 1);  // P32_0..31
        if (forced) {
            cb_reserve_back(C::cb_fid, 1);
            const InterleavedAddrGen<true> g{.bank_base_address = a_fid, .page_size = 1024};
            noc_async_read(get_noc_addr(0, g), get_write_ptr(C::cb_fid), 1024);
        }
        noc_async_read_barrier();
        cb_push_back(C::cb_cst, moe::N_CST);
        if (forced) {
            cb_push_back(C::cb_fid, 1);
        }
    }
    if constexpr (Role::exp) {
        if (r == 0) {  // shared expert down rows: item 0 of r == 0 cores
            cb_reserve_back(C::cb_dn, moe::DN_TILES);
            moe::read_bank(b, a_sd, 0, get_write_ptr(C::cb_dn), moe::DN_TILES);
        }
    }
    // ------------------------------------------------------------------ xm arrival
    // xrect = [readers in my column, my first tile, my ntiles, column rect (5, incl. me), above (5), below (5)]
    if (xrect[2]) {
        const uint32_t a = get_write_ptr(C::cb_xm) + xrect[1] * 2048;
        read_pages(a_xm, C::cb_xm, xrect[1], xrect[1], xrect[2], 1);
        noc_async_read_barrier();
        noc_async_write_multicast_loopback_src(
            a, mc_addr(xrect[3], xrect[4], xrect[5], xrect[6], a), xrect[2] * 2048, xrect[7]);
        noc_async_write_barrier();
        moe::mcast_sem_rects(xrect + 8, 2, s_xm);
        moe::sem_inc_self(s_xm);
        noc_async_atomic_barrier();
    }
    if constexpr (Role::router || Role::exp) {
        wait_sem(s_xm, xrect[0]);
        cb_reserve_back(C::cb_xm, moe::KT);
        cb_push_back(C::cb_xm, moe::KT);
        stamp<C::cb_ts>(1);
    }
    if constexpr (Role::router) {
        noc_async_read_barrier();
        cb_push_back(C::cb_wr, moe::RT_KQ);
        if (ridx % 4 == 0) {
            wait_sem(s_rq, 3);
            cb_reserve_back(C::cb_rq, 3);
            cb_push_back(C::cb_rq, 3);
            if (!forced && ridx / 4 < 8) {  // odd rows of the distributed top-k
                cb_wait_front(C::cb_rpo, 1);
                moe::topk_tile_send(
                    get_read_ptr(C::cb_rpo),
                    ridx / 4,
                    1,
                    B,
                    get_write_ptr(C::cb_tks),
                    hub_x,
                    hub_y,
                    get_write_ptr(C::cb_tk),
                    s_tk);
            }
        }
    }
    if constexpr (Role::hub) {
        wait_sem(s_rp, 9);
        cb_reserve_back(C::cb_lg, 9);
        cb_push_back(C::cb_lg, 9);
        stamp<C::cb_ts>(2);
        // routing: merge of the candidate lists for odd rows (BRISC: even rows, or all rows when forced)
        {
            volatile tt_l1_ptr uint32_t* bm =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::cb_ido) + 264 * 4);
            if (!forced) {
                wait_sem(s_tk, 16);
                cb_wait_front(C::cb_sel, 1);
                moe::topk_merge_rows(
                    1, B, get_write_ptr(C::cb_tk), get_read_ptr(C::cb_sel), get_write_ptr(C::cb_ido), bm);
            } else {
                for (uint32_t w = 0; w < 8; w++) {
                    bm[w] = 0;
                }
            }
        }
        cb_reserve_back(C::cb_tok2, 1);
        cb_push_back(C::cb_tok2, 1);
        stamp<C::cb_ts>(6);
    }
    // ------------------------------------------------------------------ expert: down stream + h all-gather
    if constexpr (Role::exp) {
        if (r == 0) {
            noc_async_read_barrier();
            cb_push_back(C::cb_dn, moe::DN_TILES);
        }
        wait_sem(s_rl, 1);
        stamp<C::cb_ts>(3);
        cb_reserve_back(C::cb_cst, moe::N_CST);
        cb_push_back(C::cb_cst, moe::N_CST);
        cb_reserve_back(C::cb_rt, 1);
        cb_push_back(C::cb_rt, 1);
        volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(C::cb_rt));
        const uint32_t n = moe::n_items(rt[0], r, R);
        if (r != 0 && n > 0) {
            const moe::Item it = moe::item_of(r, rt, a_sgu, a_sd, a_egu, a_ed);
            cb_reserve_back(C::cb_dn, moe::DN_TILES);
            moe::read_bank(b, it.dn_base, it.dn_off, get_write_ptr(C::cb_dn), moe::DN_TILES);
        }
        wait_sem(s_rw, 1);
        stamp<C::cb_ts>(4);
        cb_reserve_back(C::cb_W, 9);
        cb_push_back(C::cb_W, 9);
        if (r != 0 && n > 0) {
            noc_async_read_barrier();
            cb_push_back(C::cb_dn, moe::DN_TILES);
        }
        for (uint32_t t = 0; t < n; t++) {
            const uint32_t s = t % moe::D_HX, k = t / moe::D_HX;
            const uint32_t s_cnt = get_semaphore(SEM_CNT0 + s), s_crd = get_semaphore(SEM_CRD0 + s);
            // credit: slot s of my hx ring is free for round k
            cb_reserve_back(C::cb_hx, moe::NPEER);
            for (uint32_t p = 0; p < moe::NPEER; p++) {
                noc_semaphore_inc(get_noc_addr(peer[2 * p], peer[2 * p + 1], s_crd), 1);
            }
            // my h tile (intermediate column tile b) -> slot (s, b) on every peer
            cb_wait_front(C::cb_h, 1);
            wait_sem(s_crd, moe::NPEER * (k + 1));
            const uint32_t src = get_read_ptr(C::cb_h), dst = hx_base + (s * moe::NPEER + b) * 2048;
            for (uint32_t p = 0; p < moe::NPEER; p++) {
                noc_async_write(src, get_noc_addr(peer[2 * p], peer[2 * p + 1], dst), 2048);
            }
            noc_async_write_barrier();
            for (uint32_t p = 0; p < moe::NPEER; p++) {
                noc_semaphore_inc(get_noc_addr(peer[2 * p], peer[2 * p + 1], s_cnt), 1);
            }
            cb_pop_front(C::cb_h, 1);
            if (t + 1 < n) {
                const moe::Item it = moe::item_of(r + (t + 1) * R, rt, a_sgu, a_sd, a_egu, a_ed);
                cb_reserve_back(C::cb_dn, moe::DN_TILES);
                moe::read_bank(b, it.dn_base, it.dn_off, get_write_ptr(C::cb_dn), moe::DN_TILES);
            }
            wait_sem(s_cnt, moe::NPEER * (k + 1));
            cb_push_back(C::cb_hx, moe::NPEER);
            if (t < 200) {
                stamp<C::cb_ts>(16 + t);
            }
            if (t + 1 < n) {
                noc_async_read_barrier();
                cb_push_back(C::cb_dn, moe::DN_TILES);
            }
        }
        noc_async_atomic_barrier();
    }
    if constexpr (Role::hc) {
        wait_sem(s_po, R);
        cb_reserve_back(C::cb_pin, R);
        cb_push_back(C::cb_pin, R);
        stamp<C::cb_ts>(5);
    }
    stamp<C::cb_ts>(250);
    ts_flush<C::cb_ts>(a_ts, core_idx);

#elif defined(COMPILE_FOR_BRISC)
    if constexpr (Role::router) {
        cb_wait_front(C::cb_rpo, 1);
        if (ridx % 4 == 0) {
            send_tiles(C::cb_rpo, 0, 1, hub_x, hub_y, C::cb_lg, ridx / 4, s_rp);
            if (!forced && ridx / 4 < 8) {  // even rows of the distributed top-k
                moe::topk_tile_send(
                    get_read_ptr(C::cb_rpo),
                    ridx / 4,
                    0,
                    B,
                    get_write_ptr(C::cb_tks),
                    hub_x,
                    hub_y,
                    get_write_ptr(C::cb_tk),
                    s_tk);
            }
        } else {
            send_tiles(C::cb_rpo, 0, 1, peer[0], peer[1], C::cb_rq, ridx % 4 - 1, s_rq);
        }
        stamp<C::cb_ts>(2);
    }
    if constexpr (Role::hub) {
        // P32 selector tiles to the expert cores early (no semaphore: covered by the routing-list barrier)
        cb_wait_front(C::cb_cst, moe::N_CST);
        const uint32_t a_c = get_read_ptr(C::cb_cst) + 2048;
        moe::mcast_rects(exp_rects, 2, a_c, 32 * 2048);
        cb_wait_front(C::cb_lg, 9);
        stamp<C::cb_ts>(3);
        const uint32_t a_ido = get_write_ptr(C::cb_ido);
        cb_wait_front(C::cb_sel, 1);
        if (!forced) {
            wait_sem(s_tk, 16);
            moe::topk_merge_rows(
                0,
                B,
                get_write_ptr(C::cb_tk),
                get_read_ptr(C::cb_sel),
                a_ido,
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 256 * 4));
            cb_wait_front(C::cb_tok2, 1);
            moe::union_list(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 256 * 4),
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido + 264 * 4),
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(C::cb_rt)));
        } else {
            cb_wait_front(C::cb_fid, 1);
            cb_wait_front(C::cb_tok2, 1);
            moe::route_merge(
                B,
                true,
                get_read_ptr(C::cb_lg),
                get_write_ptr(C::cb_tk),
                get_read_ptr(C::cb_sel),
                get_read_ptr(C::cb_fid),
                a_ido,
                get_read_ptr(C::cb_rt));
        }
        cb_reserve_back(C::cb_tok, 1);
        cb_push_back(C::cb_tok, 1);
        stamp<C::cb_ts>(4);
        moe::mcast_rects(exp_rects, 2, get_read_ptr(C::cb_rt), 2048);
        noc_async_write_barrier();
        moe::mcast_sem_rects(exp_rects, 2, s_rl);
        noc_async_atomic_barrier();
        stamp<C::cb_ts>(5);
        cb_wait_front(C::cb_W, 9);
        cb_wait_front(C::cb_ws, 1);
        moe::scatter_weights(B, get_read_ptr(C::cb_ws), a_ido, get_read_ptr(C::cb_W));
        moe::mcast_rects(exp_rects, 2, get_read_ptr(C::cb_W), 9 * 4096);
        noc_async_write_barrier();
        moe::mcast_sem_rects(exp_rects, 2, s_rw);
        noc_async_atomic_barrier();
        stamp<C::cb_ts>(6);
        // debug outputs: routing ids [B, 8] and logits (9 fp32 tiles)
        {
            const InterleavedAddrGen<true> g{.bank_base_address = a_ids, .page_size = 1024};
            noc_async_write(a_ido, get_noc_addr(0, g), 1024);
        }
        write_pages(a_lg, C::cb_lg, 0, 0, 9, 1);
        noc_async_write_barrier();
    }
    if constexpr (Role::exp) {
        constexpr uint32_t BT = 2 * KB;
        moe::ReadPipe gp;
        reset_noc_trid_barrier_counter();
        moe::rp_init(gp, C::cb_gu, BT, GU_NBLK, GU_DEPTH);
        auto stream_gu = [&](uint32_t base, uint32_t off) {
            for (uint32_t k0 = 0; k0 < moe::GU_TILES; k0 += BT) {
                moe::rp_issue(gp, b, base + (off + k0) * moe::BFP8);
            }
        };
        if (r == 0) {
            stream_gu(a_sgu, 0);
            moe::rp_flush(gp);
        }
        wait_sem(s_rl, 1);
        volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(C::cb_rt));
        const uint32_t n = moe::n_items(rt[0], r, R);
        for (uint32_t t = (r == 0 ? 1 : 0); t < n; t++) {
            const moe::Item it = moe::item_of(r + t * R, rt, a_sgu, a_sd, a_egu, a_ed);
            stream_gu(it.gu_base, it.gu_off);
        }
        moe::rp_flush(gp);
        stamp<C::cb_ts>(7);
        cb_wait_front(C::cb_po, 8);
        {  // 8 partial tiles -> HC cores j = b + 8m, slot r; one write barrier, then the 8 increments
            const uint32_t src = get_read_ptr(C::cb_po), dst = get_write_ptr(C::cb_pin) + r * 4096;
            for (uint32_t m = 0; m < 8; m++) {
                noc_async_write(src + m * 4096, get_noc_addr(hct[2 * m], hct[2 * m + 1], dst), 4096);
            }
            noc_async_write_barrier();
            for (uint32_t m = 0; m < 8; m++) {
                noc_semaphore_inc(get_noc_addr(hct[2 * m], hct[2 * m + 1], s_po), 1);
            }
        }
        noc_async_atomic_barrier();
        stamp<C::cb_ts>(8);
    }
    if constexpr (Role::hc) {
        cb_wait_front(C::cb_out, 1);
        write_pages(a_out, C::cb_out, 0, j, 1, 1);
        noc_async_write_barrier();
        stamp<C::cb_ts>(9);
    }
    stamp<C::cb_ts>(250);
    ts_flush<C::cb_ts>(a_ts, core_idx);

#elif defined(COMPILE_FOR_TRISC)
    const uint32_t R = get_common_arg_val<uint32_t>(0);
    const uint32_t ridx = get_arg_val<uint32_t>(0), r = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(C::cb_xm, C::cb_xm, C::cb_out);
    if constexpr (Role::router) {
        moe::router_partial<C>(ridx % 4);
    }
    if constexpr (Role::hub) {
        moe::hub_compute<C>();
    }
    if constexpr (Role::exp) {
        moe::expert_compute<C, KB>(r, R);
    }
    if constexpr (Role::hc) {
        moe::hc_sum<C>(R);
    }
#endif
}
