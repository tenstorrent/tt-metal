// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// sdpa2 reader (NCRISC): decode key-split sparse_sdpa, one core = (query row, split g). Differences to
// ssplit_reader.cpp:
//  * the index row is read FIRST (nv, chunk share, ctrl message out in ~1 us); Q is read AFTER the first K slabs are
//  issued, and only the
//    two top faces (rows 0..15) of each of the 16 Q tile pages (the 9 live rows are in rows 0..8): 1 KB instead of 2 KB
//    per page
//  * the K gather is pushed per 32-row slab (compute tilizes slab by slab while the next slab is still in flight); two
//  slabs are in
//    flight (alternating NoC transaction ids), the other half of every slab is gathered by the writer (BRISC, other
//    NoC)
#include <stdint.h>
#include "api/tile_constants.h"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#include "../sparse_split_kernels/ssplit_common.hpp"
#ifdef S2_KCH
#include "internal/firmware_common.h"
#endif

constexpr uint32_t sentinel = 0xFFFFFFFFu;
// slab request words (reader -> writer)
constexpr uint32_t RQ_BASE = 0, RQ_SPLIT = 1, RQ_LAST = 2, RQ_DST = 3, RQ_ROWS = 4;

void kernel_main() {
    constexpr uint32_t topk = get_compile_time_arg_val(1);
    constexpr uint32_t k_chunk = get_compile_time_arg_val(2);
    constexpr uint32_t k_dim = get_compile_time_arg_val(3);
    constexpr uint32_t cb_k_rm = get_compile_time_arg_val(4);
    constexpr uint32_t cb_mask_part = get_compile_time_arg_val(5);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(6);
    constexpr uint32_t cb_ctrl = get_compile_time_arg_val(7);
    constexpr uint32_t kv_elem_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t cb_kreq = get_compile_time_arg_val(9);
    constexpr uint32_t cb_kack = get_compile_time_arg_val(10);
    constexpr uint32_t NSPLIT = get_compile_time_arg_val(11);
    constexpr uint32_t cb_q_in = get_compile_time_arg_val(12);
    constexpr uint32_t Q_FACE_BYTES =
        get_compile_time_arg_val(13);  // bytes of each Q tile page that are read (1024: faces 0, 1)
    constexpr auto q_args = TensorAccessorArgs<14, 3>();
    constexpr auto kv_args =
        TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
    constexpr auto idx_args =
        TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(2);
#ifdef S2_NORTA_W
    // (query row, split) from this core's place in the row-major layout of width S2_NORTA_W: no per-core runtime
    // arguments for the dispatcher to write
    const uint32_t core_i = get_absolute_logical_y() * S2_NORTA_W + get_absolute_logical_x();
    const uint32_t tok = core_i / NSPLIT;
    const uint32_t split_g = core_i % NSPLIT;
#else
    const uint32_t tok = get_arg_val<uint32_t>(0);
    const uint32_t split_g = get_arg_val<uint32_t>(1);
#endif

    constexpr uint32_t k_row_bytes = k_dim * kv_elem_bytes;
    constexpr uint32_t idx_row_bytes = topk * 4;
    constexpr uint32_t Skt = k_chunk / 32;

    Noc noc;
    experimental::CB k_cb(cb_k_rm), mask_part_cb(cb_mask_part), idx_cb(cb_idx), ctrl_cb(cb_ctrl), kreq_cb(cb_kreq),
        kack_cb(cb_kack), q_in_cb(cb_q_in);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto kv = TensorAccessor(kv_args, kv_addr);
    const auto idx = TensorAccessor(idx_args, idx_addr);
    const UnicastEndpoint local_l1;

    idx_cb.reserve_back(1);
    const uint32_t idx_l1 = idx_cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
#ifdef S2_KC
    // DSV41_FZ_SDPA_KC (tt/fz_sdpa_kc.py): page tok * KC_NCH + c - 1 of the cache holds the K_IN tiles of chunk c >= 1
    // of this row (KC_TILE_BYTES) and the chunk's 128 index entries. One chunk per core (n_active <= NSPLIT), so it is
    // chunk split_g and its tiles sit at the K_IN fifo base. Role 2 reads the page now (before the index row exists)
    // into K_IN, the entries into K_RM.
    constexpr auto kc_args = TensorAccessorArgs<KC_CTA, KC_CRTA>();
    const auto kcb = TensorAccessor(kc_args, get_common_arg_val<uint32_t>(KC_ADDR), KC_PAGE);
    experimental::CB kin_cb(KC_CB_KIN);
    const uint32_t kin_l1 = kin_cb.get_write_ptr();
    constexpr uint32_t KC_PIECE = 8192;
#if S2_KC == 2
    const uint32_t kc_ids_l1 = k_cb.get_write_ptr();
    const bool kc_try = split_g >= 1 && split_g <= KC_NCH;
    if (kc_try) {
        DeviceZoneScopedN("S2_KC_RISSUE");
        const uint32_t pg = tok * KC_NCH + split_g - 1;
        experimental::set_read_trid(noc, 5);
        for (uint32_t o = 0; o < KC_TILE_BYTES; o += KC_PIECE) {
            const uint32_t n = KC_TILE_BYTES - o < KC_PIECE ? KC_TILE_BYTES - o : KC_PIECE;
            noc_async_read(kcb.get_noc_addr(pg, o), kin_l1 + o, n);
        }
        noc_async_read(kcb.get_noc_addr(pg, KC_TILE_BYTES), kc_ids_l1, KC_PAGE - KC_TILE_BYTES);
        experimental::set_read_trid(noc, 0);
    }
#endif
#endif
#ifdef S2_QKS
    // DSV41_KF_ATTN_QKS (tt/kf_attn_qks.py): q_rot, the index rows and the pool's new rows are written by the qk_heads
    // + KV-step cores of this same program. The index row is read once the QKS_KVSPLIT KV cores of this row have
    // written their slices (semaphore QKS_SEM_IDX); Q once the 16 tile columns of the row are in q_rot (QKS_SEM_Q); a K
    // slab that may hold a pool row this program writes once every KV core's writes have landed (QKS_SEM_POOL, set by
    // the hub). The pos row gives those slabs: in the index row (paged_kv_step_split.cpp) entry o < nr is the ring row
    // of position p - (nr - 1) + o of this row's user, entries o >= nr are page rows.
    constexpr auto pos_args = TensorAccessorArgs<QKS_POS_CTA, QKS_POS_CRTA>();
    experimental::CB pos_cb(QKS_CB_POS);
    volatile tt_l1_ptr uint32_t* sem_q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(QKS_SEM_Q));
    volatile tt_l1_ptr uint32_t* sem_pool = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(QKS_SEM_POOL));
    pos_cb.reserve_back(1);
    {
        const auto pos_acc = TensorAccessor(pos_args, get_common_arg_val<uint32_t>(QKS_POS_ADDR), QKS_ROWS * 4);
        noc.async_read(pos_acc, pos_cb, QKS_ROWS * 4, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
#ifndef S2_SIDX
        DeviceZoneScopedN("S2_QKS_WIDX");
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(QKS_SEM_IDX)), QKS_KVSPLIT);
#endif
    }
#endif
#ifdef S2_SIDX
    // DSV41_RFL_S2IDX (with S2_QKS): this core builds the entries of the index row it reads (its chunks, and chunk 0
    // for a KCH helper) from the closed form of the KV step (paged_kv_step_split.cpp section 3: o < nr ring row; else
    // the compressed entry o - nr through the page table; else the sentinel) instead of waiting for the KV cores' row.
    // nv is the stock binary search over the same closed form, sentinel = "o >= nr and (o - nr >= cnt or id >= N)":
    // equal to the stock row's search whenever no selected entry has an unmapped page (the stock reader's own
    // precondition: sentinels are a contiguous tail). Every core of a row gets the same nv (from pos / ids only). A
    // core whose page-table span exceeds SIDX_PT_B waits for the stock row instead (entries only; same values).
    bool sidx_ok = false;
    uint32_t nv_s = 1;
    {
        DeviceZoneScopedN("S2_SIDX");
        noc.async_read_barrier();  // (pos)
        constexpr uint32_t NCOMP = topk - QKS_WIN;
        volatile tt_l1_ptr int32_t* pb = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_cb.get_write_ptr());
        const uint32_t p = pb[tok] >= 0 ? (uint32_t)pb[tok] : 0u;
        const uint32_t nr = (p + 1 < QKS_WIN) ? (p + 1) : QKS_WIN;
        uint32_t N = 0, cnt = 0;
        // scratch: the Q CB (16 x 2048 B, first written by issue_q below on this RISC; K_RM can take remote KCH writes)
        const uint32_t scr = q_in_cb.get_write_ptr();
        volatile tt_l1_ptr uint32_t* ids_l1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
        volatile tt_l1_ptr int32_t* pt_l1 = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr + 2048);
        if constexpr (SIDX_RATIO > 0) {
            N = (p + 1) / SIDX_RATIO;
            cnt = N > NCOMP ? NCOMP : N;
            if (N > NCOMP) {
                constexpr auto ids_args = TensorAccessorArgs<SIDX_IDS_CTA, SIDX_IDS_CRTA>();
                const auto ids_acc = TensorAccessor(ids_args, get_common_arg_val<uint32_t>(SIDX_IDS_ADDR), 2048);
                noc_async_read(ids_acc.get_noc_addr(tok, 0), scr, 2048);
                noc_async_read_barrier();
            }
        }
        auto ent = [&](uint32_t i) -> uint32_t { return N > NCOMP ? ids_l1[i] : i; };
        auto sent = [&](uint32_t o) -> bool {
            if (o < nr) {
                return false;
            }
            if constexpr (SIDX_RATIO == 0) {
                return true;
            }
            const uint32_t i = o - nr;
            return i >= cnt || ent(i) >= N;
        };
        {
            uint32_t lo = 0, hi = topk;
            while (lo < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (sent(mid)) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            nv_s = lo == 0 ? 1 : lo;
        }
        // the entry ranges this core reads: its chunks (same split as below) and, for a KCH helper, chunk 0
        const uint32_t na = (nv_s + k_chunk - 1) / k_chunk;
        const uint32_t cb_ = na / NSPLIT, ce_ = na % NSPLIT;
        const uint32_t mc_ = cb_ + (split_g < ce_ ? 1u : 0u);
        const uint32_t c0_ = split_g * cb_ + (split_g < ce_ ? split_g : ce_);
        uint32_t ra0 = c0_ * k_chunk, ra1 = (c0_ + mc_) * k_chunk;
        ra1 = ra1 < topk ? ra1 : topk;
        uint32_t rb1 = 0;
#ifdef S2_KCH
        if (split_g >= 1 && split_g <= Skt) {
            rb1 = k_chunk < topk ? k_chunk : topk;
        }
#endif
        // page-table span of the compressed entries in those ranges
        uint32_t pg_lo = 0xFFFFFFFFu, pg_hi = 0;
        if constexpr (SIDX_RATIO > 0) {
            for (uint32_t r = 0; r < 2; ++r) {
                const uint32_t a0 = r == 0 ? ra0 : 0, a1 = r == 0 ? ra1 : rb1;
                for (uint32_t o = (a0 > nr ? a0 : nr); o < a1; ++o) {
                    const uint32_t i = o - nr;
                    if (i >= cnt) {
                        break;
                    }
                    const uint32_t e = ent(i);
                    if (e < N) {
                        const uint32_t pg = (e * SIDX_RATIO) / SIDX_PAGE_TOK;
                        pg_lo = pg < pg_lo ? pg : pg_lo;
                        pg_hi = pg > pg_hi ? pg : pg_hi;
                    }
                }
            }
        }
        uint32_t b0 = 0;
        bool fits = true;
        if (pg_lo <= pg_hi) {
            b0 = (pg_lo * 4) & ~63u;
            uint32_t b1 = ((pg_hi + 1) * 4 + 63) & ~63u;
            b1 = b1 < SIDX_MAXP * 4 ? b1 : SIDX_MAXP * 4;
            fits = b1 - b0 <= SIDX_PT_B;
            if (fits) {
                constexpr auto pt_args = TensorAccessorArgs<SIDX_PT_CTA, SIDX_PT_CRTA>();
                const auto pt_acc = TensorAccessor(pt_args, get_common_arg_val<uint32_t>(SIDX_PT_ADDR), SIDX_MAXP * 4);
                const uint32_t user = tok / QKS_NQ;
                noc_async_read(pt_acc.get_noc_addr(user, b0), scr + 2048, b1 - b0);
                noc_async_read_barrier();
            }
        }
        if (fits) {
            const uint32_t ring_user = get_common_arg_val<uint32_t>(SIDX_RB_ADDR) + (tok / QKS_NQ) * QKS_RING;
            for (uint32_t r = 0; r < 2; ++r) {
                const uint32_t a0 = r == 0 ? ra0 : 0, a1 = r == 0 ? ra1 : rb1;
                for (uint32_t o = a0; o < a1; ++o) {
                    uint32_t v = sentinel;
                    if (o < nr) {
                        const uint32_t q = p - (nr - 1) + o;
                        v = ring_user + (q % QKS_RING);
                    } else if constexpr (SIDX_RATIO > 0) {
                        const uint32_t i = o - nr;
                        if (i < cnt) {
                            const uint32_t e = ent(i);
                            if (e < N) {
                                const uint32_t tk = e * SIDX_RATIO;
                                const int32_t page = pt_l1[(tk / SIDX_PAGE_TOK) - b0 / 4];
                                if (page >= 0) {
                                    v = (uint32_t)page * SIDX_PAGE_ROWS + SIDX_SRC_OFF +
                                        (tk % SIDX_PAGE_TOK) / SIDX_RATIO;
                                }
                            }
                        }
                    }
                    idx_ptr[o] = v;
                }
            }
            sidx_ok = true;
        }
    }
    if (!sidx_ok) {
        {
            DeviceZoneScopedN("S2_QKS_WIDX");
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(QKS_SEM_IDX)), QKS_KVSPLIT);
        }
        noc.async_read(idx, idx_cb, idx_row_bytes, {.page_id = tok}, {.offset_bytes = 0});
        noc.async_read_barrier();
    }
    const uint32_t nv = nv_s;
#else
    {
        DeviceZoneScopedN("S2_RIDX2");
        noc.async_read(idx, idx_cb, idx_row_bytes, {.page_id = tok}, {.offset_bytes = 0});
        noc.async_read_barrier();
    }
    // first sentinel -> nv (valid-key count, sentinels are a contiguous tail)
    uint32_t nv;
    {
        uint32_t lo = 0, hi = topk;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (idx_ptr[mid] == sentinel) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        nv = lo == 0 ? 1 : lo;
    }
#endif
#ifdef S2_QKS
    // entries that may be rows written by this program: ring entries [hz_lo, hz_nr) (the ring rows of this user's
    // active rows that fall in the window; other users' rings are disjoint), and every page entry o >= hz_nr when any
    // row of the program writes a latent (QKS_LAT; which page row it lands in is not checked)
    uint32_t hz_lo, hz_nr;
    bool hz_lat = false;
    {
        volatile tt_l1_ptr int32_t* pb = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_cb.get_write_ptr());
        const uint32_t p = pb[tok] >= 0 ? (uint32_t)pb[tok] : 0u;  // (an inactive row's index row is built from p = 0)
        hz_nr = (p + 1 < QKS_WIN) ? (p + 1) : QKS_WIN;
        hz_lo = hz_nr;
        const uint32_t u0 = (tok / QKS_NQ) * QKS_NQ;
        const uint32_t u1 = (u0 + QKS_NQ < QKS_ROWS) ? (u0 + QKS_NQ) : QKS_ROWS;
        for (uint32_t r = u0; r < u1; ++r) {
            if (pb[r] < 0) {
                continue;  // an inactive row writes no ring row
            }
            const uint32_t pr = (uint32_t)pb[r];
            // entry o holds position p - d, d = nr - 1 - o: it is row r's slot when d = (p - pr) mod RING
            const uint32_t d = p >= pr ? (p - pr) % QKS_RING : (QKS_RING - (pr - p) % QKS_RING) % QKS_RING;
            if (d < hz_nr && hz_nr - 1 - d < hz_lo) {
                hz_lo = hz_nr - 1 - d;
            }
        }
        if constexpr (QKS_LAT) {
            for (uint32_t r = 0; r < QKS_ROWS; ++r) {
                if (pb[r] >= 0 && ((uint32_t)pb[r] + 1) % QKS_RATIO == 0) {
                    hz_lat = true;
                }
            }
        }
    }
    bool pool_ok = false;
#endif
    const uint32_t n_active = (nv + k_chunk - 1) / k_chunk;
    const uint32_t c_base = n_active / NSPLIT, c_extra = n_active % NSPLIT;
    const uint32_t my_cnt = c_base + (split_g < c_extra ? 1u : 0u);
    const uint32_t c0 = split_g * c_base + (split_g < c_extra ? split_g : c_extra);
    const uint32_t n_used = n_active < NSPLIT ? n_active : NSPLIT;
    const uint32_t n_remote = n_used - 1;
#ifdef S2_KC
    bool kc_hit = false;
#if S2_KC == 2
    if (kc_try) {
        DeviceZoneScopedN("S2_KC_RCHECK");
        experimental::async_read_barrier_with_trid(noc, 5);
#ifdef S2_QKS
        const bool kc_ok = my_cnt == 1 && c0 == split_g && !hz_lat;  // (a latent written by this program: gather)
#else
        const bool kc_ok = my_cnt == 1 && c0 == split_g;
#endif
        if (kc_ok) {
            volatile tt_l1_ptr uint32_t* stored = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kc_ids_l1);
            kc_hit = true;
            for (uint32_t i = 0; i < k_chunk; ++i) {
                if (stored[i] != idx_ptr[c0 * k_chunk + i]) {
                    kc_hit = false;
                    break;
                }
            }
        }
    }
#endif
#endif
#ifdef S2_KCH
    // DSV41_FZ_SDPA_KCH: the 128 key rows of chunk 0 (the ring rows) are gathered one 32-row slab per core by the row's
    // cores g = 1..Skt (core g: slab g - 1, into its own K_RM base, then written into core 0's K_RM slab and counted on
    // core 0's semaphore KCH_SEM0 + g - 1); core 0 waits for each slab instead of gathering it. Same rows, same L1
    // places: the tilize input is the stock one.
    const bool kch0 = split_g == 0 && my_cnt == 1 && c0 == 0;
    const uint32_t kch_valid0 = nv < k_chunk ? nv : k_chunk;
    bool kch_done = !(split_g >= 1 && split_g <= Skt);
    auto kch_help = [&]() {
        if (kch_done) {
            return;
        }
        kch_done = true;
        DeviceZoneScopedN("S2_KCH_HELP");
        const uint32_t sl = split_g - 1;
        const uint32_t rb = sl * 32;
        const uint32_t rows = kch_valid0 > rb ? (kch_valid0 - rb < 32 ? kch_valid0 - rb : 32) : 0;
        const uint32_t j0 = tok * NSPLIT;
        const auto c0xy = get_virtual_coord_from_worker_logical_coord(j0 % S2_NORTA_W, j0 / S2_NORTA_W);
        if (rows > 0) {
#ifdef S2_QKS
            if (!pool_ok && ((rb < hz_nr && rb + rows > hz_lo) || (hz_lat && rb + rows > hz_nr))) {
                noc_semaphore_wait(sem_pool, 1);
                pool_ok = true;
            }
#endif
            const uint32_t scr = k_cb.get_write_ptr();
            for (uint32_t i = 0; i < rows; ++i) {
                noc.async_read(
                    kv, local_l1, k_row_bytes, {.page_id = idx_ptr[rb + i]}, {.addr = scr + i * k_row_bytes});
            }
            noc.async_read_barrier();
            noc_async_write(scr, get_noc_addr(c0xy.x, c0xy.y, scr + rb * k_row_bytes), rows * k_row_bytes);
            noc_async_write_barrier();
        }
        noc_semaphore_inc(get_noc_addr(c0xy.x, c0xy.y, get_semaphore(KCH_SEM0 + sl)), 1);
        noc_async_atomic_barrier();
    };
#endif
    ctrl_cb.reserve_back(1);
    {
        volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl_cb.get_write_ptr());
        cp[ssplit::control_message::ACTIVE_CHUNKS] = my_cnt;
        cp[ssplit::control_message::VALID_KEYS] = nv;
        cp[ssplit::control_message::TOTAL_CHUNKS] = n_active;
        cp[ssplit::control_message::C_START] = c0;
        cp[ssplit::control_message::N_REMOTE] = n_remote;
        cp[5] = n_used;
        cp[6] = split_g;
#ifdef S2_KC
        cp[7] = kc_hit ? 1u : 0u;
#endif
    }
    ctrl_cb.push_back(1);
    kreq_cb.reserve_back(1);
    {
        volatile tt_l1_ptr uint32_t* request = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kreq_cb.get_write_ptr());
        request[RQ_BASE] = my_cnt;
        request[RQ_SPLIT] = n_remote;
        request[RQ_LAST] = split_g;
        request[RQ_DST] = n_used;
#if defined(S2_KC) && defined(S2_KCH)
        request[RQ_ROWS] = (kc_hit || kch0) ? 0u : 1u;  // (0: no slab requests follow, the writer gathers nothing)
#elif defined(S2_KC)
        request[RQ_ROWS] = kc_hit ? 0u : 1u;  // (0: no slab requests follow, the writer gathers nothing)
#elif defined(S2_KCH)
        request[RQ_ROWS] = kch0 ? 0u : 1u;
#endif
    }
    kreq_cb.push_back(1);

    uint32_t q_state = 0;  // 0 not issued, 1 reads in flight, 2 pushed
    auto issue_q = [&]() {
        DeviceZoneScopedN("S2_R_QT");
        q_in_cb.reserve_back(16);
        experimental::set_read_trid(noc, 3);
        for (uint32_t c = 0; c < 16; ++c) {
            noc.async_read(q, q_in_cb, Q_FACE_BYTES, {.page_id = tok * 16 + c}, {.offset_bytes = c * 2048});
        }
        experimental::set_read_trid(noc, 0);
        q_state = 1;
    };
    auto push_q = [&]() {
        experimental::async_read_barrier_with_trid(noc, 3);
        q_in_cb.push_back(16);
        q_state = 2;
    };
    uint32_t sc = 0;  // running slab counter -> transaction id parity
    for (uint32_t chunk = c0; chunk < c0 + my_cnt; ++chunk) {
        DeviceZoneScopedN("S2_R_CHUNK");
        const uint32_t base = chunk * k_chunk;
        const uint32_t valid = (nv - base) < k_chunk ? (nv - base) : k_chunk;
#ifdef S2_KC
        if (kc_hit) {
            // the chunk's tiles are in K_IN already (read at program start, entries checked above): no gather, no
            // tilize
            kin_cb.reserve_back(Skt * (k_dim / 32));
            kin_cb.push_back(Skt * (k_dim / 32));  // (Q: after the loop)
            if (chunk == n_active - 1 && (valid % 32) != 0) {
                mask_part_cb.reserve_back(1);
                const uint32_t first_masked_col = valid % 32;
                volatile tt_l1_ptr uint16_t* mask_tile =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mask_part_cb.get_write_ptr());
                for (uint32_t col = 0; col < 32; ++col) {
                    const uint32_t elem_off = (col < 16) ? col : (256 + col - 16);
                    mask_tile[elem_off] = (col >= first_masked_col) ? 0xFF80u : (uint16_t)0;
                }
                mask_part_cb.push_back(1);
            }
#ifdef S2_KCH
            kch_help();
#endif
            continue;
        }
#endif
#ifdef S2_KCH
        kch_help();  // (before this core's own gather reuses its K_RM)
        if (kch0) {
            k_cb.reserve_back(k_chunk);
#ifdef S2_QKS
            if (*sem_q >= QKS_NQSIG) {
                issue_q();
            }
#else
            issue_q();
#endif
            for (uint32_t s = 0; s < Skt; ++s) {
                const uint32_t rb = s * 32;
                const uint32_t rows = valid > rb ? (valid - rb < 32 ? valid - rb : 32) : 0;
                volatile tt_l1_ptr uint32_t* ks =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KCH_SEM0 + s));
                {
                    DeviceZoneScopedN("S2_KCH_WAIT");
                    noc_semaphore_wait(ks, 1);
                }
                noc_semaphore_set(ks, 0);
                if (rows < 32) {
                    noc.async_write_zeros(k_cb, (32 - rows) * k_row_bytes, {.offset_bytes = rows * k_row_bytes});
                    noc.write_zeros_l1_barrier();
                }
                if (s == Skt - 1 && q_state == 1) {
                    push_q();
                }
                k_cb.push_back(32);
            }
            if (chunk == n_active - 1 && (valid % 32) != 0) {
                mask_part_cb.reserve_back(1);
                const uint32_t first_masked_col = valid % 32;
                volatile tt_l1_ptr uint16_t* mask_tile =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mask_part_cb.get_write_ptr());
                for (uint32_t col = 0; col < 32; ++col) {
                    const uint32_t elem_off = (col < 16) ? col : (256 + col - 16);
                    mask_tile[elem_off] = (col >= first_masked_col) ? 0xFF80u : (uint16_t)0;
                }
                mask_part_cb.push_back(1);
            }
            continue;
        }
#endif
        k_cb.reserve_back(k_chunk);
        const uint32_t k_wr = k_cb.get_write_ptr();
        const bool last_chunk = (chunk == c0 + my_cnt - 1);
        uint32_t prev_rows = 0, prev_trid = 0;
        for (uint32_t s = 0; s <= Skt; ++s) {
            // 1) issue slab s (reader half), 2) finalize slab s-1
            uint32_t rows = 0, trid = 0;
            if (s < Skt) {
                const uint32_t row_base = s * 32;
                rows = valid > row_base ? (valid - row_base < 32 ? valid - row_base : 32) : 0;
                const uint32_t split = rows >> 1;
                const uint32_t dst = k_wr + row_base * k_row_bytes;
#ifdef S2_QKS
                {
                    // entries [e0, e1) of this slab (both halves: the writer reads its half after the request below)
                    const uint32_t e0 = base + row_base, e1 = e0 + rows;
                    if (!pool_ok && rows > 0 && ((e0 < hz_nr && e1 > hz_lo) || (hz_lat && e1 > hz_nr))) {
                        DeviceZoneScopedN("S2_QKS_WPOOL");
                        noc_semaphore_wait(sem_pool, 1);
                        pool_ok = true;
                    }
                }
#endif
                kreq_cb.reserve_back(1);
                {
                    volatile tt_l1_ptr uint32_t* request =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kreq_cb.get_write_ptr());
                    request[RQ_BASE] = base + row_base;
                    request[RQ_SPLIT] = split;
                    request[RQ_LAST] =
                        (s == Skt - 1 ? 2u : 0u) |
                        ((last_chunk && s == Skt - 1) ? 1u
                                                      : 0u);  // bit0: last slab of the row, bit1: last of its chunk
                    request[RQ_DST] = dst;
                    request[RQ_ROWS] = rows;
                }
                kreq_cb.push_back(1);
                trid = (sc & 1) + 1;
                experimental::set_read_trid(noc, trid);
                for (uint32_t i = split; i < rows; ++i) {
                    noc.async_read(
                        kv,
                        local_l1,
                        k_row_bytes,
                        {.page_id = idx_ptr[base + row_base + i]},
                        {.addr = dst + i * k_row_bytes});
                }
                experimental::set_read_trid(noc, 0);
                ++sc;
#ifdef S2_QKS
                if (q_state == 0 && s == 1 && *sem_q >= QKS_NQSIG) {  // (not ready yet: issued before the push below)
#else
                if (q_state == 0 && s == 1) {  // Q behind the first two slabs (needed at the first QK only)
#endif
                    issue_q();
                }
            }
            if (s > 0) {
                const uint32_t ps = s - 1;
                experimental::async_read_barrier_with_trid(noc, prev_trid);
                kack_cb.wait_front(1);  // writer's half of slab ps landed
                kack_cb.pop_front(1);
                if (prev_rows < 32) {
                    noc.async_write_zeros(
                        k_cb,
                        (32 - prev_rows) * k_row_bytes,
                        {.offset_bytes = prev_rows * k_row_bytes});  // wr ptr = start of slab ps
                    noc.write_zeros_l1_barrier();
                }
#ifdef S2_QKS
                if (Skt > 1 && ps == Skt - 1 && q_state == 0) {  // (the stock push point of Q)
                    DeviceZoneScopedN("S2_QKS_WQX");
                    noc_semaphore_wait(sem_q, QKS_NQSIG);
                    issue_q();
                }
#endif
                if (ps == Skt - 1 && q_state == 1) {
                    push_q();
                }
                k_cb.push_back(32);
            }
            prev_rows = rows;
            prev_trid = trid;
        }

        // Boundary mask tile (only the global last chunk, mid-tile boundary), as in ssplit_reader
        if (chunk == n_active - 1 && (valid % 32) != 0) {
            mask_part_cb.reserve_back(1);
            const uint32_t first_masked_col = valid % 32;
            volatile tt_l1_ptr uint16_t* mask_tile =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mask_part_cb.get_write_ptr());
            for (uint32_t col = 0; col < 32; ++col) {
                const uint32_t elem_off = (col < 16) ? col : (256 + col - 16);
                mask_tile[elem_off] = (col >= first_masked_col) ? 0xFF80u : (uint16_t)0;
            }
            mask_part_cb.push_back(1);
        }
    }
#ifdef S2_KCH
    kch_help();
#endif
    if (q_state == 0) {  // a core without chunks still owns a Q page set (compute pops it)
#ifdef S2_QKS
        noc_semaphore_wait(sem_q, QKS_NQSIG);
#endif
        issue_q();
    }
    if (q_state == 1) {
        push_q();
    }
#ifdef S2_POST
    // S2_POST (rope_concat fused into the merge): the merger of the last output slice (dims 384..511) gets the inverse
    // RoPE pair rotation tiles R_j of dims 448 + 32 j .. + 31 (j = 0, 1) of this query row, built from row 0 of the cos
    // / negated-sin table tiles (page tok * 16 + 14 + j) exactly as attn_kernels/post_reader.cpp builds them.
    {
        constexpr uint32_t PO = idx_args.next_compile_time_args_offset();
        constexpr uint32_t cb_rt = get_compile_time_arg_val(PO);
        constexpr uint32_t cb_rsc = get_compile_time_arg_val(PO + 1);
        constexpr uint32_t M_ROPE = get_compile_time_arg_val(PO + 2);
        constexpr auto c_args = TensorAccessorArgs<PO + 3, 5>();
        constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset(), 5>();
        if (split_g == M_ROPE) {
            DeviceZoneScopedN("S2_R_ROPE");
            const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(3), 2048);
            const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(4), 2048);
            experimental::CB cbr(cb_rt), cbs(cb_rsc);
            cbr.reserve_back(2);
            cbs.reserve_back(1);
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t tp = tok * 16 + 14 + j;
                noc.async_read(c_acc, cbs, 64, {.page_id = tp, .offset_bytes = 0}, {.offset_bytes = j * 256});
                noc.async_read(c_acc, cbs, 64, {.page_id = tp, .offset_bytes = 512}, {.offset_bytes = j * 256 + 64});
                noc.async_read(s_acc, cbs, 64, {.page_id = tp, .offset_bytes = 0}, {.offset_bytes = j * 256 + 128});
                noc.async_read(s_acc, cbs, 64, {.page_id = tp, .offset_bytes = 512}, {.offset_bytes = j * 256 + 192});
            }
            noc.async_write_zeros(cbr, 4096, {.offset_bytes = 0});
            noc.write_zeros_l1_barrier();
            noc.async_read_barrier();
            // element (row r, col q) of a bf16 tile: face (r>>4)*2 + (q>>4), within-face (r&15)*16 + (q&15)
#define EL(r, q) ((((((r) >> 4) << 1) + ((q) >> 4)) << 8) + (((r) & 15) << 4) + ((q) & 15))
            for (uint32_t j = 0; j < 2; ++j) {
                volatile tt_l1_ptr uint16_t* sc =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbs.get_write_ptr() + j * 256);
                volatile tt_l1_ptr uint16_t* R =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cbr.get_write_ptr() + j * 2048);
                for (uint32_t e = 0; e < 32; e += 2) {
                    const uint32_t half = e >> 4;                      // which face half of the table row
                    const uint16_t c = sc[half * 32 + (e & 15)];       // cos at the even column
                    const uint16_t s = sc[64 + half * 32 + (e & 15)];  // sin at the even column
                    R[EL(e, e)] = c;
                    R[EL(e + 1, e + 1)] = c;
                    R[EL(e, e + 1)] = s;
                    R[EL(e + 1, e)] = s ^ 0x8000;
                }
            }
#undef EL
            cbr.push_back(2);
        }
    }
#endif
#ifdef S2_KC
#if S2_KC == 1
    // role 1: once compute has packed this core's K_IN tiles (token), the tiles and the chunk's 128 index entries go to
    // the page
    if (my_cnt == 1 && c0 >= 1 && c0 <= KC_NCH) {
        DeviceZoneScopedN("S2_KC_WRITE");
        experimental::CB tok_cb(KC_CB_TOK);
        tok_cb.wait_front(1);
        const uint32_t pg = tok * KC_NCH + c0 - 1;
        for (uint32_t o = 0; o < KC_TILE_BYTES; o += KC_PIECE) {
            const uint32_t n = KC_TILE_BYTES - o < KC_PIECE ? KC_TILE_BYTES - o : KC_PIECE;
            noc_async_write(kin_l1 + o, kcb.get_noc_addr(pg, o), n);
        }
        noc_async_write(idx_l1 + c0 * k_chunk * 4, kcb.get_noc_addr(pg, KC_TILE_BYTES), KC_PAGE - KC_TILE_BYTES);
        noc_async_write_barrier();
        tok_cb.pop_front(1);
    }
#endif
#endif
}
