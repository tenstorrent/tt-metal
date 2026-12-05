// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 s23 MoE ring, merged work cores (EX_MRW, moe_ring.py): reader_r2rs.cpp's combine on the expert cores, included
// into reader_experts.cpp's kernel_main before the deal loop. Defines cr_combine_hop(h): this core's token tiles of
// hop h's schedule items (ring_rs_sched.hpp, RC_MRING), in order; the deal loop calls it for hop k - 1 after deal k.
// Compile-time args from MRW_CT: cb x, cb w, cb meta, cb scratch, DT, y rows, then TensorAccessorArgs of y, r2_all,
// cnt, ltab, info, buf. Common args from MRW_CA: y, r2_all, cnt, ltab, info, buf (ring index r: the expert reader's).

constexpr uint32_t CR0 = MRW_CT;
constexpr uint32_t cr_cb_x = get_compile_time_arg_val(CR0);
constexpr uint32_t cr_cb_w = get_compile_time_arg_val(CR0 + 1);
constexpr uint32_t cr_cb_meta = get_compile_time_arg_val(CR0 + 2);
constexpr uint32_t cr_cb_scr = get_compile_time_arg_val(CR0 + 3);
constexpr uint32_t CR_DT = get_compile_time_arg_val(CR0 + 4);
constexpr uint32_t CR_TABLE_ROWS = get_compile_time_arg_val(CR0 + 5);
constexpr auto cr_y_args = TensorAccessorArgs<CR0 + 6>();
constexpr auto cr_r2_args = TensorAccessorArgs<cr_y_args.next_compile_time_args_offset()>();
constexpr auto cr_cnt_args = TensorAccessorArgs<cr_r2_args.next_compile_time_args_offset()>();
constexpr auto cr_ltab_args = TensorAccessorArgs<cr_cnt_args.next_compile_time_args_offset()>();
constexpr auto cr_info_args = TensorAccessorArgs<cr_ltab_args.next_compile_time_args_offset()>();
constexpr auto cr_buf_args = TensorAccessorArgs<cr_info_args.next_compile_time_args_offset()>();
constexpr uint32_t CR_ROW_BYTES = CR_DT * 32 * 2;
constexpr uint32_t CR_TROW_BYTES = 32 * CR_ROW_BYTES;
constexpr uint32_t CR_TB = 32 * 32 * 2;
constexpr uint32_t CR_F32T = 32 * 32 * 4;
constexpr uint32_t CR_ROW = r2::ROW_WORDS * 4;
constexpr uint32_t CR_KTMAX = MRW_SLOTS;
constexpr uint32_t CR_ITEMS = RC_S * 2 * RC_C;
const auto cr_y_acc = TensorAccessor(cr_y_args, get_common_arg_val<uint32_t>(MRW_CA + 0), CR_ROW_BYTES);
const auto cr_r2_acc = TensorAccessor(cr_r2_args, get_common_arg_val<uint32_t>(MRW_CA + 1), CR_TB);
const auto cr_cnt_acc = TensorAccessor(cr_cnt_args, get_common_arg_val<uint32_t>(MRW_CA + 2), CR_ROW);
const auto cr_ltab_acc = TensorAccessor(cr_ltab_args, get_common_arg_val<uint32_t>(MRW_CA + 3), CR_ROW);
const auto cr_info_acc = TensorAccessor(cr_info_args, get_common_arg_val<uint32_t>(MRW_CA + 4), r2::INFO_WORDS * 4);
const auto cr_buf_acc = TensorAccessor(cr_buf_args, get_common_arg_val<uint32_t>(MRW_CA + 5), CR_TROW_BYTES);

CircularBuffer cr_cbx(cr_cb_x), cr_cbw(cr_cb_w), cr_cbm(cr_cb_meta), cr_cbs(cr_cb_scr);
cr_cbs.reserve_back(1);
const uint32_t cr_buf_l1 = cr_cbs.get_write_ptr();
constexpr uint32_t CR_BUF = CR_TB + CR_ROW;
constexpr uint32_t CR_ZERO_BYTES = CR_F32T > CR_ROW_BYTES ? CR_F32T : CR_ROW_BYTES;
constexpr uint32_t CR_ZERO_ROWS = CR_ZERO_BYTES / CR_ROW_BYTES;
const uint32_t cr_zero_l1 = cr_buf_l1 + 2 * CR_BUF;
const uint32_t cr_rows_l1 = cr_zero_l1 + CR_ZERO_BYTES;
const uint32_t cr_tok_l1 = cr_rows_l1 + 32 * R2_K * 4;
const uint32_t cr_wb_l1 = cr_tok_l1 + 32 * R2_K * 4;
const uint32_t cr_cnt_l1 = cr_wb_l1 + 32 * R2_K * 4;
const uint32_t cr_info_l1 = cr_cnt_l1 + IX_HL * IX_P * CR_ROW;
const uint32_t cr_list_l1 = cr_info_l1 + r2::INFO_WORDS * 4;
for (uint32_t i = 0; i < CR_ZERO_BYTES / 4; ++i) {
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cr_zero_l1)[i] = 0;
}
EX_STORE_FENCE();
const uint64_t cr_zero_noc = get_noc_addr(cr_zero_l1);
uint32_t* cr_rowsv = reinterpret_cast<uint32_t*>(cr_rows_l1);
uint32_t* cr_tokv = reinterpret_cast<uint32_t*>(cr_tok_l1);
uint32_t* cr_wbv = reinterpret_cast<uint32_t*>(cr_wb_l1);
const uint32_t* cr_cntv = reinterpret_cast<const uint32_t*>(cr_cnt_l1);
const uint32_t* cr_info = reinterpret_cast<const uint32_t*>(cr_info_l1);
uint32_t* cr_list = reinterpret_cast<uint32_t*>(cr_list_l1);  // token tile | item << 20, schedule order
uint32_t cr_count = 0;
for (uint32_t i = 0; i < CR_ITEMS; ++i) {
    const ring_rs::Item it = ring_rs::item<RC_S, RC_C, RC_TS, RC_HL>(r, i);
    uint32_t m0, m1;
#if RC_JOIN_K  // (joined expert core: only the steps from RC_JOIN_K, index after the combine cores)
    if (it.k < RC_JOIN_K) {
        continue;
    }
    ring_rs::core_range(it.m, RC_NC + me, RC_ITEM_NC(it.k), &m0, &m1);
#else
    ring_rs::core_range(it.m, me, RC_NC, &m0, &m1);
#endif
    for (uint32_t m = m0; m < m1; ++m) {
        cr_list[cr_count++] = ring_rs::token_tile<IX_T, RC_TS>(it, m) | (i << 20);
    }
}
ASSERT(cr_count <= RC_MAXT);
noc.async_read(cr_info_acc, CoreLocalMem<uint32_t>(cr_info_l1), r2::INFO_WORDS * 4, {.page_id = 0}, {});
for (uint32_t q = 0; q < IX_HL * IX_P; ++q) {
    noc.async_read(cr_cnt_acc, CoreLocalMem<uint32_t>(cr_cnt_l1 + q * CR_ROW), 256, {.page_id = q}, {});
}
const auto cr_issue = [&](uint32_t tt, uint32_t b) {
    const uint32_t h = tt / IX_T, t = tt % IX_T;
    const uint32_t bb = cr_buf_l1 + b * CR_BUF;
    noc.async_read(cr_r2_acc, CoreLocalMem<uint32_t>(bb), CR_TB, {.page_id = h * IX_T + t}, {});
    noc.async_read(cr_ltab_acc, CoreLocalMem<uint32_t>(bb + CR_TB), 256, {.page_id = tt}, {});
};
uint32_t cr_pre[r2::SLOTS];
uint32_t cr_rank[r2::SLOTS];
uint32_t cr_cur = 0xFFFFFFFFu;
uint32_t cr_ywaited = 0, cr_awaited[2] = {0, 0};
if (cr_count > 0) {
    cr_issue(cr_list[0] & 0xFFFFFu, 0);
}
noc.async_read_barrier();
invalidate_l1_cache();
R2_SYNC();
const uint32_t cr_own = cr_info[r2::I_CUTS + 3], cr_prevg = cr_info[r2::I_CUTS + 4];
uint32_t cr_k = 0;
auto cr_combine_hop = [&](uint32_t hop) {
    for (; cr_k < cr_count && (cr_list[cr_k] >> 20) / (2 * RC_C) == hop; ++cr_k) {
        const uint32_t tt = cr_list[cr_k] & 0xFFFFFu, i = cr_list[cr_k] >> 20, b = cr_k & 1;
        const bool has_sum = i >= 2 * RC_C;
        noc.async_read_barrier();  // this tile's routing (issued last round)
        invalidate_l1_cache();
        R2_SYNC();
        const uint32_t h = tt / IX_T, t = tt % IX_T, c = r2::chunk_of(t);
        if (h * IX_P + c != cr_cur) {
            for (uint32_t j = 0; j < r2::SLOTS; ++j) {
                uint32_t s = 0;
                for (uint32_t cc = 0; cc < c; ++cc) {
                    s += cr_cntv[(h * IX_P + cc) * r2::ROW_WORDS + j];
                }
                cr_pre[j] = s;
            }
            cr_cur = h * IX_P + c;
        }
        const uint32_t bb = cr_buf_l1 + b * CR_BUF;
        const uint16_t* rids = reinterpret_cast<const uint16_t*>(bb);
        const uint16_t* ws = rids + R2_K;
        const uint32_t* ltrow = reinterpret_cast<const uint32_t*>(bb + CR_TB);
        for (uint32_t j = 0; j < r2::SLOTS; ++j) {
            cr_rank[j] = cr_pre[j] + ltrow[j];
        }
        uint32_t npairs = 0;
        for (uint32_t ti = 0; ti < 32; ++ti) {
            const uint32_t base = (ti >> 4) * 512 + (ti & 15) * 16;
            for (uint32_t q = 0; q < R2_K; ++q) {
                const uint32_t w16 = ws[base + q];
                if (!r2::routed(w16)) {
                    continue;
                }
                const uint32_t id = r2::bf16_int(rids[base + q]);
                const uint32_t grp = id >> 5;
                uint32_t j;
                if (grp == cr_own) {
                    j = id & 31;
                } else if (grp == cr_prevg) {
                    j = 32 + (id & 31);
                } else {
                    continue;
                }
                const uint32_t g = h * r2::SLOTS + j;
                const bool in = cr_info[r2::I_COUNTS + g] > 0;
                const uint32_t rr = cr_info[r2::I_BASE + g] + cr_rank[j] - cr_info[r2::I_SKIP + g];
                cr_rank[j] = cr_rank[j] + 1;
                if (in && rr < CR_TABLE_ROWS) {
                    cr_rowsv[npairs] = rr;
                    cr_tokv[npairs] = ti;
                    cr_wbv[npairs] = w16 << 16;
                    ++npairs;
                }
            }
        }
        if (cr_k + 1 < cr_count) {
            cr_issue(cr_list[cr_k + 1] & 0xFFFFFu, b ^ 1);
        }
        const uint32_t kp = (npairs + 31) >> 5;
        const uint32_t kt = has_sum ? kp + 1 : (kp == 0 ? 1 : kp);
        cr_cbm.reserve_back(1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cr_cbm.get_write_ptr())[0] = kt;
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cr_cbm.get_write_ptr())[1] = i >= (RC_S - 1) * 2 * RC_C ? 1 : 0;
        EX_STORE_FENCE();
        cr_cbm.push_back(1);
        for (uint32_t z = 0; z < CR_ZERO_BYTES / 4; ++z) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cr_zero_l1)[z] = 0;
        }
        EX_STORE_FENCE();
        cr_cbw.reserve_back(CR_KTMAX);
        const uint32_t w_l1 = cr_cbw.get_write_ptr();
        for (uint32_t tq = 0; tq < kt; ++tq) {
            noc_async_read(cr_zero_noc, w_l1 + tq * CR_F32T, CR_F32T);
        }
        cr_cbx.reserve_back(kt * CR_DT);
        const uint32_t x_l1 = cr_cbx.get_write_ptr();
        const uint32_t x_lim = get_local_cb_interface(cr_cb_x).fifo_limit;
        const uint32_t x_size = get_local_cb_interface(cr_cb_x).fifo_size;
        const uint32_t kpairs = has_sum ? kp : kt;
        if (cr_ywaited < hop + 1) {  // every core's y of this hop written (the gate's count)
            volatile tt_l1_ptr uint32_t* yready =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_YREADY_SEM));
            do {
                invalidate_l1_cache();
            } while (*yready < hop + 1);
            cr_ywaited = hop + 1;
        }
        for (uint32_t tq = 0; tq < kpairs; ++tq) {
            uint32_t xs = x_l1 + tq * CR_DT * 2048;
            xs = xs >= x_lim ? xs - x_size : xs;
            const uint32_t j0 = tq * 32;
            const uint32_t j1 = npairs < j0 + 32 ? npairs : j0 + 32;
            for (uint32_t j = j0; j < j1; ++j) {
                noc.async_read(cr_y_acc, CoreLocalMem<uint32_t>(xs + (j - j0) * CR_ROW_BYTES), CR_ROW_BYTES,
                               {.page_id = cr_rowsv[j]}, {});  // fmt: skip
            }
            const uint32_t used = j1 > j0 ? j1 - j0 : 0;
            for (uint32_t rz = used; rz < 32; rz += CR_ZERO_ROWS) {
                const uint32_t nr = 32 - rz < CR_ZERO_ROWS ? 32 - rz : CR_ZERO_ROWS;
                noc_async_read(cr_zero_noc, xs + rz * CR_ROW_BYTES, nr * CR_ROW_BYTES);
            }
        }
        if (has_sum) {
            const uint32_t p = i % (2 * RC_C), dir = p < RC_C ? 0 : 1, pp = p - dir * RC_C;
            const uint32_t need = (i / (2 * RC_C) - 1) * RC_C + pp + 1;
            if (cr_awaited[dir] < need) {
                volatile tt_l1_ptr uint32_t* ra =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RC_READY_SEM + dir));
                do {
                    invalidate_l1_cache();
                } while (*ra < need);
                cr_awaited[dir] = need;
            }
            uint32_t xs = x_l1 + kp * CR_DT * 2048;
            xs = xs >= x_lim ? xs - x_size : xs;
            noc.async_read(cr_buf_acc, CoreLocalMem<uint32_t>(xs), CR_TROW_BYTES, {.page_id = tt}, {});
        }
        noc.async_read_barrier();
        for (uint32_t j = 0; j < npairs; ++j) {
            const uint32_t ti = cr_tokv[j], col = j & 31;
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + (j >> 5) * CR_F32T);
            wt[((ti >> 4) * 2 + (col >> 4)) * 256 + (ti & 15) * 16 + (col & 15)] = cr_wbv[j];
        }
        if (has_sum) {
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + kp * CR_F32T);
            for (uint32_t ti = 0; ti < 32; ++ti) {
                wt[((ti >> 4) * 2 + (ti >> 4)) * 256 + (ti & 15) * 16 + (ti & 15)] = 0x3F800000u;
            }
        }
        for (uint32_t tq = 0; tq < kt; ++tq) {
            cr_cbx.push_back(CR_DT);
        }
        EX_STORE_FENCE();
        cr_cbw.push_back(CR_KTMAX);
    }
};
