// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Lane sampling (dflash/batched.py _LaneSample, DFLASH_SAMPLE): the devices' top-K logits per row, all-gathered
// ([LROWS, D * K] FP32 values and FP32 device-local column indices, device d's in columns d K .. d K + K - 1) -> each
// row's temperature / top-k / top-p draw (sample_row.hpp: the integer math of argmax_merge.cpp SAMPLE) as a global
// token id in column 0 of the output tile ([ROWS, 1] FP32, the combine's format). Every device runs the same program
// on the same gathered data, so the result is replicated. One core per 32 output rows.
// Row r is (step i, user u) = (r / U, r % U); its draw uses user u's [seed, inv_temp Q16, top_k, top_p Q16] and the
// row's position pos_rows[r]. List row = output row - ROW0 (the drafter's LM head skips the first row tile: output
// rows below ROW0 are 0). SEED_SALT: the seed xor'ed with a salt (the drafter's draws: a stream of their own).
// LEV (the verify of drafter-sampled drafts, Leviathan et al. speculative sampling): row r = (i, u), i < B - 1, checks
// the draft at row r + U, d = enc[r + U] & 0xFFFFF (enc bit 20: a lookup draft). A lookup (one-hot) draft, the last
// row and greedy rows draw y from p as above (accept iff y == d: the one-hot rule). A drafter draft (sampled from q,
// the drafter's own top-32 at the same temperature / top-k / top-p: drafter list row r + U - DROW0) is accepted with
// probability min(1, p(d) / q(d)) (out: d); else out is a draw from the residual max(0, p - q) over p's kept tokens
// (never d). The device acceptance (batched.py _next_inputs: d == out) is unchanged.
// ENC_IN (DFLASH_SAMPLE_ENCIN, with LEV): no enc tensor; arg 7 is d_tok and arg 8 look ([1, 1, ROWS, 1] FP32 tiles):
// enc[x] = d_tok[x] | (look[x] >= 0) << 20 for this core's draft rows only (the 7 small ops that built enc, gone).
// MERGE (DFLASH_SAMPLE_MERGE): vals / idx (and the drafter's) are one tensor each (see build_lists); NCT counts
// devices.
//
// TREE_DRAFT (DFLASH_LANE_TREE, the drafter's draws; lane_tree.hpp): rows of steps 1 .. 3 also write a sibling drawn
// without the row's token in column 1 (b, a2', a3'; -1: none), step 1 the tree gate in column 2 (1: q's top weight
// below TREE_GATE / 65536 of its kept mass), step 2 a second draw b2 in column 2. The output is [ROWS, 32].
// LANE_TREE (with LEV, not ENC_IN; common arg 8: the block attention's user-major positions, LT_FLAG on a tree user's
// first word): a tree user's rows are tree nodes (pos: their logical positions): a node with two children takes
// rrs2x over them (q: the drafter list of its depth + 1), with one child lev_row, a leaf a plain draw.
//
// runtime args: [rt, r_lo, r_hi] (this core's rows r_lo .. r_hi - 1 of output row tile rt: several cores per tile,
// each writing only its rows' face rows of the output tile); common runtime args: [vals, idx, pos_rows, params, out (,
// drafter vals, drafter idx, enc)] compile-time args: [NCT, U, PER_DEV, VOCAB, ROWS, K, cb, B, ROW0, DROW0, LROWS,
// DLROWS, accessors (vals, idx, pos_rows, params, out (, drafter vals, drafter idx, enc))]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
// signed order key (16-bit BF16 order key) -> the value in Q8 fixed point (integer only; as argmax_merge.cpp)
inline int32_t key_q8(int32_t key) {
    const uint32_t b = static_cast<uint32_t>(key < 0 ? (key ^ 0x7FFF) : key) & 0xFFFF;
    const int32_t e = (b >> 7) & 0xFF;
    if (e == 0) {
        return 0;
    }
    const int32_t m = (b & 0x7F) | 0x80;
    const int32_t sh = e - 126;
    const int32_t v = sh >= 0 ? (m << (sh > 22 ? 22 : sh)) : (sh < -8 ? 0 : (m >> -sh));
    return (b & 0x8000) ? -v : v;
}

// FP32 bits -> the signed 16-bit BF16 order key (argmax_merge.cpp's key format: positive values keep their BF16 bits,
// negative ones flip the magnitude bits; -0.0 keys as +0.0)
inline int32_t order_key(uint32_t bits) {
    uint32_t b = bits >> 16;
    if ((b & 0x7FFF) == 0) {
        b = 0;
    }
    int32_t k = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(b)));
    return k < 0 ? (k ^ 0x7FFF) : k;
}
}  // namespace

#include "sample_row.hpp"
#if defined(TREE_DRAFT) || defined(LANE_TREE)
#include "lane_tree.hpp"
#endif

#ifndef SEED_SALT
#define SEED_SALT 0u
#endif

namespace {
constexpr uint32_t ftile = 4096;  // FP32 tile

// stream list row tile lt's nct column tiles (values at vb, indices at ib, one pair at a time) into per-row top-32
// lists lst[slot] ([key, id] x 32, sorted) for the tile rows r with slot = want(r) >= 0
template <typename SV, typename SI, typename W>
inline void build_lists(const SV& s_v, const SI& s_i, uint32_t lt, uint32_t nct, uint32_t k_dev, uint32_t per_dev,
                        uint32_t vocab, uint32_t vb, uint32_t ib, volatile tt_l1_ptr uint32_t* lst, uint32_t* cnt,
                        W want) {
    const volatile tt_l1_ptr uint32_t* V = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vb);
    const volatile tt_l1_ptr float* I = reinterpret_cast<volatile tt_l1_ptr float*>(ib);
    for (uint32_t ct = 0; ct < nct; ++ct) {
#ifdef MERGE  // (one [LROWS, 2 D K] tensor: device d's values in tile column 2 d, its indices in 2 d + 1; s_i == s_v)
        noc_async_read_tile((lt * nct + ct) * 2, s_v, vb);
        noc_async_read_tile((lt * nct + ct) * 2 + 1, s_i, ib);
#else
        noc_async_read_tile(lt * nct + ct, s_v, vb);
        noc_async_read_tile(lt * nct + ct, s_i, ib);
#endif
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 32; ++r) {
            const int32_t slot = want(r);
            if (slot < 0) {
                continue;
            }
            volatile tt_l1_ptr uint32_t* L = lst + slot * 64;
            uint32_t m = cnt[slot];
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t o = ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16;
                const uint32_t col = ct * 32 + c;
                const uint32_t lid = static_cast<uint32_t>(I[o]);
                const uint32_t gid = lid + (col / k_dev) * per_dev;
                if (lid >= per_dev || gid >= vocab) {
                    continue;  // (the topk's -inf padding, padded vocabulary columns: no candidate)
                }
                const int32_t key = order_key(V[o]);
                if (m == 32) {
                    const int32_t lk = static_cast<int32_t>(L[62]);
                    if (!(key > lk || (key == lk && gid < L[63]))) {
                        continue;
                    }
                }
                uint32_t p = m < 32 ? m++ : 31;
                while (p > 0) {
                    const int32_t pk = static_cast<int32_t>(L[2 * p - 2]);
                    if (!(key > pk || (key == pk && gid < L[2 * p - 1]))) {
                        break;
                    }
                    L[2 * p] = L[2 * p - 2];
                    L[2 * p + 1] = L[2 * p - 1];
                    --p;
                }
                L[2 * p] = static_cast<uint32_t>(key);
                L[2 * p + 1] = gid;
            }
            cnt[slot] = m;
        }
    }
}

}  // namespace

void kernel_main() {
    const uint32_t rt = get_arg_val<uint32_t>(0);
    const uint32_t r_lo = get_arg_val<uint32_t>(1);
    const uint32_t r_hi = get_arg_val<uint32_t>(2);
    const uint32_t vals_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t prm_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(4);
    constexpr uint32_t NCT = get_compile_time_arg_val(0);  // gathered width in tiles (D * K / 32)
    constexpr uint32_t U = get_compile_time_arg_val(1);
    constexpr uint32_t PER_DEV = get_compile_time_arg_val(2);
    constexpr uint32_t VOCAB = get_compile_time_arg_val(3);
    constexpr uint32_t ROWS = get_compile_time_arg_val(4);
    constexpr uint32_t K = get_compile_time_arg_val(5);  // candidates per device
    constexpr uint32_t cb = get_compile_time_arg_val(6);
    constexpr uint32_t B = get_compile_time_arg_val(7);
    constexpr uint32_t ROW0 = get_compile_time_arg_val(8);   // the list's first output row (a multiple of 32)
    constexpr uint32_t DROW0 = get_compile_time_arg_val(9);  // (LEV) the drafter list's first output row
    constexpr uint32_t LROWS = get_compile_time_arg_val(10);
    constexpr uint32_t DLROWS = get_compile_time_arg_val(11);
    constexpr auto v_args = TensorAccessorArgs<12>();
    constexpr auto i_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr uint32_t POS_B = (ROWS * 4 + 63) / 64 * 64;
    constexpr uint32_t PRM_B = (U * 16 + 63) / 64 * 64;
    const auto s_v = TensorAccessor(v_args, vals_addr, ftile);
    const auto s_i = TensorAccessor(i_args, idx_addr, ftile);
    const auto s_p = TensorAccessor(p_args, pos_addr, ROWS * 4);
    const auto s_q = TensorAccessor(q_args, prm_addr, U * 16);
    const auto s_o = TensorAccessor(o_args, out_addr, ftile);

    // L1: [vals tile | idx tile | positions | params | output tile | lists 32 x top-32 [key, id] | top-32 keys, ids,
    // weights (| LEV: enc | drafter lists | drafter top-32 keys, ids, weights)]
    cb_reserve_back(cb, 1);
    const uint32_t base = (get_write_ptr(cb) + 63) & ~63u;  // (64-aligned: the output face-row writes)
    const uint32_t vb = base, ib = vb + ftile, pb = ib + ftile, qb = pb + POS_B, ob = qb + PRM_B;
    const uint32_t lb = ob + ftile, tb = lb + 32 * 32 * 8;
    noc_async_read(s_p.get_noc_addr(0), pb, ROWS * 4);
    noc_async_read(s_q.get_noc_addr(0), qb, U * 16);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
    for (uint32_t r = r_lo; r < r_hi; ++r) {  // (this core's rows' face rows: faces 2 (r / 16) and 2 (r / 16) + 1)
        for (uint32_t j = 0; j < 16; ++j) {
            out[(r / 16) * 512 + (r % 16) * 16 + j] = 0;
            out[(r / 16) * 512 + 256 + (r % 16) * 16 + j] = 0;
        }
    }
    const volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pb);
    const volatile tt_l1_ptr uint32_t* prm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qb);
    volatile tt_l1_ptr uint32_t* lst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb);
    volatile tt_l1_ptr int32_t* tkey = reinterpret_cast<volatile tt_l1_ptr int32_t*>(tb);
    volatile tt_l1_ptr uint32_t* tid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb + 128);
    volatile tt_l1_ptr uint32_t* tw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb + 256);
#ifdef LEV
    tt_l1_ptr uint64_t* pk = reinterpret_cast<tt_l1_ptr uint64_t*>(tb + 384 + POS_B + 32 * 32 * 8 + 384);  // (after qtb)
    tt_l1_ptr uint32_t* qh = reinterpret_cast<tt_l1_ptr uint32_t*>(tb + 384 + POS_B + 32 * 32 * 8 + 384 + 256);  // (lev_row QH)
#else
    tt_l1_ptr uint64_t* pk = reinterpret_cast<tt_l1_ptr uint64_t*>(tb + 384);  // (sample_row.hpp row_weights P)
#endif
    volatile tt_l1_ptr float* of = reinterpret_cast<volatile tt_l1_ptr float*>(ob);
    noc_async_read_barrier();
    invalidate_l1_cache();

    if (rt * 32 >= ROW0) {
        const uint32_t lt = (rt * 32 - ROW0) / 32;  // the list row tile
        uint32_t cnt[32];
        for (uint32_t r = 0; r < 32; ++r) {
            cnt[r] = 0;
        }
        build_lists(s_v, s_i, lt, NCT, K, PER_DEV, VOCAB, vb, ib, lst, cnt, [&](uint32_t r) -> int32_t {
            return (r >= r_lo && r < r_hi && lt * 32 + r < LROWS) ? static_cast<int32_t>(r) : -1;
        });
#ifdef LEV
        const uint32_t dvals_addr = get_common_arg_val<uint32_t>(5);
        const uint32_t didx_addr = get_common_arg_val<uint32_t>(6);
        const uint32_t enc_addr = get_common_arg_val<uint32_t>(7);
        constexpr auto dv_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
        constexpr auto di_args = TensorAccessorArgs<dv_args.next_compile_time_args_offset()>();
        constexpr auto e_args = TensorAccessorArgs<di_args.next_compile_time_args_offset()>();
        const auto s_dv = TensorAccessor(dv_args, dvals_addr, ftile);
        const auto s_di = TensorAccessor(di_args, didx_addr, ftile);
        const uint32_t eb = tb + 384, db = eb + POS_B, qtb = db + 32 * 32 * 8;
        const uint32_t d_lo = rt * 32 + r_lo + U, d_hi = rt * 32 + r_hi - 1 + U;
#ifdef ENC_IN
        // this core's draft rows d_lo .. d_hi (< ROWS): each row's column-0 face row (64 B) of d_tok and look, into the
        // (free until the drafter lists) vals / idx tiles; enc words at eb[x - d_lo]
        const uint32_t look_addr = get_common_arg_val<uint32_t>(8);
        constexpr auto l_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
        const auto s_dt = TensorAccessor(e_args, enc_addr, ftile);
        const auto s_lk = TensorAccessor(l_args, look_addr, ftile);
        const uint32_t e_hi = d_hi < ROWS ? d_hi : ROWS - 1;
        for (uint32_t x = d_lo; x <= e_hi; ++x) {
            const uint32_t off = ((x % 32) / 16) * 2048 + (x % 16) * 64;
            noc_async_read(s_dt.get_noc_addr(x / 32) + off, vb + (x - d_lo) * 64, 64);
            noc_async_read(s_lk.get_noc_addr(x / 32) + off, ib + (x - d_lo) * 64, 64);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* encw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb);
        for (uint32_t x = d_lo; x <= e_hi; ++x) {
            const float d = reinterpret_cast<volatile tt_l1_ptr float*>(vb + (x - d_lo) * 64)[0];
            const uint32_t lb_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ib + (x - d_lo) * 64)[0];
            const uint32_t flag = ((lb_ >> 31) == 0 || (lb_ & 0x7FFFFFFFu) == 0) ? 1u : 0u;  // (look >= 0.0)
            encw[x - d_lo] = (static_cast<uint32_t>(d) & 0xFFFFFu) | (flag << 20);
        }
        const volatile tt_l1_ptr uint32_t* enc = encw - d_lo;  // (indexed by output row, d_lo .. e_hi only)
#else
        const auto s_e = TensorAccessor(e_args, enc_addr, ROWS * 4);
        noc_async_read(s_e.get_noc_addr(0), eb, ROWS * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* enc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb);
#endif
        volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(db);
        volatile tt_l1_ptr int32_t* qkey = reinterpret_cast<volatile tt_l1_ptr int32_t*>(qtb);
        volatile tt_l1_ptr uint32_t* qid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qtb + 128);
        volatile tt_l1_ptr uint32_t* qw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qtb + 256);
        // the drafter lists of this tile's rows' drafts (output rows r + U: drafter list rows r + U - DROW0, <= 2
        // row tiles); only drafter-sampled drafts of rows i < B - 1
        uint32_t dcnt[32];
        for (uint32_t r = 0; r < 32; ++r) {
            dcnt[r] = 0;
        }
#ifdef LANE_TREE
#ifdef ENC_IN
#error "LANE_TREE: the enc tensor form only"
#endif
        // the tree flags: the block attention's user-major positions (LT_FLAG on a tree user's first word)
        const uint32_t fl_addr = get_common_arg_val<uint32_t>(8);
        constexpr auto f_args = TensorAccessorArgs<e_args.next_compile_time_args_offset()>();
        const uint32_t fb = qtb + 384 + 256 + 512;  // (after pk, qh)
        noc_async_read(TensorAccessor(f_args, fl_addr, ROWS * 4).get_noc_addr(0), fb, ROWS * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fb);
        auto tflag = [&](uint32_t uu) -> bool { return (fl[8 * uu] & LT_FLAG) != 0; };
        // each row's drafter list row (-1: none): a chain row's next row (a drafter-sampled draft), a tree node's
        // children's step (depth + 1); rows sharing one are built once (owner) and copied
        int32_t dsl[32];
        uint32_t own[32];
        int32_t dmin = 0x7FFFFFFF, dmax = -1;
        for (uint32_t r = 0; r < 32; ++r) {
            dsl[r] = -1;
            own[r] = r;
            const uint32_t row = rt * 32 + r;
            if (r < r_lo || r >= r_hi || row >= ROWS) {
                continue;
            }
            const uint32_t uu = row % U, ss = row / U;
            int32_t d = -1;
            if (tflag(uu) && ss < 8) {
                d = LT_C1[ss] == 0xFF ? -1 : static_cast<int32_t>((LT_DEPTH[ss] + 1) * U + uu);
            } else if (ss < B - 1 && ((enc[row + U] >> 20) & 1) == 0) {
                d = static_cast<int32_t>(row + U);
            }
            if (d < static_cast<int32_t>(DROW0) || d >= static_cast<int32_t>(DROW0 + DLROWS)) {
                d = -1;
            }
            dsl[r] = d;
            if (d >= 0) {
                for (uint32_t r2 = r_lo; r2 < r; ++r2) {
                    if (dsl[r2] == d) {
                        own[r] = r2;
                        break;
                    }
                }
                dmin = d < dmin ? d : dmin;
                dmax = d > dmax ? d : dmax;
            }
        }
        if (dmax >= 0) {
            for (uint32_t t = (dmin - DROW0) / 32; t <= (dmax - DROW0) / 32; ++t) {
                bool any = false;
                for (uint32_t r = r_lo; r < r_hi; ++r) {
                    any = any || (dsl[r] >= 0 && (static_cast<uint32_t>(dsl[r]) - DROW0) / 32 == t);
                }
                if (!any) {
                    continue;
                }
                build_lists(s_dv, s_di, t, NCT, K, PER_DEV, VOCAB, vb, ib, dl, dcnt, [&](uint32_t rr) -> int32_t {
                    const int32_t orow = static_cast<int32_t>(DROW0 + t * 32 + rr);
                    for (uint32_t r = r_lo; r < r_hi; ++r) {
                        if (dsl[r] == orow && own[r] == r) {
                            return static_cast<int32_t>(r);
                        }
                    }
                    return -1;
                });
            }
            for (uint32_t r = r_lo; r < r_hi; ++r) {
                if (dsl[r] >= 0 && own[r] != r) {
                    for (uint32_t w = 0; w < 64; ++w) {
                        dl[r * 64 + w] = dl[own[r] * 64 + w];
                    }
                    dcnt[r] = dcnt[own[r]];
                }
            }
        }
        if (false) {
#else
        if (d_hi >= DROW0) {
#endif
            const uint32_t t0 = d_lo < DROW0 ? 0 : (d_lo - DROW0) / 32, t1 = (d_hi - DROW0) / 32;
            for (uint32_t t = t0; t <= t1 && t * 32 < DLROWS; ++t) {
                build_lists(s_dv, s_di, t, NCT, K, PER_DEV, VOCAB, vb, ib, dl, dcnt, [&](uint32_t r) -> int32_t {
                    const uint32_t orow = DROW0 + t * 32 + r;  // the drafter list row's output row
                    if (orow < d_lo || orow > d_hi || orow >= ROWS || t * 32 + r >= DLROWS) {
                        return -1;
                    }
                    const uint32_t s = orow - (rt * 32 + U);  // (this tile's row s drafts at orow)
                    const uint32_t row = rt * 32 + s;
                    return (row / U < B - 1 && ((enc[orow] >> 20) & 1) == 0) ? static_cast<int32_t>(s) : -1;
                });
            }
        }
#endif
        for (uint32_t r = r_lo; r < r_hi; ++r) {
            const uint32_t row = rt * 32 + r;
            if (row >= ROWS || lt * 32 + r >= LROWS) {
                break;
            }
            const uint32_t u = 4 * (row % U);
            const uint32_t seed = prm[u] ^ SEED_SALT;
            uint32_t total = 0;
            const uint32_t keep =
                row_weights(lst + r * 64, cnt[r], MAIN_INV(prm[u + 1]), prm[u + 2], prm[u + 3], tkey, tid, tw, total, pk);
            uint32_t tok = keep == 0 ? 0u : tid[0];
#ifdef LEV
            const uint32_t drow = row + U;
            const bool lev = keep > 1 && row / U < B - 1 && ((enc[drow] >> 20) & 1) == 0 && dcnt[r] > 0;
#else
            constexpr bool lev = false;
#endif
            if (keep > 1 && !lev) {
                tok = pick(tid, tw, keep, total, draw_u(seed, pos[row]));
            }
#ifdef LEV
#ifdef LANE_TREE
            const uint32_t tu = row % U, ts = row / U;
            if (tflag(tu) && ts < 8) {  // (a tree node: its own rule, no chain LEV)
                if (keep <= 1) {
                } else if (LT_C1[ts] != 0xFF && dcnt[r] > 0) {
                    uint32_t qtot = 0;
                    const uint32_t qk = row_weights(
                        dl + r * 64, dcnt[r], LEVQ_INV(prm[u + 1]), prm[u + 2], prm[u + 3], qkey, qid, qw, qtot, pk);
                    const uint32_t c1 = enc[LT_C1[ts] * U + tu] & 0xFFFFFu;
                    tok = LT_C2[ts] == 0xFF ? lev_row(tid, tw, keep, total, qid, qw, qk, qtot, c1, seed, pos[row], qh)
                                            : rrs2x(
                                                  tid,
                                                  tw,
                                                  keep,
                                                  total,
                                                  qid,
                                                  qw,
                                                  qk,
                                                  qtot,
                                                  c1,
                                                  enc[LT_C2[ts] * U + tu] & 0xFFFFFu,
                                                  seed,
                                                  pos[row],
                                                  qh);
                } else if (lev) {  // (a leaf: a plain draw; with !lev it was drawn above)
                    tok = pick(tid, tw, keep, total, draw_u(seed, pos[row]));
                }
            } else
#endif
                if (lev) {
                uint32_t qtot = 0;
                const uint32_t qk =
                    row_weights(dl + r * 64, dcnt[r], LEVQ_INV(prm[u + 1]), prm[u + 2], prm[u + 3], qkey, qid, qw, qtot, pk);
                tok = lev_row(tid, tw, keep, total, qid, qw, qk, qtot, enc[drow] & 0xFFFFFu, seed, pos[row], qh);
            }
#endif
            of[(r / 16) * 512 + (r % 16) * 16] = static_cast<float>(tok);
#ifdef TREE_DRAFT
            {
                const uint32_t ts = row / U;
                float c1 = -1.0f, c2 = 0.0f;
                if (ts >= 1 && ts <= 3 && keep > 1) {
                    const uint32_t sib = pick_excl(tid, tw, keep, total, tok, draw_u(seed ^ LT_SIB_SALT, pos[row]));
                    c1 = sib == 0xFFFFFFFFu ? -1.0f : static_cast<float>(sib);
                    if (ts == 1) {
                        c2 = (static_cast<uint64_t>(tw[0]) << 16) < static_cast<uint64_t>(TREE_GATE) * total ? 1.0f
                                                                                                             : 0.0f;
                    } else if (ts == 2) {
                        c2 = static_cast<float>(pick(tid, tw, keep, total, draw_u(seed ^ LT_B2_SALT, pos[row])));
                    }
                } else if (ts == 2) {
                    c2 = static_cast<float>(tok);  // (one kept token: b2 is it)
                }
                of[(r / 16) * 512 + (r % 16) * 16 + 1] = c1;
                of[(r / 16) * 512 + (r % 16) * 16 + 2] = c2;
            }
#endif
        }
    }
    for (uint32_t r = r_lo; r < r_hi; ++r) {
        const uint32_t off = (r / 16) * 2048 + (r % 16) * 64;
        noc_async_write(ob + off, s_o.get_noc_addr(rt) + off, 64);
        noc_async_write(ob + off + 1024, s_o.get_noc_addr(rt) + off + 1024, 64);
    }
    noc_async_write_barrier();
}
