// SPDX-License-Identifier: Apache-2.0
// Sparse MQA (DSA) decode stage, one program per chip (caches replicated on every chip; this chip's 4 q heads).
//
// Cores: user groups of G cores (a rectangle of GX x G/GX), one group per user of the batch. Core g of a group owns
// the user's 32-key groups j with j % G == g (interleaved, so selected keys spread evenly over the cores).
// Per core and step:
//   NCRISC  constants (group leader reads + multicasts), meta (position, page table), input tiles, cache reads:
//           indexer-key tiles of its groups, then the K|V rows of its selected keys (1 KB gathers).
//   TRISC   q placement (P_m x q), score tiles (8 key groups x 4 heads per matmul output tile, relu, weighted head sum
//           by a second matmul: 1024 scores per fp32 tile), owner's in-place key-tile patch, flash attention over its
//           selected rows (online softmax), rescale to the group max, combiner: Sel x stacked partials, normalize.
//   BRISC   cache appends (K|V row, patched key tile), 16-bit radix select of the global top-2048 with the group
//           (two 8-bit histogram rounds merged by slices over the NoC, a tie-quota round), selected list, max
//           exchange, partial sends to the combiners, combiner output writes.
// Selection: exact top-2048 of the scores rounded to 16 bits (bf16-truncated order key); ties at the threshold are
// taken in core order. Positions t < 2048: every position 0..t (dense), no scoring.
#include "../../fused/kernels/fused_common.hpp"
#include "mqa_decode_common.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#endif

using namespace mqa;

constexpr uint32_t G = get_named_compile_time_arg_val("G");
constexpr uint32_t GX = get_named_compile_time_arg_val("GX");
constexpr uint32_t BS = get_named_compile_time_arg_val("BS");
constexpr uint32_t TPB = BS / 32;
constexpr uint32_t NSC = get_named_compile_time_arg_val("NSC");        // score tiles capacity per core
constexpr uint32_t SELCAP = get_named_compile_time_arg_val("SELCAP");  // selected-list capacity per core
constexpr uint32_t NDT = get_named_compile_time_arg_val("NDT");        // d tiles per combiner core
constexpr uint32_t SROWS = get_named_compile_time_arg_val("SROWS");    // stack rows (max(32, 4G))
constexpr uint32_t KEYCAP = get_named_compile_time_arg_val("KEYCAP");  // 16-bit keys capacity per core (debug dump)
constexpr uint32_t cb_const = get_named_compile_time_arg_val("cb_const");
constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");
constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
constexpr uint32_t cb_meta2 = get_named_compile_time_arg_val("cb_meta2");
constexpr uint32_t cb_qsel = get_named_compile_time_arg_val("cb_qsel");
constexpr uint32_t cb_wsel = get_named_compile_time_arg_val("cb_wsel");
constexpr uint32_t cb_tmp = get_named_compile_time_arg_val("cb_tmp");
constexpr uint32_t cb_kidx = get_named_compile_time_arg_val("cb_kidx");
constexpr uint32_t cb_kold = get_named_compile_time_arg_val("cb_kold");
constexpr uint32_t cb_patched = get_named_compile_time_arg_val("cb_patched");
constexpr uint32_t cb_relu = get_named_compile_time_arg_val("cb_relu");
constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
constexpr uint32_t cb_kvrm = get_named_compile_time_arg_val("cb_kvrm");
constexpr uint32_t cb_kv = get_named_compile_time_arg_val("cb_kv");
constexpr uint32_t cb_amask = get_named_compile_time_arg_val("cb_amask");
constexpr uint32_t cb_s = get_named_compile_time_arg_val("cb_s");
constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");
constexpr uint32_t cb_m = get_named_compile_time_arg_val("cb_m");
constexpr uint32_t cb_l = get_named_compile_time_arg_val("cb_l");
constexpr uint32_t cb_cm = get_named_compile_time_arg_val("cb_cm");
constexpr uint32_t cb_corr = get_named_compile_time_arg_val("cb_corr");
constexpr uint32_t cb_rs = get_named_compile_time_arg_val("cb_rs");
constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");
constexpr uint32_t cb_mx = get_named_compile_time_arg_val("cb_mx");
constexpr uint32_t cb_M = get_named_compile_time_arg_val("cb_M");
constexpr uint32_t cb_ofin = get_named_compile_time_arg_val("cb_ofin");
constexpr uint32_t cb_stackrm = get_named_compile_time_arg_val("cb_stackrm");
constexpr uint32_t cb_stack = get_named_compile_time_arg_val("cb_stack");
constexpr uint32_t cb_cout = get_named_compile_time_arg_val("cb_cout");
// DM-only buffers: one CB (same L1 address on every core), byte offsets
constexpr uint32_t cb_dm = get_named_compile_time_arg_val("cb_dm");
constexpr uint32_t o_pt = get_named_compile_time_arg_val("o_pt");
constexpr uint32_t o_xchg = get_named_compile_time_arg_val("o_xchg");
constexpr uint32_t o_keys = get_named_compile_time_arg_val("o_keys");
constexpr uint32_t o_sel = get_named_compile_time_arg_val("o_sel");
constexpr uint32_t o_stage = get_named_compile_time_arg_val("o_stage");
// semaphores
constexpr uint32_t s_const = get_named_compile_time_arg_val("s_const");
constexpr uint32_t s_in = get_named_compile_time_arg_val("s_in");
constexpr uint32_t s_merged = get_named_compile_time_arg_val("s_merged");
constexpr uint32_t s_ties = get_named_compile_time_arg_val("s_ties");
constexpr uint32_t s_mx = get_named_compile_time_arg_val("s_mx");
constexpr uint32_t s_comb = get_named_compile_time_arg_val("s_comb");
constexpr uint32_t s_meta = get_named_compile_time_arg_val("s_meta");
constexpr uint32_t s_patch = get_named_compile_time_arg_val("s_patch");
constexpr uint32_t s_sel = get_named_compile_time_arg_val("s_sel");

// common runtime args
enum : uint32_t {
    A_IDX = 0, A_KV, A_PT, A_PTB, A_POS, A_Q, A_QI, A_WI, A_KVNEW, A_KINEW, A_OUT, A_CONST, A_DBG, A_DBGK, A_NCOMMON
};
// per-core runtime args: u, g, rect x0 y0 x1 y1 (virtual, NOC0 order), then G peers (x | y << 16)
enum : uint32_t { P_U = 0, P_G, P_RX0, P_RY0, P_RX1, P_RY1, P_PEERS };

#if NC_DM
FORCE_INLINE uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t parg(uint32_t i) { return get_arg_val<uint32_t>(i); }
FORCE_INLINE volatile tt_l1_ptr uint32_t* L1W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
FORCE_INLINE volatile tt_l1_ptr uint16_t* L1H(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a); }
FORCE_INLINE uint32_t base_of(uint32_t cb) { return ncf::cb_base(cb); }
FORCE_INLINE uint64_t peer_addr(uint32_t s, uint32_t addr) {
    const uint32_t xy = parg(P_PEERS + s);
    return get_noc_addr(xy & 0xFFFF, xy >> 16, addr);
}
FORCE_INLINE uint64_t rect_mcast(uint32_t addr) {
    return ncf::mcast_addr(parg(P_RX0), parg(P_RY0), parg(P_RX1), parg(P_RY1), addr);
}
// face-layout byte offset of element (r, c) in a 32x32 tile of `esz`-byte elements
FORCE_INLINE uint32_t tofs(uint32_t r, uint32_t c, uint32_t esz) {
    return ((((r >> 4) << 1) + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)) * esz;
}
// copy 16 bf16 (32 B) from src to a face row of a bf16 tile, scaled by 2^-shift (exact exponent shift)
FORCE_INLINE void put16(uint32_t dst, uint32_t src, uint32_t shift) {
    volatile tt_l1_ptr uint16_t* d = L1H(dst);
    volatile tt_l1_ptr uint16_t* s = L1H(src);
    for (uint32_t i = 0; i < 16; ++i) {
        uint16_t v = s[i];
        if (shift) {
            const uint32_t e = (v >> 7) & 0xFF;
            v = (e <= shift || e == 0xFF) ? (e == 0xFF ? v : (uint16_t)(v & 0x8000)) : (uint16_t)(v - (shift << 7));
        }
        d[i] = v;
    }
}
// local L1 -> L1 copy through the NoC
FORCE_INLINE void l1copy(uint32_t dst, uint32_t src, uint32_t bytes) {
    noc_async_read(get_noc_addr(my_x[noc_index], my_y[noc_index], src), dst, bytes);
}
#endif

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));

#if defined(COMPILE_FOR_NCRISC)
    // =============================================================== NCRISC: reads
    const uint32_t u = parg(P_U), g = parg(P_G);
    tr.mark(1);
    // ---- constants: group leader reads them and multicasts to the group rectangle
    cb_reserve_back(cb_const, N_CONST);
    const uint32_t cbase = get_write_ptr(cb_const);
    {
        const InterleavedAddrGen<true> cg{.bank_base_address = carg(A_CONST), .page_size = 2048};
        if (g == 0) {
            for (uint32_t i = 0; i < N_CONST; ++i) {
                noc_async_read(cg.get_noc_addr(i), cbase + i * 2048, 2048);
            }
            noc_async_read_barrier();
            if (G > 1) {
                noc_async_write_multicast(cbase, rect_mcast(cbase), N_CONST * 2048, G - 1);
                noc_async_write_barrier();
                noc_semaphore_inc_multicast(rect_mcast(get_semaphore(s_const)), 1, G - 1);
                noc_async_atomic_barrier();
            }
        } else {
            noc_semaphore_wait(L1W(get_semaphore(s_const)), 1);
        }
    }
    cb_push_back(cb_const, N_CONST);
    const uint32_t zero_tile = cbase + K_ZERO * 2048;

    // ---- position and page table
    const uint32_t stage = (base_of(cb_dm) + o_stage);
    {
        const InterleavedAddrGen<true> pg{.bank_base_address = carg(A_POS), .page_size = 128};
        noc_async_read(pg.get_noc_addr(0), stage, 128);
        const uint32_t ptb = carg(A_PTB);
        const InterleavedAddrGen<true> ptg{.bank_base_address = carg(A_PT), .page_size = ptb};
        noc_async_read(ptg.get_noc_addr(u), (base_of(cb_dm) + o_pt), ptb);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* pt = L1W((base_of(cb_dm) + o_pt));
    const uint32_t t = L1W(stage)[u];
    const uint32_t jlast = t >> 5;
    const uint32_t dense = (t + 1 <= TOPK) ? 1 : 0;
    const uint32_t owner = (jlast % G == g) ? 1 : 0;
    const uint32_t ngroups = (jlast >= g) ? (jlast - g) / G + 1 : 0;
    const uint32_t npush = dense ? 0 : (ngroups + 7) / 8;  // pushes of 8 key groups
    {
        cb_reserve_back(cb_meta, 1);
        volatile tt_l1_ptr uint32_t* mt = L1W(get_write_ptr(cb_meta));
        volatile tt_l1_ptr uint32_t* mb = L1W((base_of(cb_dm) + o_xchg) + 4 * X_META);
        const uint32_t vals[6] = {ngroups, dense, owner, t, jlast, npush};
        for (uint32_t i = 0; i < 6; ++i) {
            mt[i] = vals[i];
            mb[i] = vals[i];
        }
        cb_push_back(cb_meta, 1);
        *L1W(get_semaphore(s_meta)) = 1;  // BRISC may read the meta copy
    }
    tr.mark(2);

    // ---- input tiles (bf16): zero them, then place the rows
    cb_reserve_back(cb_in, N_IN);
    const uint32_t ib = get_write_ptr(cb_in);
    for (uint32_t i = 0; i < N_IN; ++i) {
        l1copy(ib + i * 2048, zero_tile, 2048);
    }
    {  // (the barrier below also covers the zero copies)
        // stage: q [4 x 256] (2 KB) | qI [4 x 128] (1 KB) | w (64 B) | kI_t (256 B)
        const InterleavedAddrGen<true> qg{.bank_base_address = carg(A_Q), .page_size = 2048};
        const InterleavedAddrGen<true> qig{.bank_base_address = carg(A_QI), .page_size = 1024};
        const InterleavedAddrGen<true> wg{.bank_base_address = carg(A_WI), .page_size = 64};
        const InterleavedAddrGen<true> kg{.bank_base_address = carg(A_KINEW), .page_size = 256};
        noc_async_read(qg.get_noc_addr(u), stage, 2048);
        noc_async_read(qig.get_noc_addr(u), stage + 2048, 1024);
        noc_async_read(wg.get_noc_addr(u), stage + 3072, 64);
        if (owner) {
            noc_async_read(kg.get_noc_addr(u), stage + 3136, 256);
        }
        noc_async_read_barrier();
    }
    for (uint32_t h = 0; h < 4; ++h) {
        for (uint32_t k = 0; k < 4; ++k) {  // indexer q
            const uint32_t src = stage + 2048 + (h * 128 + k * 32) * 2;
            put16(ib + (I_QT + k) * 2048 + tofs(h, 0, 2), src, 0);
            put16(ib + (I_QT + k) * 2048 + tofs(h, 16, 2), src + 32, 0);
        }
        for (uint32_t k = 0; k < 8; ++k) {  // attention q, scaled by 1/16 (head_dim^-0.5)
            const uint32_t src = stage + (h * 256 + k * 32) * 2;
            put16(ib + (I_QA + k) * 2048 + tofs(h, 0, 2), src, 4);
            put16(ib + (I_QA + k) * 2048 + tofs(h, 16, 2), src + 32, 4);
        }
        L1H(ib + I_WT * 2048 + tofs(0, h, 2))[0] = L1H(stage + 3072)[h];
    }
    const uint32_t r_new = t & 31;
    if (owner) {
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t src = stage + 3136 + k * 64;
            put16(ib + (I_KNEW + k) * 2048 + tofs(r_new, 0, 2), src, 0);
            put16(ib + (I_KNEW + k) * 2048 + tofs(r_new, 16, 2), src + 32, 0);
        }
        for (uint32_t r = 0; r < r_new; ++r) {
            for (uint32_t c = 0; c < 32; c += 16) {
                volatile tt_l1_ptr uint32_t* d = L1W(ib + I_KEEP * 2048 + tofs(r, c, 2));
                for (uint32_t i = 0; i < 8; ++i) {
                    d[i] = 0x3F803F80u;
                }
            }
        }
    }
    cb_push_back(cb_in, N_IN);
    tr.mark(3);

    const InterleavedAddrGen<true> idxg{.bank_base_address = carg(A_IDX), .page_size = 1088};
    // ---- owner: the old tiles of the last key group (patched by TRISC, written back by BRISC)
    auto group_tile = [&](uint32_t j, uint32_t k) -> uint32_t {
        const uint32_t p = j * 32;
        return pt[p / BS] * (TPB * 4) + ((p % BS) >> 5) * 4 + k;
    };
    if (owner) {
        cb_reserve_back(cb_kold, 4);
        const uint32_t kb = get_write_ptr(cb_kold);
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_read(idxg.get_noc_addr(group_tile(jlast, k)), kb + k * 1088, 1088);
        }
        noc_async_read_barrier();
        cb_push_back(cb_kold, 4);
    }
    // ---- key tiles of the owned groups, 8 groups (32 tiles) per push, zero tiles past the last group
    for (uint32_t pi = 0; pi < npush; ++pi) {
        cb_reserve_back(cb_kidx, 32);
        const uint32_t kb = get_write_ptr(cb_kidx);
        for (uint32_t m = 0; m < 8; ++m) {
            const uint32_t i = pi * 8 + m;
            if (i < ngroups) {
                const uint32_t j = g + i * G;
                if (j == jlast) {
                    noc_semaphore_wait(L1W(get_semaphore(s_patch)), 1);  // BRISC wrote the patched tiles
                }
                for (uint32_t k = 0; k < 4; ++k) {
                    noc_async_read(idxg.get_noc_addr(group_tile(j, k)), kb + (m * 4 + k) * 1088, 1088);
                }
            } else {
                l1copy(kb + m * 4 * 1088, zero_tile, 4 * 1088);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_kidx, 32);
    }
    tr.mark(4);

    // ---- gather K|V rows of the selected keys, 32 rows (32 KB) per chunk
    noc_semaphore_wait(L1W(get_semaphore(s_sel)), 1);
    tr.mark(5);
    const uint32_t nsel = L1W((base_of(cb_dm) + o_sel))[0];
    volatile tt_l1_ptr uint32_t* sel = L1W((base_of(cb_dm) + o_sel)) + 16;
    const InterleavedAddrGen<true> kvg{.bank_base_address = carg(A_KV), .page_size = 1024};
    const uint32_t nchunk = (nsel + 31) / 32;
    for (uint32_t c = 0; c < nchunk; ++c) {
        cb_reserve_back(cb_kvrm, 16);
        const uint32_t kb = get_write_ptr(cb_kvrm);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t n = c * 32 + r;
            if (n < nsel) {
                const uint32_t p = sel[n];
                const uint32_t row = pt[p / BS] * BS + p % BS;
                noc_async_read(kvg.get_noc_addr(row), kb + r * 1024, 1024);
            } else {
                l1copy(kb + r * 1024, zero_tile, 1024);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_kvrm, 16);
    }
    tr.mark(6);

#elif defined(COMPILE_FOR_BRISC)
    // =============================================================== BRISC: appends, selection, exchanges, sends
    const uint32_t u = parg(P_U), g = parg(P_G);
    const uint32_t xb = (base_of(cb_dm) + o_xchg);
    volatile tt_l1_ptr uint32_t* X = L1W(xb);
    noc_semaphore_wait(L1W(get_semaphore(s_meta)), 1);
    const uint32_t ngroups = X[X_META + M_NGROUPS], dense = X[X_META + M_DENSE], owner = X[X_META + M_OWNER];
    const uint32_t t = X[X_META + M_T], jlast = X[X_META + M_JLAST];
    // combiner: reserve the stack (senders write into it) and zero its padding rows
    const uint32_t my_ndt = (g < 8) ? ((8 - g + G - 1) / G) : 0;  // d tiles k with k % G == g
    if (my_ndt) {
        cb_reserve_back(cb_stackrm, my_ndt * (SROWS / 32) * 2);
    }
    tr.mark(1);

    // ---- owner: appends (K|V row, patched indexer-key tiles)
    if (owner) {
        const uint32_t stage = (base_of(cb_dm) + o_stage) + 4096;
        const InterleavedAddrGen<true> ng{.bank_base_address = carg(A_KVNEW), .page_size = 1024};
        noc_async_read(ng.get_noc_addr(u), stage, 1024);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* pt = L1W((base_of(cb_dm) + o_pt));
        const InterleavedAddrGen<true> kvg{.bank_base_address = carg(A_KV), .page_size = 1024};
        noc_async_write(stage, kvg.get_noc_addr(pt[t / BS] * BS + t % BS), 1024);
        cb_wait_front(cb_patched, 4);
        const InterleavedAddrGen<true> idxg{.bank_base_address = carg(A_IDX), .page_size = 1088};
        const uint32_t p = jlast * 32;
        const uint32_t tile0 = pt[p / BS] * (TPB * 4) + ((p % BS) >> 5) * 4;
        const uint32_t pb = get_read_ptr(cb_patched);
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_write(pb + k * 1088, idxg.get_noc_addr(tile0 + k), 1088);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_patched, 4);
        *L1W(get_semaphore(s_patch)) = 1;
    }
    tr.mark(2);

    volatile tt_l1_ptr uint32_t* selbuf = L1W((base_of(cb_dm) + o_sel));
    volatile tt_l1_ptr uint32_t* sel = selbuf + 16;
    uint32_t nsel = 0;
    volatile tt_l1_ptr uint32_t* dbg = nullptr;
    const uint32_t dbg_addr = carg(A_DBG);
    uint32_t dinfo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (dense) {
        for (uint32_t i = 0; i < ngroups; ++i) {
            const uint32_t j = g + i * G;
            const uint32_t lim = (j == jlast) ? (t & 31) + 1 : 32;
            for (uint32_t c = 0; c < lim; ++c) {
                sel[nsel++] = j * 32 + c;
            }
        }
    } else {
        // ---- keys + pass-1 histogram as the score tiles arrive
        volatile tt_l1_ptr uint32_t* H = X + X_HIST;
        for (uint32_t b = 0; b < NBINS; ++b) {
            H[b] = 0;
        }
        volatile tt_l1_ptr uint16_t* keys = L1H((base_of(cb_dm) + o_keys));
        const uint32_t ntiles = (ngroups + 31) / 32;
        for (uint32_t b = 0; b < ntiles; ++b) {
            cb_wait_front(cb_scores, 1);
            const uint32_t sb = get_read_ptr(cb_scores);
            for (uint32_t R = 0; R < 32; ++R) {
                const uint32_t i = b * 32 + R;
                volatile tt_l1_ptr uint16_t* kr = keys + i * 32;
                if (i >= ngroups) {
                    for (uint32_t c = 0; c < 32; ++c) kr[c] = 0;
                    continue;
                }
                const uint32_t j = g + i * G;
                const uint32_t lim = (j == jlast) ? (t & 31) + 1 : 32;
                for (uint32_t c = 0; c < 32; ++c) {
                    uint32_t k16 = 0;
                    if (c < lim) {
                        const uint32_t v = L1W(sb + tofs(R, c, 4))[0];
                        const uint32_t key = (v & 0x80000000u) ? ~v : (v | 0x80000000u);
                        k16 = key >> 16;
                        if (k16 == 0) k16 = 1;
                        H[k16 >> 8]++;
                    }
                    kr[c] = (uint16_t)k16;
                }
            }
            cb_pop_front(cb_scores, 1);
        }
        if (carg(A_DBGK)) {
            const InterleavedAddrGen<true> dk{.bank_base_address = carg(A_DBGK), .page_size = KEYCAP * 2};
            noc_async_write((base_of(cb_dm) + o_keys), dk.get_noc_addr(u * G + g), KEYCAP * 2);
            noc_async_write_barrier();
        }
        const uint32_t nkeys = ngroups * 32;
        // ---- slice-merge round: H -> merged (every core gets the group's merged histogram)
        constexpr uint32_t SS = NBINS / G;
        auto xround = [&](uint32_t rnd) -> volatile tt_l1_ptr uint32_t* {
            const uint32_t inbox = xb + 4 * (X_INBOX + rnd * NBINS);
            const uint32_t merged = xb + 4 * (X_MERGED + rnd * NBINS);
            for (uint32_t s = 0; s < G; ++s) {
                noc_async_write(xb + 4 * (X_HIST + s * SS), peer_addr(s, inbox + 4 * g * SS), 4 * SS);
            }
            noc_async_write_barrier();
            if (G > 1) {
                noc_semaphore_inc_multicast(rect_mcast(get_semaphore(s_in)), 1, G - 1);
            }
            noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(s_in)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait_min(L1W(get_semaphore(s_in)), G * (rnd + 1));
            volatile tt_l1_ptr uint32_t* in = L1W(inbox);
            volatile tt_l1_ptr uint32_t* ms = X + X_MS;
            for (uint32_t b = 0; b < SS; ++b) {
                uint32_t acc = 0;
                for (uint32_t s = 0; s < G; ++s) acc += in[s * SS + b];
                ms[b] = acc;
            }
            if (G > 1) {
                noc_async_write_multicast_loopback_src(xb + 4 * X_MS, rect_mcast(merged + 4 * g * SS), 4 * SS, G);
            } else {
                for (uint32_t b = 0; b < SS; ++b) L1W(merged)[b] = ms[b];
            }
            noc_async_write_barrier();
            if (G > 1) {
                noc_semaphore_inc_multicast(rect_mcast(get_semaphore(s_merged)), 1, G - 1);
            }
            noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(s_merged)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait_min(L1W(get_semaphore(s_merged)), G * (rnd + 1));
            return L1W(merged);
        };
        tr.mark(3);
        volatile tt_l1_ptr uint32_t* M1 = xround(0);
        uint32_t above = 0, b1 = NBINS - 1;
        for (;; --b1) {
            if (above + M1[b1] >= TOPK || b1 == 0) break;
            above += M1[b1];
        }
        tr.mark(4);
        // ---- pass 2: low byte inside bucket b1
        for (uint32_t b = 0; b < NBINS; ++b) H[b] = 0;
        for (uint32_t n = 0; n < nkeys; ++n) {
            const uint32_t k16 = keys[n];
            if ((k16 >> 8) == b1) H[k16 & 0xFF]++;
        }
        volatile tt_l1_ptr uint32_t* M2 = xround(1);
        uint32_t b2 = NBINS - 1;
        for (;; --b2) {
            if (above + M2[b2] >= TOPK || b2 == 0) break;
            above += M2[b2];
        }
        const uint32_t tau = (b1 << 8) | b2;
        const uint32_t ties_needed = TOPK - above;  // >= 1
        // ---- tie quota round (core order)
        X[X_MYMX] = H[b2];
        {
            const uint32_t ties = xb + 4 * X_TIES;
            if (G > 1) {
                noc_async_write_multicast_loopback_src(xb + 4 * X_MYMX, rect_mcast(ties + 16 * g), 16, G);
            } else {
                X[X_TIES] = H[b2];
            }
            noc_async_write_barrier();
            if (G > 1) {
                noc_semaphore_inc_multicast(rect_mcast(get_semaphore(s_ties)), 1, G - 1);
            }
            noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(s_ties)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait_min(L1W(get_semaphore(s_ties)), G);
        }
        uint32_t prefix = 0;
        for (uint32_t s = 0; s < g; ++s) prefix += X[X_TIES + 4 * s];
        uint32_t quota = ties_needed > prefix ? ties_needed - prefix : 0;
        // ---- compaction (positions)
        for (uint32_t n = 0; n < nkeys && nsel < SELCAP; ++n) {
            const uint32_t k16 = keys[n];
            if (k16 > tau || (k16 == tau && quota > 0)) {
                if (k16 == tau) --quota;
                sel[nsel++] = (g + (n >> 5) * G) * 32 + (n & 31);
            }
        }
        dinfo[0] = tau;
        dinfo[1] = above;
        dinfo[2] = ties_needed;
        dinfo[3] = X[X_TIES + 4 * g];
    }
    selbuf[0] = nsel;
    *L1W(get_semaphore(s_sel)) = 1;
    tr.mark(5);
    const uint32_t nchunk = (nsel + 31) / 32;
    const uint32_t lastvalid = nsel - (nchunk ? (nchunk - 1) * 32 : 0);
    {
        cb_reserve_back(cb_meta2, 1);
        volatile tt_l1_ptr uint32_t* m2 = L1W(get_write_ptr(cb_meta2));
        m2[M2_NCHUNK] = nchunk;
        m2[M2_LASTVALID] = lastvalid;
        cb_push_back(cb_meta2, 1);
    }
    // attention mask for a partial last chunk: -inf on columns >= lastvalid
    if (nchunk && lastvalid < 32) {
        cb_reserve_back(cb_amask, 1);
        const uint32_t mb = get_write_ptr(cb_amask);
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                L1H(mb + tofs(r, c, 2))[0] = (c >= lastvalid) ? 0xFF80 : 0;
            }
        }
        cb_push_back(cb_amask, 1);
    }
    if (dbg_addr) {
        const InterleavedAddrGen<true> dg{.bank_base_address = dbg_addr, .page_size = 4 * (16 + SELCAP)};
        selbuf[1] = dinfo[0];
        selbuf[2] = dinfo[1];
        selbuf[3] = dinfo[2];
        selbuf[4] = dinfo[3];
        noc_async_write((base_of(cb_dm) + o_sel), dg.get_noc_addr(u * G + g), 4 * (16 + SELCAP));
        noc_async_write_barrier();
    }

    // ---- max exchange: my row maxima (4 heads, fp32 order keys), group max to TRISC
    volatile tt_l1_ptr uint32_t* mym = X + X_MYMX;
    if (nchunk) {
        cb_wait_front(cb_mx, 1);
        const uint32_t mb = get_read_ptr(cb_mx);
        for (uint32_t h = 0; h < 4; ++h) {
            const uint32_t v = L1W(mb + tofs(h, 0, 4))[0];
            mym[h] = (v & 0x80000000u) ? ~v : (v | 0x80000000u);
        }
        cb_pop_front(cb_mx, 1);
    } else {
        for (uint32_t h = 0; h < 4; ++h) mym[h] = 0;
    }
    {
        const uint32_t mxa = xb + 4 * X_MX;
        if (G > 1) {
            noc_async_write_multicast_loopback_src(xb + 4 * X_MYMX, rect_mcast(mxa + 16 * g), 16, G);
        } else {
            for (uint32_t h = 0; h < 4; ++h) X[X_MX + h] = mym[h];
        }
        noc_async_write_barrier();
        if (G > 1) {
            noc_semaphore_inc_multicast(rect_mcast(get_semaphore(s_mx)), 1, G - 1);
        }
        noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(s_mx)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait_min(L1W(get_semaphore(s_mx)), G);
    }
    tr.mark(6);
    if (nchunk) {
        cb_reserve_back(cb_M, 1);
        const uint32_t Mb = get_write_ptr(cb_M);
        for (uint32_t r = 0; r < 32; ++r) {  // column 0 is all that is read (column broadcast)
            L1W(Mb + tofs(r, 0, 4))[0] = 0;
        }
        for (uint32_t h = 0; h < 4; ++h) {
            uint32_t best = 0;
            for (uint32_t s = 0; s < G; ++s) {
                const uint32_t k = X[X_MX + 4 * s + h];
                best = k > best ? k : best;
            }
            L1W(Mb + tofs(h, 0, 4))[0] = (best & 0x80000000u) ? (best & 0x7FFFFFFFu) : ~best;
        }
        cb_push_back(cb_M, 1);
    }

    // ---- send partials: per combiner (d tile k), rows 4g..4g+3 of its [SROWS x 64] bf16 stack:
    //      cols 0..31 = O[h, 32k..32k+31] (rescaled), col 32 = l[h], rest 0
    {
        uint32_t ob = 0;
        if (nchunk) {
            cb_wait_front(cb_ofin, 9);
            ob = get_read_ptr(cb_ofin);
        }
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t sb = xb + 4 * (X_SEND + k * 128);
            volatile tt_l1_ptr uint32_t* sw = L1W(sb);
            for (uint32_t i = 0; i < 128; ++i) sw[i] = 0;
            if (nchunk) {
                for (uint32_t h = 0; h < 4; ++h) {
                    volatile tt_l1_ptr uint32_t* src0 = L1W(ob + k * 2048 + tofs(h, 0, 2));
                    volatile tt_l1_ptr uint32_t* src1 = L1W(ob + k * 2048 + tofs(h, 16, 2));
                    for (uint32_t i = 0; i < 8; ++i) {
                        sw[h * 32 + i] = src0[i];
                        sw[h * 32 + 8 + i] = src1[i];
                    }
                    sw[h * 32 + 16] = L1H(ob + 8 * 2048 + tofs(h, 0, 2))[0];  // l (low half = col 32)
                }
            }
            const uint32_t comb = k % G;  // combiner core of d tile k
            const uint32_t slot = k / G;
            const uint32_t dst = get_write_ptr(cb_stackrm) + slot * SROWS * 128 + 4 * g * 128;
            noc_async_write(sb, peer_addr(comb, dst), 512);
        }
        noc_async_write_barrier();
        for (uint32_t k = 0; k < 8; ++k) {
            noc_semaphore_inc(peer_addr(k % G, get_semaphore(s_comb)), 1);
        }
        noc_async_atomic_barrier();
        if (nchunk) {
            cb_pop_front(cb_ofin, 9);
        }
    }
    tr.mark(7);

    // ---- combiner: stack complete -> TRISC; write normalized rows to the output
    if (my_ndt) {
        // zero padding rows (4G .. SROWS) of each stack
        if (SROWS > 4 * G) {
            for (uint32_t kk = 0; kk < my_ndt; ++kk) {
                volatile tt_l1_ptr uint32_t* sp = L1W(get_write_ptr(cb_stackrm) + kk * SROWS * 128 + 4 * G * 128);
                for (uint32_t i = 0; i < (SROWS - 4 * G) * 32; ++i) sp[i] = 0;
            }
        }
        noc_semaphore_wait_min(L1W(get_semaphore(s_comb)), G * my_ndt);
        cb_push_back(cb_stackrm, my_ndt * (SROWS / 32) * 2);
        cb_wait_front(cb_cout, my_ndt);
        const uint32_t cb0 = get_read_ptr(cb_cout);
        const InterleavedAddrGen<true> og{.bank_base_address = carg(A_OUT), .page_size = 2048};
        for (uint32_t kk = 0; kk < my_ndt; ++kk) {
            const uint32_t k = g + kk * G;
            for (uint32_t h = 0; h < 4; ++h) {
                // row h of out tile -> out[u][h*256 + 32k .. +32] (64 B); stage contiguous first
                const uint32_t st = xb + 4 * (X_SEND + kk * 128) + h * 64;
                volatile tt_l1_ptr uint32_t* sw = L1W(st);
                volatile tt_l1_ptr uint32_t* s0 = L1W(cb0 + kk * 2048 + tofs(h, 0, 2));
                volatile tt_l1_ptr uint32_t* s1 = L1W(cb0 + kk * 2048 + tofs(h, 16, 2));
                for (uint32_t i = 0; i < 8; ++i) {
                    sw[i] = s0[i];
                    sw[8 + i] = s1[i];
                }
                noc_async_write(st, og.get_noc_addr(u, (h * 256 + 32 * k) * 2), 64);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_cout, my_ndt);
    }
    tr.mark(8);

#elif defined(COMPILE_FOR_TRISC)
    // =============================================================== TRISC: compute
    const uint32_t g = get_arg_val<uint32_t>(P_G);
    compute_kernel_hw_startup(cb_const, cb_in, cb_qsel);
    cb_wait_front(cb_const, N_CONST);
    cb_wait_front(cb_in, N_IN);
    cb_wait_front(cb_meta, 1);
    const uint32_t ngroups = read_tile_value(cb_meta, 0, M_NGROUPS);
    const uint32_t dense = read_tile_value(cb_meta, 0, M_DENSE);
    const uint32_t owner = read_tile_value(cb_meta, 0, M_OWNER);
    const uint32_t npush = read_tile_value(cb_meta, 0, M_NPUSH);
    cb_pop_front(cb_meta, 1);
    tr.mark(1);

    // ---- owner: patch the last key group's tiles: old * keep + new
    if (owner) {
        cb_wait_front(cb_kold, 4);
        cb_reserve_back(cb_patched, 4);
        reconfig_data_format(cb_kold, cb_in);
        pack_reconfig_data_format(cb_patched);
        for (uint32_t k = 0; k < 4; ++k) {
            mul_init(cb_kold, cb_in);
            tile_regs_acquire();
            mul_tiles(cb_kold, cb_in, k, I_KEEP, 0);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in, I_KNEW + k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_patched, k);
            tile_regs_release();
        }
        cb_push_back(cb_patched, 4);
        cb_pop_front(cb_kold, 4);
    }

    if (!dense && npush > 0) {
        // ---- q placements: qsel[m*4+k] = P_m x Qt_k
        reconfig_data_format(cb_in, cb_const);
        pack_reconfig_data_format(cb_qsel);
        matmul_init(cb_const, cb_in, 0);
        cb_reserve_back(cb_qsel, 32);
        for (uint32_t m = 0; m < 8; ++m) {
            for (uint32_t k = 0; k < 4; ++k) {
                tile_regs_acquire();
                matmul_tiles(cb_const, cb_in, K_P0 + m, I_QT + k, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_qsel, m * 4 + k);
                tile_regs_release();
            }
        }
        cb_push_back(cb_qsel, 32);
        // ---- Wrow = Wt x Pall^T (row 0: w at cols 4m+h), Wsel_r = C_r * bcast_rows(Wrow)
        reconfig_data_format(cb_const, cb_in);
        pack_reconfig_data_format(cb_tmp);
        matmul_init(cb_in, cb_const, 1);
        cb_reserve_back(cb_tmp, 2);  // whole CB (2 tiles), so later 2-tile uses do not straddle the wrap
        tile_regs_acquire();
        matmul_tiles(cb_in, cb_const, I_WT, K_PALL, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp, 0);
        tile_regs_release();
        cb_push_back(cb_tmp, 2);
        cb_wait_front(cb_tmp, 2);
        reconfig_data_format(cb_const, cb_tmp);
        pack_reconfig_data_format(cb_wsel);
        mul_bcast_rows_init(cb_const, cb_tmp);
        cb_reserve_back(cb_wsel, 4);
        for (uint32_t r = 0; r < 4; ++r) {
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_const, cb_tmp, K_C0 + r, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_wsel, r);
            tile_regs_release();
        }
        cb_push_back(cb_wsel, 4);
        cb_pop_front(cb_tmp, 2);
        cb_wait_front(cb_qsel, 32);
        cb_wait_front(cb_wsel, 4);
        tr.mark(2);

        // ---- scores: per 32 key groups one fp32 tile [group x key]
        const uint32_t ntiles = (ngroups + 31) / 32;
        uint32_t pi = 0;
        for (uint32_t b = 0; b < ntiles; ++b) {
            const uint32_t nr = (b + 1 == ntiles) ? (npush - b * 4) : 4;  // S_r tiles in this block
            cb_reserve_back(cb_relu, 4);
            for (uint32_t r = 0; r < nr; ++r, ++pi) {
                cb_wait_front(cb_kidx, 32);
                reconfig_data_format(cb_kidx, cb_qsel);
                pack_reconfig_data_format(cb_relu);
                matmul_init(cb_qsel, cb_kidx, 1);
                tile_regs_acquire();
                for (uint32_t m = 0; m < 8; ++m) {
                    for (uint32_t k = 0; k < 4; ++k) {
                        matmul_tiles(cb_qsel, cb_kidx, m * 4 + k, m * 4 + k, 0);
                    }
                }
                relu_tile_init();
                relu_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_relu, r);
                tile_regs_release();
                cb_pop_front(cb_kidx, 32);
            }
            cb_push_back(cb_relu, 4);
            cb_wait_front(cb_relu, 4);
            reconfig_data_format(cb_relu, cb_wsel);
            pack_reconfig_data_format(cb_scores);
            matmul_init(cb_wsel, cb_relu, 0);
            cb_reserve_back(cb_scores, 1);
            tile_regs_acquire();
            for (uint32_t r = 0; r < nr; ++r) {
                matmul_tiles(cb_wsel, cb_relu, r, r, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_scores, 0);
            tile_regs_release();
            cb_push_back(cb_scores, 1);
            cb_pop_front(cb_relu, 4);
        }
        cb_pop_front(cb_qsel, 32);
        cb_pop_front(cb_wsel, 4);
    }
    tr.mark(3);

    // ---- attention over the selected rows (online softmax), 32 rows per chunk
    cb_wait_front(cb_meta2, 1);
    const uint32_t nchunk = read_tile_value(cb_meta2, 0, M2_NCHUNK);
    const uint32_t lastvalid = read_tile_value(cb_meta2, 0, M2_LASTVALID);
    cb_pop_front(cb_meta2, 1);
    for (uint32_t c = 0; c < nchunk; ++c) {
        const bool first = (c == 0);
        // tilize [32 rows x 512] -> K tiles 0..7, V tiles 8..15
        cb_wait_front(cb_kvrm, 16);
        reconfig_data_format_srca(cb_kvrm);
        pack_reconfig_data_format(cb_kv);
        tilize_init(cb_kvrm, 16, cb_kv);
        cb_reserve_back(cb_kv, 16);
        tilize_block(cb_kvrm, 16, cb_kv);
        cb_push_back(cb_kv, 16);
        tilize_uninit(cb_kvrm, cb_kv);
        cb_pop_front(cb_kvrm, 16);
        cb_wait_front(cb_kv, 16);
        // S = Qa K^T (+ mask)
        reconfig_data_format(cb_kv, cb_in);
        pack_reconfig_data_format(cb_s);
        matmul_init(cb_in, cb_kv, 1);
        cb_reserve_back(cb_s, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 8; ++k) {
            matmul_tiles(cb_in, cb_kv, I_QA + k, k, 0);
        }
        const bool masked = (c + 1 == nchunk) && lastvalid < 32;
        if (masked) {
            cb_wait_front(cb_amask, 1);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_amask);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_amask, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_s, 0);
        tile_regs_release();
        cb_push_back(cb_s, 1);
        if (masked) {
            cb_pop_front(cb_amask, 1);
        }
        cb_wait_front(cb_s, 1);
        // cm = rowmax(S)
        reconfig_data_format(cb_s, cb_const);
        pack_reconfig_data_format(cb_cm);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_const, cb_cm);
        cb_reserve_back(cb_cm, 1);
        tile_regs_acquire();
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_const, 0, K_ONES, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_cm, 0);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_cm, 1);
        cb_wait_front(cb_cm, 1);
        // m_new = max(m, cm); corr = exp(m - m_new)
        cb_reserve_back(cb_m, 1);
        if (first) {
            reconfig_data_format_srca(cb_cm);
            pack_reconfig_data_format(cb_m);
            copy_init(cb_cm);
            tile_regs_acquire();
            copy_tile(cb_cm, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_m, 0);
            tile_regs_release();
            cb_push_back(cb_m, 1);
        } else {
            // in DST: d1 = max(m_old, cm) (new max), d0 = exp(m_old - d1) (correction); cb_m front = old max.
            // (Only tile index 0 of cb_m is read: LLK tile indices past the front do not wrap at the CB end.)
            reconfig_data_format_srca(cb_m);
            pack_reconfig_data_format(cb_m);
            cb_reserve_back(cb_corr, 1);
            copy_init(cb_m);
            tile_regs_acquire();
            copy_tile(cb_m, 0, 0);
            copy_init(cb_cm);
            copy_tile(cb_cm, 0, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(1, cb_m, 0);
            pack_reconfig_data_format(cb_corr);
            pack_tile(0, cb_corr, 0);
            tile_regs_release();
            cb_push_back(cb_m, 1);
            cb_push_back(cb_corr, 1);
            cb_pop_front(cb_m, 1);  // drop old max
        }
        cb_pop_front(cb_cm, 1);
        cb_wait_front(cb_m, 1);
        // P = exp(S - m)
        reconfig_data_format(cb_s, cb_m);
        pack_reconfig_data_format(cb_p);
        sub_bcast_cols_init(cb_s, cb_m);
        cb_reserve_back(cb_p, 1);
        tile_regs_acquire();
        sub_tiles_bcast_cols(cb_s, cb_m, 0, 0, 0);
        exp_tile_init();
        exp_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_p, 0);
        tile_regs_release();
        cb_push_back(cb_p, 1);
        cb_pop_front(cb_s, 1);
        cb_wait_front(cb_p, 1);
        // rs = rowsum(P)
        reconfig_data_format(cb_const, cb_p);
        pack_reconfig_data_format(cb_rs);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_const, cb_rs);
        cb_reserve_back(cb_rs, 1);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_const, 0, K_ONES, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rs, 0);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_rs, 1);
        cb_wait_front(cb_rs, 1);
        // l = l * corr + rs
        cb_reserve_back(cb_l, 1);
        if (first) {
            reconfig_data_format_srca(cb_rs);
            pack_reconfig_data_format(cb_l);
            copy_init(cb_rs);
            tile_regs_acquire();
            copy_tile(cb_rs, 0, 0);
        } else {
            cb_wait_front(cb_corr, 1);
            reconfig_data_format(cb_l, cb_corr);
            pack_reconfig_data_format(cb_l);
            mul_init(cb_l, cb_corr);
            tile_regs_acquire();
            mul_tiles(cb_l, cb_corr, 0, 0, 0);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rs);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rs, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_l, 0);
        tile_regs_release();
        cb_push_back(cb_l, 1);
        if (!first) {
            cb_pop_front(cb_l, 1);
        }
        cb_pop_front(cb_rs, 1);
        // O = O * corr + P V
        reconfig_data_format(cb_kv, cb_p);
        pack_reconfig_data_format(cb_o);
        cb_reserve_back(cb_o, 8);
        for (uint32_t d = 0; d < 8; ++d) {
            matmul_init(cb_p, cb_kv, 0);
            tile_regs_acquire();
            matmul_tiles(cb_p, cb_kv, 0, 8 + d, 0);
            if (!first) {
                reconfig_data_format(cb_o, cb_corr);
                mul_bcast_cols_init(cb_o, cb_corr, true);
                mul_tiles_bcast_cols(cb_o, cb_corr, d, 0, 0);
                reconfig_data_format(cb_kv, cb_p);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_o, d);
            tile_regs_release();
        }
        cb_push_back(cb_o, 8);
        if (!first) {
            cb_pop_front(cb_o, 8);
            cb_pop_front(cb_corr, 1);
        }
        cb_pop_front(cb_p, 1);
        cb_pop_front(cb_kv, 16);
        cb_wait_front(cb_o, 8);
        cb_wait_front(cb_l, 1);
    }
    tr.mark(4);
    if (nchunk) {
        // send the row maxima to BRISC; rescale by alpha = exp(m - M) with the group max M
        cb_reserve_back(cb_mx, 1);
        reconfig_data_format_srca(cb_m);
        pack_reconfig_data_format(cb_mx);
        copy_init(cb_m);
        tile_regs_acquire();
        copy_tile(cb_m, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mx, 0);
        tile_regs_release();
        cb_push_back(cb_mx, 1);
        cb_wait_front(cb_M, 1);
        reconfig_data_format(cb_m, cb_M);
        pack_reconfig_data_format(cb_corr);
        sub_init(cb_m, cb_M);
        cb_reserve_back(cb_corr, 1);
        tile_regs_acquire();
        sub_tiles(cb_m, cb_M, 0, 0, 0);
        exp_tile_init();
        exp_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_corr, 0);
        tile_regs_release();
        cb_push_back(cb_corr, 1);
        cb_wait_front(cb_corr, 1);
        cb_pop_front(cb_M, 1);
        cb_pop_front(cb_m, 1);
        reconfig_data_format(cb_o, cb_corr);
        pack_reconfig_data_format(cb_ofin);
        mul_bcast_cols_init(cb_o, cb_corr);
        cb_reserve_back(cb_ofin, 9);
        for (uint32_t d = 0; d < 8; ++d) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_o, cb_corr, d, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ofin, d);
            tile_regs_release();
        }
        reconfig_data_format(cb_l, cb_corr);
        mul_bcast_cols_init(cb_l, cb_corr);
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_l, cb_corr, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ofin, 8);
        tile_regs_release();
        cb_push_back(cb_ofin, 9);
        cb_pop_front(cb_o, 8);
        cb_pop_front(cb_l, 1);
        cb_pop_front(cb_corr, 1);
    }
    tr.mark(5);

    // ---- combiner: out_k = (Sel x O-stack) / (Sel x l-stack)
    const uint32_t my_ndt = (g < 8) ? ((8 - g + G - 1) / G) : 0;
    if (my_ndt) {
        constexpr uint32_t RT = SROWS / 32;
        reconfig_data_format_srca(cb_stackrm);
        pack_reconfig_data_format(cb_stack);
        tilize_init(cb_stackrm, 2, cb_stack);
        for (uint32_t i = 0; i < my_ndt * RT; ++i) {
            cb_wait_front(cb_stackrm, 2);
            cb_reserve_back(cb_stack, 2);
            tilize_block(cb_stackrm, 2, cb_stack);
            cb_push_back(cb_stack, 2);
            cb_pop_front(cb_stackrm, 2);
        }
        tilize_uninit(cb_stackrm, cb_stack);
        cb_wait_front(cb_stack, my_ndt * RT * 2);
        cb_reserve_back(cb_cout, my_ndt);
        for (uint32_t kk = 0; kk < my_ndt; ++kk) {
            // dst0 = sum_rt Sel x O_rt ; dst1 = sum_rt Sel x l_rt
            reconfig_data_format(cb_stack, cb_const);
            matmul_init(cb_const, cb_stack, 0);
            tile_regs_acquire();
            for (uint32_t rt = 0; rt < RT; ++rt) {
                matmul_tiles(cb_const, cb_stack, K_SEL, (kk * RT + rt) * 2, 0);
                matmul_tiles(cb_const, cb_stack, K_SEL, (kk * RT + rt) * 2 + 1, 1);
            }
            recip_tile_init();
            recip_tile(1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_tmp);
            cb_reserve_back(cb_tmp, 2);
            pack_tile(0, cb_tmp, 0);
            pack_tile(1, cb_tmp, 1);
            tile_regs_release();
            cb_push_back(cb_tmp, 2);
            cb_wait_front(cb_tmp, 2);
            reconfig_data_format(cb_tmp, cb_tmp);
            pack_reconfig_data_format(cb_cout);
            mul_bcast_cols_init(cb_tmp, cb_tmp);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_tmp, cb_tmp, 0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_cout, kk);
            tile_regs_release();
            cb_pop_front(cb_tmp, 2);
        }
        cb_push_back(cb_cout, my_ndt);
        cb_pop_front(cb_stack, my_ndt * RT * 2);
    }
    cb_pop_front(cb_in, N_IN);
    cb_pop_front(cb_const, N_CONST);
    tr.mark(6);
#endif
}
