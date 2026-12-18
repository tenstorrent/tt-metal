// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Block attention, reader (NCRISC) (dflash/block_attention.py): one core per (kv head g, tile group t, history slice
// s), fused into the QKV program. The M block rows' queries of kv head g are Tt = M / 4 packed tiles (tile t, rows
// 8 i .. 8 i + 7 = block row 4 t + i's query heads 8 g .. 8 g + 7), each [32 rows, 64 dims] = 2 BF16 tiles; this core
// runs packed Q tile t (M < 4: one tile, its first M row groups real). The Tt = 2 tile-group cores of a (kv head,
// slice) share each K / V group's read (the leader reads it from DRAM, its partner copies it from the leader's L1):
// every K / V chunk of the slice is read from DRAM once for all M rows. Pushes:
//   cb_aux: [scaler (1.0 in row 0 of each face), the causal masks of the block's chunks c_block + e (tile 1 + e: row
//            group i keeps the columns at positions <= pos[4 t + i]), the sink-column mask (tile 3: keeps column 0),
//            the sink tile (tile 4; slice 0: column 0 of row group i = kv head g's 8 sink logits / scale), a zero tile
//            (tile 5)];
//   cb_k / cb_v: the slice's chunks in groups of G ([32 positions, 32 dims] x 2 per chunk); the groups entirely before
//                the block's first position (already in the cache) while QKV runs, as far as the CBs hold them;
//   cb_q: packed Q tile t (2 BF16 tiles), after the QKV writers signal (BA_WAIT_N increments of program semaphore
//         BA_WAIT_SEM: Q and the block's K / V rows are written);
//   cb_recv: per tree round r < recv_rounds, the child's partial (written into slot r by its writer; semaphore
//            BA_TREE_SEM bit r).
//
// common runtime args: [q_addr, k_addr, v_addr, pos_addr, pt_addr, sink_addr, mask_lib_addr, core index table
// (BA_NIDX words, ba_common.hpp), noc (x << 8 | y) per core (2 per word), (BA_PATCH..: k_src, v_src, noc (x << 8 | y)
// per block row (2 per word))]
// BA_USER_ARG (batch-32 verify, dflash/batched.py): the block of user u = common arg BA_USER_ARG + core index / (cores
// per user: the program's users side by side, user-major core list): its positions are
// pos[M u .. M u + M - 1], its page table row u, its Q rows in the heads layout [1, heads, rows, 64] (BA_Q_HEADS row
// tiles per head) row r BA_Q_RSTRIDE + u.
// BA_UNIFORM: every row attends [0, pos[M - 1]] (the drafter's block; [pos[M - 1] + 1 - BA_WINDOW, ..] with a window),
// no sinks.
// BA_SWIN: row r attends the sliding window [pos[r] + 1 - BA_SWIN, pos[r]] (and the sinks): 2 more mask tiles in cb_aux
// (tiles 3, 4: the window's first 2 chunks), the sink-column mask, sink and zero tiles after them.
// The slices of each tile group are their own merge tree.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ba_common.hpp"
#ifdef BA_LANE_TREE
#include "lane_tree.hpp"
#endif

#if defined(BA_PHASES) && !defined(BA_DYN)  // (diagnosis: phase timestamps for the device profiler; not BA_DYN)
#include "api/debug/kernel_profiler.hpp"
#define BA_PH(n) DeviceTimestampedData(n, 0u)
#else
#define BA_PH(n)
#endif

namespace {
constexpr uint32_t rows8(uint32_t i, uint32_t f) { return ((i >> 1) * 2 + f) * 512 + (i & 1) * 256; }
}  // namespace

void kernel_main() {
    BA_PH("R_START");
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t pos_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t pt_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t sink_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t lib_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t ci = ba_core_index(7);  // (kv head g, tile group, slice s) = ((g NTG + tile group) S + s)
#ifndef BA_TQC
#define BA_TQC 1
#endif
// BA_DYN (DFLASH_BA_DYN, multi-user full-attention verify blocks): the users of each (kv head, tile group) share their
// BA_DYN_N x S cores as one pool split by history length at run time (below); the writer reads the split from BA_CB_POS
#if defined(BA_DYN) && (!defined(BA_USER_ARG) || defined(BA_TT_USERS) || defined(BA_SPEC_TREE) || defined(BA_UNIFORM) || \
                        defined(BA_SWIN) || BA_TQ == 4 || defined(BA_TT_USER_ROWS) || defined(BA_V_NOC1))
#error "BA_DYN: multi-user full-attention verify blocks only (no two-user, tree, uniform, sliding-window or 16-row)"
#endif
    // BA_TQC (BA_TQ2: 2): packed Q tiles per core, NTG = BA_TQ / BA_TQC tile groups with their own cores (1: one core
    // runs both of the kv head's tiles over its slice, ba_compute_ba3.cpp; no leader / partner)
    constexpr uint32_t TQC = BA_TQC, NTG = BA_TQ / BA_TQC;
    static_assert(NTG * TQC == BA_TQ, "BA_TQC divides BA_TQ");
    const uint32_t g = (ci / get_compile_time_arg_val(12) / NTG) % BA_NKV;
#ifdef BA_DYN
    uint32_t s = ci % get_compile_time_arg_val(12);  // (reassigned from the core pool split)
#else
    const uint32_t s = ci % get_compile_time_arg_val(12);
#endif
    const uint32_t t = ((ci / get_compile_time_arg_val(12)) % NTG) * TQC;  // this core's (first) packed Q tile

    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_aux = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(4);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(5);
    constexpr uint32_t M = get_compile_time_arg_val(6);
    constexpr uint32_t nkv = get_compile_time_arg_val(7);
    constexpr uint32_t block = get_compile_time_arg_val(8);  // positions per page-table block
    constexpr uint32_t kv_tile_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t pt_page_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t S = get_compile_time_arg_val(12);           // slice cores per kv head
    constexpr uint32_t min_chunks = get_compile_time_arg_val(13);  // fewest chunks per active slice
    constexpr uint32_t G = get_compile_time_arg_val(14);           // chunks per group
    constexpr uint32_t cap_groups = get_compile_time_arg_val(15);  // groups cb_k / cb_v hold
    constexpr uint32_t partial_tiles = get_compile_time_arg_val(16);
    constexpr auto q_args = TensorAccessorArgs<17>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto sink_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto lib_args = TensorAccessorArgs<sink_args.next_compile_time_args_offset()>();
#ifdef BA_OUT_SPLIT
    // (the second half of the root's output writes, BA_OUT_CONCAT: the output tensor, common arg BA_OUT_SPLIT)
    constexpr auto out_args = TensorAccessorArgs<lib_args.next_compile_time_args_offset()>();
#endif

    constexpr uint32_t tile = 2048;  // BF16 tile
    constexpr uint32_t Tt = BA_TQ;   // packed Q tiles per kv head (M / 4, 1 for M < 4: the tile's first M row groups)
    static_assert(Tt == (M + 3) / 4 && (M == 16 || M == 8 || M <= 4));
#ifdef BA_TT_USERS
#if defined(BA_TT_USER_ROWS) && BA_TT_USER_ROWS == 8
    // BA_TT_USER_ROWS = 8 (DFLASH_B2_R8, M = 16): tile groups 2 u, 2 u + 1 are user u: block rows 8 u .. 8 u + 7,
    // positions pos[8 u ..], page-table row 8 u; every tile group reads its own K / V (no leader / partner)
    static_assert(M == 16 && Tt == 4 && TQC == 1, "two users of 8 rows");
    constexpr uint32_t Mp = 8;  // this core's user's rows
    constexpr bool shared = false;
#else
    // BA_TT_USERS (DFlash two-user verify, M = 8): tile group t is user t: block rows 4 t .. 4 t + 3, positions
    // pos[4 t ..], page-table row 4 t; the tile groups read their own K / V (no leader / partner)
    static_assert(M == 8 && Tt == 2 && TQC == 1, "two users of 4 rows");
    constexpr uint32_t Mp = 4;  // this core's user's rows
    constexpr bool shared = false;
#endif
#else
    constexpr uint32_t Mp = M;
#ifdef BA_NOSHARE
    constexpr bool shared = false;  // (BA_NOSHARE: each tile group's core reads its own K / V from DRAM)
#else
    // the NTG tile groups' cores share the K / V reads: NTG = 2 one leader / partner pair; NTG = 4 (M = 16,
    // DFLASH_B1_LOOK16 / DFLASH_B1_K15) one leader and 3 partners
    constexpr bool shared = NTG == 2 || NTG == 4;
#endif
#endif
    constexpr uint32_t tpb = block / 32;
    const auto s_q = TensorAccessor(q_args, q_addr, tile);
    const auto s_k = TensorAccessor(k_args, k_addr, kv_tile_bytes);
    const auto s_v = TensorAccessor(v_args, v_addr, kv_tile_bytes);
    const auto s_pos = TensorAccessor(pos_args, pos_addr, pos_page_bytes);
    const auto s_pt = TensorAccessor(pt_args, pt_addr, pt_page_bytes);
    const auto s_sink = TensorAccessor(sink_args, sink_addr, tile);
    const auto s_lib = TensorAccessor(lib_args, lib_addr, 256);  // one 256-byte segment per page

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);  // [pos page | page-table row]
#if defined(BA_USER_ARG) && defined(BA_DYN)
    uint32_t S_eff = S, dyn_pfx = 0;  // this core's user's slice count and its first pool index
    // BA_DYN: the program's BA_DYN_N users share each (kv head, tile group)'s BA_DYN_N x S cores as one pool, split in
    // proportion to their history lengths (at least 1, at most BA_DYN_CAP each; every core computes the same split
    // from the same positions); pool index k = nominal user * S + nominal slice (the leader / partner pairs and the
    // core layout are unchanged)
    uint32_t user;
    volatile tt_l1_ptr int32_t* pos;
    {
        constexpr uint32_t n = BA_DYN_N;
        const uint32_t u0 = get_common_arg_val<uint32_t>(BA_USER_ARG);
        const uint32_t k = (ci / (S * NTG * BA_NKV)) * S + ci % S;
        const uint32_t off = u0 * M * 4, a = off & ~63u;
        uint32_t len = (off + n * M * 4 - a + 63) & ~63u;
        if (a + len > pos_page_bytes) {
            len = pos_page_bytes - a;
        }
        noc_async_read(s_pos.get_noc_addr(0) + a, scr, len);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr int32_t* P = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr + (off - a));
        uint32_t nc[n], c[n], sum = 0, tot = 0;
        for (uint32_t u = 0; u < n; ++u) {
            nc[u] = static_cast<uint32_t>(P[u * M + M - 1]) / 32 + 1;
            sum += nc[u];
        }
        constexpr uint32_t pool = n * S, extra = n * S - n;
        for (uint32_t u = 0; u < n; ++u) {
            c[u] = 1 + (extra * nc[u]) / sum;
            if (c[u] > BA_DYN_CAP) {
                c[u] = BA_DYN_CAP;
            }
            tot += c[u];
        }
        while (tot < pool) {  // the rest one at a time to the user with the most chunks per slice
            uint32_t best = n;
            for (uint32_t u = 0; u < n; ++u) {
                if (c[u] < BA_DYN_CAP && (best == n || nc[u] * c[best] > nc[best] * c[u])) {
                    best = u;
                }
            }
            if (best == n) {
                break;
            }
            ++c[best];
            ++tot;
        }
        uint32_t du = 0, pfx = 0;
        s = 255;  // (past every user's slices: an idle core)
        S_eff = 1;
        for (uint32_t u = 0; u < n; ++u) {
            if (k < pfx + c[u]) {
                du = u;
                s = k - pfx;
                S_eff = c[u];
                dyn_pfx = pfx;
                break;
            }
            pfx += c[u];
        }
        user = u0 + du;
        pos = P + du * M;
    }
#elif defined(BA_USER_ARG)
    // (several users per program: core list user-major, BA_NKV x BA_TQ x S cores per user)
    const uint32_t user =
        get_common_arg_val<uint32_t>(BA_USER_ARG) + ci / (get_compile_time_arg_val(12) * NTG * BA_NKV);
    // this user's M positions: the 64-byte aligned window holding them
    const uint32_t pos_off = user * M * 4, pos_a = pos_off & ~63u;
    noc_async_read(s_pos.get_noc_addr(0) + pos_a, scr, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr + (pos_off - pos_a));
#else
    constexpr uint32_t user = 0;
    noc_async_read(s_pos.get_noc_addr(0), scr, pos_page_bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr);
#endif
#ifdef BA_SPEC_TREE
    // (DFLASH_TREE, the 4-row batch-1 verify) row 3's position word with bit 30: its K / V slot is the low bits; its
    // mask also drops slots - 2, - 1 (the other branch's rows; one 32-position chunk with the slot, see below)
    static_assert(M == 4, "tree: the 4-row verify");
    const bool tree_ = (static_cast<uint32_t>(pos[3]) & 0x40000000u) != 0;
    if (tree_) {
        pos[3] = static_cast<int32_t>(static_cast<uint32_t>(pos[3]) & 0x3FFFFFFFu);
    }
#endif
#ifdef BA_TT_USERS
#if defined(BA_TT_USER_ROWS) && BA_TT_USER_ROWS == 8
    pos += 8 * (t / 2);  // this core's user's positions (BA_TT_USER_ROWS = 8)
    const uint32_t pt_row = 8 * (t / 2);
#else
    pos += 4 * t;  // this core's user's positions
    const uint32_t pt_row = 4 * t;
#endif
#else
    const uint32_t pt_row = user;
#endif
#ifdef BA_LANE_TREE
    // (DFLASH_LANE_TREE) a tree user's first position word carries LT_FLAG (lane_tree.hpp): cleared here (before the
    // writer's copy and every use); its rows' masks drop the non-ancestor slots below, the windows start at the depth
#if defined(BA_TT_USERS) || defined(BA_UNIFORM)
#error "BA_LANE_TREE: the lanes' 8-row verify blocks only"
#endif
    static_assert(M == 8, "BA_LANE_TREE: 8-row blocks");
    const bool ltree = (static_cast<uint32_t>(pos[0]) & LT_FLAG) != 0;
    if (ltree) {
        pos[0] = static_cast<int32_t>(static_cast<uint32_t>(pos[0]) & ~LT_FLAG);
    }
#endif
    {
        // the positions to this core's writer (BA_CB_POS): one DRAM read of them per core, not two
        cb_reserve_back(BA_CB_POS, 1);
        volatile tt_l1_ptr int32_t* wp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(BA_CB_POS));
        for (uint32_t r = 0; r < M; ++r) {
            wp[r] = pos[r < Mp ? r : Mp - 1];  // (BA_TT_USERS: the user's 4, the last repeated)
        }
#ifdef BA_DYN
        // the pool split to the writer: [user, slice, slices, first pool index]; pos from here on (the page-table read
        // overwrites the window the positions came in)
        wp[M] = static_cast<int32_t>(user);
        wp[M + 1] = static_cast<int32_t>(s);
        wp[M + 2] = static_cast<int32_t>(S_eff);
        wp[M + 3] = static_cast<int32_t>(dyn_pfx);
        pos = wp;
#endif
        cb_push_back(BA_CB_POS, 1);
    }
    uint32_t p0 = static_cast<uint32_t>(pos[0]);  // the block's first position (its K / V rows written by QKV)
    // row group i of this core's tile is block row 4 t + i (M < 4: the rows past M take the last row's position; their
    // queries are zero and their outputs are not written)
#ifdef BA_TT_USERS
#if defined(BA_TT_USER_ROWS) && BA_TT_USER_ROWS == 8
    // (BA_TT_USER_ROWS = 8: this core's tile holds its user's rows 4 (t % 2) .. 4 (t % 2) + 3)
    auto rowp = [&](uint32_t i, uint32_t tq = 0) -> int32_t { return pos[4 * (t % 2) + i]; };
#else
    auto rowp = [&](uint32_t i, uint32_t tq = 0) -> int32_t { return pos[i]; };
#endif
#else
    auto rowp = [&](uint32_t i, uint32_t tq = 0) -> int32_t {
        return pos[4 * (t + tq) + i < M ? 4 * (t + tq) + i : M - 1];
    };
#endif
#ifdef BA_UNIFORM
    // every row attends [lo, hi = pos[M - 1]] (the drafter; lo = 0, or hi + 1 - BA_WINDOW with a window): the last
    // chunk masked past hi (mask e = 0), with a window the first chunk before lo (mask e = 1, slice 0's chunk 0), no
    // sinks
#if defined(BA_TT_USERS) && defined(BA_TT_USER_ROWS)
#error "BA_UNIFORM with BA_TT_USERS: 4-row users only"
#endif
    // (BA_TT_USERS, DFLASH_B2_JOINT: this core's user's Mp = 4 rows, pos at them; Mp = M otherwise)
    const uint32_t hi = static_cast<uint32_t>(pos[Mp - 1]);
    // pos holds hi for every row, but the block's rows (written this round) are hi + 1 - M .. hi: a group ending
    // before hi may still hold some of them (the block crossing a chunk boundary), so it is not old before they land
    p0 = hi + 1 >= Mp ? hi + 1 - Mp : 0;
#ifdef BA_WINDOW
    const uint32_t lo = hi + 1 >= BA_WINDOW ? hi + 1 - BA_WINDOW : 0;
#else
    const uint32_t lo = 0;
#endif
    const BaSlice sl = ba_slice(hi, hi, s, S, min_chunks, lo / 32);
    constexpr bool has_sink = false;
#elif defined(BA_SWIN)
    // BA_SWIN (the verify's sliding-window layers): row r attends [lo(r), pos[r]], lo(r) = pos[r] + 1 - BA_SWIN (0 at
    // most): causal masks on the block's chunks, window masks (tiles 3, 4: row group i keeps the columns at positions
    // >= lo(4 t + i)) on the window's first 2 chunks lo(0) / 32 + e; the history starts at chunk lo(0) / 32
    static_assert(BA_SWIN >= 128, "the window's first 2 chunks lie before the block's chunks");
    const uint32_t w_lo = static_cast<uint32_t>(pos[0]) + 1 >= BA_SWIN ? pos[0] + 1 - BA_SWIN : 0;
    const BaSlice sl = ba_slice(p0, static_cast<uint32_t>(pos[Mp - 1]), s, S, min_chunks, w_lo / 32);
    constexpr bool has_sink = true;
#elif defined(BA_DYN)
    const BaSlice sl = ba_slice(p0, static_cast<uint32_t>(pos[Mp - 1]), s, S_eff, min_chunks);
    constexpr bool has_sink = true;
#else
    const BaSlice sl = ba_slice(p0, static_cast<uint32_t>(pos[Mp - 1]), s, S, min_chunks);
    constexpr bool has_sink = true;
#endif
#ifdef BA_SWIN
    constexpr uint32_t NM = 4;
#else
    constexpr uint32_t NM = 2;
#endif
    volatile tt_l1_ptr uint32_t* qkv_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(BA_WAIT_SEM));
    auto kv_ready = [&]() {
        invalidate_l1_cache();
        return *qkv_sem >= BA_WAIT_N;
    };
#ifdef BA_PATCH
    // BA_PATCH (the drafter, fused with its K / V cache write, dflash/kv_write.py DraftKVWrite.parts notify): the
    // block's chunks (holding rows hi + 1 - M .. hi) are read from DRAM with the old ones (their other rows are old),
    // and the block's rows are patched in from the head-sharded K / V (row r: user core r's shard, kv head g = tile row
    // g) once the KV write signals that those are written (BA_WAIT_N): the cache write is off this op's path.
    // common args BA_PATCH..: [k_src, v_src, noc (x << 8 | y) per row (2 per word)]
#endif
    if (sl.c_hi == sl.c_lo) {
        // idle slice: done (the QKV writers' increments may still land here: harmless, the next program on this core
        // starts after this one completes, i.e. after those writers' atomic barriers)
        return;
    }
    // only this slice's page-table entries (every core reading the whole row would hit one DRAM bank with cores x
    // the row): entries [e0, e1), read from the 64-byte boundary at or below e0
    const uint32_t e0 = sl.c_lo * 32 / block, e1 = (sl.c_hi * 32 - 1) / block + 1;
    const uint32_t a0 = (e0 * 4) & ~63u;
    const uint32_t a1 = (e1 * 4 + 63) & ~63u;
    noc_async_read(s_pt.get_noc_addr(pt_row) + a0, scr + 256, (a1 < pt_page_bytes ? a1 : pt_page_bytes) - a0);
    noc_async_read_barrier();
    const uint32_t pt_first = a0 / 4;  // the first entry read (pt[] below indexes entries from it)
    const uint32_t nc = sl.c_hi - sl.c_lo;
    const uint32_t n_groups = (nc + G - 1) / G;

    // aux: scaler, causal masks, sink-column mask, sink tile, zero tile
    constexpr uint32_t NMT = NM * TQC;  // the core's mask tiles (tile tq's at 1 + NM tq ..)
#ifdef BA_LMM
    constexpr uint32_t n_aux = NMT + 5;  // (+ a ones tile: the row sum of P as P . ones)
#else
    constexpr uint32_t n_aux = NMT + 4;
#endif
    cb_reserve_back(cb_aux, n_aux);
    const uint32_t aux = get_write_ptr(cb_aux);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < tile; z += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, aux + z, MEM_ZEROS_SIZE);
        noc_async_read(zeros, aux + (NMT + 3) * tile + z, MEM_ZEROS_SIZE);
    }
    if (has_sink &&
        s == 0) {  // the sink tile (aux NM + 2): kv head g's rows of the heads' sink tile, in every row group
        const uint64_t src = s_sink.get_noc_addr(0);
        for (uint32_t i = 0; i < 4; ++i) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(src + rows8(g, f), aux + (NMT + 2) * tile + rows8(i, f), 256);
            }
        }
    }
    // mask tile: row group i keeps columns [from, keep[i]) (BF16 -1e30 elsewhere): its 8 segments (8 rows x 16
    // columns) copied from the mask library (segment (a, b, f) = half f of a row group keeping columns [a, b), a, b in
    // 0 .. 32)
    // (from_i: per row group, overriding from)
    auto mask = [&](uint32_t a, const uint32_t* keep, uint32_t from = 0, const uint32_t* from_i = nullptr) {
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t fr = from_i ? from_i[i] : from;
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(s_lib.get_noc_addr((fr * 33 + keep[i]) * 2 + f), aux + a * tile + rows8(i, f), 256);
            }
        }
    };
    // only the causal masks of the block's chunks this slice holds (chunk c_block + e)
    for (uint32_t e = 0; e < 2; ++e) {
        const uint32_t c = sl.c_block + e;
        if (c < sl.c_lo || c >= sl.c_hi) {
            continue;
        }
        for (uint32_t tq = 0; tq < TQC; ++tq) {
            uint32_t keep[4];
            const int32_t c0 = static_cast<int32_t>(c * 32);
            for (uint32_t i = 0; i < 4; ++i) {
#ifdef BA_UNIFORM
                const int32_t k = pos[Mp - 1] - c0 + 1;
#else
                const int32_t k = rowp(i, tq) - c0 + 1;
#endif
                keep[i] = k < 0 ? 0 : (k > 32 ? 32 : static_cast<uint32_t>(k));
            }
#ifdef BA_UNIFORM
            // the window's first chunk is this one too: keep [lo % 32, ..)
            mask(1 + NM * tq + e, keep, c == lo / 32 ? lo % 32 : 0);
#else
            mask(1 + NM * tq + e, keep);
#endif
        }
    }
#ifdef BA_UNIFORM
    // the window's first chunk (slice 0's chunk 0) when it is not the last: keep [lo % 32, 32)
    if (sl.c_lo == lo / 32 && (lo % 32) && lo / 32 != hi / 32) {
        const uint32_t keep32[4] = {32, 32, 32, 32};
        mask(1 + 1, keep32, lo % 32);
    }
#endif
#ifdef BA_SWIN
    // the window masks of chunks w_lo / 32 + e this slice holds: row group i keeps [lo(4 t + i) - c0, 32)
    for (uint32_t e = 0; e < 2; ++e) {
        const uint32_t c = w_lo / 32 + e;
        if (c < sl.c_lo || c >= sl.c_hi) {
            continue;
        }
        const uint32_t keep32[4] = {32, 32, 32, 32};
        uint32_t from[4];
        for (uint32_t i = 0; i < 4; ++i) {
#ifdef BA_LANE_TREE
            // (a tree row's window starts below its logical position start + depth)
            const int32_t lo_i = (ltree ? pos[0] + static_cast<int32_t>(LT_DEPTH[(4 * t + i) & 7]) : rowp(i)) + 1 -
                                 static_cast<int32_t>(BA_SWIN);
#else
            const int32_t lo_i = rowp(i) + 1 - static_cast<int32_t>(BA_SWIN);
#endif
            const int32_t a = lo_i - static_cast<int32_t>(c * 32);
            from[i] = a < 0 ? 0 : (a > 32 ? 32 : static_cast<uint32_t>(a));
        }
        mask(3 + e, keep32, 0, from);
    }
#endif
    if (has_sink && s == 0) {
        const uint32_t keep1[4] = {1, 1, 1, 1};
        mask(1 + NMT, keep1);
    }
    noc_async_read_barrier();  // the zero fill / sink / masks
#ifdef BA_LANE_TREE
    if (ltree) {
        // block row r = 4 (t + tq) + i must not see the slots LT_EXCL[r] (positions p0 + x): -1e30 in their columns of
        // the block chunks' causal mask tiles (8 query-head rows x 1 column each, BF16)
        for (uint32_t tq = 0; tq < TQC; ++tq) {
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t r = 4 * (t + tq) + i;
                const uint32_t ex = r < 8 ? LT_EXCL[r] : 0u;
                for (uint32_t x = 0; x < 8; ++x) {
                    if (((ex >> x) & 1u) == 0) {
                        continue;
                    }
                    const uint32_t P = p0 + x, c = P / 32;
                    if (c < sl.c_lo || c >= sl.c_hi || c < sl.c_block || c >= sl.c_block + 2) {
                        continue;
                    }
                    const uint32_t col = P % 32;
                    const uint32_t b_ =
                        aux + (1 + NM * tq + (c - sl.c_block)) * tile + rows8(i, col / 16) + (col % 16) * 2;
                    for (uint32_t k = 0; k < 8; ++k) {
                        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(b_ + k * 32) = 0xF14Au;
                    }
                }
            }
        }
    }
#endif
#ifdef BA_SPEC_TREE
    if (tree_) {
        // row group 3 (block row 3) of the mask of chunk S / 32 (a block chunk: S <= pos[0] + 3): columns of slots
        // S - 2, S - 1 to -1e30 (8 query-head rows x 2 columns, BF16)
        static_assert(TQC == 1, "tree: one packed Q tile per core");
        const uint32_t S = static_cast<uint32_t>(pos[3]), c = S / 32;
        if (c >= sl.c_lo && c < sl.c_hi && c >= sl.c_block && c < sl.c_block + 2) {
            const uint32_t mt = aux + (1 + (c - sl.c_block)) * tile;
            for (uint32_t x = (S - 2) & 31; x <= ((S - 1) & 31); ++x) {
                const uint32_t base = mt + rows8(3, x / 16) + (x % 16) * 2;
                for (uint32_t k = 0; k < 8; ++k) {
                    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base + k * 32) = 0xF14Au;
                }
            }
        }
    }
#endif
    // scaler: 1.0 in row 0 of each face (BF16)
    volatile tt_l1_ptr uint16_t* sc = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(aux);
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t c = 0; c < 16; ++c) {
            sc[f * 256 + c] = 0x3F80;
        }
    }
#ifdef BA_LMM
    {
        volatile tt_l1_ptr uint32_t* on = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(aux + (NMT + 4) * tile);
        for (uint32_t i = 0; i < 512; ++i) {
            on[i] = 0x3F803F80;
        }
    }
#endif
    cb_push_back(cb_aux, n_aux);
    BA_PH("R_AUX");

    // K / V groups pipelined (up to cap_groups in flight, NOC transaction id 1 + slot), pushed in order as each
    // lands; Q as soon as the QKV writers have signalled (a group holding the block's rows waits for it too)
    volatile tt_l1_ptr int32_t* pt = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr + 256);
    const uint32_t k_base = get_write_ptr(cb_k), v_base = get_write_ptr(cb_v);  // fresh CBs: slot 0
    constexpr uint32_t group_pages = 2 * G;
    auto issue_group = [&](uint32_t gi) {
        const uint32_t slot = gi % cap_groups;
        noc_async_read_set_trid(1 + slot);
#ifdef BA_V_NOC1
        noc_async_read_set_trid(1 + slot, 1);
#endif
        const uint32_t kl1 = k_base + slot * group_pages * kv_tile_bytes,
                       vl1 = v_base + slot * group_pages * kv_tile_bytes;
        const uint32_t j0 = gi * G, j1 = j0 + G < nc ? j0 + G : nc;
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t p = (sl.c_lo + j) * 32;
            const uint32_t blk = static_cast<uint32_t>(pt[p / block - pt_first]);
            const uint32_t t0 = ((blk * nkv + g) * tpb + (p % block) / 32) * 2;
            for (uint32_t d = 0; d < 2; ++d) {
#if !defined(BA_SKIP_KV) || BA_SKIP_KV == 1
#ifdef BA_MMBLOCK  // (K group layout [d][j]: the compute kernel's matmul_block reads a row of chunks per inner tile)
                noc_async_read(s_k.get_noc_addr(t0 + d), kl1 + (d * G + (j - j0)) * kv_tile_bytes, kv_tile_bytes);
#else
                noc_async_read(s_k.get_noc_addr(t0 + d), kl1 + (2 * (j - j0) + d) * kv_tile_bytes, kv_tile_bytes);
#endif
#endif
#if !defined(BA_SKIP_KV)
#ifdef BA_V_NOC1  // (img_b1att) the V reads on NOC 1 (the writer, BRISC, owns NOC 1 but reads nothing in the K / V phase)
                noc_async_read(s_v.get_noc_addr(t0 + d, 0, 1), vl1 + (2 * (j - j0) + d) * kv_tile_bytes, kv_tile_bytes, 1);
#else
                noc_async_read(s_v.get_noc_addr(t0 + d), vl1 + (2 * (j - j0) + d) * kv_tile_bytes, kv_tile_bytes);
#endif
#endif
            }
        }
        noc_async_read_set_trid(0);
#ifdef BA_V_NOC1
        noc_async_read_set_trid(0, 1);
#endif
    };
#ifdef BA_PATCH
    const uint32_t kv_c0 = (hi + 1 - Mp) / 32;  // the block's first chunk
    auto block_chunks = [&](uint32_t gi) {     // group gi holds a block chunk
        const uint32_t c0 = sl.c_lo + gi * G, c1 = sl.c_lo + ((gi + 1) * G < nc ? (gi + 1) * G : nc);
        return c1 > kv_c0 && c0 <= hi / 32;
    };
#endif
    // a group is old when its last chunk ends before position p0 (the QKV writes start there)
    auto old_group = [&](uint32_t gi) {
#ifdef BA_PATCH
        return true;  // (the block's rows are patched in after the read)
#endif
        const uint32_t j_last = (gi + 1) * G < nc ? (gi + 1) * G - 1 : nc - 1;
        return (sl.c_lo + j_last) * 32 + 31 < p0;
    };
    bool q_done = false;
    auto read_q = [&]() {
        cb_reserve_back(cb_q, 2 * TQC);
        const uint32_t ql1 = get_write_ptr(cb_q);
        if constexpr (M < 4) {  // the tile's rows past the block's M rows: zero queries
#ifdef BA_Q_SPLIT
            constexpr uint32_t zt = 1;  // (column tile 1: the writer's)
#else
            constexpr uint32_t zt = 2;
#endif
            for (uint32_t z = 0; z < zt * tile; z += MEM_ZEROS_SIZE) {
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ql1 + z, MEM_ZEROS_SIZE);
            }
            noc_async_read_barrier();
        }
        noc_async_read_set_trid(15);
#ifdef BA_Q_HEADS
        // Q in the heads layout [1, heads, rows, 64] (the RoPE output: head h's row tile rt at pages (h BA_Q_HEADS +
        // rt) 2 + d, row R = block row r BA_Q_RSTRIDE + user): packed tile (t, d) row 8 i + j = row 4 t + i of head 8 g
        // + j, one 32-byte face row per (i, j, f) (BA_Q_SPLIT: column tile 1 read by the writer, flag BA_Q_SEM)
#ifdef BA_Q_SPLIT
        constexpr uint32_t n_qd = 1;
#else
        constexpr uint32_t n_qd = 2;
#endif
        for (uint32_t tq = 0; tq < TQC; ++tq) {  // (page 2 tq + d)
        for (uint32_t d = 0; d < n_qd; ++d) {
            for (uint32_t i = 0; i < 4 && 4 * (t + tq) + i < M; ++i) {
                const uint32_t R = (4 * (t + tq) + i) * BA_Q_RSTRIDE + user, rr = R % 32;
                for (uint32_t j = 0; j < 8; ++j) {
                    const uint64_t src = s_q.get_noc_addr(((8 * g + j) * BA_Q_HEADS + R / 32) * 2 + d);
                    const uint32_t pr = 8 * i + j;
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_read(
                            src + ((rr / 16) * 2 + f) * 512 + (rr % 16) * 32,
                            ql1 + (2 * tq + d) * tile + ((pr / 16) * 2 + f) * 512 + (pr % 16) * 32,
                            32);
                    }
                }
            }
        }
        }
#elif defined(BA_Q_ROWS)
        // Q in the rows layout [1, M, heads, 64] (row r's tiles 2 r + d, heads in tile rows): gather packed tile (t, d)
        // rows 8 i .. 8 i + 7 = row 4 t + i's heads 8 g .. 8 g + 7 (256-byte segments per 16-column half f)
        for (uint32_t tq = 0; tq < TQC; ++tq) {
        for (uint32_t d = 0; d < 2; ++d) {
            for (uint32_t i = 0; i < 4 && 4 * (t + tq) + i < M; ++i) {
                const uint64_t src = s_q.get_noc_addr(2 * (4 * (t + tq) + i) + d);
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(src + rows8(g, f), ql1 + (2 * tq + d) * tile + rows8(i, f), 256);
                }
            }
        }
        }
#else
        for (uint32_t d = 0; d < 2 * TQC; ++d) {
            noc_async_read(s_q.get_noc_addr((g * Tt + t) * 2 + d), ql1 + d * tile, tile);
        }
#endif
        noc_async_read_set_trid(0);
        noc_async_read_barrier_with_trid(15);
#ifdef BA_Q_SPLIT
        {
            volatile tt_l1_ptr uint32_t* qf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(BA_Q_SEM));
            while (*qf == 0) {
                invalidate_l1_cache();
            }
            *qf = 0;
        }
#endif
        cb_push_back(cb_q, 2 * TQC);
        BA_PH("R_Q");
        q_done = true;
    };
#ifdef BA_PATCH
    // the block's rows of group gi's chunks (landed in its slot): row r (position hi + 1 - M + r) = head row g of user
    // core r's K / V shard (2 tiles d, 32 bytes per face f) -> row pos % 32 of the chunk's tiles
    auto patch = [&](uint32_t gi) {
        const uint32_t slot = gi % cap_groups;
        const uint32_t kl1 = k_base + slot * group_pages * kv_tile_bytes,
                       vl1 = v_base + slot * group_pages * kv_tile_bytes;
        const uint32_t k_src = get_common_arg_val<uint32_t>(BA_PATCH),
                       v_src = get_common_arg_val<uint32_t>(BA_PATCH + 1);
        const uint32_t src_off = (g < 16 ? 0 : 1024) + (g % 16) * 32;
        const uint32_t c0 = sl.c_lo + gi * G;
#if defined(BA_TT_USERS)
        const uint32_t r0 = 4 * t;  // (DFLASH_B2_JOINT: this core's user's block rows 4 t ..)
#else
        const uint32_t r0 = 0;
#endif
        for (uint32_t r = 0; r < Mp; ++r) {
            const uint32_t p = hi + 1 - Mp + r, c = p / 32;
            if (c < c0 || c >= c0 + G || c >= sl.c_hi) {
                continue;
            }
            const uint32_t j = c - c0;
            const uint32_t nw = get_common_arg_val<uint32_t>(BA_PATCH + 2 + (r0 + r) / 2) >> (16 * ((r0 + r) % 2));
            const uint32_t x = (nw >> 8) & 0xFF, y = nw & 0xFF;
            const uint32_t rr = p % 32;
            const uint32_t dst_off = (rr < 16 ? 0 : 1024) + (rr % 16) * 32;
            for (uint32_t d = 0; d < 2; ++d) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t so = d * tile + src_off + f * 512, dof = (2 * j + d) * tile + dst_off + f * 512;
#ifdef BA_MMBLOCK
                    noc_async_read(get_noc_addr(x, y, k_src + so), kl1 + (d * G + j) * tile + dst_off + f * 512, 32);
#else
                    noc_async_read(get_noc_addr(x, y, k_src + so), kl1 + dof, 32);
#endif
                    noc_async_read(get_noc_addr(x, y, v_src + so), vl1 + dof, 32);
                }
            }
        }
        noc_async_read_barrier();
    };
#endif
    uint32_t pushed = 0;
    uint32_t issued = 0;
    // The shared K / V reads (2 tile groups, 1 Q tile per core): the tile-group-0 core of each (kv head, slice) reads
    // K / V from DRAM (the leader); its tile-group-1 partner copies each landed group from the leader's L1 (2 NOC reads
    // per group, the same CB addresses) instead: one DRAM read for both Q tiles. The groups holding the block's rows
    // (only readable after QKV, on the critical path) the partner reads from DRAM itself. Program semaphores:
    // BA_LAND_SEM on the partner (groups landed in the leader), BA_COPY_SEM on the leader (groups the partner has
    // copied: a slot is reused after).
    const bool leader = !shared || (ci / S) % NTG == 0;
#if BA_TQ == 4
    // (Tt = 4: a partner's pnx / pny is its leader, tile group 0 of its (kv head, slice); a leader's the first partner)
    const uint32_t partner = !shared ? ci : leader ? ci + S : ci - t * S;
#else
    const uint32_t partner = !shared ? ci : leader ? ci + S : ci - S;  // (one tile per kv head: no partner)
#endif
    const uint32_t pnw = get_common_arg_val<uint32_t>(7 + BA_NIDX + partner / 2) >> (16 * (partner % 2));
    const uint32_t pnx = (pnw >> 8) & 0xFF, pny = pnw & 0xFF;
    volatile tt_l1_ptr uint32_t* land_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(BA_LAND_SEM));
    volatile tt_l1_ptr uint32_t* copy_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(BA_COPY_SEM));
#if BA_TQ == 4
    // the leader's partners t = 1 .. 3 (cores ci + t S): noc coordinates; each partner t counts its copies in bits
    // [10 (t - 1), 10 t) of the leader's BA_COPY_SEM (at most 1023 groups per slice)
    constexpr uint32_t n_part = 3;
    uint32_t px4[n_part], py4[n_part];
    for (uint32_t k = 0; k < n_part; ++k) {
        const uint32_t pk = shared && leader ? ci + (k + 1) * S : ci;
        const uint32_t w = get_common_arg_val<uint32_t>(7 + BA_NIDX + pk / 2) >> (16 * (pk % 2));
        px4[k] = (w >> 8) & 0xFF;
        py4[k] = w & 0xFF;
    }
    auto copied_min = [&]() -> uint32_t {  // groups every partner has copied
        const uint32_t v = *copy_sem;
        uint32_t m = v & 0x3FF;
        for (uint32_t k = 1; k < n_part; ++k) {
            const uint32_t c = (v >> (10 * k)) & 0x3FF;
            m = c < m ? c : m;
        }
        return m;
    };
    auto slot_free = [&](uint32_t gi) {  // every partner has copied what this slot held before
        invalidate_l1_cache();
        return !shared || gi < cap_groups || copied_min() >= gi - cap_groups + 1;
    };
#else
    auto slot_free = [&](uint32_t gi) {  // the partner has copied what this slot held before
        invalidate_l1_cache();
        return !shared || gi < cap_groups || *copy_sem >= gi - cap_groups + 1;
    };
#endif
    if (!leader) {
        while (pushed < n_groups) {
            invalidate_l1_cache();
            if (!q_done && kv_ready()) {
                read_q();
                continue;
            }
            if (!cb_pages_reservable_at_back(cb_k, group_pages) || !cb_pages_reservable_at_back(cb_v, group_pages)) {
                continue;
            }
            if (old_group(pushed)) {
                // prefetched by the leader before QKV ends: copy it from the leader's L1
                if (*land_sem < pushed + 1) {
                    continue;
                }
                const uint32_t off = (pushed % cap_groups) * group_pages * kv_tile_bytes;
                noc_async_read_set_trid(1);
                noc_async_read(get_noc_addr(pnx, pny, k_base + off), k_base + off, group_pages * kv_tile_bytes);
                noc_async_read(get_noc_addr(pnx, pny, v_base + off), v_base + off, group_pages * kv_tile_bytes);
                noc_async_read_set_trid(0);
            } else {
                // holds the block's rows (written by QKV): read straight from DRAM after Q, no hop via the leader
                if (!q_done) {
                    continue;
                }
                issue_group(pushed);
                noc_async_read_barrier_with_trid(1 + pushed % cap_groups);
            }
            noc_async_read_barrier_with_trid(1);
            cb_push_back(cb_k, group_pages);
            cb_push_back(cb_v, group_pages);
            ++pushed;
#if BA_TQ == 4
            noc_semaphore_inc(get_noc_addr(pnx, pny, get_semaphore(BA_COPY_SEM)), 1u << (10 * (t - 1)));
#else
            noc_semaphore_inc(get_noc_addr(pnx, pny, get_semaphore(BA_COPY_SEM)), 1);
#endif
        }
        issued = n_groups;
    }
    while (pushed < n_groups) {
#if defined(BA_Q_FIRST) && !defined(BA_DYN)
        // (BA_Q_FIRST: Q ahead of further K / V issues: the compute's first op waits for it)
        if (!q_done && kv_ready()) {
            read_q();
        }
#endif
        while (issued < n_groups && issued - pushed < cap_groups && (q_done || old_group(issued)) &&
               slot_free(issued) && cb_pages_reservable_at_back(cb_k, (issued - pushed + 1) * group_pages) &&
               cb_pages_reservable_at_back(cb_v, (issued - pushed + 1) * group_pages)) {  // V frees later than K
            issue_group(issued++);
        }
        if (!q_done && kv_ready()) {
            read_q();
            continue;
        }
        if (issued > pushed) {
            noc_async_read_barrier_with_trid(1 + pushed % cap_groups);
#ifdef BA_V_NOC1
            noc_async_read_barrier_with_trid(1 + pushed % cap_groups, 1);
#endif
#ifdef BA_PATCH
            if (block_chunks(pushed)) {
                if (!q_done) {
                    while (!kv_ready()) {  // the source shards (and Q) written
                    }
                    read_q();
                }
                patch(pushed);
            }
#endif
            cb_push_back(cb_k, group_pages);
            cb_push_back(cb_v, group_pages);
            ++pushed;
            if (shared) {
#if BA_TQ == 4
                for (uint32_t k = 0; k < n_part; ++k) {  // the partners may copy it
                    noc_semaphore_inc(get_noc_addr(px4[k], py4[k], get_semaphore(BA_LAND_SEM)), 1);
                }
#else
                noc_semaphore_inc(get_noc_addr(pnx, pny, get_semaphore(BA_LAND_SEM)), 1);  // the partner may copy it
#endif
            }
        } else if (!q_done) {
            while (!kv_ready()) {  // nothing in flight: the next group needs the block's rows
            }
            read_q();
        }
        // else: the CBs are full (compute frees a slot)
    }
    if (!q_done) {
        while (!kv_ready()) {
        }
        read_q();
    }
    if (shared && leader) {  // the slots stay readable until the partner has copied the last groups
        while (true) {
            invalidate_l1_cache();
#if BA_TQ == 4
            if (copied_min() >= n_groups) {
#else
            if (*copy_sem >= n_groups) {
#endif
                break;
            }
        }
    }
    BA_PH("R_KVDONE");
    noc_async_atomic_barrier();

    // the global read barrier too: the loops above wait on per-transaction-id counts only, and a read response still
    // to be counted in the NOC's received count at kernel exit leaves the next kernel's global read barrier waiting
    // forever (the same race hung the grouped MoE, gmoe_gu_reader.cpp)
    noc_async_read_barrier();
#ifdef BA_V_NOC1
    for (uint32_t i = 0; i < cap_groups; ++i) {  // (every NOC 1 read landed before exit)
        noc_async_read_barrier_with_trid(1 + i, 1);
    }
#endif
    // the children's partials (their writers fill slot r of cb_recv and set bit r of the tree semaphore)
    volatile tt_l1_ptr uint32_t* tree_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(BA_TREE_SEM));
#if defined(BA_TREE_TILE) && !defined(BA_DYN)
    for (uint32_t i = 0; i < sl.recv_rounds; ++i) {
        for (uint32_t t = 0; t < 2; ++t) {
            cb_reserve_back(cb_recv, 4);
            while ((*tree_sem & (1u << (2 * i + t))) == 0) {
                invalidate_l1_cache();
            }
            cb_push_back(cb_recv, 4);
        }
    }
#else
    for (uint32_t i = 0; i < sl.recv_rounds; ++i) {
        const uint32_t r = i;
        cb_reserve_back(cb_recv, partial_tiles);
        while ((*tree_sem & (1u << r)) == 0) {
            invalidate_l1_cache();
        }
        cb_push_back(cb_recv, partial_tiles);
    }
#endif
    if (sl.recv_rounds) {
        noc_semaphore_set(tree_sem, 0);
    }
    BA_PH("R_RECV");
#ifdef BA_OUT_SPLIT
    // the root's output, column tile d = 1 of its packed tile (the writer writes d = 0; 64 32-byte writes each: the
    // writer alone left a ~5 us tail after the compute's last tile); the writer pops cb_out after this core's flag
    if (sl.send_round < 0) {
        const auto s_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(BA_OUT_SPLIT), tile);
        cb_wait_front(BA_CB_OUT, 2 * TQC);
        const uint32_t src = get_read_ptr(BA_CB_OUT);
        constexpr uint32_t d = 1;
        for (uint32_t tq = 0; tq < TQC; ++tq) {  // (cb_out page 2 tq + d)
        for (uint32_t i = 0; i < 4 && 4 * (t + tq) + i < M; ++i) {
            const uint32_t R = (4 * (t + tq) + i) * BA_Q_RSTRIDE + user, rr = R % 32;
            for (uint32_t j = 0; j < 8; ++j) {
                const uint64_t dst = s_out.get_noc_addr((R / 32) * BA_OUT_CONCAT + 2 * (8 * g + j) + d);
                const uint32_t pr = 8 * i + j;
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(
                        src + (2 * tq + d) * tile + ((pr / 16) * 2 + f) * 512 + (pr % 16) * 32,
                        dst + ((rr / 16) * 2 + f) * 512 + (rr % 16) * 32,
                        32);
                }
            }
        }
        }
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(BA_OUT_SEM)) = 1;
    }
#endif
    BA_PH("R_END");
}
