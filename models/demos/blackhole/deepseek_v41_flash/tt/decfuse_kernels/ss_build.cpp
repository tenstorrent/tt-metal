// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DSV41_FUSE_STEP_STATE (tt/fused_step_state.py). Round-start step-state build of DeepSeek-V4.1-Flash decode
// as ONE data-movement-only program (one dataflow kernel per core, no compute kernel), replacing ~50 tiny ttnn ops
// per layer kind (rel8 tt/paged_attention.py:359-415, tt/rope_compact.py:100-171).
//
// Every core: (1) reads pos [T] int32 (one RM page), (2) derives idx / gi / ent / nu / vmax / valid with integer
// maths (exact: ratio r is 0, 1 or 2, positions < 2^24), (3) gathers the 64-wide bf16 cos / sin rows of the positions
// it needs from the compact [P,64] tables (RM pages of 128 B, page id = position), (4) writes its range of output
// pages:
//   K_ROPE_USER  [1,T,1,W] or [T,1,1,W] TILE: page u*wt + j; row 0 = const (j < wt-2) or rope values (j = wt-2, wt-1)
//   K_ROPE_ROWS  [1,1,T,W] TILE: page j; rows 0..T-1 = const or the rope values of user u
//   K_ENT        [T] int32 RM, one page; K_VALID [1,1,1,1] uint32 RM; K_NVALID [T,1,1,1] fp32 TILE, element (0,0) =
//   nu[u]
// Constant pages come from L1 templates built once per core (1.0 / 0.0 / -0.0 rows), rope pages from two
// zero-initialised build buffers whose data rows are overwritten per page (no per-page zeroing).
// Tile layout (bf16, 32x32): 4 faces of 16x16, face = (row/16)*2 + col/16, element offset in face (row%16)*16 + col%16.
//
// Compile-time args: 0 T, 1 r, 2 log2(r), 3 number of outputs, 4 scratch CB, 5 table page bytes (128), 6 scratch bytes,
//                    7 rope only (1: the outputs are persistent and their constant pages already written, so only the
//                    two rope tile columns of each rope output, ent, valid and nvalid are walked; DSV41_FUSE_STEP_STATE=2)
// Runtime args: 0 pos addr, 1 C table addr, 2 S table addr, 3 first global page, 4 page count,
//               5 + 8k: output k = {addr, page bytes, kind, width tiles, const bf16 bits, table, negate, position set}
// SS_BROKEN_MATH: gi = pos and ent = pos (S2 must fail). SS_BROKEN_NOPUSH: waits on semaphore 0 forever (S3 hang).
// UNVERIFIED: 4 B / T*4 B DRAM page writes of the RM outputs (stock writes them; alignment rules of the NoC for
// sub-32 B DRAM writes not checked), MEM_ZEROS_BASE availability on the simulator.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t K_ROPE_USER = 0, K_ROPE_ROWS = 1, K_ENT = 2, K_VALID = 3, K_NVALID = 4;
constexpr uint32_t TILE_BF16 = 2048, TILE_FP32 = 4096, ROPE = 64;

FORCE_INLINE void zero_l1(uint32_t addr, uint32_t bytes) {
    // hardware zeros region, the usual way stock kernels clear L1
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes) {
        const uint32_t n = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(zeros, addr, n);
        addr += n;
        bytes -= n;
    }
    noc_async_read_barrier();
}

FORCE_INLINE uint32_t bf16_off(uint32_t row, uint32_t col) {
    return (((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15)) * 2;
}

FORCE_INLINE void fill_row_const(uint32_t tile, uint32_t row, uint16_t bits) {
    volatile tt_l1_ptr uint16_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile + bf16_off(row, 0));
    volatile tt_l1_ptr uint16_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile + bf16_off(row, 16));
    for (uint32_t c = 0; c < 16; ++c) {
        p0[c] = bits;
        p1[c] = bits;
    }
}

// stock ttnn.neg: sign flip, but a zero result is +0.0 (measured on ttsim: no -0.0 in its output)
FORCE_INLINE uint16_t neg_bf16(uint16_t v) { return (v & 0x7FFF) ? static_cast<uint16_t>(v ^ 0x8000) : 0; }

// row `row` of a bf16 tile <- 32 bf16 values starting at `src` (optionally negated as stock ttnn.neg does)
FORCE_INLINE void fill_row_vals(uint32_t tile, uint32_t row, uint32_t src, bool neg) {
    volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    volatile tt_l1_ptr uint16_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile + bf16_off(row, 0));
    volatile tt_l1_ptr uint16_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile + bf16_off(row, 16));
    for (uint32_t c = 0; c < 16; ++c) {
        p0[c] = neg ? neg_bf16(s[c]) : s[c];
        p1[c] = neg ? neg_bf16(s[16 + c]) : s[16 + c];
    }
}

// exact int -> fp32 bits for 0 <= v < 2^24 (no FPU on the data-movement RISC-V)
FORCE_INLINE uint32_t u2f(uint32_t v) {
    if (v == 0) {
        return 0;
    }
    const uint32_t msb = 31 - __builtin_clz(v);
    return ((127 + msb) << 23) | ((v << (23 - msb)) & 0x7FFFFF);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t R = get_compile_time_arg_val(1);
    constexpr uint32_t LOG2R = get_compile_time_arg_val(2);
    constexpr uint32_t NOUT = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(4);
    constexpr uint32_t TAB_PAGE = get_compile_time_arg_val(5);
    constexpr uint32_t ROPE_ONLY = get_compile_time_arg_val(7);
    static_assert(T >= 1 && T <= 32, "one tile row of users");

    const uint32_t pos_addr = get_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_arg_val<uint32_t>(1);
    const uint32_t s_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);

#ifdef SS_BROKEN_NOPUSH
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 1);
#endif

    // scratch layout inside the one CB page
    cb_reserve_back(cb_scr, 1);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t POS = base;                          // 128 B
    const uint32_t ROWS = base + 128;                   // [set 2][table 2][32 users][64 bf16] = 16 KiB
    const uint32_t TPL = ROWS + 2 * 2 * 32 * TAB_PAGE;  // 6 constant templates x 2 KiB (user/rows x 1.0/0.0/-0.0)
    const uint32_t BUILD = TPL + 6 * TILE_BF16;         // 2 rope build buffers x 2 KiB
    const uint32_t FBUILD = BUILD + 2 * TILE_BF16;      // fp32 build buffer 4 KiB (nvalid), RM staging after it
    const uint32_t RMST = FBUILD + TILE_FP32;           // 128 B for ent / valid

    // (1) positions
    const InterleavedAddrGen<true> pos_g = {.bank_base_address = pos_addr, .page_size = T * 4};
    noc_async_read(pos_g.get_noc_addr(0), POS, T * 4);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(POS);

    // (2) integer maths, as the stock ops compute it (see step_state.py docstring)
    uint32_t idx[32], gi[32], ent[32], nu[32];
    uint32_t vmax = 0;
    for (uint32_t u = 0; u < T; ++u) {
        const uint32_t p = static_cast<uint32_t>(pos[u]);
        idx[u] = p;
#ifdef SS_BROKEN_MATH
        gi[u] = p;
        ent[u] = p;
#else
        gi[u] = R ? ((p + 1 >= R) ? p + 1 - R : 0) : p;  // relu(pos + 1 - r)
        ent[u] = p >> LOG2R;                             // floor(pos / r), r in {1, 2}
#endif
        nu[u] = (p + 1) >> LOG2R;  // floor((pos + 1) / r)
        vmax = nu[u] > vmax ? nu[u] : vmax;
    }
    const uint32_t valid = vmax < 512 ? 512 : vmax;

    // (3) rope rows: set 0 = idx, set 1 = gi (ratio > 0); table 0 = C, 1 = S; 128 B pages, page-aligned reads.
    // Only the rows this core's rope pages use: a pre-pass over its page range marks them (per-user page: its user; rows-layout
    // page: all T users), so a core that writes a few pages does not wait for all 4 T row reads.
    uint32_t need[2][2] = {{0, 0}, {0, 0}};  // bit u: row of user u, per (position set, table)
    {
        const uint32_t all_users = T == 32 ? 0xFFFFFFFFu : ((1u << T) - 1);
        uint32_t g = 0, done = 0;
        for (uint32_t k = 0; k < NOUT && done < count; ++k) {
            const uint32_t a = 5 + 8 * k;
            const uint32_t kind = get_arg_val<uint32_t>(a + 2);
            const uint32_t wt = get_arg_val<uint32_t>(a + 3);
            const uint32_t table = get_arg_val<uint32_t>(a + 5);
            const uint32_t set = get_arg_val<uint32_t>(a + 7);
            const uint32_t n = kind == K_ROPE_USER ? (ROPE_ONLY ? T * 2 : T * wt)
                               : kind == K_ROPE_ROWS ? (ROPE_ONLY ? 2 : wt)
                               : kind == K_NVALID    ? T
                                                     : 1;
            if (g + n <= first) {
                g += n;
                continue;
            }
            for (uint32_t q = 0; q < n; ++q, ++g) {
                if (g < first || done >= count) {
                    continue;
                }
                ++done;
                if (kind != K_ROPE_USER && kind != K_ROPE_ROWS) {
                    continue;
                }
                const uint32_t p = !ROPE_ONLY             ? q
                                   : kind == K_ROPE_USER ? (q >> 1) * wt + wt - 2 + (q & 1)
                                                         : wt - 2 + q;
                const uint32_t j = kind == K_ROPE_USER ? p % wt : p;
                if (j + 2 >= wt) {  // a rope page
                    need[set][table] |= kind == K_ROPE_USER ? (1u << (p / wt)) : all_users;
                }
            }
        }
    }
    const InterleavedAddrGen<true> cg = {.bank_base_address = c_addr, .page_size = TAB_PAGE};
    const InterleavedAddrGen<true> sg = {.bank_base_address = s_addr, .page_size = TAB_PAGE};
    const uint32_t nsets = R ? 2 : 1;
    for (uint32_t set = 0; set < nsets; ++set) {
        for (uint32_t u = 0; u < T; ++u) {
            const uint32_t p = set ? gi[u] : idx[u];
            if (need[set][0] & (1u << u)) {
                noc_async_read(cg.get_noc_addr(p), ROWS + ((set * 2 + 0) * 32 + u) * TAB_PAGE, TAB_PAGE);
            }
            if (need[set][1] & (1u << u)) {
                noc_async_read(sg.get_noc_addr(p), ROWS + ((set * 2 + 1) * 32 + u) * TAB_PAGE, TAB_PAGE);
            }
        }
    }
    // templates and build buffers start as zeros (pad rows of every output tile are 0, as to_layout pads)
    zero_l1(TPL, 6 * TILE_BF16 + 2 * TILE_BF16 + TILE_FP32);  // also waits for the row reads above (read barrier)
    bool tpl_done[6] = {false, false, false, false, false, false};

    // (4) walk this core's global pages
    uint32_t g = 0, done = 0, flip = 0;
    for (uint32_t k = 0; k < NOUT && done < count; ++k) {
        const uint32_t a = 5 + 8 * k;
        const uint32_t addr = get_arg_val<uint32_t>(a + 0);
        const uint32_t page = get_arg_val<uint32_t>(a + 1);
        const uint32_t kind = get_arg_val<uint32_t>(a + 2);
        const uint32_t wt = get_arg_val<uint32_t>(a + 3);
        const uint16_t cbits = static_cast<uint16_t>(get_arg_val<uint32_t>(a + 4));
        const uint32_t table = get_arg_val<uint32_t>(a + 5);
        const bool neg = get_arg_val<uint32_t>(a + 6) != 0;
        const uint32_t set = get_arg_val<uint32_t>(a + 7);
        const uint32_t n = kind == K_ROPE_USER ? (ROPE_ONLY ? T * 2 : T * wt)
                           : kind == K_ROPE_ROWS ? (ROPE_ONLY ? 2 : wt)
                           : kind == K_NVALID    ? T
                                                 : 1;
        if (g + n <= first) {  // none of this output's pages is this core's
            g += n;
            continue;
        }
        const InterleavedAddrGen<true> og = {.bank_base_address = addr, .page_size = page};
        for (uint32_t q = 0; q < n; ++q, ++g) {
            if (g < first || done >= count) {
                continue;
            }
            ++done;
            // page id: rope-only walks the last two tile columns (wt - 2, wt - 1) of every user / of the rows tile row
            const uint32_t p = !ROPE_ONLY             ? q
                               : kind == K_ROPE_USER ? (q >> 1) * wt + wt - 2 + (q & 1)
                               : kind == K_ROPE_ROWS ? wt - 2 + q
                                                     : q;
            if (kind == K_ROPE_USER || kind == K_ROPE_ROWS) {
                const uint32_t j = kind == K_ROPE_USER ? p % wt : p;
                const uint32_t u0 = kind == K_ROPE_USER ? p / wt : 0;
                const uint32_t nrows = kind == K_ROPE_USER ? 1 : T;
                if (j + 2 < wt) {  // constant page: template per (layout, value)
                    const uint32_t ti = (kind == K_ROPE_USER ? 0 : 3) + (cbits == 0x3F80 ? 0 : cbits == 0 ? 1 : 2);
                    const uint32_t tpl = TPL + ti * TILE_BF16;
                    if (!tpl_done[ti]) {
                        for (uint32_t row = 0; row < nrows; ++row) {
                            fill_row_const(tpl, row, cbits);
                        }
                        tpl_done[ti] = true;
                    }
                    noc_async_write(tpl, og.get_noc_addr(p), page);
                } else {  // rope page: overwrite the data rows of an alternating build buffer
                    const uint32_t buf = BUILD + flip * TILE_BF16;
                    flip ^= 1;
                    noc_async_writes_flushed();        // the previous write from this buffer has left L1
                    const uint32_t half = j + 2 - wt;  // 0: rope values 0..31, 1: 32..63
                    for (uint32_t row = 0; row < nrows; ++row) {
                        const uint32_t u = kind == K_ROPE_USER ? u0 : row;
                        const uint32_t src = ROWS + ((set * 2 + table) * 32 + u) * TAB_PAGE + half * 64;
                        fill_row_vals(buf, row, src, neg);
                    }
                    noc_async_write(buf, og.get_noc_addr(p), page);
                }
            } else if (kind == K_NVALID) {
                noc_async_writes_flushed();
                volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(FBUILD);
                f[0] = u2f(nu[p]);  // element (0,0) of face 0; the rest of the tile stays 0
                noc_async_write(FBUILD, og.get_noc_addr(p), page);
            } else {
                noc_async_writes_flushed();
                volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(RMST);
                if (kind == K_ENT) {
                    for (uint32_t u = 0; u < T; ++u) {
                        w[u] = ent[u];
                    }
                } else {
                    w[0] = valid;
                }
                noc_async_write(RMST, og.get_noc_addr(0), page);
            }
        }
    }
    noc_async_write_barrier();
}
