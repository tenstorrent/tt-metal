// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_merge / merge (D-749 R1): the whole `finish` of the device merge (devmerge.DeviceMerge.finish: ~55 tiny stock
// ops, ~0.7 ms on silicon in the v5 window) as ONE single-core data-movement program. Input: the all_gather of every
// chip's pack payload, fp32-typed row-major [1, 1, n, tp * 32] (one page of tp * 32 words per row; chip c's block =
// words c * 32 ..: 16 value words (fp32 BITS of bf16 values) then 16 LOCAL ids). Per row the tp * 16 candidates are
// merged by the production rule lockstep.merge_candidates: value DESC (fp32 order key: +-0 equal), GLOBAL id ASC (id =
// c * per + local id), top 16, by insertion into a sorted 16-slot array. The result is the host rule whatever order a
// chip's own (unstable) top-k returned its ties in: the kernel never relies on the chips' lists being sorted.
//
// Outputs (all persistent, DRAM, written in place):
//   cand  uint32 RM  [n pages of 16 words]  merged global ids              (only when SHARED = 1)
//   vals  bf16  TILE [1, 1, n, 16]          merged values (a whole 2 KB tile, padding zero; face 0 / face 2 layout)
//   (SHARED) sidx  uint32 RM  [n pages of 16 words]  codebook shard rows of the candidates:   id - chip_base if in [0,
//   per) else per pidx  uint32 RM  [n pages of 16 words]  the same for the PREDECESSOR ids: row b * k + 0 -> the
//   anchors (anc page b: 16
//                                           copies of the lane's anchor), row b * k + j -> the candidates of row b * k
//                                           + j - 1
// chip_base = this chip's first global id (a per-device constant tensor, first word). n = B * k <= 32.
//
// Compile-time args: 0 n, 1 B, 2 k, 3 tp, 4 per, 5 SHARED, then TensorAccessorArgs of gathered, anc, chip_base, cand,
// vals, pidx, sidx. Runtime args: 0..6 buffer addresses (same order).
// -DDM_MUTANT=n (default 0 = shipped): 1 = ties keep the LARGER global id, 2 = the chip offset is dropped from the
// global id (id = local id), 3 = the local row of the shard's last id is the zero row (off by one), 4 = the predecessor
// of every row is its OWN candidates (no previous-slot dependency).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef DM_MUTANT
#define DM_MUTANT 0
#endif

namespace {
constexpr uint32_t cb_scratch = 0;
constexpr uint32_t l1_align = 64;
constexpr uint32_t topk = 16, row_bytes = topk * 4, tile_bytes = 2048;

// order-preserving integer key of an fp32 bit pattern (unsigned compare == float compare); -0.0 and +0.0 equal
FORCE_INLINE uint32_t key(uint32_t x) {
    if ((x << 1) == 0) {
        return 0x80000000u;
    }
    return (x & 0x80000000u) ? ~x : (x | 0x80000000u);
}

// candidate (k1, g1) ranks above (k2, g2): value descending, then global id ascending
FORCE_INLINE bool better(uint32_t k1, uint32_t g1, uint32_t k2, uint32_t g2) {
#if DM_MUTANT == 1
    return k1 > k2 || (k1 == k2 && g1 > g2);
#else
    return k1 > k2 || (k1 == k2 && g1 < g2);
#endif
}

// element (r, c < 16) of a 16-bit 32 x 32 tile: faces 0 (rows 0..15) and 2 (rows 16..31), 16 x 16 each
FORCE_INLINE uint32_t tile_off(uint32_t r, uint32_t c) { return ((r >> 4) << 9) + ((r & 15) << 4) + c; }
}  // namespace

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr uint32_t B = get_compile_time_arg_val(1);
    constexpr uint32_t k = get_compile_time_arg_val(2);
    constexpr uint32_t tp = get_compile_time_arg_val(3);
    constexpr uint32_t per = get_compile_time_arg_val(4);
    constexpr uint32_t shared = get_compile_time_arg_val(5);
    constexpr auto g_args = TensorAccessorArgs<6>();
    constexpr auto a_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    static_assert(n == B * k && n >= 1 && n <= 32, "n = B * k rows of one row tile");
    static_assert(tp >= 1 && per >= 1 && tp * per < (1u << 31), "global ids are uint32");

    const auto gathered = TensorAccessor(g_args, get_arg_val<uint32_t>(0));
    const auto anc = TensorAccessor(a_args, get_arg_val<uint32_t>(1));
    const auto chip_base = TensorAccessor(b_args, get_arg_val<uint32_t>(2));
    const auto cand = TensorAccessor(c_args, get_arg_val<uint32_t>(3));
    const auto vals = TensorAccessor(v_args, get_arg_val<uint32_t>(4));
    const auto pidx = TensorAccessor(p_args, get_arg_val<uint32_t>(5));
    const auto sidx = TensorAccessor(s_args, get_arg_val<uint32_t>(6));
    const Noc noc;

    constexpr uint32_t in_words = tp * 2 * topk, in_page = in_words * 4;
    // scratch: [gathered n pages][anc B][chip_base][cand n][pidx n][sidx n][vals tile]
    constexpr uint32_t o_in = 0, o_anc = o_in + n * in_page, o_base = o_anc + B * row_bytes,
                       o_cand = o_base + row_bytes, o_pidx = o_cand + n * row_bytes, o_sidx = o_pidx + n * row_bytes,
                       o_vals = o_sidx + n * row_bytes;
    constexpr uint32_t scratch_bytes = o_vals + tile_bytes;
    CircularBuffer cb(cb_scratch);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);

    for (uint32_t r = 0; r < n; ++r) {
        noc.async_read(
            gathered,
            CoreLocalMem<uint32_t>(base + o_in + r * in_page),
            in_page,
            {.page_id = r, .offset_bytes = 0},
            {.offset_bytes = 0});
    }
    for (uint32_t b = 0; b < B; ++b) {
        noc.async_read(
            anc,
            CoreLocalMem<uint32_t>(base + o_anc + b * row_bytes),
            row_bytes,
            {.page_id = b, .offset_bytes = 0},
            {.offset_bytes = 0});
    }
    noc.async_read(
        chip_base,
        CoreLocalMem<uint32_t>(base + o_base),
        row_bytes,
        {.page_id = 0, .offset_bytes = 0},
        {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();

    const CoreLocalMem<volatile uint32_t> inw(base + o_in), ancw(base + o_anc), basew(base + o_base),
        candw(base + o_cand), pidxw(base + o_pidx), sidxw(base + o_sidx);
    const CoreLocalMem<volatile uint16_t> valsw(base + o_vals);
    const uint32_t lo = basew[0];
    for (uint32_t i = 0; i < tile_bytes / 4; ++i) {
        CoreLocalMem<volatile uint32_t>(base + o_vals)[i] = 0;  // the padding of the vals tile is zero
    }

    for (uint32_t r = 0; r < n; ++r) {
        uint32_t tk[topk], tg[topk], tv[topk];  // the sorted top 16: order key, global id, fp32 value bits
        for (uint32_t s = 0; s < topk; ++s) {
            tk[s] = tg[s] = tv[s] = 0;
        }
        uint32_t cnt = 0;
        for (uint32_t c = 0; c < tp; ++c) {
            for (uint32_t j = 0; j < topk; ++j) {
                const uint32_t vb = inw[r * in_words + c * 2 * topk + j];
                const uint32_t lid = inw[r * in_words + c * 2 * topk + topk + j];
#if DM_MUTANT == 2
                const uint32_t g = lid;
#else
                const uint32_t g = c * per + lid;
#endif
                const uint32_t kk = key(vb);
                uint32_t pos;
                if (cnt < topk) {
                    pos = cnt++;
                } else if (better(kk, g, tk[topk - 1], tg[topk - 1])) {
                    pos = topk - 1;
                } else {
                    continue;
                }
                while (pos > 0 && better(kk, g, tk[pos - 1], tg[pos - 1])) {
                    tk[pos] = tk[pos - 1];
                    tg[pos] = tg[pos - 1];
                    tv[pos] = tv[pos - 1];
                    --pos;
                }
                tk[pos] = kk;
                tg[pos] = g;
                tv[pos] = vb;
            }
        }
        for (uint32_t s = 0; s < topk; ++s) {
            candw[r * topk + s] = tg[s];
            valsw[tile_off(r, s)] = (uint16_t)(tv[s] >> 16);  // bf16 values are exact in the fp32 high half
        }
    }
    // codebook shard rows: id - chip_base if this chip owns it, the zero row `per` otherwise (unsigned wrap = below
    // chip_base)
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t s = 0; s < topk; ++s) {
            const uint32_t d = candw[r * topk + s] - lo;
#if DM_MUTANT == 3
            sidxw[r * topk + s] = (d + 1 < per) ? d : per;
#else
            sidxw[r * topk + s] = (d < per) ? d : per;
#endif
            uint32_t pid;
#if DM_MUTANT == 4
            pid = candw[r * topk + s];
#else
            if (r % k == 0) {
                pid = ancw[(r / k) * topk + s];
            } else {
                pid = candw[(r - 1) * topk + s];
            }
#endif
            const uint32_t e = pid - lo;
            pidxw[r * topk + s] = (e < per) ? e : per;
        }
    }
    for (uint32_t r = 0; r < n; ++r) {
        if (shared) {
            noc.async_write(
                CoreLocalMem<uint32_t>(base + o_cand + r * row_bytes),
                cand,
                row_bytes,
                {.offset_bytes = 0},
                {.page_id = r, .offset_bytes = 0});
        }
        noc.async_write(
            CoreLocalMem<uint32_t>(base + o_pidx + r * row_bytes),
            pidx,
            row_bytes,
            {.offset_bytes = 0},
            {.page_id = r, .offset_bytes = 0});
        noc.async_write(
            CoreLocalMem<uint32_t>(base + o_sidx + r * row_bytes),
            sidx,
            row_bytes,
            {.offset_bytes = 0},
            {.page_id = r, .offset_bytes = 0});
    }
    if (shared) {
        noc.async_write(
            CoreLocalMem<uint32_t>(base + o_vals),
            vals,
            tile_bytes,
            {.offset_bytes = 0},
            {.page_id = 0, .offset_bytes = 0});
    }
    noc.async_write_barrier();
}
