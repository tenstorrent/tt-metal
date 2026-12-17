// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_walk: the greedy walk of the Dflash2 candidate selector as ONE single-core data-movement program (K-E,
// DFLASH2_PLAN.md D6; no compute kernel, no semaphore, no cross-core wait). Everything before it is one batched pass
// (all 8 block rows through the 5 layers, the top-16 candidates of every proposal slot, the edge scores of every slot
// at once); this op is the only serial part, 7 dependent lookups in 16 x 16 tables:
//
//   i_0 = argmax_c E[slot 0][pred 0][c]                 (pred slot 0 = the anchor: its row is the first row of the
//   slot) i_l = argmax_c E[slot l][pred i_{l-1}][c]           out[l] = cand[slot l][i_l]
//
// E[slot][p][c] = unary[slot][c] + <A[pred_p] * proj(h), B[cand_c]> is built by the batched stage (fp32, bf16-rounded
// edge term like the reference). The lanes (users) are independent: step l of every lane is issued together, so the 7
// steps cost 7 dependent NoC reads of 64 B, not 7 x B.
//
// Tie rule = torch ``argmax``: the FIRST maximal index (lowest candidate slot). fp32 compare on the integer key
// (sign-magnitude -> ordered unsigned; +-0 equal; no FPU, no soft-float); NaNs never occur in E (a NaN would order
// above +inf: the host check of the batched stage rejects non-finite edges).
//
// Tensors (all DRAM interleaved, row-major, 64 B pages):
//   edges  fp32  [B * K * 16 pages of 16 words]: page (u * K + l) * 16 + p = E[u][l][p][0..15]
//   cand   uint32 [B * K pages of 16 words]:     page u * K + l = candidate ids of slot l of lane u
//   out    uint32 [1 page of 32 words]:          word l * B + u = proposal l + 1 of lane u (the compact D' layout of
//   the D2H buffer); words >= K * B untouched (0)
// Compile-time args: 0 B, 1 K, then TensorAccessorArgs of edges, cand, out. Runtime args: 0..2 buffer addresses.
// -DDW_MUTANT=n (default 0 = the shipped kernel): 1 = last maximal index instead of the first, 2 = every step reads
// pred slot 0 (no dependency).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef DW_MUTANT
#define DW_MUTANT 0
#endif
#ifndef DW_OUT_WORDS  // D-796: 64 when B * K > 32 (one page of 64 words); 32 = the shipped kernel
#define DW_OUT_WORDS 32
#endif

namespace {
constexpr uint32_t cb_scratch = 0;
constexpr uint32_t l1_align = 64;
constexpr uint32_t topk = 16, page_bytes = topk * 4, out_words = DW_OUT_WORDS;

// order-preserving integer key of an fp32 bit pattern (unsigned compare == float compare); -0.0 and +0.0 map to the
// same key
FORCE_INLINE uint32_t key(uint32_t x) {
    if ((x << 1) == 0) {
        return 0x80000000u;
    }
    return (x & 0x80000000u) ? ~x : (x | 0x80000000u);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr auto edge_args = TensorAccessorArgs<2>();
    constexpr auto cand_args = TensorAccessorArgs<edge_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<cand_args.next_compile_time_args_offset()>();
    static_assert(B >= 1 && K >= 1 && B * K <= out_words, "the compact proposal row holds B * K <= DW_OUT_WORDS words");

    const auto edges = TensorAccessor(edge_args, get_arg_val<uint32_t>(0));
    const auto cand = TensorAccessor(cand_args, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    const Noc noc;

    // scratch: [cand pages B*K][one edge row per lane B][out row]
    constexpr uint32_t o_cand = 0, o_edge = o_cand + B * K * page_bytes, o_out = o_edge + B * page_bytes;
    constexpr uint32_t scratch_bytes = o_out + out_words * 4;
    CircularBuffer cb(cb_scratch);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);

    for (uint32_t s = 0; s < B * K; ++s) {
        noc.async_read(
            cand,
            CoreLocalMem<uint32_t>(base + o_cand + s * page_bytes),
            page_bytes,
            {.page_id = s, .offset_bytes = 0},
            {.offset_bytes = 0});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();

    const CoreLocalMem<volatile uint32_t> candw(base + o_cand), edgew(base + o_edge), outw(base + o_out);
    for (uint32_t i = 0; i < out_words; ++i) {
        outw[i] = 0;
    }
    uint32_t idx[B];
    for (uint32_t u = 0; u < B; ++u) {
        idx[u] = 0;  // slot 0's predecessor is the anchor: pred slot 0
    }
    for (uint32_t l = 0; l < K; ++l) {
        for (uint32_t u = 0; u < B; ++u) {
#if DW_MUTANT == 2
            const uint32_t p = 0;
#else
            const uint32_t p = idx[u];
#endif
            noc.async_read(
                edges,
                CoreLocalMem<uint32_t>(base + o_edge + u * page_bytes),
                page_bytes,
                {.page_id = (u * K + l) * topk + p, .offset_bytes = 0},
                {.offset_bytes = 0});
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t u = 0; u < B; ++u) {
            uint32_t best = 0, best_key = key(edgew[u * topk]);
            for (uint32_t c = 1; c < topk; ++c) {
                const uint32_t k = key(edgew[u * topk + c]);
#if DW_MUTANT == 1
                if (k >= best_key) {
#else
                if (k > best_key) {
#endif
                    best_key = k;
                    best = c;
                }
            }
            idx[u] = best;
            outw[l * B + u] = candw[(u * K + l) * topk + best];
        }
    }
    noc.async_write(
        CoreLocalMem<uint32_t>(base + o_out),
        out,
        out_words * 4,
        {.offset_bytes = 0},
        {.page_id = 0, .offset_bytes = 0});
    noc.async_write_barrier();
}
