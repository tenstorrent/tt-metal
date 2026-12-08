// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// verdict_advance P2 ("tables"), S2 of VERDICT_ADVANCE_DESIGN.md: the device-side half of the host's per-round feeds.
// From pos_dev (written by P1 in the same commit trace: the positions of the NEXT round) it writes, bit for bit what
// the host uploads today (``PleLaneRing.set_taps`` / ``set_write0``, ``set_lane_pos`` -> ``host_feed.LaneTables``):
//
//   masks 0..6   bf16 TILE [9, 1, 32, 1] (9 tile pages of 2048 B): mask 0 = PLE write mask 0, masks 1..6 = the tap
//   masks (c, j) = (m-1)/3, (m-1)%3, one-hot of
//                (pos[u] + c + 3 j) % 9 (mask 0: offset 0) at lane u < B, 0x3F80 = bf16 1.0, all else zero.  Compact
//                lanes, identical on every device.
//   cos, sin     bf16 TILE [1, 1, 32, 64]: rows of the rope tables at P[l];  cosb32, sinb32: rows at (P[l] / ratio) *
//   ratio (``cos16[P]``, 4 chunks of 32 B per row scattered into the face layout) it_pos       uint32 RM [1, 1, 1, 32]:
//   P[l]                               mt_row  uint32 RM [1, 1, 1, 32]: (l / rpu) * ctx + P[l] for l < pool_lanes, else
//   0 keep_bits, fill   uint32 RM, K1: [32, 2112] rows 0..nlive-1 (dead rows never change); K-split: [nlive * k, bc +
//   64] (the virtual rows): ``host_feed.LaneTables`` /
//                ``_split_tables``, generated in L1 (no DRAM templates): done = ratio * min(cb, topk), tail = length -
//                ratio * cb, SENT = 0xFFFFFFFF.
//
// where lane l < nlive of the pair of THIS device (word 0 of the per-device ``cfg`` row) has P[l] = pos[pair * h + l /
// rpu] + l % rpu, P[l] = 0 for l >= nlive.
//
// Many cores (jobs strided over them: job j runs on core j % ncores), data movement only, no semaphore, no multicast,
// no cross-core wait.  Jobs: 0..6 masks, 7 cos / sin, 8 cosb32 / sinb32, 9 it_pos + mt_row, 10 + 2 r + w: row r of
// keep_bits (w = 0) / fill (w = 1).  Every DRAM transfer is 64 B aligned / sized.
//
// Compile-time args: 0 B, 1 h, 2 rpu, 3 nlive, 4 pool_lanes, 5 ratio, 6 topk, 7 ctx, 8 max_pos, 9 ks (1 = K-split
// tables), 10 sel_rows, 11 sel_cols, 12 k, 13 bc, 14 ncores, 15 n_jobs,
//   then the TensorAccessorArgs of: pos_dev (= cfg = it_pos = mt_row: one [1,1,1,32] uint32 row), a rope table (cos_tab
//   = sin_tab), cos (= sin = cosb32 = sinb32), a mask (all 7), keep_bits (= fill).
// Runtime args: 0 core index, 1 pos_dev, 2 cfg, 3 cos_tab, 4 sin_tab, 5..11 masks 0..6, 12 cos, 13 sin, 14 cosb32, 15
// sinb32, 16 it_pos, 17 mt_row, 18 keep_bits, 19 fill. -DVA_MUTANT=n (default 0): audit mutants 5 6 21..29
// (tests/perf/verdict_advance/p2_sim.py), NEVER set in a model run.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

#ifndef VA_MUTANT
#define VA_MUTANT 0
#endif

namespace {
constexpr uint32_t cb_scratch = 0;
constexpr uint32_t l1_align = 64;
constexpr uint32_t slots = 9, tile_bytes = 2048, face_bytes = 512, bf16_row_bytes = 32;
constexpr uint32_t one_bf16 = 0x3F80;
constexpr uint32_t lanes = 32;
constexpr uint32_t sent = 0xFFFFFFFFu;
constexpr uint32_t n_masks = 7;

// scratch layout (offsets from the 64 B aligned base)
constexpr uint32_t o_lp = 0, o_cfg = 128, o_pos = 256, o_work = 512;
constexpr uint32_t work_bytes = slots * tile_bytes;  // 18432: a mask / 2 rope stages / a selection row (<= 8448 B)
constexpr uint32_t scratch_bytes = o_work + work_bytes;
}  // namespace

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t h = get_compile_time_arg_val(1);
    constexpr uint32_t rpu = get_compile_time_arg_val(2);
    constexpr uint32_t nlive = get_compile_time_arg_val(3);
    constexpr uint32_t pool_lanes = get_compile_time_arg_val(4);
    constexpr uint32_t ratio = get_compile_time_arg_val(5);
    constexpr uint32_t topk = get_compile_time_arg_val(6);
    constexpr uint32_t ctx = get_compile_time_arg_val(7);
    constexpr uint32_t max_pos = get_compile_time_arg_val(8);
    constexpr uint32_t ks = get_compile_time_arg_val(9);
    constexpr uint32_t sel_rows = get_compile_time_arg_val(10);
    constexpr uint32_t sel_cols = get_compile_time_arg_val(11);
    constexpr uint32_t ks_k = get_compile_time_arg_val(12);
    constexpr uint32_t ks_bc = get_compile_time_arg_val(13);
    constexpr uint32_t ncores = get_compile_time_arg_val(14);
    constexpr uint32_t n_jobs = get_compile_time_arg_val(15);
    constexpr auto row_args = TensorAccessorArgs<16>();
    constexpr auto rope_args = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();
    constexpr auto tile2_args = TensorAccessorArgs<rope_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<tile2_args.next_compile_time_args_offset()>();
    constexpr auto sel_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr uint32_t body = ratio * topk;  // token budget columns of the K = 1 selection row
    static_assert(B >= 2 && B <= 16, "P2 serves B <= 16 users");
    static_assert(nlive == h * rpu && nlive <= lanes && rpu >= 1 && rpu <= 2, "lane geometry");
    static_assert(pool_lanes >= nlive && pool_lanes <= lanes, "pool lanes");
    static_assert(sel_cols * 4 <= work_bytes && sel_cols % 16 == 0, "a selection row is written as 64 B units");
    static_assert(
        ks == 0 || (ks_k >= 2 && ks_bc * ks_k == body && sel_cols == ks_bc + 64 && sel_rows == nlive * ks_k),
        "K-split geometry");
    static_assert(ks == 1 || (sel_rows == nlive && sel_cols == body + 64), "K = 1 geometry");
    static_assert(ncores >= 1 && n_jobs == 10 + 2 * sel_rows, "job table");

    const uint32_t core_index = get_arg_val<uint32_t>(0);
    const uint32_t a_pos = get_arg_val<uint32_t>(1), a_cfg = get_arg_val<uint32_t>(2);
    const uint32_t a_cos_tab = get_arg_val<uint32_t>(3), a_sin_tab = get_arg_val<uint32_t>(4);
    const Noc noc;

    CircularBuffer cb(cb_scratch);
    cb.reserve_back(1);
    const uint32_t base = (cb.get_write_ptr() + l1_align - 1) & ~(l1_align - 1);

    {
        const auto pos_acc = TensorAccessor(row_args, a_pos);
        const auto cfg_acc = TensorAccessor(row_args, a_cfg);
        noc.async_read(
            pos_acc, CoreLocalMem<uint32_t>(base + o_pos), 128, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read(
            cfg_acc, CoreLocalMem<uint32_t>(base + o_cfg), 128, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        invalidate_l1_cache();
    }
    const CoreLocalMem<volatile uint32_t> lp(base + o_lp), cfgw(base + o_cfg), posw(base + o_pos);
#if VA_MUTANT == 27
    const uint32_t pair = 0;  // M27: the pair of the device ignored
#else
    const uint32_t pair = cfgw[0];
#endif
    for (uint32_t l = 0; l < lanes; ++l) {
        uint32_t p = 0;
        if (l < nlive) {
            p = posw[pair * h + l / rpu] + (l % rpu);
            if (p > max_pos) {
                p = max_pos;  // the host raises on such positions; P1's overflow word reports them on the checked
                              // rounds
            }
        }
        lp[l] = p;
    }

    for (uint32_t job = core_index; job < n_jobs; job += ncores) {
        const CoreLocalMem<volatile uint32_t> workw(base + o_work);
        const CoreLocalMem<volatile uint16_t> workh(base + o_work);
        if (job < n_masks) {
            // ---- PLE masks: one-hot of (pos[u] + off) % 9 at lane u < B
            const uint32_t m = job;
            uint32_t off = (m == 0) ? 0 : ((m - 1) / 3) + 3 * ((m - 1) % 3);
#if VA_MUTANT == 28
            if (m == 0) {
                off = 1;  // M28: write mask 0 one slot late
            }
#endif
            for (uint32_t i = 0; i < work_bytes / 4; ++i) {
                workw[i] = 0;
            }
            for (uint32_t u = 0; u < B; ++u) {
#if VA_MUTANT == 5 || VA_MUTANT == 26
                const uint32_t slot =
                    (posw[u] + off + ((u == 1 && m == 3) ? 1 : 0)) % slots;  // M5: one lane's tap offset wrong
#else
                const uint32_t slot = (posw[u] + off) % slots;
#endif
                workh[(slot * tile_bytes + (u >> 4) * 2 * face_bytes + (u & 15) * bf16_row_bytes) / 2] = one_bf16;
            }
            const auto mask = TensorAccessor(mask_args, get_arg_val<uint32_t>(5 + m));
            for (uint32_t s = 0; s < slots; ++s) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(base + o_work + s * tile_bytes),
                    mask,
                    tile_bytes,
                    {.offset_bytes = 0},
                    {.page_id = s, .offset_bytes = 0});
            }
            noc.async_write_barrier();
        } else if (job < 9) {
            // ---- rope rows: 32 gathered rows of the bf16 table -> the face layout of a [32, 64] tile tensor (2 tiles
            // side by side)
            const uint32_t b32 = job == 8;  // cosb32 / sinb32: the first position of the block of ``ratio`` tokens
            for (uint32_t t = 0; t < 2; ++t) {
                const auto tab = TensorAccessor(rope_args, t ? a_sin_tab : a_cos_tab);
                for (uint32_t l = 0; l < lanes; ++l) {
#if VA_MUTANT == 21
                    const uint32_t pr = lp[l];  // M21: cosb32 / sinb32 read the row of P
#else
                    const uint32_t pr = b32 ? (lp[l] / ratio) * ratio : lp[l];
#endif
                    noc.async_read(
                        tab,
                        CoreLocalMem<uint32_t>(base + o_work + l * 128),
                        128,
                        {.page_id = pr, .offset_bytes = 0},
                        {.offset_bytes = 0});
                }
                noc.async_read_barrier();
                invalidate_l1_cache();
                const CoreLocalMem<volatile uint32_t> stage(base + o_work), tile(base + o_work + lanes * 128);
                for (uint32_t l = 0; l < lanes; ++l) {
                    for (uint32_t c = 0; c < 4;
                         ++c) {  // 32 B chunk c of the row: tile c / 2, face (l / 16) * 2 + c % 2
#if VA_MUTANT == 29
                        const uint32_t face = (l >> 4) + (c & 1) * 2;  // M29: the faces transposed
#else
                        const uint32_t face = (l >> 4) * 2 + (c & 1);
#endif
                        const uint32_t dst =
                            ((c >> 1) * tile_bytes + face * face_bytes + (l & 15) * bf16_row_bytes) / 4;
                        const uint32_t src = (l * 128 + c * 32) / 4;
                        for (uint32_t w = 0; w < 8; ++w) {
                            tile[dst + w] = stage[src + w];
                        }
                    }
                }
                const uint32_t a_out = get_arg_val<uint32_t>(b32 ? (t ? 15 : 14) : (t ? 13 : 12));
                const auto out = TensorAccessor(tile2_args, a_out);
                for (uint32_t s = 0; s < 2; ++s) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(base + o_work + lanes * 128 + s * tile_bytes),
                        out,
                        tile_bytes,
                        {.offset_bytes = 0},
                        {.page_id = s, .offset_bytes = 0});
                }
                noc.async_write_barrier();
            }
        } else if (job == 9) {
            // ---- it_pos = P, mt_row = pool_user * ctx + P
            for (uint32_t l = 0; l < lanes; ++l) {
                workw[l] = lp[l];
#if VA_MUTANT == 22
                workw[32 + l] = (l < pool_lanes) ? lp[l] : 0;  // M22: the pool-user term missing
#else
                workw[32 + l] = (l < pool_lanes) ? (l / rpu) * ctx + lp[l] : 0;
#endif
            }
            const auto it = TensorAccessor(row_args, get_arg_val<uint32_t>(16));
            const auto mt = TensorAccessor(row_args, get_arg_val<uint32_t>(17));
            noc.async_write(
                CoreLocalMem<uint32_t>(base + o_work), it, 128, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
            noc.async_write(
                CoreLocalMem<uint32_t>(base + o_work + 128),
                mt,
                128,
                {.offset_bytes = 0},
                {.page_id = 0, .offset_bytes = 0});
            noc.async_write_barrier();
        } else {
            // ---- one row of keep_bits (w = 0) / fill (w = 1): page r (K = 1: the lane; K-split: the virtual row lane
            // * k + s)
            const uint32_t sj = job - 10;
            const uint32_t r = sj >> 1;
            const uint32_t w = sj & 1;
            const uint32_t lane = ks ? r / ks_k : r;
            const uint32_t s = ks ? r % ks_k : 0;
            const uint32_t p = lp[lane];
            const uint32_t length = p + 1;
            const uint32_t cbl = length / ratio;
            uint32_t blocks = cbl < topk ? cbl : topk;
#if VA_MUTANT == 6 || VA_MUTANT == 23
            if (lane == 1 && blocks > 0) {
                blocks -= 1;  // M6: one lane's template row - 1
            }
#endif
            const uint32_t done = ratio * blocks;
            const uint32_t tail_start = ratio * cbl;
            const uint32_t tail = length - tail_start;
            const uint32_t user = lane / rpu;
            if (!ks) {
                for (uint32_t i = 0; i < sel_cols; ++i) {
                    workw[i] = w ? (i < done ? 0 : sent) : (i < done ? sent : 0);
                }
                if (w) {
                    for (uint32_t j = 0; j < tail; ++j) {
#if VA_MUTANT == 24
                        if (lane == 1) {
                            continue;  // M24: the tail scatter missing for one lane
                        }
#endif
                        workw[done + j] = tail_start + j + user * ctx;
                    }
                }
            } else {
                int32_t lead = (int32_t)done - (int32_t)(s * ks_bc);
                lead = lead < 0 ? 0 : (lead > (int32_t)ks_bc ? (int32_t)ks_bc : lead);
                for (uint32_t c = 0; c < sel_cols; ++c) {
                    if (c < ks_bc) {
                        workw[c] = w ? ((int32_t)c < lead ? 0 : sent) : ((int32_t)c < lead ? sent : 0);
                    } else {
                        workw[c] = w ? sent : 0;
                    }
                }
                if (w) {
                    bool placed = false;
                    for (uint32_t j = 0; j < tail; ++j) {
                        const uint32_t g = done + j;
                        const bool in_body = g < body;
                        const uint32_t vrow = in_body ? g / ks_bc : ks_k - 1;
                        const uint32_t col = in_body ? g % ks_bc : ks_bc + g - body;
#if VA_MUTANT == 24
                        if (lane == 1) {
                            continue;
                        }
#endif
                        if (vrow == s) {
                            workw[col] = tail_start + j + user * ctx;
                            placed = true;
                        }
                    }
#if VA_MUTANT != 25
                    if (lead == 0 && !placed) {
                        workw[0] = ctx - 1;  // F-1: the all-zero dummy key row in every EMPTY virtual row
                    }
#endif
                }
            }
            const auto sel = TensorAccessor(sel_args, get_arg_val<uint32_t>(w ? 19 : 18));
            noc.async_write(
                CoreLocalMem<uint32_t>(base + o_work),
                sel,
                sel_cols * 4,
                {.offset_bytes = 0},
                {.page_id = r, .offset_bytes = 0});
            noc.async_write_barrier();
        }
    }
}
