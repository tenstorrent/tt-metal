// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_avg_pool2d reader (NCRISC).
//
// R1_window (op_design "Block schedule"):
//   load_input_row  : the row's in-image sticks -> ring slot, phase-separated by (w - w_base) mod sW, so every
//                     W-shifted slab is ONE contiguous run of the ring row. Out-of-image positions are zeroed.
//                     RM: DRAM/L1 stick reads (TensorAccessor), prefetched one row ahead (trid per ring slot).
//                     TILE: tiles -> cb_in_tiles -> (compute untilize) -> cb_in_sticks -> L1 copies into the ring.
//   gather_wslabs   : R x kW chunks of 2 KB, tile-interleaved (kw fastest) -> cb_wslabs, wslab_depth per barrier.
//   load_wscale     : SEPARABLE only — 1/Dw(wo) per stick, once per run.
// R2_global:
//   load_chunk      : RM sticks -> 32-stick groups (cb_groups); TILE tiles -> cb_in_tiles with foreign/pad rows
//                     zeroed. Every chunk pushes the full block (missing groups / tile-rows zero-filled) so the
//                     indexed reduce never crosses the CB ring end.
//
// Sharded input (HEIGHT / BLOCK, Refinement 2): every page read goes through page_noc_addr(). A page inside
// this core's own shard rectangle is sourced from the zero-copy shard CB (cb_shard, a local L1->L1 copy that
// doubles as the ring's phase-separating layout transform); only halo pages owned by other cores go through
// the sharded TensorAccessor. Interleaved inputs compile the accessor-only path.
//
// Raw NoC calls are used (no dataflow helper expresses the phase-permuted ring placement — see op_design
// "Helpers considered and rejected"); zero sources come from the l1 helper's NoC zero-write.

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "gen_avg_pool2d_common.hpp"

using namespace gap;

namespace {

constexpr uint32_t TRID_ROW0 = 1;   // + ring slot (ring_rows <= 4)
constexpr uint32_t TRID_LOCAL = 8;  // slab-chunk / zero copies
constexpr uint32_t TRID_TILES = 9;  // input tile reads

uint32_t g_zero_addr = 0;

FORCE_INLINE void local_copy(uint32_t dst, uint32_t src, uint32_t bytes) {
    noc_async_read(get_noc_addr(src), dst, bytes);
}

FORCE_INLINE void zero_fill(uint32_t dst, uint32_t bytes) {
    while (bytes > 0) {
        const uint32_t n = bytes < ZERO_SRC_BYTES ? bytes : ZERO_SRC_BYTES;
        local_copy(dst, g_zero_addr, n);
        dst += n;
        bytes -= n;
    }
}

// Zero rows [r0, r1) of one 32x32 input tile at `tile_addr` (faces: 0/1 = rows 0..15, 2/3 = rows 16..31).
// bf16: a face row is 16 x 2 B. bfp8_b: 64 B of shared exponents, then per face 16 rows x 16 mantissa bytes
// (sign + 7-bit mantissa); a zero mantissa byte is +0 whatever the row's shared exponent.
constexpr bool in_bfp8 = tile_in_bytes != 2048;
constexpr uint32_t FACE_ROW_BYTES = in_bfp8 ? 16 : 32;
constexpr uint32_t FACE_BYTES = 16 * FACE_ROW_BYTES;
constexpr uint32_t FACE_DATA_OFFSET = in_bfp8 ? 64 : 0;
FORCE_INLINE void zero_tile_rows(uint32_t tile_addr, uint32_t r0, uint32_t r1) {
    const uint32_t data = tile_addr + FACE_DATA_OFFSET;
    const uint32_t u0 = r0, u1 = r1 < 16 ? r1 : 16;
    if (u1 > u0) {
        zero_fill(data + 0 * FACE_BYTES + u0 * FACE_ROW_BYTES, (u1 - u0) * FACE_ROW_BYTES);
        zero_fill(data + 1 * FACE_BYTES + u0 * FACE_ROW_BYTES, (u1 - u0) * FACE_ROW_BYTES);
    }
    const uint32_t l0 = r0 > 16 ? r0 : 16, l1 = r1;
    if (l1 > l0) {
        zero_fill(data + 2 * FACE_BYTES + (l0 - 16) * FACE_ROW_BYTES, (l1 - l0) * FACE_ROW_BYTES);
        zero_fill(data + 3 * FACE_BYTES + (l0 - 16) * FACE_ROW_BYTES, (l1 - l0) * FACE_ROW_BYTES);
    }
}

// ---- input page sources ----
uint32_t g_shard_base = 0;                        // L1 address of this core's resident shard (cb_shard)
uint32_t g_r0 = 0, g_r1 = 0, g_k0 = 0, g_k1 = 0;  // own page rectangle [r0, r1) x [k0, k1)

// NoC address of byte `off` of input page (prow, pcol): own shard -> local L1, else the accessor (halo).
template <typename Acc>
FORCE_INLINE uint64_t page_noc_addr(const Acc& acc, uint32_t prow, uint32_t pcol, uint32_t off) {
    if constexpr (in_sharded) {
        if (prow >= g_r0 && prow < g_r1 && pcol >= g_k0 && pcol < g_k1) {
            return get_noc_addr(g_shard_base + ((prow - g_r0) * shard_cols + (pcol - g_k0)) * shard_page_bytes + off);
        }
    }
    return acc.get_noc_addr(prow * pages_per_row + pcol, off);
}

// RM: channels [c0, c0 + bytes/2) of stick `s` -> dst. One read unless the slice crosses a page (RM BLOCK
// shards narrower than the channel block).
template <typename Acc>
FORCE_INLINE void read_stick(const Acc& acc, uint32_t s, uint32_t c0, uint32_t dst, uint32_t bytes) {
    if constexpr (pages_per_row == 1) {
        noc_async_read(page_noc_addr(acc, s, 0, c0 * 2), dst, bytes);
    } else {
        uint32_t c = c0;
        while (bytes > 0) {
            const uint32_t pc = c / page_elems;
            const uint32_t off = c - pc * page_elems;
            const uint32_t room = (page_elems - off) * 2;
            const uint32_t n = bytes < room ? bytes : room;
            noc_async_read(page_noc_addr(acc, s, pc, off * 2), dst, n);
            dst += n;
            c += n / 2;
            bytes -= n;
        }
    }
}

// Ring slot of input position w' = w - w_base: phase (w' mod sW), position w' div sW.
FORCE_INLINE uint32_t ring_pos_addr(uint32_t slot_base, uint32_t p, uint32_t q) {
    return slot_base + (p * L + q) * S_in;
}

}  // namespace

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t unit_count = get_arg_val<uint32_t>(2);
    const uint32_t unit_end = unit_start + unit_count;
    const uint32_t read_rot = get_arg_val<uint32_t>(8);  // bank-stagger: first stick of each row read
    [[maybe_unused]] const uint32_t r2_part = get_arg_val<uint32_t>(9);  // R2_split: this core's part of the image

    constexpr auto in_args = TensorAccessorArgs<num_common_ct_args>();
    const auto in_acc = TensorAccessor(in_args, in_addr);
    if constexpr (in_sharded) {
        if (get_arg_val<uint32_t>(3) != 0) {  // this core holds a shard
            g_shard_base = get_read_ptr(cb_shard);
            g_r0 = get_arg_val<uint32_t>(4);
            g_r1 = get_arg_val<uint32_t>(5);
            g_k0 = get_arg_val<uint32_t>(6);
            g_k1 = get_arg_val<uint32_t>(7);
        }
    }

    // Constant zero source (NoC zero-write, not a CPU fill).
    {
        DataflowBuffer zero_dfb(cb_zero_src);
        dataflow_kernel_lib::zero_tile(zero_dfb);
    }
    g_zero_addr = get_write_ptr(cb_zero_src);

    if (unit_count == 0) {
        return;
    }

    if constexpr (regime == 0) {
        // ======================= R1_window =======================
        const uint32_t ring_base = get_write_ptr(cb_ring_scratch);
        [[maybe_unused]] const uint32_t stage_base = row_runs ? get_write_ptr(cb_row_stage) : 0;
        [[maybe_unused]] const uint32_t run_nb = row_read != ROW_READ_STICKS ? in_acc.contiguous_page_stride() : 1;
        [[maybe_unused]] const uint32_t run_pg = row_read != ROW_READ_STICKS ? in_acc.get_aligned_page_size() : 0;
        if constexpr (row_direct) {
            ASSERT(run_nb == run_P * sW && run_pg == S_in);  // host gate: nb = run_P * sW, page = stick slot
        }
        const uint32_t wslab_base = get_write_ptr(cb_wslabs);
        constexpr uint32_t wslab_cap_bytes = wslab_pages * FLAT_TILE_BYTES;
        constexpr uint32_t wslab_batch = wslab_depth < wslab_pages ? wslab_depth : wslab_pages;
        [[maybe_unused]] const uint32_t sticks_base = in_tile ? get_write_ptr(cb_in_sticks) : 0;
        constexpr uint32_t sticks_cap_bytes = in_sticks_pages * FLAT_TILE_BYTES;
        constexpr uint32_t tile_row_bytes = C_t * FLAT_TILE_BYTES;  // one untilized tile-row (32 sticks)

        // Zero the ring once so pad-channel lanes start clean. DIRECT bank-run reads write every gathered byte
        // (whole-tile sticks, no out-of-image positions), so there is nothing to clean.
        if constexpr (!row_direct) {
            noc_async_read_set_trid(TRID_LOCAL);
            zero_fill(ring_base, ring_rows * ring_row_bytes);
            noc_async_read_barrier_with_trid(TRID_LOCAL);
        }

        uint32_t row_counter = 0;
        // Pad-channel lanes (beyond stick_bytes) must stay zero: a block-float output tile shares one exponent
        // per 16 lanes, so stale lanes from an earlier, wider channel block would crush the real values. The
        // ring is re-zeroed when the channel block narrows below the widest stick written since the last zero.
        [[maybe_unused]] uint32_t ring_dirty_bytes = 0;
        for (uint32_t u = unit_start; u < unit_end;) {
            const Run run = decode_run(u, unit_end);
            u += run.len;
            const uint32_t ho_b = run.ho_a + run.len - 1;
            const uint32_t c0 = c0_of(run.c_blk);
            const uint32_t stick_bytes = cblk_elems(run.c_blk) * 2;
            if constexpr (!in_tile) {
                if (ring_dirty_bytes > stick_bytes) {
                    noc_async_read_set_trid(TRID_LOCAL);
                    zero_fill(ring_base, ring_rows * ring_row_bytes);
                    noc_async_read_barrier_with_trid(TRID_LOCAL);
                    ring_dirty_bytes = 0;
                }
                ring_dirty_bytes = ring_dirty_bytes > stick_bytes ? ring_dirty_bytes : stick_bytes;
            }
            const WRange wr = w_range(run.wo_blk);
            const uint32_t eff = wo_eff(run.wo_blk);
            const uint32_t nslot = n_slots(eff);  // ring / Y / output slots of the block (DIRECT: + dummies)
            const uint32_t slab_bytes = nslot * S_in;
            [[maybe_unused]] const uint32_t dK = row_direct ? dir_K(eff) : 0;
            // in-image ring positions [in_lo, in_hi) of the span (out-of-image ones sit only at the two ends)
            const uint32_t in_lo = (uint32_t)((int32_t)wr.w_lo - wr.w_base);
            const uint32_t in_hi = (uint32_t)((int32_t)wr.w_hi - wr.w_base);
            const uint32_t h_first = first_row(run.ho_a);
            const uint32_t h_last = last_row(ho_b);

            if constexpr (scale_mode == SCALE_SEPARABLE) {
                // load_wscale_block: 1/Dw(wo) per stick (bf16), resident for the run.
                cb_reserve_back(cb_wscale, R);
                const uint32_t wp = get_write_ptr(cb_wscale);
                const uint32_t wo0 = wo0_of(run.wo_blk);
                // 1/Dw differs only at the clipped edge windows: the software reciprocal runs once per distinct Dw
                uint32_t d_prev = 0, v_prev = 0;
                for (uint32_t m = 0; m < nslot; ++m) {
                    const uint32_t j = out_pos(m, eff);
                    const uint32_t d = j < eff ? Dw(wo0 + j) : 1;  // a dummy slot's scale is never written out
                    if (d != d_prev) {
                        d_prev = d;
                        v_prev = bf16_bits_rne(recip_bits(d));
                    }
                    dataflow_kernel_lib::fill_l1_range<2>(wp + m * S_in, S_in, v_prev);
                }
                cb_push_back(cb_wscale, R);
            }

            auto needed = [&](uint32_t h) -> bool { return lo_out(h, run.ho_a) <= hi_out(h, ho_b); };
            auto next_needed = [&](int32_t h) -> int32_t {
                for (int32_t x = h + 1; x <= (int32_t)h_last; ++x) {
                    if (needed((uint32_t)x)) {
                        return x;
                    }
                }
                return -1;
            };

            // ---- load_input_row (RM): issue every stick read of the row, tagged with the slot's trid
            auto issue_row_rm = [&](uint32_t h, uint32_t slot) {
                const uint32_t slot_base = ring_base + slot * ring_row_bytes;
                noc_async_read_set_trid(TRID_ROW0 + slot);
                const uint32_t row_page0 = rm_row_page(run.n, h);
                for (uint32_t p = 0; p < sW; ++p) {
                    for (uint32_t q = 0;; ++q) {
                        const uint32_t wp_ = q * sW + p;
                        if (wp_ >= wr.span) {
                            break;
                        }
                        const int32_t w = wr.w_base + (int32_t)wp_;
                        const uint32_t dst = ring_pos_addr(slot_base, p, q);
                        if (w >= 0 && w < (int32_t)W) {
                            read_stick(in_acc, row_page0 + (uint32_t)w, c0, dst, stick_bytes);
                        } else {
                            zero_fill(dst, S_in);
                        }
                    }
                }
            };

            // ---- load_input_row (RM, bank runs): one read per DRAM bank run of the row's in-image pages into the
            // staging slot (run r = pages p_lo + r + k*nb, landing at stage offset run_off(r) + k), out-of-image
            // positions zeroed in the ring. scatter_row then places each staged stick at its ring position.
            [[maybe_unused]] const uint32_t row_cnt = wr.w_hi - wr.w_lo;  // in-image sticks per row
            [[maybe_unused]] const uint32_t row_nruns = row_cnt < run_nb ? row_cnt : run_nb;
            auto run_off = [&](uint32_t r) -> uint32_t {  // stage page index of run r's first stick
                const uint32_t q = row_cnt / run_nb, rem = row_cnt - q * run_nb;
                return r * q + (r < rem ? r : rem);
            };
            auto issue_row_runs = [&](uint32_t h, uint32_t slot) {
                const uint32_t slot_base = ring_base + slot * ring_row_bytes;
                const uint32_t stage = stage_base + slot * stage_slot_bytes;
                noc_async_read_set_trid(TRID_ROW0 + slot);
                for (uint32_t wp_ = 0; wp_ < in_lo; ++wp_) {
                    zero_fill(ring_pos_addr(slot_base, wp_ % sW, wp_ / sW), S_in);
                }
                for (uint32_t wp_ = in_hi; wp_ < wr.span; ++wp_) {
                    zero_fill(ring_pos_addr(slot_base, wp_ % sW, wp_ / sW), S_in);
                }
                const uint32_t p_lo = rm_row_page(run.n, h) + wr.w_lo;
                const uint32_t p_end = p_lo + row_cnt;
                const uint32_t rot = row_nruns > 0 ? read_rot % row_nruns : 0;
                for (uint32_t i = 0; i < row_nruns; ++i) {
                    uint32_t r = i + rot;
                    if (r >= row_nruns) {
                        r -= row_nruns;
                    }
                    uint32_t dst = stage + run_off(r) * run_pg;
                    for (uint32_t p = p_lo + r; p < p_end;) {
                        const uint32_t k = in_acc.num_contiguous_pages(p, p_end);
                        noc_async_read(in_acc.get_noc_addr(p), dst, k * run_pg);
                        dst += k * run_pg;
                        p += k * run_nb;
                    }
                }
            };
            // ---- load_input_row (RM, direct bank runs): run (p, i) covers the in-image positions q = i + k*run_P of
            // phase p (w' = q*sW + p), bank-contiguous pages landing at ring (p, i*K + k). Phases >= kW (gaps between
            // disjoint windows) are never read; out-of-image positions (padding / ceil overhang) are zeroed.
            auto issue_row_direct = [&](uint32_t h, uint32_t slot) {
                const uint32_t slot_base = ring_base + slot * ring_row_bytes;
                noc_async_read_set_trid(TRID_ROW0 + slot);
                for (uint32_t wp_ = 0; wp_ < in_lo; ++wp_) {
                    zero_fill(ring_pos_addr(slot_base, wp_ % sW, ring_slot(wp_ / sW, dK)), S_in);
                }
                for (uint32_t wp_ = in_hi; wp_ < wr.span; ++wp_) {
                    zero_fill(ring_pos_addr(slot_base, wp_ % sW, ring_slot(wp_ / sW, dK)), S_in);
                }
                const uint32_t row_page = rm_row_page(run.n, h);  // page of w = 0
                const uint32_t p_end = row_page + wr.w_hi;
                constexpr uint32_t n_ph = kW < sW ? kW : sW;
                for (uint32_t i0 = 0; i0 < n_ph * run_P; ++i0) {
                    uint32_t ri = i0 + read_rot;  // bank-stagger rotation over this row's runs
                    ri %= n_ph * run_P;
                    const uint32_t ph = ri / run_P, i = ri - ph * run_P;
                    // in-image positions of the phase: q in [q_lo, q_hi); of run i: k in [k_lo, k_hi)
                    const uint32_t q_lo = in_lo > ph ? (in_lo - ph + sW - 1) / sW : 0;
                    const uint32_t q_hi = in_hi > ph ? (in_hi - ph + sW - 1) / sW : 0;
                    const uint32_t k_lo = q_lo > i ? (q_lo - i + run_P - 1) / run_P : 0;
                    const uint32_t k_hi = q_hi > i ? (q_hi - i + run_P - 1) / run_P : 0;
                    if (k_hi <= k_lo) {
                        continue;
                    }
                    uint32_t page = (uint32_t)((int32_t)row_page + wr.w_base + (int32_t)((i + k_lo * run_P) * sW + ph));
                    uint32_t dst = ring_pos_addr(slot_base, ph, i * dK + k_lo);
                    for (uint32_t left = k_hi - k_lo; left > 0;) {
                        uint32_t k = in_acc.num_contiguous_pages(page, p_end);
                        k = k < left ? k : left;
                        noc_async_read(in_acc.get_noc_addr(page), dst, k * run_pg);
                        dst += k * run_pg;
                        page += k * run_nb;
                        left -= k;
                    }
                }
            };
            auto scatter_row = [&](uint32_t slot) {
                const uint32_t slot_base = ring_base + slot * ring_row_bytes;
                const uint32_t stage = stage_base + slot * stage_slot_bytes;
                const uint32_t wp0 = wr.w_lo - wr.w_base;  // ring position of the first in-image stick
                noc_async_read_set_trid(TRID_LOCAL);
                for (uint32_t r = 0; r < row_nruns; ++r) {
                    uint32_t src = stage + run_off(r) * run_pg;
                    for (uint32_t wp_ = wp0 + r; wp_ < wp0 + row_cnt; wp_ += run_nb, src += run_pg) {
                        local_copy(ring_pos_addr(slot_base, wp_ % sW, wp_ / sW), src, stick_bytes);
                    }
                }
                noc_async_read_barrier_with_trid(TRID_LOCAL);
            };

            // ---- TILE input state: resident untilized tile-rows [t_lo, t_hi) in cb_in_sticks
            uint32_t t_lo = 0, t_hi = 0;
            auto load_row_tile = [&](uint32_t h, uint32_t slot) {
                const uint32_t tf = tile_row_of(run.n, h, wr.w_lo);
                const uint32_t tl = tile_row_of(run.n, h, wr.w_hi - 1);
                // drop tile-rows no later row of the run needs
                if (t_hi > t_lo) {
                    uint32_t drop = (tf >= t_hi) ? (t_hi - t_lo) : (tf > t_lo ? tf - t_lo : 0);
                    // one tile-row (C_t pages) per pop: the capacity is a multiple of C_t, so every pop lands
                    // exactly on the ring end when it reaches it (dataflow pops only wrap on equality)
                    for (; drop > 0; --drop) {
                        cb_pop_front(cb_in_sticks, C_t);
                        ++t_lo;
                    }
                }
                if (t_lo == t_hi) {
                    t_lo = t_hi = tf;
                }
                // read the new tile-rows; compute untilizes each into cb_in_sticks
                noc_async_read_set_trid(TRID_TILES);
                for (uint32_t t = (t_hi > tf ? t_hi : tf); t <= tl; ++t) {
                    cb_reserve_back(cb_in_tiles, C_t);
                    const uint32_t wp = get_write_ptr(cb_in_tiles);
                    for (uint32_t k = 0; k < C_t; ++k) {
                        const uint32_t ct = run.c_blk * C_t + k;
                        if (ct < Ct_total) {
                            noc_async_read(page_noc_addr(in_acc, t, ct, 0), wp + k * tile_in_bytes, tile_in_bytes);
                        }
                    }
                    noc_async_read_barrier_with_trid(TRID_TILES);
                    cb_push_back(cb_in_tiles, C_t);
                }
                t_hi = tl + 1;
                cb_wait_front(cb_in_sticks, (t_hi - t_lo) * C_t);
                const uint32_t rd = get_read_ptr(cb_in_sticks);
                const uint32_t slot_base = ring_base + slot * ring_row_bytes;
                noc_async_read_set_trid(TRID_ROW0 + slot);
                for (uint32_t p = 0; p < sW; ++p) {
                    for (uint32_t q = 0;; ++q) {
                        const uint32_t wp_ = q * sW + p;
                        if (wp_ >= wr.span) {
                            break;
                        }
                        const int32_t w = wr.w_base + (int32_t)wp_;
                        const uint32_t dst = ring_pos_addr(slot_base, p, q);
                        if (w >= 0 && w < (int32_t)W) {
                            const uint32_t t = tile_row_of(run.n, h, (uint32_t)w);
                            const uint32_t o = tile_row_off(run.n, h, (uint32_t)w);
                            uint32_t src = rd + (t - t_lo) * tile_row_bytes + o * S_in;
                            if (src >= sticks_base + sticks_cap_bytes) {
                                src -= sticks_cap_bytes;
                            }
                            local_copy(dst, src, S_in);
                        } else {
                            zero_fill(dst, S_in);
                        }
                    }
                }
                noc_async_read_barrier_with_trid(TRID_ROW0 + slot);
            };

            // ---- gather_wslabs: R x kW chunks (kw fastest), wslab_depth chunks per barrier
            auto gather = [&](uint32_t slot) {
                const uint32_t slot_base = ring_base + slot * ring_row_bytes;
                // slab kw = phase kw mod sW shifted by s = kw div sW positions. Permuted (DIRECT) layout, s = a + b*P:
                // output bytes [0, split) come from ring slots a*K + b.., the rest from slots b + 1..
                constexpr uint32_t n_pk = out_permuted ? kW : 1;
                [[maybe_unused]] uint32_t src_lo[n_pk], src_hi[n_pk], split[n_pk];
                if constexpr (out_permuted) {
                    for (uint32_t kw = 0; kw < kW; ++kw) {
                        const uint32_t ph = kw % sW, sh = kw / sW;
                        const uint32_t a = sh % run_P, b = sh / run_P;
                        split[kw] = (run_P - a) * dK * S_in;
                        src_lo[kw] = ring_pos_addr(slot_base, ph, a * dK + b);
                        src_hi[kw] = ring_pos_addr(slot_base, ph, b + 1) - split[kw];
                    }
                }
                noc_async_read_set_trid(TRID_LOCAL);
                constexpr uint32_t total = R * kW;
                uint32_t idx = 0;
                while (idx < total) {
                    // a batch never crosses the ring end (dataflow pushes only wrap on equality)
                    const uint32_t to_end = (wslab_base + wslab_cap_bytes - get_write_ptr(cb_wslabs)) / FLAT_TILE_BYTES;
                    uint32_t batch = (total - idx) < wslab_batch ? (total - idx) : wslab_batch;
                    batch = batch < to_end ? batch : to_end;
                    cb_reserve_back(cb_wslabs, batch);
                    const uint32_t wp = get_write_ptr(cb_wslabs);
                    for (uint32_t b = 0; b < batch; ++b, ++idx) {
                        const uint32_t r = idx / kW;
                        const uint32_t kw = idx - r * kW;
                        uint32_t dst = wp + b * FLAT_TILE_BYTES;
                        if (dst >= wslab_base + wslab_cap_bytes) {
                            dst -= wslab_cap_bytes;
                        }
                        const uint32_t off = r * FLAT_TILE_BYTES;
                        if constexpr (!out_permuted) {
                            if (off < slab_bytes) {
                                const uint32_t src = ring_pos_addr(slot_base, kw % sW, kw / sW) + off;
                                const uint32_t n =
                                    (slab_bytes - off) < FLAT_TILE_BYTES ? (slab_bytes - off) : FLAT_TILE_BYTES;
                                local_copy(dst, src, n);
                            }
                        } else if (off < slab_bytes) {
                            const uint32_t end =
                                (slab_bytes - off) < FLAT_TILE_BYTES ? slab_bytes : off + FLAT_TILE_BYTES;
                            const uint32_t sp = split[kw];
                            if (off < sp) {
                                const uint32_t e = end < sp ? end : sp;
                                local_copy(dst, src_lo[kw] + off, e - off);
                            }
                            if (end > sp) {
                                const uint32_t o = off > sp ? off : sp;
                                local_copy(dst + (o - off), src_hi[kw] + o, end - o);
                            }
                        }
                    }
                    noc_async_read_barrier_with_trid(TRID_LOCAL);
                    cb_push_back(cb_wslabs, batch);
                }
            };

            int32_t h = needed(h_first) ? (int32_t)h_first : next_needed((int32_t)h_first);
            if constexpr (!in_tile) {
                if constexpr (ring_rows > 1) {
                    // prefetch pipeline: rows k+1 .. k+ring_rows-1 are in flight while row k is [scattered and]
                    // gathered (each in its own ring slot / trid)
                    auto issue = [&](uint32_t hh, uint32_t slot) {
                        if constexpr (row_direct) {
                            issue_row_direct(hh, slot);
                        } else if constexpr (row_runs) {
                            issue_row_runs(hh, slot);
                        } else {
                            issue_row_rm(hh, slot);
                        }
                    };
                    int32_t h_iss = h;  // next row to issue
                    for (uint32_t d = 0; d + 1 < ring_rows && h_iss >= 0; ++d) {
                        issue((uint32_t)h_iss, (row_counter + d) % ring_rows);
                        h_iss = next_needed(h_iss);
                    }
                    while (h >= 0) {
                        const uint32_t slot = row_counter % ring_rows;
                        noc_async_read_barrier_with_trid(TRID_ROW0 + slot);
                        const int32_t hn = next_needed(h);
                        if (h_iss >= 0) {  // into the slot gathered last iteration
                            issue((uint32_t)h_iss, (row_counter + ring_rows - 1) % ring_rows);
                            h_iss = next_needed(h_iss);
                        }
                        if constexpr (row_runs) {
                            scatter_row(slot);
                        }
                        gather(slot);
                        h = hn;
                        ++row_counter;
                    }
                } else {
                    while (h >= 0) {
                        const uint32_t slot = row_counter % ring_rows;
                        if constexpr (row_direct) {
                            issue_row_direct((uint32_t)h, slot);
                            noc_async_read_barrier_with_trid(TRID_ROW0 + slot);
                        } else if constexpr (row_runs) {
                            issue_row_runs((uint32_t)h, slot);
                            noc_async_read_barrier_with_trid(TRID_ROW0 + slot);
                            scatter_row(slot);
                        } else {
                            issue_row_rm((uint32_t)h, slot);
                            noc_async_read_barrier_with_trid(TRID_ROW0 + slot);
                        }
                        gather(slot);
                        h = next_needed(h);
                        ++row_counter;
                    }
                }
            } else {
                while (h >= 0) {
                    const uint32_t slot = row_counter % ring_rows;
                    load_row_tile((uint32_t)h, slot);
                    gather(slot);
                    h = next_needed(h);
                    ++row_counter;
                }
                for (; t_lo < t_hi; ++t_lo) {
                    cb_pop_front(cb_in_sticks, C_t);
                }
            }
        }
    } else {
        // ======================= R2_global =======================
        // cb_groups pad-channel lanes (beyond stick_bytes) are never written by the stick reads: every chunk
        // slot is zeroed once after each change of the channel-block width (the first group_depth chunks
        // cover every slot of the ring), so stale / uninitialised lanes never reach a block-float tile.
        [[maybe_unused]] uint32_t groups_width = 0;
        [[maybe_unused]] uint32_t groups_clean_chunks = 0;
        for (uint32_t u = unit_start; u < unit_end; ++u) {
            uint32_t n, c_blk;
            decode_r2(u, n, c_blk);
            const uint32_t c0 = c0_of(c_blk);
            const uint32_t stick_bytes = cblk_elems(c_blk) * 2;
            if constexpr (!in_tile) {
                uint32_t g0, g1;  // this core's part of the image's groups (all of them unless R2_split)
                r2_part_range(r2_num_groups, r2_part, g0, g1);
                const uint32_t part_pos_end = umin(HW, g1 * STICKS_PER_GROUP);
                const uint32_t n_chunks = (g1 - g0 + chunk - 1) / chunk;
                if (stick_bytes != groups_width) {
                    groups_width = stick_bytes;
                    groups_clean_chunks = 0;
                }
                for (uint32_t k = 0; k < n_chunks; ++k) {
                    cb_reserve_back(cb_groups, chunk * C_t);
                    const uint32_t wp = get_write_ptr(cb_groups);
                    noc_async_read_set_trid(TRID_LOCAL);
                    if (stick_bytes < S_in && groups_clean_chunks < group_depth) {
                        zero_fill(wp, chunk * GROUP_BYTES);
                        noc_async_read_barrier_with_trid(TRID_LOCAL);
                        ++groups_clean_chunks;
                    }
                    const uint32_t pos0 = (g0 + k * chunk) * STICKS_PER_GROUP;
                    const uint32_t pos1 = umin(part_pos_end, pos0 + chunk * STICKS_PER_GROUP);
                    for (uint32_t pos = pos0; pos < pos1; ++pos) {
                        read_stick(in_acc, rm_pos_page(n, pos), c0, wp + (pos - pos0) * S_in, stick_bytes);
                    }
                    if (pos1 < pos0 + chunk * STICKS_PER_GROUP) {
                        // empty slots of the last group (+ unused groups) are summed: they must be zero
                        zero_fill(wp + (pos1 - pos0) * S_in, (pos0 + chunk * STICKS_PER_GROUP - pos1) * S_in);
                    }
                    noc_async_read_barrier_with_trid(TRID_LOCAL);
                    cb_push_back(cb_groups, chunk * C_t);
                }
            } else {
                const uint32_t tr0 = r2_tr_first(n);
                uint32_t t0, tcnt;  // this core's part [t0, tcnt) of the image's tile-rows (all unless R2_split)
                r2_part_range(r2_tr_count(n), r2_part, t0, tcnt);
                const uint32_t n_chunks = (tcnt - t0 + chunk - 1) / chunk;
                for (uint32_t k = 0; k < n_chunks; ++k) {
                    cb_reserve_back(cb_in_tiles, chunk * C_t);
                    const uint32_t wp = get_write_ptr(cb_in_tiles);
                    noc_async_read_set_trid(TRID_TILES);
                    // rows [a, b) of tile-row ti belong to image n; the rest (flat straddle / nhwc tile padding)
                    // is zeroed after the read
                    auto valid_rows = [&](uint32_t ti, uint32_t& a, uint32_t& b) {
                        if constexpr (form_nhwc) {
                            a = 0;
                            b = umin(W - (ti % Wtr) * 32, 32);
                        } else {
                            const uint32_t t = tr0 + ti;
                            a = (uint32_t)imax((int32_t)(n * HW) - (int32_t)(t * 32), 0);
                            b = umin((n + 1) * HW - t * 32, 32);
                        }
                    };
                    // Trailing rows >= b (tile padding / the next image) are never read: each face that holds rows < b
                    // contributes only those rows (two requests: the first carries a bfp8 tile's exponent section). The
                    // unread rows are zero-filled in the same batch: the byte ranges are disjoint, so one barrier
                    // covers both and the DRAM stream never waits on a mask.
                    auto read_tile_rows = [&](uint64_t src, uint32_t dst, uint32_t b) {
                        if (b >= 32) {
                            noc_async_read(src, dst, tile_in_bytes);
                            return;
                        }
                        const uint32_t f = b > 16 ? 2 : 0;  // first face pair holding the last valid row
                        const uint32_t rows = b > 16 ? b - 16 : b;
                        noc_async_read(src, dst, FACE_DATA_OFFSET + f * FACE_BYTES + rows * FACE_ROW_BYTES);
                        const uint32_t f2 = FACE_DATA_OFFSET + (f + 1) * FACE_BYTES;
                        noc_async_read(src + f2, dst + f2, rows * FACE_ROW_BYTES);
                        zero_tile_rows(dst, b, 32);
                    };
                    uint32_t run_ti = 0, run_rows = 0;  // bank-affine: pending run of whole (b == 32) tile-rows
                    auto flush_run = [&]() {
                        if (run_rows > 0) {
                            noc_async_read(
                                in_acc.get_noc_addr((tr0 + run_ti) * Ct_total + c_blk, 0),
                                wp + (run_ti - t0 - k * chunk) * C_t * tile_in_bytes,
                                run_rows * C_t * tile_in_bytes);
                            run_rows = 0;
                        }
                    };
                    for (uint32_t i = 0; i < chunk; ++i) {
                        const uint32_t ti = t0 + k * chunk + i;
                        const uint32_t dst_row = wp + i * C_t * tile_in_bytes;
                        if (ti >= tcnt) {
                            zero_fill(dst_row, C_t * tile_in_bytes);
                            continue;
                        }
                        uint32_t a, b;
                        valid_rows(ti, a, b);
                        if constexpr (r2_bank_affine) {
                            // whole tile-rows of bank c_blk are contiguous (and continue into the next tile-row):
                            // coalesce them into one read; a row with tile padding reads its tiles trimmed
                            if (b == 32) {
                                if (run_rows == 0) {
                                    run_ti = ti;
                                }
                                ++run_rows;
                                continue;
                            }
                            flush_run();
                        }
                        const uint32_t t = tr0 + ti;
                        for (uint32_t kc = 0; kc < C_t; ++kc) {
                            const uint32_t ct = ctile_of(c_blk, kc);
                            if (ct < Ct_total) {
                                read_tile_rows(page_noc_addr(in_acc, t, ct, 0), dst_row + kc * tile_in_bytes, b);
                            }
                        }
                    }
                    flush_run();
                    noc_async_read_barrier_with_trid(TRID_TILES);
                    if constexpr (!form_nhwc) {
                        // flat straddle: the leading rows [0, a) of an image's first tile-row belong to the previous
                        // image; they were read, so they are zeroed after the read lands (at most one tile-row)
                        noc_async_read_set_trid(TRID_LOCAL);
                        const uint32_t ti = t0 + k * chunk;
                        uint32_t a, b;
                        valid_rows(ti, a, b);
                        for (uint32_t kc = 0; kc < C_t && a > 0; ++kc) {
                            zero_tile_rows(wp + kc * tile_in_bytes, 0, a);
                        }
                    }
                    noc_async_read_barrier_with_trid(TRID_LOCAL);
                    cb_push_back(cb_in_tiles, chunk * C_t);
                }
            }
        }
    }
}
