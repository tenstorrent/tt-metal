// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_avg_pool2d writer (BRISC) — store_rows / store_unit.
// RM output:
//   R1: per finalized output row (ascending ho within each run), cb_out_sticks holds R flat tiles = the
//       row segment's block_wo sticks at stride S_in; the valid sticks are written to their output pages
//       (channel block offset c0), all writes of the row issued back-to-back, one barrier per row.
//   R2: per unit, stick 0 of the untilized tile-row is the pooled stick of image n.
// TILE output (one flush per 32-stick group = C_t tiles, final barrier at the end):
//   direct : compute tilizes each row segment's eff/32 tile-rows straight from cb_z; the writer writes them.
//   stream : the writer repacks each finalized cb_z row (Wo sticks, DEST width) into 32-stick groups of
//            cb_tile_stream at the running fill offset (one contiguous L1 copy per group piece), pushes each
//            completed group (the chain's last row flushes its partial group), and writes the tilized
//            groups from cb_out_tiles lagging stream_depth-1 groups behind, so compute's tilize never waits
//            on a full cb_out_tiles while the writer waits on cb_tile_stream space.
// R2_split: contributors unicast their partial row to the combiner (+ semaphore inc) and emit nothing; the combiner
//          publishes the arrivals to compute (cb_partials) and then emits its unit like plain R2.
//   R2     : one output tile-row per unit (n, c_blk) (global layout / N == 1); a flat N > 1 output runs the stream
//            repack above on the untilized collapsed rows (units c_blk-major = R1's order at Ho = Wo = 1).

#include "api/dataflow/dataflow_api.h"
#include "gen_avg_pool2d_common.hpp"

using namespace gap;

namespace {

// write one tilized group (C_t tiles, the real ones only) whose first output page is `page0`
template <typename Acc>
FORCE_INLINE void write_tile_group(const Acc& out_acc, uint32_t page0, uint32_t n_real, uint32_t step = 1) {
    cb_wait_front(cb_out_tiles, C_t);
    const uint32_t rp = get_read_ptr(cb_out_tiles);
    for (uint32_t k = 0; k < n_real; ++k) {
        noc_async_write(rp + k * tile_out_bytes, out_acc.get_noc_addr(page0 + k * step), tile_out_bytes);
    }
    noc_async_writes_flushed();
    cb_pop_front(cb_out_tiles, C_t);
}

FORCE_INLINE uint32_t real_tiles(uint32_t c_blk) {
    const uint32_t ct0 = c_blk * C_t;
    return umin(C_t, Ct_total - ct0);
}

}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t unit_count = get_arg_val<uint32_t>(2);
    const uint32_t unit_end = unit_start + unit_count;

    constexpr auto out_args = TensorAccessorArgs<num_common_ct_args>();
    const auto out_acc = TensorAccessor(out_args, out_addr);

    if constexpr (regime == 1 && r2_split) {
        // R2_split combine (one (n, c_blk) unit per core). Contributor: unicast the partial row into slot part - 1 of
        // the combiner's cb_partials (same CB address on every core, first and only use there), then bump its
        // semaphore. Combiner: publish cb_partials to compute once all r2_parts - 1 partials have landed, then emit.
        const uint32_t part = get_arg_val<uint32_t>(3);
        constexpr uint32_t partial_bytes = C_t * (fp32_dest ? 4096 : 2048);
        const uint32_t sem_addr = get_semaphore(r2_sem_id);
        if (part != 0) {
            const uint32_t comb_x = get_arg_val<uint32_t>(4);
            const uint32_t comb_y = get_arg_val<uint32_t>(5);
            cb_wait_front(cb_psend, C_t);
            const uint32_t slot = get_write_ptr(cb_partials) + (part - 1) * partial_bytes;
            noc_async_write(get_read_ptr(cb_psend), get_noc_addr(comb_x, comb_y, slot), partial_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(comb_x, comb_y, sem_addr), 1);
            noc_async_atomic_barrier();
            cb_pop_front(cb_psend, C_t);
            return;
        }
        cb_reserve_back(cb_partials, (r2_parts - 1) * C_t);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait(sem, r2_parts - 1);
        noc_semaphore_set(sem, 0);
        cb_push_back(cb_partials, (r2_parts - 1) * C_t);
    }

    if constexpr (regime == 0 && out_mode == OUT_RM) {
        // bank-run writes: output pages p, p + nb, ... sit back to back in one DRAM bank
        [[maybe_unused]] const uint32_t out_nb = out_runs ? out_acc.contiguous_page_stride() : 1;
        [[maybe_unused]] const uint32_t stage = out_runs ? get_write_ptr(cb_out_stage) : 0;
        for (uint32_t u = unit_start; u < unit_end;) {
            const Run run = decode_run(u, unit_end);
            u += run.len;
            const uint32_t c0 = c0_of(run.c_blk);
            const uint32_t stick_bytes = cblk_elems(run.c_blk) * 2;
            const uint32_t wo0 = wo0_of(run.wo_blk);
            const uint32_t eff = wo_eff(run.wo_blk);
            const uint32_t nslot = n_slots(eff);
            [[maybe_unused]] const uint32_t n_cls = eff < out_nb ? eff : out_nb;  // output bank classes
            [[maybe_unused]] const uint32_t cls_q = eff / out_nb, cls_rem = eff - cls_q * out_nb;
            for (uint32_t i = 0; i < run.len; ++i) {
                const uint32_t ho = run.ho_a + i;
                cb_wait_front(cb_out_sticks, R);
                const uint32_t rp = get_read_ptr(cb_out_sticks);
                const uint32_t page0 = (run.n * Ho + ho) * Wo + wo0;
                if constexpr (out_runs) {
                    // gather: class c = sticks j = c + t*nb, stage offset c*q + min(c, rem) + t; its slot walk is
                    // strided (permuted rows: slot (j mod P)*K + j div P, step nb / P)
                    noc_async_writes_flushed();  // the previous row's writes have read the stage
                    const uint32_t K = out_permuted ? dir_K(eff) : 0;
                    const uint32_t step = out_permuted ? out_nb / run_P : out_nb;
                    uint32_t dst = stage;
                    for (uint32_t c = 0; c < n_cls; ++c) {
                        const uint32_t cnt = cls_q + (c < cls_rem ? 1 : 0);
                        uint32_t slot = out_permuted ? (c % run_P) * K + c / run_P : c;
                        for (uint32_t t = 0; t < cnt; ++t, slot += step, dst += S_in) {
                            noc_async_read(get_noc_addr(rp + slot * S_in), dst, S_in);
                        }
                    }
                    noc_async_read_barrier();
                    cb_pop_front(cb_out_sticks, R);
                    // one write per bank run, classes rotated per core (bank stagger)
                    const uint32_t p_end = page0 + eff;
                    for (uint32_t c0_ = 0; c0_ < n_cls; ++c0_) {
                        uint32_t c = c0_ + unit_start;
                        c %= n_cls;
                        uint32_t src = stage + (c * cls_q + (c < cls_rem ? c : cls_rem)) * S_in;
                        uint32_t page = page0 + c;
                        for (uint32_t left = cls_q + (c < cls_rem ? 1 : 0); left > 0;) {
                            uint32_t k = out_acc.num_contiguous_pages(page, p_end);
                            k = k < left ? k : left;
                            noc_async_write(src, out_acc.get_noc_addr(page), k * S_in);
                            src += k * S_in;
                            page += k * out_nb;
                            left -= k;
                        }
                    }
                } else {
                    for (uint32_t m = 0; m < nslot; ++m) {
                        const uint32_t j = out_pos(m, eff);
                        if (j < eff) {  // DIRECT dummy slots are never written
                            noc_async_write(rp + m * S_in, out_acc.get_noc_addr(page0 + j, c0 * 2), stick_bytes);
                        }
                    }
                    noc_async_write_barrier();
                    cb_pop_front(cb_out_sticks, R);
                }
            }
        }
        noc_async_write_barrier();
    } else if constexpr (regime == 0 && out_mode == OUT_TILE_DIRECT) {
        for (uint32_t u = unit_start; u < unit_end;) {
            const Run run = decode_run(u, unit_end);
            u += run.len;
            const uint32_t n_real = real_tiles(run.c_blk);
            const uint32_t groups = wo_eff(run.wo_blk) / 32;
            [[maybe_unused]] const uint32_t eff = wo_eff(run.wo_blk);
            for (uint32_t i = 0; i < run.len; ++i) {
                if constexpr (out_permuted) {
                    // un-permute the finalized row (cb_z, slot m) into output order (cb_tile_stream, stick
                    // out_pos(m)) for compute's tilize: one local copy per stick
                    cb_wait_front(cb_z, R);
                    cb_reserve_back(cb_tile_stream, R);
                    const uint32_t src = get_read_ptr(cb_z);
                    const uint32_t dst = get_write_ptr(cb_tile_stream);
                    for (uint32_t m = 0; m < eff; ++m) {
                        noc_async_read(get_noc_addr(src + m * S_y), dst + out_pos(m, eff) * S_y, S_y);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_tile_stream, R);
                    cb_pop_front(cb_z, R);
                }
                const uint32_t tr0 = direct_tile_row(run.n, run.ho_a + i, run.wo_blk);
                for (uint32_t gi = 0; gi < groups; ++gi) {
                    write_tile_group(out_acc, (tr0 + gi) * Ct_total + run.c_blk * C_t, n_real);
                }
            }
        }
        noc_async_write_barrier();
    } else if constexpr (out_mode == OUT_TILE_STREAM) {
        // R1 rows, or (R2, Ho = Wo = 1) one untilized collapsed row per image: stick 0 of C_t pages
        constexpr uint32_t z_pages = regime == 0 ? R : C_t;
        constexpr uint32_t lag = stream_depth - 1;
        constexpr uint32_t row_bytes = Wo * S_y;
        uint32_t pend_page[stream_depth];  // first output page of each pushed, not yet written group
        uint32_t pend_real[stream_depth];
        uint32_t pend_head = 0, pend_count = 0;
        uint32_t fill = 0;  // sticks in the group being filled
        uint32_t sp = 0;    // its stream write pointer
        auto drain = [&](uint32_t keep) {
            while (pend_count > keep) {
                write_tile_group(out_acc, pend_page[pend_head], pend_real[pend_head]);
                pend_head = (pend_head + 1) % stream_depth;
                --pend_count;
            }
        };
        auto push_group = [&](uint32_t gi, uint32_t c_blk) {
            noc_async_read_barrier();  // the group's L1 copies have landed
            cb_push_back(cb_tile_stream, C_t);
            const uint32_t slot = (pend_head + pend_count) % stream_depth;
            pend_page[slot] = gi * Ct_total + c_blk * C_t;
            pend_real[slot] = real_tiles(c_blk);
            ++pend_count;
            fill = 0;
            drain(lag);
        };
        for (uint32_t u = unit_start; u < unit_end;) {
            const Run run = decode_run(u, unit_end);
            const uint32_t u_run = u;
            u += run.len;
            for (uint32_t i = 0; i < run.len; ++i) {
                const uint32_t ur = u_run + i;
                const uint32_t r = ur % rows_per_chain;
                uint32_t f = r * Wo;  // flat stick index (within the chain) of the next stick to place
                cb_wait_front(cb_z, z_pages);
                uint32_t src = get_read_ptr(cb_z);
                const uint32_t src_end = src + row_bytes;
                while (src < src_end) {
                    if (fill == 0) {
                        cb_reserve_back(cb_tile_stream, C_t);
                        sp = get_write_ptr(cb_tile_stream);
                    }
                    const uint32_t take = umin(32 - fill, (src_end - src) / S_y);
                    noc_async_read(get_noc_addr(src), sp + fill * S_y, take * S_y);
                    src += take * S_y;
                    fill += take;
                    f += take;
                    if (fill == 32) {
                        push_group((f - 1) / 32, run.c_blk);
                    }
                }
                if (r + 1 == rows_per_chain && fill > 0) {
                    push_group((f - 1) / 32, run.c_blk);  // chain end: flush the partial group
                }
                noc_async_read_barrier();
                cb_pop_front(cb_z, z_pages);
            }
        }
        drain(0);
        noc_async_write_barrier();
    } else if constexpr (out_tile) {
        // R2, TILE output: one output tile-row per unit
        for (uint32_t u = unit_start; u < unit_end; ++u) {
            uint32_t n, c_blk;
            decode_r2(u, n, c_blk);
            write_tile_group(out_acc, n * Ct_total + ctile_of(c_blk, 0), real_tiles(c_blk), ctile_step);
        }
        noc_async_write_barrier();
    } else {
        for (uint32_t u = unit_start; u < unit_end; ++u) {
            uint32_t n, c_blk;
            decode_r2(u, n, c_blk);
            cb_wait_front(cb_out_sticks, C_t);
            const uint32_t rp = get_read_ptr(cb_out_sticks);
            if constexpr (r2_bank_affine) {
                // strided channel tiles: one 32-channel piece per tile of the block
                for (uint32_t kc = 0; kc < C_t; ++kc) {
                    const uint32_t ct = ctile_of(c_blk, kc);
                    noc_async_write(rp + kc * 64, out_acc.get_noc_addr(n, ct * 64), umin(32, C - ct * 32) * 2);
                }
            } else {
                noc_async_write(rp, out_acc.get_noc_addr(n, c0_of(c_blk) * 2), cblk_elems(c_blk) * 2);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out_sticks, C_t);
        }
    }
}
