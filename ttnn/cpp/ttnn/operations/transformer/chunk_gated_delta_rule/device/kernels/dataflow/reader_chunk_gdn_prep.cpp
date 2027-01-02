// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Phase A (prep) reader: the constants (eye, tril, ones, masks) built in L1 once, then per-chunk q,k,v,g,beta. g and
// beta are token-major [B, T, HV] (chunk_gdn_gate_read.hpp); q/k/v are head-major per chunk or flat (V_FLAT/QK_FLAT).
// No initial state — the prep phase is state-independent. Device 2.0 API.
// The reads of one item are issued as one flight behind a single read barrier: the compute cannot start an
// item before q and k have landed, and at kickoff every producer of the fused program reads at once, so each
// extra barrier is a contended round trip. The constants are not read from DRAM: every producer would fetch
// the same few pages from one bank at kickoff.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#if defined(GDN_FUSED_PRODUCER)
#include "chunk_gdn_fused_map.hpp"
#endif
#include "chunk_gdn_gate_read.hpp"

// The constants are built in L1 from one face of ones (kernel_main): these two NoC helpers sit out of line because
// the prep program's binaries run close to the kernel-config budget in watcher builds.
constexpr uint32_t kFaceWords = 256, kFaceBytes = kFaceWords * 4;
template <typename Dfb>
__attribute__((noinline)) static void zero_cb(const Noc& noc, const Dfb& cb, uint32_t bytes) {
    noc.async_write_zeros(cb, bytes);
}
// Loopback copy of the face at src_addr (this core's L1) to byte offset `offset` of cb's write slot.
template <typename Dfb>
__attribute__((noinline)) static void copy_face(const Noc& noc, uint32_t src_addr, const Dfb& cb, uint32_t offset) {
    UnicastEndpoint self;
    const auto src = noc_traits_t<UnicastEndpoint>::src_args_type{
        .noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = src_addr};
    noc.async_read(self, cb, kFaceBytes, src, {.offset_bytes = offset});
}

void kernel_main() {
    constexpr uint32_t Ct = get_arg(args::Ct);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);
    // OPT-A: 1 => read that tensor FLAT token-major.
    constexpr uint32_t V_FLAT = get_arg(args::v_flat);
    constexpr uint32_t QK_FLAT = get_arg(args::qk_flat);

    // A work-item is a flat (head, chunk) index — exactly the DRAM tile-group index h*NC + c.
#if defined(GDN_FUSED_PRODUCER)
    // Fused producer p of the map (chunk_gdn_fused_map.hpp): its wi_count items in map order.
    const uint32_t p = get_arg(args::p);
#else
    // Chunk-parallel: this core handles the work-items wi_start + n, n < wi_count.
    const uint32_t wi_start = get_arg(args::wi_start);
#endif
    const uint32_t wi_count = get_arg(args::wi_count);
    // Flat metadata (used by V_FLAT/QK_FLAT): NC = chunks/head, HV = value-head count, Hk = key-head count.
    const uint32_t NC = get_arg(args::NC);
    const uint32_t HV = get_arg(args::HV);
    const uint32_t Hk = get_arg(args::Hk);
    // The gates' source: tokens T (rows past it are zero).
    const uint32_t T = get_arg(args::T);
#if defined(GDN_FUSED_PRODUCER)
    // Cycles to wait before the first read: the fused factory's kickoff stagger.
    const uint32_t kickoff_wait_cycles = get_arg(args::kickoff_wait_cycles);
    // The producer map: BH, then (NPH, NX, num, den) as in chunk_gdn_fused_map.hpp.
    const GdnFusedMap map{
        get_arg(args::BH), NC, get_arg(args::NPH), get_arg(args::NX), get_arg(args::num), get_arg(args::den)};
    // The DRAM row of this program's head 0: the map's heads start at 0, the tensors' at head_offset.
    const uint32_t head_offset = get_arg(args::head_offset);
    auto item_wi = [&](uint32_t n) {
        const GdnFusedItem it = gdn_fused_item(map, p, n);
        return (head_offset + it.h) * NC + it.c;
    };
#else
    auto item_wi = [&](uint32_t n) { return wi_start + n; };
#endif

    DataflowBuffer q(dfb::q), k(dfb::k), v(dfb::v), g(dfb::g), beta(dfb::beta);
    DataflowBuffer eye(dfb::eye), tril(dfb::tril), ones(dfb::ones);
    // The three 32x32 WY-inverse quadrant masks (Qtl|Qbr|Q10).
    DataflowBuffer mask(dfb::mask);

    // Mixed precision: q/k/v are bf16; the constants are fp32, as are the gate buffers the compute reads (their
    // sources are fp32 or bf16; each accessor pages at its tensor's own tile size).
    const uint32_t tb_io = q.get_tile_size();
    const uint32_t tb_f = g.get_tile_size();
    const auto q_acc = TensorAccessor(tensor::q);
    const auto k_acc = TensorAccessor(tensor::k);
    const auto v_acc = TensorAccessor(tensor::v);
    const auto g_acc = TensorAccessor(tensor::g);
    const auto b_acc = TensorAccessor(tensor::beta);
    const gdn_gate::Source g_src = gdn_gate::source(T, HV, g_acc.get_aligned_page_size());
    const gdn_gate::Source b_src = gdn_gate::source(T, HV, b_acc.get_aligned_page_size());

    constexpr uint32_t cc = Ct * Ct;
    constexpr uint32_t ck = Ct * Kt;
    constexpr uint32_t cv = Ct * Vt;

    Noc noc;

    // Reserve `n` tiles of a buffer and post their reads; no barrier, no push. The caller ends a flight with
    // `noc.async_read_barrier()` and pushes every buffer it reserved.
    auto issue = [&](const auto& acc, auto& dst, uint32_t base, uint32_t n, uint32_t tb) {
        dst.reserve_back(n);
        for (uint32_t t = 0; t < n; t++) {
            noc.async_read(acc, dst, tb, {.page_id = base + t}, {.offset_bytes = t * tb});
        }
    };

    // Flat-v token-major read: fetch head hv's chunk c out of the flat [B,T,HV*V] tile grid
    // (row stride HV*Vt tiles, column offset hv*Vt), packing the [Ct,Vt] block contiguously into
    // v in the SAME row-major order the head-major read produces (entry rt*Vt+ct) — so the
    // compute sees byte-identical tiles regardless of source layout. Requires pad==0 (T=NC*Ct*32).
    auto issue_v_flat = [&](uint32_t hc) {
        const uint32_t bh = hc / NC;
        const uint32_t c = hc % NC;
        const uint32_t hv = bh % HV;
        const uint32_t b = bh / HV;
        const uint32_t row_stride = HV * Vt;                   // tiles per token-row in flat v
        const uint32_t batch_base = b * NC * Ct * row_stride;  // b * (T/32) * row_stride
        v.reserve_back(cv);
        for (uint32_t rt = 0; rt < Ct; rt++) {
            for (uint32_t ct = 0; ct < Vt; ct++) {
                const uint32_t page = batch_base + (c * Ct + rt) * row_stride + hv * Vt + ct;
                noc.async_read(v_acc, v, tb_io, {.page_id = page}, {.offset_bytes = (rt * Vt + ct) * tb_io});
            }
        }
    };

    // Flat-q/k token-major read: work-item is value-head hv; its key-head is hk = hv / G (GQA group
    // size G = HV/Hk). Fetch [Ct,Kt] for (hk, chunk c) from the flat [B,T,Hk*K] grid (row stride Hk*Kt,
    // col offset hk*Kt), packed row-major into `cb` — identical layout to the head-major read.
    auto issue_qk_flat = [&](const auto& acc, auto& dst, uint32_t hc) {
        const uint32_t G = HV / Hk;
        const uint32_t bh = hc / NC;
        const uint32_t c = hc % NC;
        const uint32_t hv = bh % HV;
        const uint32_t b = bh / HV;
        const uint32_t hk = hv / G;
        const uint32_t row_stride = Hk * Kt;
        const uint32_t batch_base = b * NC * Ct * row_stride;
        dst.reserve_back(ck);
        for (uint32_t rt = 0; rt < Ct; rt++) {
            for (uint32_t kt = 0; kt < Kt; kt++) {
                const uint32_t page = batch_base + (c * Ct + rt) * row_stride + hk * Kt + kt;
                noc.async_read(acc, dst, tb_io, {.page_id = page}, {.offset_bytes = (rt * Kt + kt) * tb_io});
            }
        }
    };

    // One item's inputs, q and k first (the norm consumes them first), as one flight. The gates come from the
    // token-major [B, T, HV] tensors: the tile holding the head's column, settled into column 0 after the barrier.
    // The three per-item lambdas run at the kickoff and in the loop: out of line, one copy each (the prep program's
    // binaries sit close to the kernel-config budget in watcher builds).
    auto issue_item = [&](uint32_t hc) __attribute__((noinline)) {
        if constexpr (QK_FLAT) {
            issue_qk_flat(q_acc, q, hc);
            issue_qk_flat(k_acc, k, hc);
        } else {
            issue(q_acc, q, hc * ck, ck, tb_io);
            issue(k_acc, k, hc * ck, ck, tb_io);
        }
        if constexpr (V_FLAT) {
            issue_v_flat(hc);
        } else {
            issue(v_acc, v, hc * cv, cv, tb_io);
        }
        gdn_gate::issue(noc, g_acc, g, hc / NC, hc % NC, Ct, g_src, tb_f);
        gdn_gate::issue(noc, b_acc, beta, hc / NC, hc % NC, Ct, b_src, tb_f);
    };
    auto settle_item = [&](uint32_t hc) __attribute__((noinline)) {
        gdn_gate::settle(g, hc / NC, hc % NC, Ct, g_src, tb_f);
        gdn_gate::settle(beta, hc / NC, hc % NC, Ct, b_src, tb_f);
    };
    auto publish_item = [&]() __attribute__((noinline)) {
        q.push_back(ck);
        k.push_back(ck);
        v.push_back(cv);
        g.push_back(Ct);
        beta.push_back(Ct);
    };

    // Constants in L1: eye and tril (diagonal included) [Ct x Ct tiles], ones [Ct x Ct tiles], the quadrant masks
    // Qtl, Qbr, Q10 (tiles 0, 1, 2). An fp32 tile is four 16x16 faces: (0) rows 0-15 cols 0-15, (1) rows 0-15
    // cols 16-31, (2) rows 16-31 cols 0-15, (3) rows 16-31 cols 16-31. zero_constants: reserve and zero fill (own
    // barrier). fill_constants: one face of ones by RISC stores, NoC loopback copies of that face, the diagonal
    // patterns by RISC stores; the caller ends the copies with a read barrier and pushes the four CBs.
    constexpr uint32_t kOne = 0x3F800000u;
    auto zero_constants = [&]() {
        eye.reserve_back(cc);
        tril.reserve_back(cc);
        ones.reserve_back(cc);
        mask.reserve_back(3);
        zero_cb(noc, eye, cc * tb_f);
        zero_cb(noc, tril, cc * tb_f);
        zero_cb(noc, mask, 3 * tb_f);
        noc.write_zeros_l1_barrier();
    };
    auto fill_constants = [&]() {
        const uint32_t ones_face = ones.get_write_ptr();
        const CoreLocalMem<volatile uint32_t> w(ones_face);
        for (uint32_t i = 0; i < kFaceWords; i++) {
            w[i] = kOne;
        }
        for (uint32_t t = 0; t < Ct; t++) {
            const CoreLocalMem<volatile uint32_t> e(eye.get_write_ptr() + (t * Ct + t) * tb_f);
            const CoreLocalMem<volatile uint32_t> l(tril.get_write_ptr() + (t * Ct + t) * tb_f);
            for (uint32_t f = 0; f < 4 * kFaceWords; f += 3 * kFaceWords) {  // faces 0 and 3
                for (uint32_t r = 0; r < 16; r++) {
                    e[f + r * 17] = kOne;
                    for (uint32_t q = 0; q <= r; q++) {
                        l[f + r * 16 + q] = kOne;
                    }
                }
            }
        }
        asm volatile("fence");
        auto copy = [&](const auto& cb, uint32_t tile, uint32_t face) {
            copy_face(noc, ones_face, cb, tile * tb_f + face * kFaceBytes);
        };
        for (uint32_t t = 0; t < cc; t++) {
            for (uint32_t f = (t == 0) ? 1u : 0u; f < 4; f++) {
                copy(ones, t, f);
            }
        }
        for (uint32_t rt = 0; rt < Ct; rt++) {
            for (uint32_t ct = 0; ct < rt; ct++) {
                for (uint32_t f = 0; f < 4; f++) {
                    copy(tril, rt * Ct + ct, f);
                }
            }
            copy(tril, rt * Ct + rt, 2);
        }
        constexpr uint32_t kMaskFaces[3] = {0, 3, 2};  // Qtl, Qbr, Q10: the all-ones quadrant of each mask tile
        for (uint32_t t = 0; t < 3; t++) {
            copy(mask, t, kMaskFaces[t]);
        }
    };
    auto publish_constants = [&]() {
        eye.push_back(cc);
        tril.push_back(cc);
        ones.push_back(cc);
        mask.push_back(3);
    };

    // Kickoff: the first item's reads in flight while the constants are filled; one barrier for both.
    zero_constants();
#if defined(GDN_FUSED_PRODUCER)
    if (kickoff_wait_cycles != 0) {
        riscv_wait(kickoff_wait_cycles);
    }
#endif
    const uint32_t hc0 = wi_count > 0 ? item_wi(0) : 0;
    {
        DeviceZoneScopedN("rd_kick");
        if (wi_count > 0) {
            issue_item(hc0);
        }
        fill_constants();
        noc.async_read_barrier();
    }
    if (wi_count > 0) {
        settle_item(hc0);
        publish_item();
    }
    publish_constants();

    for (uint32_t i = 1; i < wi_count; i++) {
        const uint32_t hc = item_wi(i);
        {
            DeviceZoneScopedN("rd_item");
            issue_item(hc);
            noc.async_read_barrier();
        }
        settle_item(hc);
        publish_item();
    }
}
