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
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#if defined(GDN_FUSED_PRODUCER)
#include "chunk_gdn_fused_map.hpp"
#include "chunk_gdn_fused_rt_args.hpp"
#endif
#include "chunk_gdn_handoff.hpp"
#include "chunk_gdn_gate_read.hpp"

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_g = 3, cb_beta = 4;
constexpr uint32_t cb_eye = 5, cb_tril = 6, cb_ones = 7;
// Three 32x32 WY-inverse quadrant masks (Qtl|Qbr|Q10) packed into one [1,1,32,96] tensor.
// Loaded once into the cb_u slot (17), which the stable-form prep no longer uses.
constexpr uint32_t cb_mask = 17;

// The constants are built in L1 from one face of ones (kernel_main): these two NoC helpers sit out of line because
// the prep program's binaries run close to the kernel-config budget in watcher builds.
constexpr uint32_t kFaceWords = 256, kFaceBytes = kFaceWords * 4;
__attribute__((noinline)) static void zero_cb(const Noc& noc, const CircularBuffer& cb, uint32_t bytes) {
    noc.async_write_zeros(cb, bytes);
}
// Loopback copy of the face at src_addr (this core's L1) to byte offset `offset` of cb's write slot.
__attribute__((noinline)) static void copy_face(
    const Noc& noc, uint32_t src_addr, const CircularBuffer& cb, uint32_t offset) {
    UnicastEndpoint self;
    const auto src = noc_traits_t<UnicastEndpoint>::src_args_type{
        .noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = src_addr};
    noc.async_read(self, cb, kFaceBytes, src, {.offset_bytes = offset});
}
static_assert(cb_mask == gdn_handoff::kCbU, "mask CB index drifted from chunk_gdn_handoff.hpp");

#if defined(GDN_NO_ZONES)
#undef DeviceZoneScopedN
#define DeviceZoneScopedN(name)
#endif

void kernel_main() {
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Vt = get_compile_time_arg_val(2);

    constexpr auto q_a = TensorAccessorArgs<3>();
    constexpr auto k_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto v_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto b_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    // Trailing compile args (after all TensorAccessorArgs). 1 => read that tensor FLAT token-major.
    constexpr uint32_t V_FLAT = get_compile_time_arg_val(b_a.next_compile_time_args_offset());
    constexpr uint32_t QK_FLAT = get_compile_time_arg_val(b_a.next_compile_time_args_offset() + 1);

    // A work-item is a flat (head, chunk) index — exactly the DRAM tile-group index h*NC + c.
#if defined(GDN_FUSED_PRODUCER)
    // Fused producer p of the map (chunk_gdn_fused_map.hpp): its wi_count items in map order.
    const uint32_t p = get_arg_val<uint32_t>(0);
#else
    // Chunk-parallel: this core handles the work-items wi_start + n * wi_stride, n < wi_count.
    const uint32_t wi_start = get_arg_val<uint32_t>(0);
#endif
    const uint32_t wi_count = get_arg_val<uint32_t>(1);
    const uint32_t q_addr = get_arg_val<uint32_t>(2);
    const uint32_t k_addr = get_arg_val<uint32_t>(3);
    const uint32_t v_addr = get_arg_val<uint32_t>(4);
    const uint32_t g_addr = get_arg_val<uint32_t>(5);
    const uint32_t b_addr = get_arg_val<uint32_t>(6);
    // Flat metadata (used by V_FLAT/QK_FLAT): NC = chunks/head, HV = value-head count, Hk = key-head count.
    const uint32_t NC = get_arg_val<uint32_t>(7);
    const uint32_t HV = get_arg_val<uint32_t>(8);
    const uint32_t Hk = get_arg_val<uint32_t>(9);
    // Cycles to wait before the first read: the fused factory's kickoff stagger, 0 for the phased prep.
    const uint32_t kickoff_wait_cycles = get_arg_val<uint32_t>(11);
    // The gates' source: tokens T (rows past it are zero) and the tile size of each tensor (fp32 or bf16).
    const uint32_t T = get_arg_val<uint32_t>(16);
    const uint32_t g_tile_bytes = get_arg_val<uint32_t>(17);
    const uint32_t b_tile_bytes = get_arg_val<uint32_t>(18);
#if defined(GDN_FUSED_PRODUCER)
    // The producer map: BH, then (NPH, NX, num, den) as in chunk_gdn_fused_map.hpp.
    const GdnFusedMap map{
        get_arg_val<uint32_t>(10),
        NC,
        get_arg_val<uint32_t>(12),
        get_arg_val<uint32_t>(13),
        get_arg_val<uint32_t>(14),
        get_arg_val<uint32_t>(15)};
    // The DRAM row of this program's head 0: the map's heads start at 0, the tensors' at head_offset.
    const uint32_t head_offset = get_arg_val<uint32_t>(fused_rt::kPrepReaderHeadOffsetArg);
    auto item_wi = [&](uint32_t n) {
        const GdnFusedItem it = gdn_fused_item(map, p, n);
        return (head_offset + it.h) * NC + it.c;
    };
#else
    // Work-item stride: 1 for a contiguous slice (phased prep).
    const uint32_t wi_stride = get_arg_val<uint32_t>(10);
    auto item_wi = [&](uint32_t n) { return wi_start + n * wi_stride; };
#endif

    // Mixed precision: q/k/v are bf16; the constants are fp32, as are the gate CBs the compute reads (their
    // sources are fp32 or bf16; the accessors page at the source's tile size).
    const uint32_t tb_io = get_tile_size(cb_q);
    const uint32_t tb_f = get_tile_size(cb_g);
    const auto q_acc = TensorAccessor(q_a, q_addr, tb_io);
    const auto k_acc = TensorAccessor(k_a, k_addr, tb_io);
    const auto v_acc = TensorAccessor(v_a, v_addr, tb_io);
    const auto g_acc = TensorAccessor(g_a, g_addr, g_tile_bytes);
    const auto b_acc = TensorAccessor(b_a, b_addr, b_tile_bytes);
    const gdn_gate::Source g_src = gdn_gate::source(T, HV, g_tile_bytes);
    const gdn_gate::Source b_src = gdn_gate::source(T, HV, b_tile_bytes);

    constexpr uint32_t cc = Ct * Ct;
    constexpr uint32_t ck = Ct * Kt;
    constexpr uint32_t cv = Ct * Vt;

    Noc noc;
#if defined(GDN_DECAY_PRE)
    // the gates' dec tensor [B, T, 4 tile columns] fp32 (page (b * Tt + rt) * 4 + j: decay, decay_exp,
    // decayfac, dl; heads in columns 0..HV-1) replaces g: head column -> column 0 of decay / decay_exp / decayfac[0] /
    // decayfac[1] (= dl), and decay as a row (row 0) into scr1 (decay_row). Chunk 32 only.
    static_assert(Ct == 1, "GDN_DECAY_PRE: chunk 32 only");
    constexpr auto d_a = TensorAccessorArgs<b_a.next_compile_time_args_offset() + 2>();
    const auto d_acc = TensorAccessor(d_a, get_arg_val<uint32_t>(20), 4096);
    constexpr uint32_t cb_decay = 9, cb_dexp = 10, cb_dfac = 11, cb_drow = 28;
    const uint32_t Tt = T / 32;
    auto issue_dec = [&](uint32_t hc) {
        const uint32_t page = ((hc / NC) / HV * Tt + hc % NC) * 4;
        CircularBuffer d0(cb_decay), d1(cb_dexp), d2(cb_dfac), dr(cb_drow);
        d0.reserve_back(1);
        d1.reserve_back(1);
        d2.reserve_back(2);
        dr.reserve_back(1);
        noc.async_read(d_acc, d0, 4096, {.page_id = page}, {.offset_bytes = 0});
        noc.async_read(d_acc, d1, 4096, {.page_id = page + 1}, {.offset_bytes = 0});
        noc.async_read(d_acc, d2, 4096, {.page_id = page + 2}, {.offset_bytes = 0});
        noc.async_read(d_acc, d2, 4096, {.page_id = page + 3}, {.offset_bytes = 4096});
    };
    auto settle_dec = [&](uint32_t hc) __attribute__((noinline)) {
        const uint32_t j = ((hc / NC) % HV) % 32;
        const uint32_t col_j = (j >> 4) * 256 + (j & 15);
        invalidate_l1_cache();
        const uint32_t pages[4] = {CircularBuffer(cb_decay).get_write_ptr(), CircularBuffer(cb_dexp).get_write_ptr(),
                                   CircularBuffer(cb_dfac).get_write_ptr(), CircularBuffer(cb_dfac).get_write_ptr() + 4096};
        volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_drow).get_write_ptr());
        for (uint32_t pg = 0; pg < 4; pg++) {
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pages[pg]);
            uint32_t col[32];
            for (uint32_t i = 0; i < 32; i++) {
                col[i] = w[col_j + (i >> 4) * 512 + (i & 15) * 16];
            }
            for (uint32_t i = 0; i < 32; i++) {
                w[(i >> 4) * 512 + (i & 15) * 16] = col[i];
                if (pg == 0) {
                    row[(i >> 4) * 256 + (i & 15)] = col[i];  // row 0, column i
                }
            }
        }
        asm volatile("fence");
    };
#endif

    // Reserve `n` tiles of a CB and post their reads; no barrier, no push. The caller ends a flight with
    // `noc.async_read_barrier()` and pushes every CB it reserved.
    auto issue = [&](const auto& acc, uint32_t cb_id, uint32_t base, uint32_t n, uint32_t tb) {
        CircularBuffer cb(cb_id);
        cb.reserve_back(n);
        for (uint32_t t = 0; t < n; t++) {
            noc.async_read(acc, cb, tb, {.page_id = base + t}, {.offset_bytes = t * tb});
        }
    };
    auto publish = [](uint32_t cb_id, uint32_t n) { CircularBuffer(cb_id).push_back(n); };

    // Flat-v token-major read: fetch head hv's chunk c out of the flat [B,T,HV*V] tile grid
    // (row stride HV*Vt tiles, column offset hv*Vt), packing the [Ct,Vt] block contiguously into
    // cb_v in the SAME row-major order the head-major read produces (CB idx rt*Vt+ct) — so the
    // compute sees byte-identical tiles regardless of source layout. Requires pad==0 (T=NC*Ct*32).
    auto issue_v_flat = [&](uint32_t hc) {
        const uint32_t bh = hc / NC;
        const uint32_t c = hc % NC;
        const uint32_t hv = bh % HV;
        const uint32_t b = bh / HV;
        const uint32_t row_stride = HV * Vt;                   // tiles per token-row in flat v
        const uint32_t batch_base = b * NC * Ct * row_stride;  // b * (T/32) * row_stride
        CircularBuffer cbv(cb_v);
        cbv.reserve_back(cv);
        for (uint32_t rt = 0; rt < Ct; rt++) {
            for (uint32_t ct = 0; ct < Vt; ct++) {
                const uint32_t page = batch_base + (c * Ct + rt) * row_stride + hv * Vt + ct;
                noc.async_read(v_acc, cbv, tb_io, {.page_id = page}, {.offset_bytes = (rt * Vt + ct) * tb_io});
            }
        }
    };

    // Flat-q/k token-major read: work-item is value-head hv; its key-head is hk = hv / G (GQA group
    // size G = HV/Hk). Fetch [Ct,Kt] for (hk, chunk c) from the flat [B,T,Hk*K] grid (row stride Hk*Kt,
    // col offset hk*Kt), packed row-major into `cb` — identical layout to the head-major read.
    auto issue_qk_flat = [&](const auto& acc, uint32_t cb_id, uint32_t hc) {
        const uint32_t G = HV / Hk;
        const uint32_t bh = hc / NC;
        const uint32_t c = hc % NC;
        const uint32_t hv = bh % HV;
        const uint32_t b = bh / HV;
        const uint32_t hk = hv / G;
        const uint32_t row_stride = Hk * Kt;
        const uint32_t batch_base = b * NC * Ct * row_stride;
        CircularBuffer cb(cb_id);
        cb.reserve_back(ck);
        for (uint32_t rt = 0; rt < Ct; rt++) {
            for (uint32_t kt = 0; kt < Kt; kt++) {
                const uint32_t page = batch_base + (c * Ct + rt) * row_stride + hk * Kt + kt;
                noc.async_read(acc, cb, tb_io, {.page_id = page}, {.offset_bytes = (rt * Kt + kt) * tb_io});
            }
        }
    };

    // One item's inputs, q and k first (the norm consumes them first), as one flight. The gates come from the
    // token-major [B, T, HV] tensors: the tile holding the head's column, settled into column 0 after the barrier.
    // The three per-item lambdas run at the kickoff and in the loop: out of line, one copy each (the prep program's
    // binaries sit close to the kernel-config budget in watcher builds).
    // (GDN_ILV): items are numbered by the receivers' logical step; the data is the physical chunk's
    auto phys = [&](uint32_t hc) {
#if defined(GDN_ILV)
        const uint32_t t = hc % NC;
        return hc - t + (t % GDN_ILV) * (NC / GDN_ILV) + t / GDN_ILV;
#else
        return hc;
#endif
    };
    auto issue_item = [&](uint32_t hc) __attribute__((noinline)) {
        if constexpr (QK_FLAT) {
            issue_qk_flat(q_acc, cb_q, hc);
            issue_qk_flat(k_acc, cb_k, hc);
        } else {
            issue(q_acc, cb_q, hc * ck, ck, tb_io);
            issue(k_acc, cb_k, hc * ck, ck, tb_io);
        }
        if constexpr (V_FLAT) {
            issue_v_flat(hc);
        } else {
            issue(v_acc, cb_v, hc * cv, cv, tb_io);
        }
#if defined(GDN_DECAY_PRE)
        issue_dec(hc);
#else
        gdn_gate::issue(noc, g_acc, cb_g, hc / NC, hc % NC, Ct, g_src, tb_f);
#endif
        gdn_gate::issue(noc, b_acc, cb_beta, hc / NC, hc % NC, Ct, b_src, tb_f);
    };
    auto settle_item = [&](uint32_t hc) __attribute__((noinline)) {
#if defined(GDN_DECAY_PRE)
        settle_dec(hc);
#else
        gdn_gate::settle(cb_g, hc / NC, hc % NC, Ct, g_src, tb_f);
#endif
        gdn_gate::settle(cb_beta, hc / NC, hc % NC, Ct, b_src, tb_f);
    };
    auto publish_item = [&]() __attribute__((noinline)) {
        publish(cb_q, ck);
        publish(cb_k, ck);
        publish(cb_v, cv);
#if defined(GDN_DECAY_PRE)
        publish(cb_decay, 1);
        publish(cb_dexp, 1);
        publish(cb_dfac, 2);
        publish(cb_drow, 1);
#else
        publish(cb_g, Ct);
#endif
        publish(cb_beta, Ct);
    };

    // Constants in L1: eye and tril (diagonal included) [Ct x Ct tiles], ones [Ct x Ct tiles], the quadrant masks
    // Qtl, Qbr, Q10 (tiles 0, 1, 2). An fp32 tile is four 16x16 faces: (0) rows 0-15 cols 0-15, (1) rows 0-15
    // cols 16-31, (2) rows 16-31 cols 0-15, (3) rows 16-31 cols 16-31. zero_constants: reserve and zero fill (own
    // barrier). fill_constants: one face of ones by RISC stores, NoC loopback copies of that face, the diagonal
    // patterns by RISC stores; the caller ends the copies with a read barrier and pushes the four CBs.
    constexpr uint32_t kOne = 0x3F800000u;
    CircularBuffer eye(cb_eye), tril(cb_tril), ones(cb_ones), mask(cb_mask);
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
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones_face);
        for (uint32_t i = 0; i < kFaceWords; i++) {
            w[i] = kOne;
        }
        for (uint32_t t = 0; t < Ct; t++) {
            volatile tt_l1_ptr uint32_t* e =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eye.get_write_ptr() + (t * Ct + t) * tb_f);
            volatile tt_l1_ptr uint32_t* l =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tril.get_write_ptr() + (t * Ct + t) * tb_f);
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
        auto copy = [&](const CircularBuffer& cb, uint32_t tile, uint32_t face) {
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
    if (kickoff_wait_cycles != 0) {
        riscv_wait(kickoff_wait_cycles);
    }
    const uint32_t hc0 = wi_count > 0 ? item_wi(0) : 0;
    {
        DeviceZoneScopedN("rd_kick");
        if (wi_count > 0) {
            issue_item(phys(hc0));
        }
        fill_constants();
        noc.async_read_barrier();
    }
    if (wi_count > 0) {
        settle_item(phys(hc0));
        publish_item();
    }
    publish_constants();

    for (uint32_t i = 1; i < wi_count; i++) {
        const uint32_t hc = item_wi(i);
        {
            DeviceZoneScopedN("rd_item");
#if defined(GDN_DBG_NOREAD)  // TIMING PROBE ONLY: stale inputs
            for (const uint32_t cb : {uint32_t(cb_q), uint32_t(cb_k)}) {
                CircularBuffer(cb).reserve_back(ck);
            }
            CircularBuffer(cb_v).reserve_back(cv);
#if defined(GDN_DECAY_PRE)
            CircularBuffer(cb_dfac).reserve_back(2);
#endif
            CircularBuffer(cb_beta).reserve_back(1);
#else
            issue_item(phys(hc));
            noc.async_read_barrier();
#endif
        }
#if !defined(GDN_DBG_NOSETTLE)  // TIMING PROBE ONLY when set
        settle_item(phys(hc));
#endif
        publish_item();
    }
}
