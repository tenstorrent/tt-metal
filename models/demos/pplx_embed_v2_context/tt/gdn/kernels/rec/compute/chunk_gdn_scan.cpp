// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Phase B (scan) compute kernel: the sequential-over-chunk recurrence for one head.
// Consumes the state-independent per-chunk quantities produced by the prep phase
// (u, w, q_decay, intra, k_dec_t, dl) and carries the recurrent state S [K,V] on-core.
//
// Per chunk (Ct=C/32, Kt=K/32, Vt=V/32):
//   v_new = T_inv @ (v_beta + nkd @ S)      (nkd = -(k_beta*decay_exp), handed off negated)
//   o     = q_decay @ S + intra @ v_new         (one DST accumulate)
//   S     = (dl*I) @ S + k_dec_t @ v_new        (one DST accumulate; dl = exp(g_sum) on the diagonal)
// No matrix inverse here — that (the expensive part) lives entirely in the prep phase.
//

#include <cstdint>
#include "api/compute/common.h"
#include "api/debug/kernel_profiler.hpp"
// Scan-only: batch four fp32 output tiles per DST acquire in the shared math helpers.
// The prep kernel stays per-tile (its Ct=2 binary is at the kernel-config-buffer limit).
#define GDN_DST_TILES 4
#if defined(GDN_NO_ZONES)
#undef DeviceZoneScopedN
#define DeviceZoneScopedN(name)
#endif
#include "chunk_gdn_math.hpp"
#include "../dataflow/chunk_gdn_handoff.hpp"

namespace {

// The seven per-chunk inputs live at PREP'S OUTPUT indices (v_beta=14, nkd=18, q_decay=19,
// intra=20, k_dec_t=24, dl=22, t_inv=13) so the fused program can declare ONE hand-off CB set on
// the producer/receiver core union. That put dl at 22 (the slot prep's compute pushes dl into)
// and moved the v_new scratch to the freed 11.
constexpr uint32_t cb_dl = 22, cb_Tinv = 13;
constexpr uint32_t cb_S = 8, cb_out = 16;
constexpr uint32_t cb_vbeta = 14, cb_nkd = 18, cb_qdecay = 19, cb_intra = 20;
constexpr uint32_t cb_s2 = 21, cb_vnew = 11, cb_ointer = 23, cb_kdec_t = 24;
constexpr uint32_t cb_final = 27;
constexpr uint32_t cb_eye = 5;  // one 32x32 identity tile, written by the reader (scan_step's I @ v_beta operand)
static_assert(
    cb_Tinv == gdn_handoff::kCbTinv && cb_vbeta == gdn_handoff::kCbVbeta && cb_nkd == gdn_handoff::kCbNkd &&
        cb_qdecay == gdn_handoff::kCbQdecay && cb_intra == gdn_handoff::kCbIntra &&
        cb_kdec_t == gdn_handoff::kCbKdecT && cb_dl == gdn_handoff::kCbDl,
    "scan input CB indices drifted from ../dataflow/chunk_gdn_handoff.hpp");
constexpr uint32_t cb_s3 = 31;

constexpr GdnScanCbs CBS{
    .dl = cb_dl,
    .Tinv = cb_Tinv,
    .out = cb_out,
    .vbeta = cb_vbeta,
    .nkd = cb_nkd,
    .qdecay = cb_qdecay,
    .intra = cb_intra,
    .vnew = cb_vnew,
    .ointer = cb_ointer,
    .kdec_t = cb_kdec_t,
    .eye = cb_eye};

}  // namespace

void kernel_main() {
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Vt = get_compile_time_arg_val(2);
    const uint32_t NC = get_arg_val<uint32_t>(0);
    // hard state reset for row folding. RC = chunks per ORIGINAL row (0 = off): chunk c > 0 with c % RC == 0
    // starts a row folded behind another one, so the state entering it is replaced by exact zeros (the previous row's
    // state, padding included, cannot reach it; the old g reset G_RESET = -20 only scaled it by ~2e-9).
    const uint32_t RC = get_arg_val<uint32_t>(1);
    // Z0 = 1 -> the initial state is zero and formed here (the reader skips its s0 read; no s0 tensor needed)
    const uint32_t Z0 = get_arg_val<uint32_t>(2);

#ifdef GDN_O_BF16
#if defined(GDN_ILV)
    compute_kernel_hw_startup(cb_nkd, cb_vbeta, cb_s2);  // ILV allocates no cb_S on receivers (fp32 either way)
#else
    compute_kernel_hw_startup(cb_nkd, cb_vbeta, cb_S);  // packer starts fp32; st_o switches to bf16 o and back
#endif
#else
    compute_kernel_hw_startup(cb_nkd, cb_vbeta, cb_out);
#endif

    WAIT(cb_eye, 1);  // the reader's identity tile (never popped)
#if defined(GDN_HO16)
    // PPLX_REC_HO16: every srcB operand of the step (nkd, eye, T_inv, q_decay, intra, dl, k_dec_t) is bf16 and
    // every srcA operand (S, v_beta, diff, v_new) fp32: one unpacker format config serves the whole kernel (the step
    // skips per-call reconfigs).
    reconfig_data_format(cb_vbeta, cb_nkd);  // srcA <- fp32, srcB <- bf16
#endif

#if defined(GDN_ILV)
    // PPLX_REC_ILV: GDN_ILV independent chains interleaved. Logical step t is physical chunk
    // (t % IL) * (NC / IL) + t / IL; the chains start at original-row boundaries, so with the exact row reset (RC) they
    // share nothing. Consecutive steps belong to different chains, so no block waits on the pack of the block just
    // before it (the receiver step is latency-bound). States live in ONE FIFO cb_s2 of IL + 1 states:
    // its front is always the state of the chain whose turn it is (round robin). A zero-state step (a chain's first
    // chunk, or a row start) skips the S terms (scan_step zs) and drops the chain's carried state first. Needs Z0.
    {
        constexpr uint32_t IL = GDN_ILV;
        constexpr uint32_t kvs = Kt * Vt;
        const uint32_t NCI = NC / IL;
#if defined(GDN_ILV_FUSE)
        static_assert(IL == 2, "GDN_ILV_FUSE: ILV = 2");
        // steps (t, t + 1) = chains 0 and 1 at the same in-row position: one fused step. Both reset together.
        for (uint32_t t = 0; t < NC; t += 2) {
            const uint32_t phys = t / 2;
            const bool zs = (t < IL) || (RC != 0 && (phys % RC) == 0);
            if (zs && t >= IL) {
                WAIT(cb_s2, 2 * kvs);
                POP(cb_s2, 2 * kvs);
            }
            DeviceZoneScopedN("scan_step2");
            scan_step2<Ct, Kt, Vt>(CBS, cb_s2, cb_s2, (t + 2 >= NC) ? cb_final : cb_s2, zs);
        }
        WAIT(cb_s2, kvs);  // chain 0's last state
        POP(cb_s2, kvs);
        return;
#endif
        for (uint32_t t = 0; t < NC; t++) {
            const uint32_t phys = (t % IL) * NCI + t / IL;
            const bool zs = (t < IL) || (RC != 0 && (phys % RC) == 0);
            if (zs && t >= IL) {
                WAIT(cb_s2, kvs);
                POP(cb_s2, kvs);
            }
            DeviceZoneScopedN("scan_step");
            scan_step<Ct, Kt, Vt>(CBS, cb_s2, (t == NC - 1) ? cb_final : cb_s2, zs);
        }
        for (uint32_t x = 1; x < IL; x++) {  // the other chains' last states
            WAIT(cb_s2, kvs);
            POP(cb_s2, kvs);
        }
        return;
    }
#endif

    for (uint32_t c = 0; c < NC; c++) {
        // State uses three single-producer CBs:
        //   cb_S      : reader-produced initial state, consumed only by chunk 0.
        //   cb_s2/cb_s3: compute-only ping-pong for chunk outputs.
        const uint32_t cur_S = (c == 0) ? cb_S : ((c & 1u) ? cb_s2 : cb_s3);
        const uint32_t nxt_S = (c & 1u) ? cb_s3 : cb_s2;
        const bool last = (c == NC - 1);
        const uint32_t dst = last ? cb_final : nxt_S;
        if ((RC != 0 && c != 0 && (c % RC) == 0) || (c == 0 && Z0 != 0)) {
            // drop the carried state and re-push zeros in its place: DST is zero after acquire (the packer zeroes it at
            // release; the matmul accumulations below rely on the same), so packing untouched DST tiles writes 0.0f.
            // Chunk 0 with Z0: cb_S gets zeros from here instead of the reader's s0 read.
            constexpr uint32_t kv = Kt * Vt;
            if (c != 0) {
                WAIT(cur_S, kv);
                POP(cur_S, kv);
            }
            CircularBuffer(cur_S).reserve_back(kv);
            for (uint32_t t0 = 0; t0 < kv; t0 += kDstTiles) {
                const uint32_t nb = (kv - t0 < kDstTiles) ? (kv - t0) : kDstTiles;
                tile_regs_acquire();
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nb; j++) {
                    pack_tile(j, cur_S, t0 + j);
                }
                tile_regs_release();
            }
            CircularBuffer(cur_S).push_back(kv);
        }

#if defined(PROFILE_KERNEL)
        {
            // Diagnostic only (Tracy device runs): wait for all seven inputs up front so the zone below
            // measures pure compute.
            DeviceZoneScopedN("scan_wait_in");
            WAIT(cb_nkd, Ct * Kt);
            WAIT(cb_vbeta, Ct * Vt);
            WAIT(cb_Tinv, Ct * Ct);
            WAIT(cb_qdecay, Ct * Kt);
            WAIT(cb_intra, Ct * Ct);
            WAIT(cb_kdec_t, Kt * Ct);
            WAIT(cb_dl, 1);
        }
#endif
        {
            DeviceZoneScopedN("scan_step");
            scan_step<Ct, Kt, Vt>(CBS, cur_S, dst);
        }
    }
}
