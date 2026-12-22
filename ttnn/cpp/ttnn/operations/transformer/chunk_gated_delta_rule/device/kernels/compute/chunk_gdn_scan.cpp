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
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
// Scan-only: batch four fp32 output tiles per DST acquire in the shared math helpers.
// The prep kernel stays per-tile (its Ct=2 binary is at the kernel-config-buffer limit).
#define GDN_DST_TILES 4
#include "chunk_gdn_math.hpp"

void kernel_main() {
    constexpr uint32_t Ct = get_arg(args::Ct);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);
    const uint32_t NC = get_arg(args::NC);

    DataflowBuffer dl(dfb::dl), Tinv(dfb::Tinv), S(dfb::S), out(dfb::out), vbeta(dfb::vbeta), nkd(dfb::nkd);
    DataflowBuffer qdecay(dfb::qdecay), intra(dfb::intra), s2(dfb::s2), vnew(dfb::vnew), ointer(dfb::ointer);
    DataflowBuffer kdec_t(dfb::kdec_t), final_s(dfb::final_s), eye(dfb::eye), s3(dfb::s3);
    using Dfb = decltype(dl);
    // eye: one 32x32 identity tile written by the reader (scan_step's I @ v_beta operand).
    const GdnScanDfbs<Dfb> dfbs{
        .dl = dl,
        .Tinv = Tinv,
        .out = out,
        .vbeta = vbeta,
        .nkd = nkd,
        .qdecay = qdecay,
        .intra = intra,
        .vnew = vnew,
        .ointer = ointer,
        .kdec_t = kdec_t,
        .eye = eye};

    compute_kernel_hw_startup(nkd.get_id(), vbeta.get_id(), out.get_id());

    WAIT(eye, 1);  // the reader's identity tile (popped at exit on Quasar only)

    for (uint32_t c = 0; c < NC; c++) {
        // State uses three single-producer buffers:
        //   S      : reader-produced initial state, consumed only by chunk 0.
        //   s2/s3  : compute-only ping-pong for chunk outputs.
        Dfb& cur_S = (c == 0) ? S : ((c & 1u) ? s2 : s3);
        Dfb& nxt_S = (c & 1u) ? s3 : s2;
        const bool last = (c == NC - 1);
        Dfb& dst = last ? final_s : nxt_S;

#if defined(PROFILE_KERNEL)
        {
            // Diagnostic only (Tracy device runs): wait for all seven inputs up front so the zone below
            // measures pure compute.
            DeviceZoneScopedN("scan_wait_in");
            WAIT(nkd, Ct * Kt);
            WAIT(vbeta, Ct * Vt);
            WAIT(Tinv, Ct * Ct);
            WAIT(qdecay, Ct * Kt);
            WAIT(intra, Ct * Ct);
            WAIT(kdec_t, Kt * Ct);
            WAIT(dl, 1);
        }
#endif
        {
            DeviceZoneScopedN("scan_step");
            scan_step<Ct, Kt, Vt>(dfbs, cur_S, dst);
        }
    }
#ifdef ARCH_QUASAR
    // Quasar firmware waits at exit until every bound DFB is empty; dummy_unpack orders the POP after its WAIT.
    dummy_unpack(eye.get_id());
    POP(eye, 1);
#endif
}
