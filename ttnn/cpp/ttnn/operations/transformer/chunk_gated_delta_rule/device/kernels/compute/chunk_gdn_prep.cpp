// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute kernel: full chunked Gated Delta Rule forward for one head, sequential
// over chunks, holding state S [K,V] on-core. Derived from flash-linear-attention
// `naive_chunk_gated_delta_rule`. fp32 / HiFi4 throughout.
//
// Per chunk (C=chunk, K=key dim, V=val dim; Ct=C/32, Kt=K/32, Vt=V/32):
//   v_beta = v*beta ; k_beta = k*beta
//   decay = cumsum(g) = tril @ g ; decay_exp = exp(decay)
//   L_mask = tril( exp(decay_i - decay_j) )
//   N = strictly_lower(k_beta@k^T * L_mask) ; T_inv = (I+N)^-1  (Horner quadrants, or the SFPU
//                                             forward substitution under GDN_TINV_SFPU)
//   u = T_inv @ v_beta ; w = T_inv @ (k_beta*decay_exp)
//   intra = (q@k^T) * L_mask
//   q_decay = q*decay_exp ; k_dec_t = transpose(k * exp(decay_last - decay))
//   v_prime = w@S ; v_new = u - v_prime ; o = q_decay@S + intra@v_new
//   S = S*exp(decay_last) + k_dec_t@v_new
//

#include <cstdint>
#include "api/compute/common.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "chunk_gdn_math.hpp"
#include "../dataflow/chunk_gdn_handoff.hpp"

void kernel_main() {
    constexpr uint32_t Ct = get_arg(args::Ct);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);
    // OPT-B: QK_NORM=1 => L2-normalize q/k over K in-kernel (host skipped it), folding q's `scale`
    // into the norm. scale/eps arrive as fp32 bits. Only valid for Ct==1 (uses supd/stmp, which
    // are free outside the Ct==2 inverse branch) — the op host gates QK_NORM on chunk_size==32.
    constexpr uint32_t QK_NORM = get_arg(args::QK_NORM);
    constexpr uint32_t SCALE_BITS = get_arg(args::SCALE_BITS);
    constexpr uint32_t EPS_BITS = get_arg(args::EPS_BITS);
    // Chunk-parallel: this core's work-item count (chunks assigned to it), NOT the sequence-wide chunk count.
    // Each work-item is an independent (head, chunk) prep — no cross-item state — so the loop just processes
    // `n_items` items regardless of which (h, c) they map to.
    const uint32_t n_items = get_arg(args::n_items);

    constexpr uint32_t cc = Ct * Ct;

    DataflowBuffer q(dfb::q), k(dfb::k), v(dfb::v), g(dfb::g), beta(dfb::beta);
    DataflowBuffer eye(dfb::eye), tril(dfb::tril), ones(dfb::ones), S(dfb::S);
    DataflowBuffer decay(dfb::decay), decay_exp(dfb::decay_exp), decayfac(dfb::decayfac), lmask(dfb::lmask);
    DataflowBuffer Tinv(dfb::Tinv), vbeta(dfb::vbeta), kbeta(dfb::kbeta), nkd(dfb::nkd), qdecay(dfb::qdecay);
    DataflowBuffer intra(dfb::intra), s2(dfb::s2), ointer(dfb::ointer), kdec_t(dfb::kdec_t), supd(dfb::supd);
    DataflowBuffer stmp(dfb::stmp), final_s(dfb::final_s), scr1(dfb::scr1), scr2(dfb::scr2), scr3(dfb::scr3);
    DataflowBuffer s3(dfb::s3), dl(dfb::dl), mask(dfb::mask), kdec(dfb::kdec);
    using Dfb = decltype(q);
    // nkd: the negated k_beta*decay_exp hand-off (prep_chunk's w); mask: the WY quadrant masks Qtl, Qbr, Q10;
    // kdec: k_dec before its transpose.
    const GdnPrepDfbs<Dfb> dfbs{
        .q = q,
        .k = k,
        .v = v,
        .g = g,
        .beta = beta,
        .eye = eye,
        .tril = tril,
        .ones = ones,
        .S = S,
        .decay = decay,
        .decay_exp = decay_exp,
        .decayfac = decayfac,
        .lmask = lmask,
        .Tinv = Tinv,
        .vbeta = vbeta,
        .kbeta = kbeta,
        .w = nkd,
        .qdecay = qdecay,
        .intra = intra,
        .s2 = s2,
        .ointer = ointer,
        .kdec_t = kdec_t,
        .supd = supd,
        .stmp = stmp,
        .final_s = final_s,
        .scr1 = scr1,
        .scr2 = scr2,
        .scr3 = scr3,
        .s3 = s3,
        .dl = dl,
        .mask = mask,
        .kdec = kdec};

    compute_kernel_hw_startup(q.get_id(), k.get_id(), mask.get_id());

    // Constants (loaded once by reader).
    WAIT(eye, cc);
    WAIT(tril, cc);
    WAIT(ones, cc);
    WAIT(mask, gdn_handoff::kMaskTiles);  // Qtl, Qbr, Q10 (used by invert_block)

    // PHASE A (prep): state-independent per-chunk quantities. No recurrent state here; the
    // sequential state scan lives in the separate scan kernel. Outputs (per chunk) v_beta, nkd, t_inv,
    // k_dec_t, q_decay, intra, dl are pushed to their buffers and drained by the prep writer (or the fused writer).
    for (uint32_t c = 0; c < n_items; c++) {
#if defined(PROFILE_KERNEL)
        {
            // Diagnostic only (Tracy device runs): wait for the item's inputs up front so the zone
            // below measures pure prep math (w_p). Idempotent waits; absent from production binaries.
            DeviceZoneScopedN("prep_wait_in");
            WAIT(q, Ct * Kt);
            WAIT(k, Ct * Kt);
            WAIT(v, Ct * Vt);
            WAIT(g, Ct);
            WAIT(beta, Ct);
        }
#endif
        {
            DeviceZoneScopedN("prep_item");
            prep_chunk<Ct, Kt, Vt, QK_NORM != 0>(dfbs, SCALE_BITS, EPS_BITS);
        }
    }
#ifdef ARCH_QUASAR
    // Quasar firmware waits at exit until every bound DFB is empty; dummy_unpack orders each POP after its WAIT
    // (the SFPU solve never reads mask).
    dummy_unpack(eye.get_id());
    POP(eye, cc);
    dummy_unpack(tril.get_id());
    POP(tril, cc);
    dummy_unpack(ones.get_id());
    POP(ones, cc);
    dummy_unpack(mask.get_id());
    POP(mask, gdn_handoff::kMaskTiles);
#endif
}
