// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute kernel: the sequential-over-token recurrence for one unit, a V-slice of one head (Vs of the head's V tile
// columns; the whole head at NV = 1). Carries the unit's slice of the recurrent state S [K, V / NV] on-core across T
// tokens. A slice's bits are the same columns' bits of the whole head: every V tile column is read, combined with v
// and updated on its own, and the per-token constants depend only on q, k, g and beta. Derived from
// flash-linear-attention `naive_recurrent_gated_delta_rule`; the vLLM `fused_sigmoid_gating_delta_rule_update` is this
// same recurrence over the K+1 speculative tokens.
//
// Per token (q, k raw with the in-kernel norm, else L2-normed by the caller; the scale is always folded in here; g is
// the log decay):
//   e      = exp(g)                      (SFPU, exact)
//   q~, k^ = scale q / |q|, k / |k|      (norm: SFPU squares of exact row copies, rsqrt; folded into the passes)
//   c      = q~ . k^                     (FPU dot of the raw rows, scaled)
//   r      = [k; q] . S_old              (FPU pass 1: r_k = k . S_old, r_q = q . S_old)
//   u      = beta * (v - e * r_k)        (SFPU, fp32)
//   o      = e * r_q + c * u             (SFPU)
//   S_new  = e * S_old + k^T (x) u       (per S tile: exact seed, SFPU decay, FPU rank-1 accumulate)
// The passes are decode_token<Kt, Vs> in fused_recurrent_gdn_math.hpp; this file is the token loop and the state
// ring: S_cur is the reader's S at t = 0 and then alternates between s2 and s3 (each a utd buffer with the flow control
// and a never-pushed matmul view), and the state goes to state_out for every token (per_token) or the last one.
// Buffer tile dims and the state ring: ../fused_recurrent_gdn_cb.hpp.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#include "fused_recurrent_gdn_math.hpp"

void kernel_main() {
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vs = get_arg(args::Vs);  // the unit's V tile columns
    constexpr uint32_t per_token = get_arg(args::per_token);
    constexpr bool norm = get_arg(args::norm) != 0;         // the in-kernel L2 norm of q and k
    const uint32_t T = get_arg(args::T);                    // every runtime argument is common to the cores
    const uint32_t scale_bits = get_arg(args::scale_bits);  // the query scale, fp32 bits

    DataflowBuffer qk16(dfb::qk16), kT16(dfb::kT16), qcol32(dfb::qcol32), v16(dfb::v16);
    DataflowBuffer gcol32(dfb::gcol32), bcol16(dfb::bcol16), ones32(dfb::ones32), ecol32(dfb::ecol32);
    DataflowBuffer craw16(dfb::craw16), u16(dfb::u16), out16(dfb::out16), state_out(dfb::state_out);
    DataflowBuffer ebc16(dfb::ebc16), qk16_utd(dfb::qk16_utd), ncol16(dfb::ncol16);
    DataflowBuffer S(dfb::S), S_mm(dfb::S_mm), s2(dfb::s2), s2_mm(dfb::s2_mm), s3(dfb::s3), s3_mm(dfb::s3_mm);
    using Dfb = decltype(qk16);

    // Every buffer is fp32 (see the program factory). Matmul operand order: in0 (qk16) -> SrcB, in1 (S) -> SrcA; the
    // passes re-initialise the unpacker / packer per buffer tile shape as they go.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::qk16, dfb::S, dfb::out16);

    const gdn_decode::TokenDfbs<Dfb> tcb{
        .qk16 = qk16,
        .kT16 = kT16,
        .qcol32 = qcol32,
        .v16 = v16,
        .gcol32 = gcol32,
        .bcol16 = bcol16,
        .ones32 = ones32,
        .ecol32 = ecol32,
        .craw16 = craw16,
        .u16 = u16,
        .out16 = out16,
        .state_out = state_out,
        .ebc16 = ebc16,
        .qk16_utd = qk16_utd,
        .ncol16 = ncol16,
    };
    // The reader's S at t = 0, then s2 / s3 alternate (a token reads one, writes the other).
    const gdn_decode::StateDfbs<Dfb> state_S{S, S_mm}, state_s2{s2, s2_mm}, state_s3{s3, s3_mm};
    for (uint32_t t = 0; t < T; t++) {
        const bool last = (t == T - 1);
        const bool odd = (t & 1u) != 0;
        // decode_token pops the token's inputs and S_cur (pop_inputs = true); S_next is intentionally left in its
        // buffer: the next iteration reads it as S_cur.
        // The update pass runs four state tiles per acquire, and one K row per acquire on the last token, so the
        // writer starts on the final state a row earlier.
        gdn_decode::decode_token<Kt, Vs, norm>(
            tcb,
            t == 0 ? state_S : (odd ? state_s2 : state_s3),
            odd ? state_s3 : state_s2,
            per_token || last,
            scale_bits,
            (t % gdn_decode_cb::token_cb_nbuf) * Kt,  // qk16 holds token_cb_nbuf tokens, walked in order
            /*pop_inputs=*/true,
            gdn_decode::NoHook{},
            last ? gdn_decode::update_run_row(Vs) : gdn_decode::kUpdateGroup);
    }
    // Drain what stays pushed: ones32 (read every token) and the last token's S_next.
    ones32.pop_front(1);
    Dfb& s_last = (T & 1u) ? s2 : s3;
    s_last.wait_front(Kt * Vs);
    s_last.pop_front(Kt * Vs);
}
