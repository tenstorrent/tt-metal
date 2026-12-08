// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute kernel: the sequential-over-token recurrence for the core's units, one after the other. A unit is a
// V-slice of one head (Vs of the head's V tile columns; the whole head at NV = 1). Carries the unit's slice of the
// recurrent state S [K, V / NV] on-core across T tokens. A slice's bits are the same columns' bits of the whole head:
// every V tile column is read, combined with v and updated on its own, and the per-token constants depend only on q, k,
// g and beta. Derived from flash-linear-attention `naive_recurrent_gated_delta_rule`; the vLLM
// `fused_sigmoid_gating_delta_rule_update` is this same recurrence over the K+1 speculative tokens.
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
// The passes are decode_token<Kt, Vs, true> (fused read + vector pass) in fused_recurrent_gdn_math.hpp; this file is
// the token loop and the state
// ring: S_cur is the reader's S at t = 0 and then alternates between s2 and s3 (each a StateCb: a utd id with the flow
// control and a never-pushed matmul view), and the state goes to state_out for every token (per_token) or the last one.
// CB ids, tile dims and the state ring: ../fused_recurrent_gdn_cb.hpp.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

#include "../fused_recurrent_gdn_cb.hpp"
#include "../fused_recurrent_gdn_units.hpp"
#include "fused_recurrent_gdn_math.hpp"

namespace cb = gdn_decode_cb;

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Vs = get_compile_time_arg_val(1);  // the unit's V tile columns
    constexpr uint32_t per_token = get_compile_time_arg_val(2);
    constexpr bool norm = get_compile_time_arg_val(3) != 0;       // the in-kernel L2 norm of q and k
    const uint32_t T = get_common_arg_val<uint32_t>(0);           // every runtime argument is common to the cores
    const uint32_t scale_bits = get_common_arg_val<uint32_t>(1);  // the query scale, fp32 bits
    // The core's unit count, from the unit map: N (2), C (3) and the grid stride (4).
    const uint32_t core = get_absolute_logical_x() * get_common_arg_val<uint32_t>(4) + get_absolute_logical_y();
    const uint32_t units =
        gdn_decode_units::core_units(get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3), core).count;

    // Every CB is fp32 (see the program factory). Matmul operand order: in0 (qk16) -> SrcB, in1 (S) -> SrcA; the
    // passes re-initialise the unpacker / packer per CB tile shape as they go.
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb::qk16, cb::S, cb::out16);

    // r16 and ccol32 are named by TokenCbs but never touched by the fused read+vector form; their ids are not
    // allocated (see the CB header).
    constexpr gdn_decode::TokenCbs tcb{
        .qk16 = cb::qk16,
        .kT16 = cb::kT16,
        .qcol32 = cb::qcol32,
        .v16 = cb::v16,
        .gcol32 = cb::gcol32,
        .bcol16 = cb::bcol16,
        .ones32 = cb::ones32,
        .ecol32 = cb::ecol32,
        .r16 = cb::freed_r16,
        .craw16 = cb::craw16,
        .ccol32 = cb::freed_ccol32,
        .u16 = cb::u16,
        .out16 = cb::out16,
        .state_out = cb::state_out,
        .ebc16 = cb::ebc16,
        .qk16_utd = cb::qk16_utd,
        .ncol16 = cb::ncol16,
    };
    for (uint32_t u = 0; u < units; u++) {
        for (uint32_t t = 0; t < T; t++) {
            const bool last = (t == T - 1);
            // decode_token pops the token's inputs and S_cur (pop_inputs = true); S_next is intentionally left in its
            // CB: the next iteration reads it as S_cur. The ring (S, then s2 / s3 alternating) is the CB header's.
            // The update pass runs four state tiles per acquire, and one K row per acquire on the last token, so the
            // writer starts on the final state a row earlier. S can hold two states, so its matmul view is synced.
            gdn_decode::decode_token<Kt, Vs, /*FuseReadVector=*/true, norm>(
                tcb,
                cb::state_cur(t),
                cb::state_next(t),
                per_token || last,
                scale_bits,
                /*pop_inputs=*/true,
                gdn_decode::NoHook{},
                last ? gdn_decode::update_run_row(Vs) : gdn_decode::kUpdateGroup,
                /*sync_s_cur_view=*/t == 0);
        }
        // The unit's last state stays in its ring CB for a next token. The next unit starts from S again. The pop is
        // not preceded by a wait, so the unpack thread may count these tiles off before the pack thread has pushed
        // them. Nothing reads the count in between: the next wait on this CB comes after the next token's constants
        // pass, which waits for tiles the pack thread pushes after these.
        CircularBuffer(cb::state_next(T - 1).utd).pop_front(Kt * Vs);
    }
}
