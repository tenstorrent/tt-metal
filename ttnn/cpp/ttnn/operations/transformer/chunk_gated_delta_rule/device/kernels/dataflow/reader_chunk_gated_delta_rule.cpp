// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader: constants (eye, tril) once, initial state S once (from s0, a required input),
// then per-chunk q,k,v,g,beta; g and beta are token-major [B, T, HV] (chunk_gdn_gate_read.hpp). Device 2.0 API.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "chunk_gdn_gate_read.hpp"

void kernel_main() {
    constexpr uint32_t Ct = get_arg(args::Ct);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);

    const uint32_t h = get_arg(args::h);
    const uint32_t NC = get_arg(args::NC);
    // The gates' source: value heads per batch row and tokens T (rows past it are zero).
    const uint32_t HV = get_arg(args::HV);
    const uint32_t T = get_arg(args::T);

    DataflowBuffer q(dfb::q), k(dfb::k), v(dfb::v), g(dfb::g), beta(dfb::beta);
    DataflowBuffer eye(dfb::eye), tril(dfb::tril), ones(dfb::ones), S(dfb::S);

    // Mixed precision: q/k/v are bf16 (half tile size); constants/state and the gate DFBs are fp32 (the gates'
    // sources are fp32 or bf16, and each accessor pages at its tensor's own tile size).
    const uint32_t tb_io = q.get_tile_size();  // bf16 q/k/v
    const uint32_t tb_f = g.get_tile_size();   // fp32 g/beta/eye/tril/ones/state
    const auto q_acc = TensorAccessor(tensor::q);
    const auto k_acc = TensorAccessor(tensor::k);
    const auto v_acc = TensorAccessor(tensor::v);
    const auto g_acc = TensorAccessor(tensor::g);
    const auto b_acc = TensorAccessor(tensor::beta);
    const gdn_gate::Source g_src = gdn_gate::source(T, HV, g_acc.get_aligned_page_size());
    const gdn_gate::Source b_src = gdn_gate::source(T, HV, b_acc.get_aligned_page_size());
    const auto eye_acc = TensorAccessor(tensor::eye_c);
    const auto tril_acc = TensorAccessor(tensor::tril_c);
    const auto ones_acc = TensorAccessor(tensor::ones_c);
    const auto s0_acc = TensorAccessor(tensor::initial_state);

    constexpr uint32_t cc = Ct * Ct;
    constexpr uint32_t ck = Ct * Kt;
    constexpr uint32_t cv = Ct * Vt;
    constexpr uint32_t kv = Kt * Vt;

    Noc noc;

    auto read_into = [&](const auto& acc, auto& dst, uint32_t base, uint32_t n, uint32_t tb) {
        dst.reserve_back(n);
        for (uint32_t t = 0; t < n; t++) {
            noc.async_read(acc, dst, tb, {.page_id = base + t}, {.offset_bytes = t * tb});
        }
        noc.async_read_barrier();
        dst.push_back(n);
    };

    // constants (once)
    read_into(eye_acc, eye, 0, cc, tb_f);
    read_into(tril_acc, tril, 0, cc, tb_f);
    read_into(ones_acc, ones, 0, cc, tb_f);

    // initial state S (once) — host always provides it (zeros if none).
    read_into(s0_acc, S, h * kv, kv, tb_f);

    for (uint32_t c = 0; c < NC; c++) {
        const uint32_t hc = h * NC + c;
        read_into(q_acc, q, hc * ck, ck, tb_io);
        read_into(k_acc, k, hc * ck, ck, tb_io);
        read_into(v_acc, v, hc * cv, cv, tb_io);
        // The gates: the token-major tiles holding head h's column, settled into column 0 once landed.
        gdn_gate::issue(noc, g_acc, g, h, c, Ct, g_src, tb_f);
        gdn_gate::issue(noc, b_acc, beta, h, c, Ct, b_src, tb_f);
        noc.async_read_barrier();
        gdn_gate::settle(g, h, c, Ct, g_src, tb_f);
        gdn_gate::settle(beta, h, c, Ct, b_src, tb_f);
        g.push_back(Ct);
        beta.push_back(Ct);
    }
}
