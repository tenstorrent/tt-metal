// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Phase A (prep) writer: per chunk, drain the 7 state-independent intermediates to DRAM.
//   v_beta [C,V], nkd [C,K], q_decay [C,K], intra [C,C], k_dec_t [K,C], dl*I [1 tile], t_inv [C,C].
// All fp32. Each DRAM tensor is [BH, NC, R, Col] TILE, so head h chunk c starts at
// tile (h*NC + c) * (tiles-per-chunk).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t Ct = get_arg(args::Ct);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);

    // Chunk-parallel: drain this core's contiguous work-item slice [wi_start, wi_start+wi_count).
    // Work-item index == flat DRAM tile-group index (h*NC + c), so no h/c needed here.
    const uint32_t wi_start = get_arg(args::wi_start);
    const uint32_t wi_count = get_arg(args::wi_count);

    DataflowBuffer vbeta(dfb::vbeta), Tinv(dfb::Tinv), nkd(dfb::nkd), intra(dfb::intra);
    DataflowBuffer qdecay(dfb::qdecay), kdec_t(dfb::kdec_t), dl(dfb::dl);

    const uint32_t tb = vbeta.get_tile_size();  // all outputs are fp32 -> same tile size
    const auto vb_acc = TensorAccessor(tensor::v_beta);
    const auto nkd_acc = TensorAccessor(tensor::nkd);
    const auto qd_acc = TensorAccessor(tensor::q_decay);
    const auto it_acc = TensorAccessor(tensor::intra);
    const auto kc_acc = TensorAccessor(tensor::k_dec_t);
    const auto dl_acc = TensorAccessor(tensor::dl);
    const auto ti_acc = TensorAccessor(tensor::t_inv);

    constexpr uint32_t cc = Ct * Ct;
    constexpr uint32_t ck = Ct * Kt;
    constexpr uint32_t cv = Ct * Vt;
    constexpr uint32_t kc = Kt * Ct;

    Noc noc;

    auto drain = [&](auto& src, const auto& acc, uint32_t n, uint32_t chunk_base) {
        src.wait_front(n);
        for (uint32_t t = 0; t < n; t++) {
            noc.async_write(src, acc, tb, {.offset_bytes = t * tb}, {.page_id = chunk_base + t});
        }
        noc.async_write_barrier();
        src.pop_front(n);
    };

    // Drain roughly in the compute's push order (v_beta, t_inv, nkd, intra, q_decay, k_dec_t, dl).
    for (uint32_t i = 0; i < wi_count; i++) {
        const uint32_t hc = wi_start + i;  // flat (head, chunk) index
        drain(vbeta, vb_acc, cv, hc * cv);
        drain(Tinv, ti_acc, cc, hc * cc);
        drain(nkd, nkd_acc, ck, hc * ck);
        drain(intra, it_acc, cc, hc * cc);
        drain(qdecay, qd_acc, ck, hc * ck);
        drain(kdec_t, kc_acc, kc, hc * kc);
        drain(dl, dl_acc, 1, hc * 1);
    }
}
