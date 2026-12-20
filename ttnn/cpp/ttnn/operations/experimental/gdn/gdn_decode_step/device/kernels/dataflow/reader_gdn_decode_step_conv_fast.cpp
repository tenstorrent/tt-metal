// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Reader for the batched fused-conv variant: one core = value head `head`, users [u0, u0 + nu). Per core once: taps,
// norm weight, z tiles (rows = users), dt_bias / -exp(A) scalars, constants. Per user: 3 packed history slots, the new
// token packed from row b of the projection tile, a/b scalars from row b, per-user selector + mask tiles, the state.
#include "ttnn/cpp/ttnn/operations/experimental/gdn/gdn_decode_step/device/kernels/dataflow/gdn_step_dataflow_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#define GDN_GATE_NOINLINE 1  // code size; see gdn_step_gate_math.hpp
#include "ttnn/cpp/ttnn/operations/experimental/gdn/gdn_decode_step/device/kernels/dataflow/gdn_step_gate_math.hpp"

using namespace gdn_step_df;

template <
    uint32_t Kt,
    uint32_t Vt,
    uint32_t R,
    uint32_t Nk,
    uint32_t Nv,
    uint32_t z_tile0,
    uint32_t ab_page,
    uint32_t dtb_fp32,
    uint32_t nea_fp32,
    uint32_t per_head_norm,
    uint32_t l2_eps_bits,
    uint32_t norm_eps_bits>
TT_KERNEL void reader(uint32_t head, uint32_t u0, uint32_t nu) {
    const auto qkv_acc = TensorAccessor(tensor::qkv);
    const auto dtb_acc = TensorAccessor(tensor::dtb);
    const auto nea_acc = TensorAccessor(tensor::nea);
    const auto state_acc = TensorAccessor(tensor::state);
    const auto w_acc = TensorAccessor(tensor::weight);
    const auto hist_acc = TensorAccessor(tensor::hist);
    const auto taps_acc = TensorAccessor(tensor::taps);
#ifdef GDN_STATE_PAGE_IDX
    const auto pidx_acc = TensorAccessor(tensor::pidx);
    DataflowBuffer pidx(dfb::pidx_r);
#endif
#ifdef GDN_STATE_POOL2  // = page count of `state`: index pages from there on address state_pool2
    const auto state2_acc = same_layout_accessor(state_acc, tensor::state2);
    constexpr bool state2 = true;
    constexpr uint32_t state_pages_a = GDN_STATE_POOL2;
#else
    const auto& state2_acc = state_acc;
    constexpr bool state2 = false;
    constexpr uint32_t state_pages_a = 0;
#endif
#ifdef GDN_HIST_POOL2  // = page count of `conv_hist`: index pages from there on address conv_hist_pool2
    const auto hist2_acc = same_layout_accessor(hist_acc, tensor::hist2);
    constexpr bool hist2 = true;
    constexpr uint32_t hist_pages_a = GDN_HIST_POOL2;
#else
    const auto& hist2_acc = hist_acc;
    constexpr bool hist2 = false;
    constexpr uint32_t hist_pages_a = 0;
#endif
    DataflowBuffer hist(dfb::hist);
    DataflowBuffer taps(dfb::taps);
    DataflowBuffer cur(dfb::cur);
    DataflowBuffer sel(dfb::sel);
    DataflowBuffer z_in(dfb::z_in);
    DataflowBuffer a_s(dfb::a_s);
    DataflowBuffer b_s(dfb::b_s);
    DataflowBuffer dtb_s(dfb::dtb_s);
    DataflowBuffer nea_s(dfb::nea_s);
    DataflowBuffer state_in(dfb::state_in);
    DataflowBuffer w_in(dfb::w_in);
    DataflowBuffer eps_l2(dfb::eps_l2);
    DataflowBuffer eps_norm(dfb::eps_norm);
    DataflowBuffer mask(dfb::mask);
    Noc noc;
    constexpr uint32_t KV = Kt * Vt;
    constexpr uint32_t Ct = (1 + R) * Kt + R * Vt;
    constexpr uint32_t rf = Nv / Nk;
    const uint32_t h = head;
    const uint32_t hk = h / rf;

#ifdef GDN_STATE_PAGE_IDX
    // issued before the constant-tile fills so its latency (every core reads the same two pages) is hidden; the
    // z read barrier completes it
    read_state_page_idx(pidx_acc, pidx, noc, h, Nv);
#endif
    dataflow_kernel_lib::
        calculate_and_prepare_reduce_scaler<dfb::scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>();
    generate_bcast_col_scalar(eps_l2, l2_eps_bits);
    generate_bcast_col_scalar(eps_norm, norm_eps_bits);
    // FAST: order = when the compute needs it: z first (its SiLU runs while the conv inputs are still in flight), then
    // the conv inputs (taps, selectors, history, new token), then dt_bias / -exp(A) / a / b (gates run after the L2
    // norms), then the state, then the norm weight. Scalar tiles are filled with plain (non-volatile, unrolled) stores.
    read_tiles(qkv_acc, z_in, noc, z_tile0 + h * Vt, Vt);  // all users' rows of this head's z
    read_tiles(taps_acc, taps, noc, h * 4, 4);
    uint32_t dtb_bits = 0, nea_bits = 0;
    for (uint32_t ui = 0; ui < nu; ++ui) {
        const uint32_t b = u0 + ui;
#ifdef GDN_STATE_PAGE_IDX
        const uint32_t state_page = state_page_idx_at(pidx, 0, b);
        const uint32_t hist_page = state_page_idx_at(pidx, 1, b);
        ASSERT(page_run_in_one_pool(state_page, KV, state_pages_a, GDN_STATE_PAGES));
        ASSERT(page_run_in_one_pool(hist_page, 4, hist_pages_a, GDN_HIST_PAGES));
#else
        const uint32_t state_page = (b * Nv + h) * KV;
        const uint32_t hist_page = (b * Nv + h) * 4;
#endif
        build_user_selectors(sel, mask, noc, b, Ct, R > 1);
        read_tiles_2<hist2>(hist_acc, hist2_acc, hist_pages_a, hist, noc, hist_page + 1, 3);  // slots 1..3
        cur.reserve_back(1);
        zero_reserved(cur, noc, 1);
        pack_head_tile_user<Kt, Vt, Nk, R, Nv>(qkv_acc, cur, noc, hk, h, b, 0);
        noc.async_read_barrier();
        cur.push_back(1);
        if (ui == 0) {
            dtb_bits = read_head_scalar_bits < dtb_fp32 != 0 > (dtb_acc, dtb_s, noc, h);
            nea_bits = read_head_scalar_bits < nea_fp32 != 0 > (nea_acc, nea_s, noc, h);
        }
        // a[b,h], beta[r,b,h]: row b of the gate tile, columns h and Nv + r*Nv + h.
        a_s.reserve_back(R);
        noc.async_read(qkv_acc, a_s, 2048, {.page_id = ab_page, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        uint32_t a_bits, b_bits[R], beta_bits[R], dec_bits = 0;
        {
            auto lock = a_s.scoped_write_lock(1);
            auto p16 = lock.template get_ptr<volatile uint16_t>();
            a_bits = static_cast<uint32_t>(p16[tile_elem_index(b, h)]) << 16;
            for (uint32_t r = 0; r < R; ++r) {
                b_bits[r] = static_cast<uint32_t>(p16[tile_elem_index(b, Nv + r * Nv + h)]) << 16;
            }
        }
        // a_s <- one sigmoid(beta) tile per Householder update; b_s <- the shared decay.
        gate_beta_decay_bits(a_bits, b_bits[0], dtb_bits, nea_bits, beta_bits[0], dec_bits);
        for (uint32_t r = 1; r < R; ++r) {
            beta_bits[r] = gate_beta_bits(b_bits[r]);
        }
        fill_scalar_tiles_fast(a_s, beta_bits, R);
        a_s.push_back(R);
        b_s.reserve_back(1);
        fill_scalar_tile_fast(b_s, dec_bits);
        b_s.push_back(1);
        read_tiles_2<state2>(state_acc, state2_acc, state_pages_a, state_in, noc, state_page, KV);
        if (ui == 0) {
            read_tiles(w_acc, w_in, noc, per_head_norm ? h * Vt : 0, Vt);
        }
    }
}
