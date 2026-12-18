// SPDX-License-Identifier: Apache-2.0
// Prefill router writer (BRISC): per token, top-10 over the 512 keys (ties -> lower id, NaN -> +inf, integer compares
// of order-preserving bits), weights p/sum*3.16 (softfloat), from the fp32 32x32 tiles of p and key in L1.
// Writes the decode route record (uint32 ids[16], fp32 wts[16]; 128 B) of token t to route page t, and buckets this
// core's contiguous token range by expert for the expert op (no host plan, no global sort):
//   bucket counts page rc (G groups x 16 uint32; group g = experts [b_g, b_g+1), b_g = g*512/G): count of slots of
//   this range routed to each expert;  bucket list page rc*512+e: (t*16+s, weight bits) pairs, in token order.
// CT: cb_p, cb_key, cb_out, CAPR (max tokens of a range), G, TensorAccessorArgs(route, counts, lists).
// RT: route_addr, counts_addr, lists_addr, tr0, n_tr, rc.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "router_stage.hpp"

void kernel_main() {
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t cb_key = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t CAPR = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr auto ra = TensorAccessorArgs<5>();
    constexpr auto ca = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    constexpr auto la = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr uint32_t NT = 16, K = nemo_moe::TOPK, E = 512;
    const auto route = TensorAccessor(ra, get_arg_val<uint32_t>(0));
    const auto bcnt = TensorAccessor(ca, get_arg_val<uint32_t>(1));
    const auto blist = TensorAccessor(la, get_arg_val<uint32_t>(2));
    const uint32_t tr0 = get_arg_val<uint32_t>(3);
    const uint32_t n_tr = get_arg_val<uint32_t>(4);
    const uint32_t rc = get_arg_val<uint32_t>(5);
    if (n_tr == 0) {
        return;
    }
    // L1 (cb_out, one page): route records 32 x 128 B | counts[512] | G*16 count page | lists[512][CAPR][2]
    cb_reserve_back(cb_out, 1);
    const uint32_t out_l1 = get_write_ptr(cb_out);
    auto* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
    auto* counts = rec + 32 * 32;
    auto* cpage = counts + E;
    auto* lists = cpage + G * 16;
    for (uint32_t e = 0; e < E; ++e) {
        counts[e] = 0;
    }
    for (uint32_t i = 0; i < n_tr; ++i) {
        const uint32_t tr = tr0 + i;
        cb_wait_front(cb_p, NT);
        cb_wait_front(cb_key, NT);
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_p));
        auto* key = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_key));
        noc_async_write_barrier();  // previous tile row's route records left L1
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t ord[K], id[K], pb[K];
            uint32_t cnt = 0;
            const uint32_t roff = (r >> 4) * 512 + (r & 15) * 16;  // face row offset (faces 0/1 or 2/3)
            for (uint32_t j = 0; j < NT; ++j) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t base = j * 1024 + roff + f * 256;
                    const uint32_t e0 = j * 32 + f * 16;
                    for (uint32_t c = 0; c < 16; ++c) {
                        const uint32_t o = nemo_moe::f32_order(key[base + c]);
                        if (cnt == K && o <= ord[K - 1]) {
                            continue;  // ids increase, so an equal key loses
                        }
                        cnt = nemo_moe::topk_insert(ord, id, pb, cnt, K, o, e0 + c, p[base + c]);
                    }
                }
            }
            nemo_moe::F32U s;
            s.f = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                nemo_moe::F32U v;
                v.u = pb[k];
                s.f += v.f;
            }
            const uint32_t t = tr * 32 + r;
            volatile tt_l1_ptr uint32_t* rr = rec + r * 32;
            for (uint32_t k = 0; k < 16; ++k) {
                nemo_moe::F32U w;
                w.f = 0.0f;
                if (k < K) {
                    nemo_moe::F32U v;
                    v.u = pb[k];
                    w.f = v.f / s.f * nemo_moe::ROUTED_SCALE;
                    const uint32_t e = id[k];
                    const uint32_t n = counts[e];
                    lists[(e * CAPR + n) * 2] = (t << 4) | k;
                    lists[(e * CAPR + n) * 2 + 1] = w.u;
                    counts[e] = n + 1;
                }
                rr[k] = k < K ? id[k] : 0;
                rr[16 + k] = w.u;
            }
        }
        cb_pop_front(cb_p, NT);
        cb_pop_front(cb_key, NT);
        for (uint32_t r = 0; r < 32; ++r) {
            noc_async_write(out_l1 + r * 128, route.get_noc_addr(tr * 32 + r), 128);
        }
    }
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t b0 = g * E / G, b1 = (g + 1) * E / G;
        for (uint32_t k = 0; k < 16; ++k) {
            cpage[g * 16 + k] = (b0 + k < b1) ? counts[b0 + k] : 0;
        }
    }
    noc_async_write(reinterpret_cast<uint32_t>(cpage), bcnt.get_noc_addr(rc), G * 64);
    for (uint32_t e = 0; e < E; ++e) {
        if (counts[e]) {
            noc_async_write(reinterpret_cast<uint32_t>(lists + e * CAPR * 2), blist.get_noc_addr(rc * E + e),
                            counts[e] * 8);
        }
    }
    noc_async_write_barrier();
}
