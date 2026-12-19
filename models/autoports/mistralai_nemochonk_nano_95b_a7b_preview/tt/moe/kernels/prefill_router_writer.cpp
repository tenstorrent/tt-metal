// SPDX-License-Identifier: Apache-2.0
// Prefill router writer (BRISC): per token, top-10 over the 512 keys (ties -> lower id, NaN -> +inf, integer compares
// of order-preserving bits), weights p/sum*3.16 (softfloat), from the fp32 32x32 tiles of p and key in L1.
// Writes the decode route record (uint32 ids[16], fp32 wts[16]; 128 B) of token t to route page t, and buckets this
// core's contiguous token range by expert for the expert op (no host plan, no global sort):
//   bucket counts page rc (G groups x 16 uint32; group g = experts [b_g, b_g+1), b_g = g*512/G): count of slots of
//   this range routed to each expert;  bucket list page rc*512+e: (t*16+s, weight bits) pairs, in token order.
// CT: cb_p, cb_key, cb_out, CAPR (max tokens of a range), G, TensorAccessorArgs(route, counts, lists), sem_go,
//     sem_done (the reader takes the second half of each tile row's rows: go = tile row index + 1 when p/key are in,
//     done = same when its records are in rec).
// RT: route_addr, counts_addr, lists_addr, tr0, n_tr, rc, r0, r1 (tokens of this range), dbg_addr, n_valid (tokens
//     >= n_valid are bucket padding: route records written, but no bucket entries, so no expert work).
// PF_VALID (opt-in, NEMO_MOE_VALID_MASK=1): also CT TensorAccessorArgs(valid) after sem_done, RT valid_addr (arg 10),
//     CT cb_v (one 128 B page): valid is uint32 [T/32, 32] row-major (page = tile row); rows with valid 0 (inner
//     padding of batched prefill rows) get no bucket entries either, like rows >= n_valid.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "prefill_router_rows.hpp"

void kernel_main() {
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t cb_key = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t CAPR = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr auto ra = TensorAccessorArgs<5>();
    constexpr auto ca = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    constexpr auto la = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    constexpr uint32_t sem_go = get_compile_time_arg_val(la.next_compile_time_args_offset());
    constexpr uint32_t sem_done = get_compile_time_arg_val(la.next_compile_time_args_offset() + 1);
    constexpr uint32_t NT = 16, K = nemo_moe::TOPK, E = 512;
#ifdef PF_VALID
    constexpr auto va = TensorAccessorArgs<la.next_compile_time_args_offset() + 2>();
    constexpr uint32_t cb_v = get_compile_time_arg_val(va.next_compile_time_args_offset());
    const auto vmask = TensorAccessor(va, get_arg_val<uint32_t>(10));
    const uint32_t v_l1 = get_write_ptr(cb_v);
    auto* vrow = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(v_l1);
#endif
    auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go));
    auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done));
    const auto route = TensorAccessor(ra, get_arg_val<uint32_t>(0));
    const auto bcnt = TensorAccessor(ca, get_arg_val<uint32_t>(1));
    const auto blist = TensorAccessor(la, get_arg_val<uint32_t>(2));
    const uint32_t tr0 = get_arg_val<uint32_t>(3);
    const uint32_t n_tr = get_arg_val<uint32_t>(4);
    const uint32_t rc = get_arg_val<uint32_t>(5);
    const uint32_t r0 = get_arg_val<uint32_t>(6);  // this range's tokens [r0, r1) (may cover part of a tile row)
    const uint32_t r1 = get_arg_val<uint32_t>(7);
    const uint32_t dbg_addr = get_arg_val<uint32_t>(8);  // 0: off; else 8 tick words of range rc (tests only)
    const uint32_t n_valid = get_arg_val<uint32_t>(9);
    auto wall = []() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    // ticks: 0 wait p/key, 1 own top-k rows, 2 wait reader rows, 3 bucket append + record writes, 4 count page +
    // list writes, 5 total
    uint32_t tk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t tstart = wall();
    uint32_t ta = tstart;
    if (n_tr == 0) {
        return;
    }
    // L1 (cb_out, one page): route records 32 x 128 B | counts[512] | count page (G*16 + 16 bitmap) | lists[512][CAPR][2]
    cb_reserve_back(cb_out, 1);
    const uint32_t out_l1 = get_write_ptr(cb_out);
    auto* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
    auto* counts = rec + 32 * 32;
    auto* cpage = counts + E;
    auto* lists = cpage + G * 16 + 16;
    for (uint32_t e = 0; e < E; ++e) {
        counts[e] = 0;
    }
    for (uint32_t i = 0; i < n_tr; ++i) {
        const uint32_t tr = tr0 + i;
        cb_wait_front(cb_p, NT);
        cb_wait_front(cb_key, NT);
        tk[0] += wall() - ta;
        ta = wall();
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_p));
        auto* key = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_key));
        noc_async_write_barrier();  // previous tile row's route records left L1
        asm volatile("" ::: "memory");
        const uint32_t* pp = const_cast<const uint32_t*>(p);
        const uint32_t* kk = const_cast<const uint32_t*>(key);
        // this range's rows of the tile row: [a, mid) here, [mid, b) on the reader (NCRISC)
        const uint32_t a = r0 > tr * 32 ? r0 - tr * 32 : 0;
        const uint32_t b = r1 < tr * 32 + 32 ? r1 - tr * 32 : 32;
        const uint32_t mid = nemo_moe::pf_row_mid(a, b);
#ifdef PF_VALID
        noc_async_read(vmask.get_noc_addr(tr), v_l1, 128);  // waits below, before the bucket append
#endif
        noc_semaphore_set(go, i + 1);
        for (uint32_t r = a; r < mid; ++r) {
            nemo_moe::pf_row_topk(kk, pp, r, rec + r * 32);
        }
        tk[1] += wall() - ta;
        ta = wall();
        noc_semaphore_wait(done, i + 1);  // the reader's rows are in rec (invalidates the L1 cache while polling)
        tk[2] += wall() - ta;
        ta = wall();
        const uint32_t bv = tr * 32 + b <= n_valid ? b : (n_valid > tr * 32 ? n_valid - tr * 32 : 0);
#ifdef PF_VALID
        noc_async_read_barrier();
        invalidate_l1_cache();
#endif
        for (uint32_t r = a; r < bv; ++r) {
#ifdef PF_VALID
            if (vrow[r] == 0) {
                continue;
            }
#endif
            const uint32_t t = tr * 32 + r;
            volatile tt_l1_ptr uint32_t* rr = rec + r * 32;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t e = rr[k];
                const uint32_t n = counts[e];
                lists[(e * CAPR + n) * 2] = (t << 4) | k;
                lists[(e * CAPR + n) * 2 + 1] = rr[16 + k];
                counts[e] = n + 1;
            }
        }
        cb_pop_front(cb_p, NT);
        cb_pop_front(cb_key, NT);
        for (uint32_t r = 0; r < 32; ++r) {
            if (tr * 32 + r >= r0 && tr * 32 + r < r1) {
                noc_async_write(out_l1 + r * 128, route.get_noc_addr(tr * 32 + r), 128);
            }
        }
        tk[3] += wall() - ta;
        ta = wall();
    }
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t b0 = g * E / G, b1 = (g + 1) * E / G;
        for (uint32_t k = 0; k < 16; ++k) {
            cpage[g * 16 + k] = (b0 + k < b1) ? counts[b0 + k] : 0;
        }
    }
    // touched bitmap after the group counts: bit e of the 512
    for (uint32_t w = 0; w < 16; ++w) {
        uint32_t b = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            b |= (counts[w * 32 + i] ? 1u : 0u) << i;
        }
        cpage[G * 16 + w] = b;
    }
    noc_async_write(reinterpret_cast<uint32_t>(cpage), bcnt.get_noc_addr(rc), G * 64 + 64);
    for (uint32_t e = 0; e < E; ++e) {
        if (counts[e]) {
            noc_async_write(reinterpret_cast<uint32_t>(lists + e * CAPR * 2), blist.get_noc_addr(rc * E + e),
                            counts[e] * 8);
        }
    }
    noc_async_write_barrier();
    tk[4] = wall() - ta;
    tk[5] = wall() - tstart;
    if (dbg_addr) {
        for (uint32_t i = 0; i < 8; ++i) {
            counts[i] = tk[i];
        }
        noc_async_write(reinterpret_cast<uint32_t>(counts), get_noc_addr_from_bank_id<true>(rc % 8, dbg_addr + (rc / 8) * 32), 32);
        noc_async_write_barrier();
    }
}
