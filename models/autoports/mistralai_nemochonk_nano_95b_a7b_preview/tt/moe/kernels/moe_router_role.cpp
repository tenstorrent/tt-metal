// SPDX-License-Identifier: Apache-2.0
// MoE decode, ROUTER role (tt/moe/role.py): NSUB cores per token t (row r = t % R of row tile rt = t / R); sub-router
// s of token t takes the chip's logit tiles [s*LTS, (s+1)*LTS) (LTS = LT / NSUB) and sends its own candidate record
// (slot [rank][t][s] of the cand landing); sub-router 0 merges the TP*NSUB records of its token. NSUB > 1 shortens
// the sigmoid and the top-k scan at small B (they are on the MoE head's critical path).
//
//   NCRISC  router bias (this chip's EPC experts, DRAM consts page) -> cb_bias [R,32] fp32 tiles (rows equal);
//           waits the J_gate logits (program semaphore, count from the block builder) -> pushes cb_logit
//   TRISC   p = sigmoid(logit), key = p + bias (fp32) for the LT tiles of row tile rt -> cb_p, cb_key
//   BRISC   top-10 of the chip's EPC keys of row r (ties -> lower id) -> candidate record (router_stage.hpp) to the
//           red core's cand landing slot [rank][t] (+ red semaphore); waits the red relay of all chips' records
//           (router semaphore, 1); k-way merge of the TP records -> route record {ids[10], n at word 15,
//           wts[16..25] = p / sum * 3.16} -> multicast to the expert cores' routes landing slot t (Dests).
//           Inactive token (pos < 0): empty record, n = 0 (adds no expert, weight 0).
#include "../../fused/kernels/fused_common.hpp"
#include "router_stage.hpp"
#include "merge_tree.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef TRISC_MATH
#include "moe_sfpu.h"
#endif
#endif

namespace {
constexpr uint32_t R = get_named_compile_time_arg_val("moe_R");
constexpr uint32_t RT = get_named_compile_time_arg_val("moe_RT");
constexpr uint32_t B = get_named_compile_time_arg_val("moe_B");
constexpr uint32_t TP = get_named_compile_time_arg_val("moe_TP");
constexpr uint32_t LT = get_named_compile_time_arg_val("moe_LT");  // logit tiles per row tile (EPC / 32)
constexpr uint32_t NSUB = get_named_compile_time_arg_val("moe_NSUB");  // sub-routers per token
constexpr uint32_t LTS = LT / NSUB;                                    // logit tiles per sub-router
// gate partial planes (J_gate K-split over GP cores): plane p of the logits landing at p * RT * LT tiles; summed here
constexpr uint32_t GP = get_named_compile_time_arg_val("moe_GP");
constexpr uint32_t PASS = 4 / GP;  // logit tiles per DEST pass (partials of tile q in q + PASS * p)
constexpr uint32_t cb_logit = get_named_compile_time_arg_val("moe_cb_logit");
constexpr uint32_t cb_bias = get_named_compile_time_arg_val("moe_cb_bias");
constexpr uint32_t cb_p = get_named_compile_time_arg_val("moe_cb_p");
constexpr uint32_t cb_key = get_named_compile_time_arg_val("moe_cb_key");
constexpr uint32_t cb_scr = get_named_compile_time_arg_val("moe_cb_scr");
constexpr uint32_t REC_BYTES = nemo_moe::CAND_WORDS * 4;  // 192
constexpr uint32_t ROUTE_BYTES = 128;
}  // namespace

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#endif

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_NCRISC)
    tr.mark(0x100);
    ncf::ArgCursor a{0, false};
    const uint32_t s_logit = a.next();
    const uint32_t n_logit = a.next();
    const uint32_t consts = a.next();  // DRAM, one page: bias[EPC] fp32 | gamma ...
    // bias: LT [R,32] fp32 tiles, pre-expanded on the host (consts page start)
    cb_reserve_back(cb_bias, LT);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, consts), get_write_ptr(cb_bias), LT * R * 128);
    noc_async_read_barrier();
    cb_push_back(cb_bias, LT);
    tr.mark(0x101);
    noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(s_logit)), n_logit);
    tr.mark(0x102);
    cb_reserve_back(cb_logit, GP * RT * LT);
    cb_push_back(cb_logit, GP * RT * LT);
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t rt = get_arg_val<uint32_t>(0);
    const uint32_t sub = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_logit, cb_bias, cb_p);
    cb_wait_front(cb_bias, LT);
    cb_wait_front(cb_logit, GP * RT * LT);
    tr.mark(0x301);
    cb_reserve_back(cb_p, LTS);
    cb_reserve_back(cb_key, LTS);
    // full-sync DEST: up to PASS logit tiles in 0..PASS-1 (their other gate partials in q + PASS * p, summed into q),
    // bias tiles in 4.. -> p in 0.., key = p + bias in 4..
    for (uint32_t j0 = 0; j0 < LTS; j0 += PASS) {
        const uint32_t nj = LTS - j0 < PASS ? LTS - j0 : PASS;
        tile_regs_acquire();
        copy_init(cb_logit);
        for (uint32_t gp = 0; gp < GP; ++gp) {
            for (uint32_t q = 0; q < nj; ++q) {
                copy_tile(cb_logit, gp * RT * LT + rt * LT + sub * LTS + j0 + q, q + PASS * gp);
            }
        }
        if constexpr (GP > 1) {
            MATH(moe_sfpu::init());
            for (uint32_t gp = 1; gp < GP; ++gp) {
                for (uint32_t q = 0; q < nj; ++q) {
                    MATH(moe_sfpu::add_to<moe_sfpu::it_for<R>>(q + PASS * gp, q));
                }
            }
        }
        copy_init(cb_bias);
        for (uint32_t q = 0; q < nj; ++q) {
            copy_tile(cb_bias, sub * LTS + j0 + q, 4 + q);
        }
        sigmoid_tile_init<false>();
        for (uint32_t q = 0; q < nj; ++q) {
            sigmoid_tile<VectorMode::R, false>(q);
        }
        MATH(moe_sfpu::init());
        for (uint32_t q = 0; q < nj; ++q) {
            MATH(moe_sfpu::add_to<moe_sfpu::it_for<R>>(q, 4 + q));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t q = 0; q < nj; ++q) {
            pack_tile<true>(q, cb_p, j0 + q);
            pack_tile<true>(4 + q, cb_key, j0 + q);
        }
        tile_regs_release();
    }
    cb_push_back(cb_p, LTS);
    cb_push_back(cb_key, LTS);
    tr.mark(0x302);
#elif defined(COMPILE_FOR_BRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t t = a.next();
    const uint32_t sub = a.next();
    const uint32_t pos_addr = a.next();  // DRAM int32 [B] (one page), 0 = all tokens active
    const uint32_t id_base = a.next();   // rank * EPC
    const uint32_t cand_base = a.next();  // cand landing (same address on the red core and here)
    const uint32_t rank = a.next();
    const uint32_t red_x = a.next();
    const uint32_t red_y = a.next();
    const uint32_t s_cand_red = a.next();  // on the red core: + 1 per router record
    const uint32_t s_cand = a.next();      // here: + 1 by the red relay
    const uint32_t routes = a.next();      // routes landing (expert cores)
    const uint32_t ndest = a.next();
    const uint32_t r = t % R;
    tr.mark(0x200);

    const uint32_t scr = get_write_ptr(cb_scr);
    volatile tt_l1_ptr uint32_t* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    volatile tt_l1_ptr uint32_t* route = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 256);
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr + 512);
    bool active = true;
    if (pos_addr != 0) {
        noc_async_read(get_noc_addr_from_bank_id<true>(0, pos_addr), scr + 512, 64);
        noc_async_read_barrier();
        active = pos[t] >= 0;
    }
    cb_wait_front(cb_key, LTS);
    cb_wait_front(cb_p, LTS);
    tr.mark(0x201);
    {
        nemo_moe::TopK tk;
        if (active) {
            const uint32_t* keys = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_key));
            const uint32_t* p = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_p));
            asm volatile("" ::: "memory");
            for (uint32_t j = 0; j < LTS; ++j) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t off = j * R * 32 + f * R * 16 + r * 16;
                    tk.scan(keys + off, p + off, 16, id_base + (sub * LTS + j) * 32 + f * 16);
                }
            }
        }
        for (uint32_t j = 0; j < 16; ++j) {
            const bool v = j < tk.cnt;
            cand[j] = v ? tk.ord[j] : 0;
            cand[16 + j] = v ? tk.id[j] : 0;
            cand[32 + j] = v ? tk.pb[j] : 0;
        }
    }
    tr.mark(0x202);
    noc_async_write(scr, get_noc_addr(red_x, red_y, cand_base + ((rank * B + t) * NSUB + sub) * REC_BYTES), REC_BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(red_x, red_y, ncf::resolve_sem(s_cand_red)), 1);
    noc_async_atomic_barrier();
    if (sub != 0) {  // sub-router 0 merges the token's records
        tr.mark(0x205);
        return;
    }
    // all chips' records (relayed by the red core)
    noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(s_cand)), 1);
    invalidate_l1_cache();
    tr.mark(0x203);
    {
        // k-way merge of the TP * NSUB records of token t (each sorted best first, zero-terminated); record h = (chip
        // q, sub s) at slot (q * B + t) * NSUB + s
        constexpr uint32_t NH = TP * NSUB;
        volatile tt_l1_ptr uint32_t* base =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cand_base + t * NSUB * REC_BYTES);
        constexpr uint32_t QSTRIDE = B * NSUB * nemo_moe::CAND_WORDS;
        auto rec = [&](uint32_t h) { return base + (h / NSUB) * QSTRIDE + (h % NSUB) * nemo_moe::CAND_WORDS; };
        nemo_moe::TopK tk;
#ifdef MOE_FINAL2
        // NEMO_MOE_FINAL2: tournament merge (merge_tree.hpp; same picks as the linear merge below)
        if constexpr (NH >= 2 && (NH & (NH - 1)) == 0) {
            tk.cnt = nemo_moe::merge_tree<NH, nemo_moe::TOPK>(rec, tk.ord, tk.id, tk.pb);
        } else
#endif
        {
        uint32_t head[NH], ho[NH], hi[NH];
        for (uint32_t q = 0; q < NH; ++q) {
            head[q] = 0;
            ho[q] = rec(q)[0];
            hi[q] = rec(q)[16];
        }
        for (uint32_t k = 0; k < nemo_moe::TOPK; ++k) {
            uint32_t best = NH, bo = 0, bi = 0;
            for (uint32_t q = 0; q < NH; ++q) {
                const uint32_t o = ho[q];
                if (o != 0 && (o > bo || (o == bo && hi[q] < bi))) {
                    best = q;
                    bo = o;
                    bi = hi[q];
                }
            }
            if (best == NH) {
                break;
            }
            volatile tt_l1_ptr uint32_t* c = rec(best);
            tk.ord[k] = bo;
            tk.id[k] = bi;
            tk.pb[k] = c[32 + head[best]];
            tk.cnt = k + 1;
            const uint32_t h = ++head[best];
            ho[best] = h < nemo_moe::TOPK ? c[h] : 0;
            hi[best] = h < nemo_moe::TOPK ? c[16 + h] : 0;
        }
        }
#ifdef MOE_ROUTE2
        // two-phase route record (B = 1, direct to the experts): ids + n first (the expert readers start on them),
        // then the weights (softfloat normalisation off the head's critical path; the expert BRISC waits for both)
        for (uint32_t j = 0; j < 16; ++j) {
            route[j] = j < tk.cnt ? tk.id[j] : 0;
        }
        route[15] = tk.cnt;
        tr.mark(0x204);
        {
            ncf::Dest d;
            ncf::ArgCursor a2 = a;
            d.load(a2);
            d.write(scr + 256, t * ROUTE_BYTES, 64);
            noc_async_write_barrier();
            if (d.kind == 0) {
                noc_semaphore_inc(get_noc_addr(d.x0, d.y0, d.sem), 1);
            } else {
                noc_semaphore_inc_multicast(ncf::mcast_addr(d.x0, d.y0, d.x1, d.y1, d.sem), 1, d.num() - (d.loopback() ? 1 : 0));
                if (d.loopback()) {
                    noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], d.sem), 1);
                }
            }
        }
        tr.mark(0x206);
        if (tk.cnt > 0) {
            nemo_moe::route_weights(tk, route);
        } else {
            for (uint32_t j = 0; j < 32; ++j) {
                route[j] = 0;
            }
        }
        route[15] = tk.cnt;
    }
    tr.mark(0x207);
    {
        ncf::Dest d;
        d.load(a);
        d.write(scr + 256 + 64, t * ROUTE_BYTES + 64, 64);
        d.signal();
        noc_async_atomic_barrier();
    }
#else
        if (tk.cnt > 0) {
            nemo_moe::route_weights(tk, route);
        } else {
            for (uint32_t j = 0; j < 32; ++j) {
                route[j] = 0;
            }
        }
        route[15] = tk.cnt;
    }
    tr.mark(0x204);
    // route record -> slot t of the routes landing at the Dest: the lead combine core (it multicasts all B records
    // once) or, at B = 1, the expert cores directly (one multicast over their bounding box)
    {
        ncf::Dest d;
        d.load(a);
        d.write(scr + 256, t * ROUTE_BYTES, ROUTE_BYTES);
        d.signal();
        noc_async_atomic_barrier();
    }
#endif
    (void)ndest;
    (void)routes;
    tr.mark(0x205);
#endif
}
