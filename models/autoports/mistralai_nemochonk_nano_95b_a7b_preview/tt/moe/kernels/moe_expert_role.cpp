// SPDX-License-Identifier: Apache-2.0
// MoE decode, EXPERT role (tt/moe/role.py): worker w (2 per DRAM bank) owns hidden tiles 4b+2j, 4b+2j+1 of every
// routed expert on this chip (layout.py: 2 consecutive units = 96 bfp8 tiles, one contiguous 104 KB read per expert).
//
// Both DM cores read the B route records (routes landing, after the routers' semaphore) and derive the same expert
// set U = union of the active tokens' top-10, ascending.
//   NCRISC  streams the U experts' units into cb_w (expert_stage.hpp expert_reader, 2 reads in flight)
//   BRISC   zeroes the fp32 partial y (cb_y, L1-accumulated), pushes ctl {|U|}; waits x (red relay) -> cb_x;
//           per expert: ctl {row-tile mask} + weight tile per row tile (cb_wt, 32x32 fp32: row r of the [R,32] data
//           = the expert's routing weight for token rt*R + r, 0 if not routed); at the end sends y's 3-tile column
//           slices to the combine cores' part landing (+ their semaphore).
//   TRISC   per expert, per row tile in the mask:  h = x W1^T (2 tiles), a = relu(16 tanh(h/16))^2 * w, rounded to
//           1+6 bits (one SFPU pass, moe_sfpu.h act_w_round) -> cb_a (bf16);  y += a W2^T (custom_mm, packer L1 accumulation, fp32)
#include "../../fused/kernels/fused_common.hpp"
#include "expert_stage.hpp"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef TRISC_MATH
#include "moe_sfpu.h"
#endif
#include "../../fused/kernels/custom_mm_hifi2.h"
#ifdef MOE_YBLOCK
#include "api/compute/experimental/pack_block.h"
#endif
#endif

#if defined(MOE_YBLOCK) && defined(TRISC_PACK)
// MOE_YBLOCK (NEMO_MOE_YBLOCK=1, opt-in): the HALF y tiles of a DEST half in ONE packer MOP (llk_pack_block's
// contiguous MOP: one Last=1 PACR per block instead of per tile, so the L1-accumulating packs pipeline) to the
// consecutive cb_y tiles from tile0 (out of order, as pack_tile<true>; the CB pointers do not move). Compact layout:
// tiles 16 DEST rows apart, face 1 at row 8 (the W / Z strides of _llk_pack_custom_mm_init_<Compact>). Each y tile is
// still accumulated once per (expert, half) in the same order: bit-identical to the per-tile packs.
inline void moe_pack_y_block(uint32_t dst0, uint32_t cb, uint32_t tile0, uint32_t n) {
    const std::uint8_t id = get_output_id(cb);
    const uint32_t addr = get_output_tile_address<true, PackMode::Default>(id, tile0);
    _llk_pack_block_contiguous_<DST_SYNC_MODE, DST_ACCUM_MODE>(dst0, addr, n);
}
#endif

namespace {
constexpr uint32_t R = get_named_compile_time_arg_val("moe_R");
constexpr uint32_t RT = get_named_compile_time_arg_val("moe_RT");
constexpr uint32_t B = get_named_compile_time_arg_val("moe_B");
constexpr uint32_t NC = get_named_compile_time_arg_val("moe_NC");  // combine cores (CT latent tiles each)
constexpr uint32_t CT = get_named_compile_time_arg_val("moe_CT");
constexpr uint32_t cb_x = get_named_compile_time_arg_val("moe_cb_x");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("moe_cb_w");
constexpr uint32_t cb_wt = get_named_compile_time_arg_val("moe_cb_wt");
constexpr uint32_t cb_a = get_named_compile_time_arg_val("moe_cb_a");
constexpr uint32_t cb_y = get_named_compile_time_arg_val("moe_cb_y");
constexpr uint32_t cb_ctl = get_named_compile_time_arg_val("moe_cb_ctl");
constexpr uint32_t cb_scr = get_named_compile_time_arg_val("moe_cb_scr");
constexpr uint32_t W_RING = get_named_compile_time_arg_val("moe_w_ring");  // cb_w tiles (multiple of 96)
constexpr uint32_t U = get_named_compile_time_arg_val("moe_U");             // units (hidden tiles) per worker
constexpr uint32_t BLK = U * nemo_moe::UNIT_TILES;                          // 96 tiles per expert
constexpr uint32_t K = nemo_moe::K_TILES;                                    // 24
constexpr uint32_t TB32 = R * 32 * 4;                                        // fp32 [R,32] tile
constexpr uint32_t E_MAX = 512;
constexpr uint32_t WT_SLOTS = 4;  // cb_wt ring depth in experts (role.py: WT_SLOTS * RT pages)
constexpr bool HIFI = get_named_compile_time_arg_val("moe_hifi") != 0;  // HiFi2 (phase-major custom_mm_hifi2.h)
constexpr uint32_t CT2 = 4;  // HiFi W2: output tiles per DEST group (Default layout, half-sync fp32)
}  // namespace

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
// U (ascending) from the B route records {ids[0..9], n at 15, wts[16..25]}; returns |U|.
FORCE_INLINE uint32_t build_union(volatile tt_l1_ptr uint32_t* rec, volatile tt_l1_ptr uint32_t* list) {
    uint32_t bm[E_MAX / 32];
    for (uint32_t i = 0; i < E_MAX / 32; ++i) {
        bm[i] = 0;
    }
    for (uint32_t t = 0; t < B; ++t) {
        const uint32_t n = rec[t * 32 + 15];
        for (uint32_t s = 0; s < n; ++s) {
            const uint32_t e = rec[t * 32 + s] & (E_MAX - 1);
            bm[e >> 5] |= 1u << (e & 31);
        }
    }
    uint32_t nu = 0;
    for (uint32_t i = 0; i < E_MAX / 32; ++i) {
        uint32_t v = bm[i];
        while (v) {
            const uint32_t b = __builtin_ctz(v);
            list[nu++] = i * 32 + b;
            v &= v - 1;
        }
    }
    return nu;
}
#endif

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_NCRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t routes = a.next();
    const uint32_t s_routes = a.next();
    const uint32_t bank = a.next();
    const uint32_t w_base = a.next();
    const uint32_t unit_off = a.next();
    const uint32_t stride = a.next();
    // the lead combine core's relay (1) or, at B = 1 and with NEMO_MOE_ROUTE_DIRECT, the B routers' records
    noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(s_routes)), get_named_compile_time_arg_val("moe_route_n"));
    invalidate_l1_cache();
    tr.mark(0x101);
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scr));
    const uint32_t nu = build_union(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(routes), list);
    tr.mark(0x102);
    // expert units -> cb_w ring (2 experts in flight on transaction ids 1/2); counts the cycles spent waiting for
    // ring room (compute-bound) for the trace
    constexpr uint32_t TBW = 1088, PKT = 12 * TBW, NPK = BLK / 12, UB = BLK * TBW;
#ifdef MOE_UPUSH
    constexpr uint32_t NPU = nemo_moe::UNIT_TILES / 12;
    static_assert(nemo_moe::UNIT_TILES % 12 == 0 && 2 * U <= 15, "MOE_UPUSH: 12-tile packets per unit, 2U trids");
#endif
    uint32_t stall = 0;
    {
        const uint64_t bank_noc = get_noc_addr_from_bank_id<true>(bank, w_base);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        noc_async_read_one_packet_set_state<true>(bank_noc, PKT, 0);
        cb_reserve_back(cb_w, BLK);
        const uint32_t base = get_write_ptr(cb_w);
        const uint32_t end = base + W_RING * TBW;
        uint32_t wr = base;
        for (uint32_t i = 0; i < nu; ++i) {
            const uint32_t trid = (i & 1) + 1;
            if (i > 0) {
                const uint32_t t0 = ncf::wall_clock_lo();
                cb_reserve_back(cb_w, 2 * BLK);
                stall += ncf::wall_clock_lo() - t0;
            }
            uint32_t src = list[i] * stride + unit_off;
            uint32_t dst = wr;
#ifdef MOE_UPUSH
            // one transaction id per (expert slot, unit): the previous expert's units are pushed one by one as they land
            (void)trid;
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t tu = (i & 1) * U + u + 1;
                noc_async_read_set_trid(tu);
                for (uint32_t p = 0; p < NPU; ++p) {
                    noc_async_read_one_packet_with_state_with_trid((uint32_t)bank_noc, src, dst, tu);
                    src += PKT;
                    dst += PKT;
                }
            }
#else
            noc_async_read_set_trid(trid);
            for (uint32_t p = 0; p < NPK; ++p) {
                noc_async_read_one_packet_with_state_with_trid((uint32_t)bank_noc, src, dst, trid);
                src += PKT;
                dst += PKT;
            }
#endif
            wr += UB;
            if (wr >= end) {
                wr = base;
            }
            if (i > 0) {
#ifdef MOE_UPUSH
                for (uint32_t u = 0; u < U; ++u) {
                    noc_async_read_barrier_with_trid(((i - 1) & 1) * U + u + 1);
                    cb_push_back(cb_w, nemo_moe::UNIT_TILES);
                }
#else
                noc_async_read_barrier_with_trid(((i - 1) & 1) + 1);
                cb_push_back(cb_w, BLK);
#endif
            }
        }
        if (nu > 0) {
#ifdef MOE_UPUSH
            for (uint32_t u = 0; u < U; ++u) {
                noc_async_read_barrier_with_trid(((nu - 1) & 1) * U + u + 1);
                cb_push_back(cb_w, nemo_moe::UNIT_TILES);
            }
#else
            noc_async_read_barrier_with_trid(((nu - 1) & 1) + 1);
            cb_push_back(cb_w, BLK);
#endif
        }
    }
    tr.mark(0x103);
    tr.mark(0x10000000u | (stall >> 4));  // value record: ring-room wait, 16-cycle units
#elif defined(COMPILE_FOR_BRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t routes = a.next();
    const uint32_t s_routes = a.next();
    const uint32_t s_x = a.next();
    const uint32_t widx = a.next();
    const uint32_t part = ncf::resolve_addr(a.next());  // part landing base on the combine cores (same address here)
    const uint32_t s_part = a.next();
    // y <- 0 (TRISC accumulates every expert into it)
    {
        volatile tt_l1_ptr uint32_t* y = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_y));
        for (uint32_t i = 0; i < RT * K * R * 32; ++i) {
            y[i] = 0;
        }
    }
    // the lead combine core's relay (1) or, at B = 1 and with NEMO_MOE_ROUTE_DIRECT, the B routers' records; with the
    // two-phase route record (NEMO_MOE_FINAL2, B = 1) the ids come first (union, ctl, x: the TRISC starts on them) and
    // the weights in a second write, waited for below (moe_route_nw) before the weight tiles
    noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(s_routes)), get_named_compile_time_arg_val("moe_route_n"));
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(routes);
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scr) + 2048);
    const uint32_t nu = build_union(rec, list);
    cb_reserve_back(cb_ctl, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl))[0] = nu;
    cb_push_back(cb_ctl, 1);
    noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(s_x)), 1);
    cb_reserve_back(cb_x, RT * K);
    cb_push_back(cb_x, RT * K);
    tr.mark(0x201);
    if constexpr (get_named_compile_time_arg_val("moe_route_nw") != get_named_compile_time_arg_val("moe_route_n")) {
        noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(s_routes)), get_named_compile_time_arg_val("moe_route_nw"));
        invalidate_l1_cache();
    }
    // weight tiles: the cb_wt ring (WT_SLOTS experts of RT pages) is zeroed once; per expert only the 3 row positions of
    // its routed tokens are written, and the rows a slot held from its previous expert are cleared (per-slot token
    // mask). Token records sorted by id once, so each expert needs one compare per token.
    {
        volatile tt_l1_ptr uint32_t* wt0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wt));
        cb_reserve_back(cb_wt, WT_SLOTS * RT);
        for (uint32_t i = 0; i < WT_SLOTS * RT * 1024; ++i) {
            wt0[i] = 0;
        }
    }
    volatile tt_l1_ptr uint32_t* sid = list + E_MAX;  // [B][16]: ids ascending | [B][16] matching weights after
    uint32_t cur[B];
    for (uint32_t t = 0; t < B; ++t) {
        const uint32_t n = rec[t * 32 + 15];
        volatile tt_l1_ptr uint32_t* ids = sid + t * 32;
        for (uint32_t s = 0; s < n; ++s) {
            const uint32_t id = rec[t * 32 + s], w = rec[t * 32 + 16 + s];
            uint32_t j = s;
            while (j > 0 && ids[j - 1] > id) {
                ids[j] = ids[j - 1];
                ids[16 + j] = ids[16 + j - 1];
                --j;
            }
            ids[j] = id;
            ids[16 + j] = w;
        }
        ids[n] = 0xFFFFFFFFu;
        cur[t] = 0;
    }
    uint32_t held[WT_SLOTS];
    for (uint32_t q = 0; q < WT_SLOTS; ++q) {
        held[q] = 0;
    }
    uint32_t touches = 0;  // (expert, row tile) pairs computed: the TRISC's work; nu experts: the DRAM work
    for (uint32_t k = 0; k < nu; ++k) {
        const uint32_t e = list[k];
        const uint32_t slot = k % WT_SLOTS;
        cb_reserve_back(cb_wt, RT);
        cb_reserve_back(cb_ctl, 1);
        volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_wt));
        uint32_t mask = 0, now = 0;
        for (uint32_t t = 0; t < B; ++t) {
            volatile tt_l1_ptr uint32_t* ids = sid + t * 32;
            uint32_t w = 0;
            if (ids[cur[t]] == e) {
                w = ids[16 + cur[t]];
                ++cur[t];
                mask |= 1u << (t / R);
                now |= 1u << t;
            } else if (!((held[slot] >> t) & 1)) {
                continue;  // row already zero
            }
            // 32x32 fp32 tile: faces of 16x16, face f at f*256. The [R,32] data in DEST is either face-aligned
            // (face1 at rows 16..) or compact (face1 at rows R..): fill both (face0 rows r and R + r, face1 row r).
            const uint32_t r = t % R;
            volatile tt_l1_ptr uint32_t* tl = wt + (t / R) * 1024;
            for (uint32_t c = 0; c < 16; ++c) {
                tl[r * 16 + c] = w;
                tl[(R + r) * 16 + c] = w;
                tl[256 + r * 16 + c] = w;
            }
        }
        held[slot] = now;
        touches += __builtin_popcount(mask);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl))[0] = mask;
        cb_push_back(cb_ctl, 1);
        cb_push_back(cb_wt, RT);
    }
    tr.mark(0x202);
    tr.mark(0x10000000u | (touches << 12) | nu);  // value record: row-tile touches (bits 12..27) | experts (0..11)
    cb_wait_front(cb_y, RT * K);
    tr.mark(0x203);
    const uint32_t y = get_read_ptr(cb_y);
    for (uint32_t k = 0; k < NC; ++k) {
        const uint32_t cx = a.next();
        const uint32_t cy = a.next();
        for (uint32_t rt = 0; rt < RT; ++rt) {
            noc_async_write(y + (rt * K + CT * k) * TB32, get_noc_addr(cx, cy, part + ((widx * RT + rt) * CT) * TB32),
                            CT * TB32);
        }
    }
#ifdef MOE_COMB_EARLY
    {  // flag[widx] on every combine core, after the partial (moe_combine_role.cpp releases partials in worker order)
        constexpr uint32_t FLAG_OFF = get_named_compile_time_arg_val("moe_flag_off");
        noc_async_write_barrier();
        ncf::ArgCursor f{a.i - 2 * NC, false};
        for (uint32_t k = 0; k < NC; ++k) {
            const uint32_t cx = f.next();
            const uint32_t cy = f.next();
            noc_inline_dw_write(get_noc_addr(cx, cy, part + FLAG_OFF + widx * 4), 1);
        }
    }
#endif
    noc_async_write_barrier();
    ncf::ArgCursor b{a.i - 2 * NC, false};
    for (uint32_t k = 0; k < NC; ++k) {
        const uint32_t cx = b.next();
        const uint32_t cy = b.next();
        noc_semaphore_inc(get_noc_addr(cx, cy, ncf::resolve_sem(s_part)), 1);
    }
    noc_async_atomic_barrier();
    tr.mark(0x204);
#elif defined(COMPILE_FOR_TRISC)
    constexpr auto DEF = CustomMmDestLayout::Default;
    constexpr auto CMP = CustomMmDestLayout::Compact;
    constexpr uint32_t HALF = K / 2;  // 12 fp32 [R,32] output tiles per DEST half (compact)
    custom_mm_block_init<true, DEF>(cb_x, cb_w, cb_a, 1);
    cb_wait_front(cb_ctl, 1);
    const uint32_t nu = read_tile_value(cb_ctl, 0, 0);
    cb_pop_front(cb_ctl, 1);
    cb_wait_front(cb_x, RT * K);
    cb_reserve_back(cb_y, RT * K);
    tr.mark(0x301);
    uint32_t wwait = 0;
#ifdef MOE_PHASE_PROF
    // per-thread phase cycles (value records after the weight wait): W1 + activation + pack a, y += a W2, time in
    // tile_regs_acquire (math waiting for the packer), time in tile_regs_wait (packer waiting for math)
    uint32_t p_w1 = 0, p_w2 = 0, p_acq = 0, p_rw = 0, p_t = 0, p_pk = 0, p_post = 0, p_q = 0, p_rc = 0, p_in = 0, p_l1 = 0;
#define MOE_T0() (p_t = ncf::wall_clock_lo())
#define MOE_ACC(v) (v += ncf::wall_clock_lo() - p_t)
#define MOE_ACQ() do { const uint32_t q0 = ncf::wall_clock_lo(); tile_regs_acquire(); p_acq += ncf::wall_clock_lo() - q0; } while (0)
#define MOE_RWAIT() do { const uint32_t q0 = ncf::wall_clock_lo(); tile_regs_wait(); p_rw += ncf::wall_clock_lo() - q0; } while (0)
// LoFi W2 split (packer thread): y pack loop + release, and the l1_acc(0) + uninit epilogue
#define MOE_Q0() (p_q = ncf::wall_clock_lo())
#define MOE_QACC(v) (v += ncf::wall_clock_lo() - p_q)
#else
#define MOE_Q0() ((void)0)
#define MOE_QACC(v) ((void)0)
#define MOE_T0() ((void)0)
#define MOE_ACC(v) ((void)0)
#define MOE_ACQ() tile_regs_acquire()
#define MOE_RWAIT() tile_regs_wait()
#endif
#ifdef MOE_YBLOCK
    bool yblk = false;
#endif
    for (uint32_t k = 0; k < nu; ++k) {
        cb_wait_front(cb_ctl, 1);
        const uint32_t mask = read_tile_value(cb_ctl, 0, 0);
        cb_pop_front(cb_ctl, 1);
        cb_wait_front(cb_wt, RT);
        {
            const uint32_t t0 = ncf::wall_clock_lo();
#ifdef MOE_UPUSH
            cb_wait_front(cb_w, nemo_moe::UNIT_TILES);  // the later units are waited for in the W1 loop
#else
            cb_wait_front(cb_w, BLK);
#endif
            wwait += ncf::wall_clock_lo() - t0;
        }
        // ---- a = act(x W1^T) * w  (per row tile, both units)
        MOE_T0();
        cb_reserve_back(cb_a, U * RT);
        pack_reconfig_data_format(cb_a);
        for (uint32_t rt = 0; rt < RT; ++rt) {
            if (!((mask >> rt) & 1)) {
                continue;
            }
            reconfig_data_format(cb_w, cb_x);
            custom_mm_block_init_short<true, DEF>(cb_x, cb_w, cb_a, 1);
            if constexpr (HIFI) {
                MATH((ncf_mm::pm_init<true>(1)));
            }
            MOE_ACQ();
            for (uint32_t u = 0; u < U; ++u) {
#ifdef MOE_UPUSH
                if (u > 0) {
                    const uint32_t t0 = ncf::wall_clock_lo();
                    cb_wait_front(cb_w, (u + 1) * nemo_moe::UNIT_TILES);
                    wwait += ncf::wall_clock_lo() - t0;
                }
#endif
                if constexpr (HIFI) {
                    UNPACK((llk_unpack_AB_custom_mm<false>(cb_x, cb_w, rt * K, u * nemo_moe::UNIT_TILES, K, 1)));
                    MATH((ncf_mm::pm_block(u, K)));
                } else {
                    custom_mm_block<DEF>(cb_x, cb_w, rt * K, u * nemo_moe::UNIT_TILES, u, K, 1);
                }
            }
            reconfig_data_format_srca(cb_wt);
            copy_init(cb_wt);
            copy_tile(cb_wt, rt, U);
            MATH(SFPU_UNARY_INIT(softcap));
            for (uint32_t u = 0; u < U; ++u) {
                MATH(moe_sfpu::act_w_round<moe_sfpu::it_for<R>>(u, U));
            }
            tile_regs_commit();
            MOE_RWAIT();
            for (uint32_t u = 0; u < U; ++u) {
                pack_tile<true>(u, cb_a, rt * U + u);
            }
            tile_regs_release();
        }
#ifdef MOE_UPUSH
        cb_wait_front(cb_w, BLK);  // all units (no-op after a row tile's W1; keeps the pop below behind the pushes)
#endif
        cb_push_back(cb_a, U * RT);
        cb_wait_front(cb_a, U * RT);
        MOE_ACC(p_w1);
        MOE_T0();
        // ---- y += a W2^T
        MOE_Q0();
        pack_reconfig_data_format(cb_y);
        MOE_QACC(p_rc);
        for (uint32_t rt = 0; rt < RT; ++rt) {
            if (!((mask >> rt) & 1)) {
                continue;
            }
            reconfig_data_format(cb_w, cb_a);
            if constexpr (HIFI) {
                custom_mm_block_init_short<true, DEF>(cb_a, cb_w, cb_y, CT2);
                MATH((ncf_mm::pm_init<true>(CT2)));
                pack_reconfig_l1_acc(1);
                for (uint32_t g = 0; g < K / CT2; ++g) {
                    tile_regs_acquire();
                    for (uint32_t u = 0; u < U; ++u) {
                        UNPACK((llk_unpack_AB_custom_mm<false>(
                            cb_a, cb_w, rt * U + u, u * nemo_moe::UNIT_TILES + K + g * CT2, 1, CT2)));
                        MATH((ncf_mm::pm_block(0, 1)));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t t = 0; t < CT2; ++t) {
                        pack_tile<true>(t, cb_y, rt * K + g * CT2 + t);
                    }
                    tile_regs_release();
                }
                pack_reconfig_l1_acc(0);
                custom_mm_block_uninit<DEF>(cb_y);
            } else {
                MOE_Q0();
                custom_mm_block_init_short<true, CMP>(cb_a, cb_w, cb_y, HALF);
#ifdef MOE_YBLOCK
                pack_block_contiguous_init(cb_y);
                yblk = true;
#endif
                MOE_QACC(p_in);
                MOE_Q0();
                pack_reconfig_l1_acc(1);
                MOE_QACC(p_l1);
                for (uint32_t hf = 0; hf < 2; ++hf) {
                    MOE_ACQ();
                    for (uint32_t u = 0; u < U; ++u) {
                        custom_mm_block<CMP>(cb_a, cb_w, rt * U + u, u * nemo_moe::UNIT_TILES + K + hf * HALF, 0, 1,
                                             HALF);
                    }
                    tile_regs_commit();
                    MOE_RWAIT();
                    MOE_Q0();
#ifdef MOE_YBLOCK
                    PACK((moe_pack_y_block(0, cb_y, rt * K + hf * HALF, HALF)));
#else
                    for (uint32_t t = 0; t < HALF; ++t) {
                        pack_tile<true>(t, cb_y, rt * K + hf * HALF + t);
                    }
#endif
                    tile_regs_release();
                    MOE_QACC(p_pk);
                }
                MOE_Q0();
                pack_reconfig_l1_acc(0);
                custom_mm_block_uninit<CMP>(cb_y);
                MOE_QACC(p_post);
            }
        }
#ifdef MOE_YBLOCK
        if (yblk) {  // the standard pack MOP back for the a packs (as custom_mm_block_init programmed it for cb_a)
            PACK((llk_pack_init<PackMode::Default, false>(cb_a)));
            yblk = false;
        }
#endif
        MOE_ACC(p_w2);
        cb_pop_front(cb_a, U * RT);
        cb_pop_front(cb_wt, RT);
        cb_pop_front(cb_w, BLK);
    }
    cb_push_back(cb_y, RT * K);
    tr.mark(0x302);
    tr.mark(0x10000000u | (wwait >> 4));  // value record: weight wait, 16-cycle units
#ifdef MOE_PHASE_PROF
    tr.mark(0x10000000u | (p_w1 >> 4));
    tr.mark(0x10000000u | (p_w2 >> 4));
    tr.mark(0x10000000u | (p_acq >> 4));
    tr.mark(0x10000000u | (p_rw >> 4));
    tr.mark(0x10000000u | (p_pk >> 4));
    tr.mark(0x10000000u | (p_post >> 4));
    tr.mark(0x10000000u | (p_rc >> 4));
    tr.mark(0x10000000u | (p_in >> 4));
    tr.mark(0x10000000u | (p_l1 >> 4));
#endif
#endif
}
