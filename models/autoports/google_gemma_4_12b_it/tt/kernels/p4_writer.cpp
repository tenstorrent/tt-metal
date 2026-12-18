// SPDX-License-Identifier: Apache-2.0
// Post-attention worker dataflow (BRISC): inputs, all exchanges, outputs. See p4_compute.cpp for the stages.
//
// Cross-core addressing: every buffer another core writes into or reads from is a CB allocated on both cores
// (same address), so local get_write_ptr() at kernel start names the remote buffer too:
//   cb_x on F (outside the worker rectangle, so no multicast lands there) is F's all-reduce send staging,
//   cb_a on F (free after F multicast the attention rows) holds the peer chip's partials,
//   cb_x on R holds the per-worker sum-of-squares partials (round k at tile 24k).
// Activation tiles are [TH, 32] (TH = tile height, >= batch): a bf16 tile is TH*64 bytes, fp32 TH*128.
// The all-reduce staging on F is reused by round 2 once F's fabric RISC signals sem_sf (round 1 sent).
//
// Compile-time args: see post_attn.py (positional), then TensorAccessor args for xres, gam, xo, xob.
// Runtime args: w, col0, f_x, f_y, r_x, r_y, g_x, g_y, mx0, my0, mx1, my1, n_rect, xres, gam, xo, xob, then NW (x, y).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_a = get_compile_time_arg_val(0);
constexpr uint32_t cb_x = get_compile_time_arg_val(1);
constexpr uint32_t cb_out = get_compile_time_arg_val(2);
constexpr uint32_t cb_rem = get_compile_time_arg_val(3);
constexpr uint32_t cb_xres = get_compile_time_arg_val(4);
constexpr uint32_t cb_gam = get_compile_time_arg_val(5);
constexpr uint32_t cb_psum = get_compile_time_arg_val(6);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(7);
constexpr uint32_t cb_x1b = get_compile_time_arg_val(8);
constexpr uint32_t cb_h = get_compile_time_arg_val(9);
constexpr uint32_t cb_xo = get_compile_time_arg_val(10);
constexpr uint32_t cb_xob = get_compile_time_arg_val(11);
constexpr uint32_t cb_ones = get_compile_time_arg_val(12);
constexpr uint32_t cb_x1s = get_compile_time_arg_val(13);
constexpr uint32_t KTO = get_compile_time_arg_val(14);
constexpr uint32_t TH = get_compile_time_arg_val(15);
constexpr uint32_t NW = get_compile_time_arg_val(16);
constexpr uint32_t sem_in0_id = get_compile_time_arg_val(17);
constexpr uint32_t sem_rem_id = get_compile_time_arg_val(18);
constexpr uint32_t sem_rinv_id = get_compile_time_arg_val(19);
constexpr uint32_t sem_x_id = get_compile_time_arg_val(20);
constexpr uint32_t sem_h_id = get_compile_time_arg_val(21);
constexpr uint32_t sem_fg_id = get_compile_time_arg_val(22);
constexpr uint32_t sem_rp_id = get_compile_time_arg_val(23);
constexpr uint32_t FULL = get_compile_time_arg_val(24);
constexpr uint32_t cb_prof = get_compile_time_arg_val(25);
constexpr uint32_t sem_xg_id = get_compile_time_arg_val(26);
constexpr uint32_t sem_hg_id = get_compile_time_arg_val(27);
constexpr uint32_t sem_sf_id = get_compile_time_arg_val(28);
constexpr uint32_t NC = get_compile_time_arg_val(29);  // output columns per worker (O and down)
constexpr uint32_t NP = get_compile_time_arg_val(30);  // gate/up pairs per worker
constexpr uint32_t ARR = get_compile_time_arg_val(31);  // rows per tile face the all-reduces carry (batch, <= TH)
constexpr uint32_t TA0 = 32;

#ifdef P4_PROF
static volatile tt_l1_ptr uint32_t* prof;
#define STAMP(i) prof[i] = get_timestamp_32b()
#else
#define STAMP(i)
#endif

constexpr uint32_t KTX = 120, KTH = 240;
constexpr uint32_t T16 = TH * 64, T32 = TH * 128, ONES_BYTES = 2048;
// all-reduce staging / landing layout: per tile, face 0 rows 0..ARR-1 then face 1 rows 0..ARR-1 (ARR * 64 bytes); with
// ARR == TH that is the [TH, 32] tile itself. Rows >= batch are padding: they need not travel.
constexpr uint32_t TC = ARR * 64;
constexpr uint32_t AR_BYTES = KTX * TC;  // one all-reduce payload

FORCE_INLINE uint64_t mcast_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

// partial tiles (bf16) -> F staging, then bump F's gather semaphore
FORCE_INLINE void send_partials(uint32_t fx, uint32_t fy, uint32_t stg, uint32_t col0) {
    cb_wait_front(cb_out, NC);
    const uint32_t src0 = get_read_ptr(cb_out);
    if constexpr (ARR == TH) {
        noc_async_write(src0, get_noc_addr(fx, fy, stg + col0 * T16), NC * T16);
    } else {
        for (uint32_t t = 0; t < NC; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_write(
                    src0 + t * T16 + f * TH * 32, get_noc_addr(fx, fy, stg + (col0 + t) * TC + f * ARR * 32), ARR * 32);
            }
        }
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(fx, fy, get_semaphore(sem_fg_id)), 1);
}

FORCE_INLINE void recv_partials(uint32_t fx, uint32_t fy, uint32_t rstg, uint32_t col0, uint32_t round) {
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rem_id));
    noc_semaphore_wait_min(sem, round);
    cb_reserve_back(cb_rem, NC);
    const uint32_t d0 = get_write_ptr(cb_rem);
    if constexpr (ARR == TH) {
        noc_async_read(get_noc_addr(fx, fy, rstg + col0 * T16), d0, NC * T16);
    } else {
        // rows >= ARR of cb_rem stay as zeroed at kernel start (cb_rem holds exactly NC tiles: same pages each round)
        for (uint32_t t = 0; t < NC; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_read(
                    get_noc_addr(fx, fy, rstg + (col0 + t) * TC + f * ARR * 32), d0 + t * T16 + f * TH * 32, ARR * 32);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_rem, NC);
}

FORCE_INLINE void send_psum(uint32_t rx, uint32_t ry, uint32_t slots, uint32_t round, uint32_t w) {
    cb_wait_front(cb_psum, 1);
    noc_async_write(get_read_ptr(cb_psum), get_noc_addr(rx, ry, slots + (round * NW + w) * T16), T16);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(sem_rp_id)), 1);
    cb_pop_front(cb_psum, 1);
}

FORCE_INLINE void recv_rinv(uint32_t round) {
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rinv_id));
    cb_reserve_back(cb_rinv, 1);
    noc_semaphore_wait_min(sem, round);
    cb_push_back(cb_rinv, 1);
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t w = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t fx = get_arg_val<uint32_t>(a++);
    const uint32_t fy = get_arg_val<uint32_t>(a++);
    const uint32_t rx = get_arg_val<uint32_t>(a++);
    const uint32_t ry = get_arg_val<uint32_t>(a++);
    const uint32_t gx = get_arg_val<uint32_t>(a++);
    const uint32_t gy = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t n_rect = get_arg_val<uint32_t>(a++);
    const uint32_t xres_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gam_addr = get_arg_val<uint32_t>(a++);
    const uint32_t xo_addr = get_arg_val<uint32_t>(a++);
    const uint32_t xob_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wc0 = a;  // NW (x, y) pairs follow

    constexpr auto xres_args = TensorAccessorArgs<TA0>();
    constexpr auto gam_args = TensorAccessorArgs<xres_args.next_compile_time_args_offset()>();
    constexpr auto xo_args = TensorAccessorArgs<gam_args.next_compile_time_args_offset()>();
    constexpr auto xob_args = TensorAccessorArgs<xo_args.next_compile_time_args_offset()>();
    const auto xres = TensorAccessor(xres_args, xres_addr, T32);
    const auto gam = TensorAccessor(gam_args, gam_addr, T16);
    const auto xo = TensorAccessor(xo_args, xo_addr, T32);
    const auto xob = TensorAccessor(xob_args, xob_addr, T16);

    const uint32_t a_base = get_write_ptr(cb_a);
    const uint32_t x_base = get_write_ptr(cb_x);
    if constexpr (ARR < TH) {
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rem));
        for (uint32_t i = 0; i < NC * T16 / 4; ++i) {
            z[i] = 0;
        }
    }
#ifdef P4_PROF
    constexpr auto prof_args = TensorAccessorArgs<xob_args.next_compile_time_args_offset()>();
    const uint32_t prof_addr = get_arg_val<uint32_t>(wc0 + 2 * NW);
    const auto prof_t = TensorAccessor(prof_args, prof_addr, 256);
    prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
#endif
    STAMP(0);

    // constants and inputs that do not depend on the attention output
    cb_reserve_back(cb_ones, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < ONES_BYTES / 4; ++i) {
            p[i] = 0x3f803f80u;
        }
    }
    cb_push_back(cb_ones, 1);
    // ---- O input: multicast by F into cb_a
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_in0_id));
        cb_reserve_back(cb_a, KTO);
        noc_semaphore_wait_min(sem, 1);
        STAMP(1);
        cb_push_back(cb_a, KTO);
        cb_reserve_back(cb_a, KTH - KTO);  // filler, see compute
        cb_push_back(cb_a, KTH - KTO);
    }

    // residual and gammas are needed only after all-reduce 1: read them after O's input is exposed
    cb_reserve_back(cb_xres, NC);
    cb_reserve_back(cb_gam, 2 * NC);
    {
        const uint32_t xr = get_write_ptr(cb_xres);
        const uint32_t gm = get_write_ptr(cb_gam);
        for (uint32_t i = 0; i < NC; ++i) {
            noc_async_read(xres.get_noc_addr(col0 + i), xr + i * T32, T32);
            noc_async_read(gam.get_noc_addr(col0 + i), gm + i * T16, T16);
            noc_async_read(gam.get_noc_addr(KTX + col0 + i), gm + (NC + i) * T16, T16);
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_xres, NC);
    cb_push_back(cb_gam, 2 * NC);

    // ---- all-reduce 1
    send_partials(fx, fy, x_base, col0);
    STAMP(2);
    recv_partials(fx, fy, a_base, col0, 1);
    STAMP(3);
    // cb_out is popped by compute (its only consumer); capacity is exactly NC so both rounds sit at its base
    send_psum(rx, ry, x_base, 0, w);
    STAMP(4);
    recv_rinv(1);
    STAMP(5);

    if constexpr (!FULL) {
        cb_wait_front(cb_x1s, NC);
        const uint32_t s0 = get_read_ptr(cb_x1s);
        for (uint32_t i = 0; i < NC; ++i) {
            noc_async_write(s0 + i * T32, xo.get_noc_addr(col0 + i), T32);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_x1s, NC);
        return;
    }

    // ---- x1 all-gather: our 5 tiles -> G, G multicasts the assembled [TH, 120 tiles] to all
    {
        cb_wait_front(cb_x1b, NC);
        STAMP(6);
        noc_async_write(get_read_ptr(cb_x1b), get_noc_addr(gx, gy, x_base + col0 * T16), NC * T16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(gx, gy, get_semaphore(sem_xg_id)), 1);
        cb_pop_front(cb_x1b, NC);
    }
    send_psum(rx, ry, x_base, 1, w);
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_x_id));
        cb_reserve_back(cb_x, KTX);
        noc_semaphore_wait_min(sem, 1);
        STAMP(7);
        cb_push_back(cb_x, KTX);
    }
    recv_rinv(2);
    STAMP(8);

    // ---- h all-gather via G into every worker's cb_a (all workers finished O long ago: see post_attn.py)
    {
        cb_wait_front(cb_h, NP);
        STAMP(9);
        noc_async_write(get_read_ptr(cb_h), get_noc_addr(gx, gy, a_base + w * NP * T16), NP * T16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(gx, gy, get_semaphore(sem_hg_id)), 1);
        cb_pop_front(cb_h, NP);
    }
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_h_id));
        cb_reserve_back(cb_a, KTH);
        noc_semaphore_wait_min(sem, 1);
        STAMP(10);
        cb_push_back(cb_a, KTH);
    }

    // ---- all-reduce 2
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_sf_id)), 1);
    send_partials(fx, fy, x_base, col0);
    STAMP(11);
    recv_partials(fx, fy, a_base + AR_BYTES, col0, 2);
    STAMP(12);
    send_psum(rx, ry, x_base, 2, w);
    recv_rinv(3);
    STAMP(13);

    // ---- outputs
    cb_wait_front(cb_xo, NC);
    cb_wait_front(cb_xob, NC);
    {
        const uint32_t s0 = get_read_ptr(cb_xo);
        const uint32_t s1 = get_read_ptr(cb_xob);
        for (uint32_t i = 0; i < NC; ++i) {
            noc_async_write(s0 + i * T32, xo.get_noc_addr(col0 + i), T32);
            noc_async_write(s1 + i * T16, xob.get_noc_addr(col0 + i), T16);
        }
        noc_async_write_barrier();
    }
    cb_pop_front(cb_xo, NC);
    cb_pop_front(cb_xob, NC);
    STAMP(14);
#ifdef P4_PROF
    {
        volatile tt_l1_ptr uint32_t* done = prof + 63;
        while (*done != 0xabcd1234u) {
            invalidate_l1_cache();
        }
        *done = 0;
        noc_async_write(get_write_ptr(cb_prof), prof_t.get_noc_addr(w), 256);
        noc_async_write_barrier();
    }
#endif
}
