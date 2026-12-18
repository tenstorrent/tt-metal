// SPDX-License-Identifier: Apache-2.0
// Standalone test program for the HC mix stage (see hc_mix.hpp).
#include "hc_mix.hpp"

using namespace q4;

struct Role {
    static constexpr bool hc = NCT("is_hc") == 1;
    static constexpr bool leader = NCT("is_leader") == 1;
    static constexpr bool hub = NCT("is_hub") == 1;
};

constexpr uint32_t cb_x = NCT("cb_x"), cb_cst = NCT("cb_cst"), cb_nw = NCT("cb_nw"), cb_wd = NCT("cb_wd"),
                   cb_wu = NCT("cb_wu"), cb_sq = NCT("cb_sq"), cb_ss = NCT("cb_ss"), cb_ssr = NCT("cb_ssr"),
                   cb_ssl = NCT("cb_ssl"), cb_r = NCT("cb_r"), cb_xn = NCT("cb_xn"), cb_dp = NCT("cb_dp"),
                   cb_dpr = NCT("cb_dpr"), cb_dl = NCT("cb_dl"), cb_h = NCT("cb_h"), cb_inj = NCT("cb_inj"),
                   cb_g = NCT("cb_g"), cb_bin = NCT("cb_bin"), cb_hs = NCT("cb_hs"), cb_tmp = NCT("cb_tmp");
constexpr uint32_t SEM_SS = NCT("sem_ss"), SEM_DP = NCT("sem_dp"), SEM_R = NCT("sem_r"), SEM_H = NCT("sem_h");

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    // common rt: x, cst, nw, wd, wu, out(bin), out(inj) addrs ; per-core rt: j
    const uint32_t a_x = get_common_arg_val<uint32_t>(0), a_cst = get_common_arg_val<uint32_t>(1),
                   a_nw = get_common_arg_val<uint32_t>(2), a_wd = get_common_arg_val<uint32_t>(3),
                   a_wu = get_common_arg_val<uint32_t>(4);
    const uint32_t j = get_arg_val<uint32_t>(0);
    if constexpr (Role::hc || Role::hub) {
        cb_reserve_back(cb_cst, 12);
        read_pages(a_cst, cb_cst, 0, 0, 12, 1);
    }
    if constexpr (Role::hc) {
        cb_reserve_back(cb_x, 4);
        read_pages(a_x, cb_x, 0, j, 4, 64);
        cb_reserve_back(cb_nw, 4);
        read_pages(a_nw, cb_nw, 0, j, 4, 64);
        noc_async_read_barrier();
        cb_push_back(cb_cst, 12);
        cb_push_back(cb_x, 4);
        cb_push_back(cb_nw, 4);
        // Wd rows (s*64+j), all 9 N tiles each
        cb_reserve_back(cb_wd, 36);
        for (uint32_t s = 0; s < 4; s++) {
            read_pages(a_wd, cb_wd, s * 9, (s * 64 + j) * 9, 9, 1);
        }
        noc_async_read_barrier();
        cb_push_back(cb_wd, 36);
        // Wu columns (s*64+j), all 8 K tiles
        cb_reserve_back(cb_wu, 32);
        for (uint32_t s = 0; s < 4; s++) {
            read_pages(a_wu, cb_wu, s * 8, s * 64 + j, 8, 256);
        }
        noc_async_read_barrier();
        cb_push_back(cb_wu, 32);
    } else if constexpr (Role::hub) {
        noc_async_read_barrier();
        cb_push_back(cb_cst, 12);
    }
    if constexpr (Role::leader || Role::hub) {
        wait_sem(get_semaphore(SEM_SS), 8);
        cb_reserve_back(cb_ssr, 8);
        cb_push_back(cb_ssr, 8);
    }
    if constexpr (Role::hc) {
        wait_sem(get_semaphore(SEM_R), 1);
        cb_reserve_back(cb_r, 4);
        cb_push_back(cb_r, 4);
    }
    if constexpr (Role::leader || Role::hub) {
        wait_sem(get_semaphore(SEM_DP), 8);
        cb_reserve_back(cb_dpr, 72);
        cb_push_back(cb_dpr, 72);
    }
    if constexpr (Role::hc) {
        wait_sem(get_semaphore(SEM_H), 1);
        cb_reserve_back(cb_h, 8);
        cb_push_back(cb_h, 8);
        cb_reserve_back(cb_inj, 4);
        cb_push_back(cb_inj, 4);
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_out = get_common_arg_val<uint32_t>(5), a_inj = get_common_arg_val<uint32_t>(6);
    const uint32_t mx0 = get_common_arg_val<uint32_t>(7), my0 = get_common_arg_val<uint32_t>(8),
                   mx1 = get_common_arg_val<uint32_t>(9), my1 = get_common_arg_val<uint32_t>(10),
                   mn = get_common_arg_val<uint32_t>(11);
    const uint32_t hub_x = get_common_arg_val<uint32_t>(12), hub_y = get_common_arg_val<uint32_t>(13);
    const uint32_t j = get_arg_val<uint32_t>(0);
    const uint32_t lx = get_arg_val<uint32_t>(1), ly = get_arg_val<uint32_t>(2);
    const uint32_t s_ss = get_semaphore(SEM_SS), s_dp = get_semaphore(SEM_DP), s_r = get_semaphore(SEM_R),
                   s_h = get_semaphore(SEM_H);
    if constexpr (Role::hc) {
        cb_wait_front(cb_ss, 1);
        send_tiles(cb_ss, 0, 1, lx, ly, cb_ssr, j % 8, s_ss);
    }
    if constexpr (Role::leader) {
        cb_wait_front(cb_ssl, 1);
        send_tiles(cb_ssl, 0, 1, hub_x, hub_y, cb_ssr, j / 8, s_ss);
    }
    if constexpr (Role::hub) {
        cb_wait_front(cb_r, 4);
        mcast_tiles(cb_r, 0, 4, mx0, my0, mx1, my1, mn, s_r);
    }
    if constexpr (Role::hc) {
        cb_wait_front(cb_dp, 9);
        send_tiles(cb_dp, 0, 9, lx, ly, cb_dpr, (j % 8) * 9, s_dp);
    }
    if constexpr (Role::leader) {
        cb_wait_front(cb_dl, 9);
        send_tiles(cb_dl, 0, 9, hub_x, hub_y, cb_dpr, (j / 8) * 9, s_dp);
    }
    if constexpr (Role::hub) {
        cb_wait_front(cb_h, 8);
        cb_wait_front(cb_inj, 4);
        // inj and h are separate CBs; mcast both then bump the semaphore once
        {
            const uint32_t th = get_tile_size(cb_h), ti = get_tile_size(cb_inj);
            const uint32_t ah = get_read_ptr(cb_h), ai = get_read_ptr(cb_inj);
            noc_async_write_multicast(ah, mc_addr(mx0, my0, mx1, my1, ah), 8 * th, mn);
            noc_async_write_multicast(ai, mc_addr(mx0, my0, mx1, my1, ai), 4 * ti, mn);
            noc_async_write_barrier();
            noc_semaphore_inc_multicast(mc_addr(mx0, my0, mx1, my1, s_h), 1, mn);
            noc_async_atomic_barrier();
        }
        write_pages(a_inj, cb_inj, 0, 0, 4, 1);
        const uint32_t a_dbg = get_common_arg_val<uint32_t>(14);
        write_pages(a_dbg, cb_r, 0, 0, 4, 1);
        write_pages(a_dbg, cb_h, 0, 4, 8, 1);
        noc_async_write_barrier();
    }
    if constexpr (Role::hc) {
        cb_wait_front(cb_bin, 1);
        write_pages(a_out, cb_bin, 0, j, 1, 1);
        if (j == 0) {
            const uint32_t a_dbg = get_common_arg_val<uint32_t>(14);
            cb_wait_front(cb_xn, 4);
            write_pages(a_dbg, cb_xn, 0, 12, 4, 1);
            write_pages(a_dbg, cb_x, 0, 16, 4, 1);
        }
        noc_async_write_barrier();
    }
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    if constexpr (Role::hc) {
        hc::hc_sumsq<cb_x, cb_cst, cb_sq, cb_ss>();
    }
    if constexpr (Role::leader) {
        cb_wait_front(cb_ssr, 8);
        cb_reserve_back(cb_ssl, 1);
        hc::sum_tiles(cb_ssr, 8, 1, 0, cb_ssl, 0);
        cb_push_back(cb_ssl, 1);
    }
    if constexpr (Role::hub) {
        hc::hub_norm<cb_ssr, cb_hs, cb_cst, cb_r>(eps_bits);
    }
    if constexpr (Role::hc) {
        hc::hc_normalize<cb_x, cb_r, cb_nw, cb_tmp, cb_xn>();
        hc::hc_down_partial<cb_xn, cb_wd, cb_dp>();
    }
    if constexpr (Role::leader) {
        cb_wait_front(cb_dpr, 72);
        cb_reserve_back(cb_dl, 9);
        for (uint32_t n = 0; n < 9; n++) {
            hc::sum_tiles(cb_dpr, 8, 9, n, cb_dl, n);
        }
        cb_push_back(cb_dl, 9);
    }
    if constexpr (Role::hub) {
        hc::hub_down<cb_dpr, cb_hs, cb_cst, cb_h, cb_inj>();
    }
    if constexpr (Role::hc) {
        hc::hc_up_gate<cb_h, cb_wu, cb_g, cb_xn, cb_bin>();
    }
#endif
}
