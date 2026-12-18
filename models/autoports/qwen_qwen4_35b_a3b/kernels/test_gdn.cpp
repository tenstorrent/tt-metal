// SPDX-License-Identifier: Apache-2.0
// Standalone test program for the GDN decode core stage (see gdn.hpp): 16 cores per chip, core h = local v-head h.
#include "gdn.hpp"

using namespace q4;

constexpr uint32_t cb_x = NCT("cb_x"), cb_cs = NCT("cb_cs"), cb_cw = NCT("cb_cw"), cb_cst = NCT("cb_cst"),
                   cb_adt = NCT("cb_adt"), cb_nw = NCT("cb_nw"), cb_y = NCT("cb_y"), cb_sq = NCT("cb_sq"),
                   cb_rn = NCT("cb_rn"), cb_qk = NCT("cb_qk"), cb_t = NCT("cb_t"), cb_gb = NCT("cb_gb"),
                   cb_qkv0 = NCT("cb_qkv0"), cb_t1 = NCT("cb_t1"), cb_sc = NCT("cb_sc"), cb_S = NCT("cb_S"),
                   cb_sv = NCT("cb_sv"), cb_vr = NCT("cb_vr"), cb_u = NCT("cb_u"), cb_kc = NCT("cb_kc"),
                   cb_sn = NCT("cb_sn"), cb_snv = NCT("cb_snv"), cb_o0 = NCT("cb_o0"), cb_O = NCT("cb_O"),
                   cb_tmp = NCT("cb_tmp"), cb_out = NCT("cb_out");
constexpr uint32_t SEM_CS = NCT("sem_cs");

// conv channel tile (0..11 = q4 k4 v4) -> local channel tile in the 128-tile conv layout
FORCE_INLINE uint32_t ch_tile(uint32_t c, uint32_t h) {
    const uint32_t kh = h / 2;
    return c < 4 ? kh * 4 + c : (c < 8 ? 32 + kh * 4 + (c - 4) : 64 + h * 4 + (c - 8));
}

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_x = get_common_arg_val<uint32_t>(0), a_cs = get_common_arg_val<uint32_t>(1),
                   a_cw = get_common_arg_val<uint32_t>(2), a_cst = get_common_arg_val<uint32_t>(3),
                   a_adt = get_common_arg_val<uint32_t>(4), a_nw = get_common_arg_val<uint32_t>(5),
                   a_S = get_common_arg_val<uint32_t>(6), B = get_common_arg_val<uint32_t>(7);
    const uint32_t h = get_arg_val<uint32_t>(0), sx = get_arg_val<uint32_t>(1), sy = get_arg_val<uint32_t>(2);
    const uint32_t kh = h / 2;
    cb_reserve_back(cb_cst, 76);
    read_pages(a_cst, cb_cst, 0, 0, 76, 1);
    cb_reserve_back(cb_x, gdn::NX);
    read_pages(a_x, cb_x, 0, kh * 4, 4, 1);
    read_pages(a_x, cb_x, 4, 32 + kh * 4, 4, 1);
    read_pages(a_x, cb_x, 8, 64 + h * 4, 4, 1);
    read_pages(a_x, cb_x, 12, 128 + h * 4, 4, 1);
    read_pages(a_x, cb_x, 16, 192, 1, 1);
    cb_reserve_back(cb_cs, 3 * gdn::NC);
    cb_reserve_back(cb_cw, 4 * gdn::NC);
    for (uint32_t c = 0; c < gdn::NC; c++) {
        const uint32_t ch = ch_tile(c, h);
        for (uint32_t i = 0; i < 3; i++) {
            read_pages(a_cs, cb_cs, i * gdn::NC + c, i * 128 + ch, 1, 1);
        }
        for (uint32_t i = 0; i < 4; i++) {
            read_pages(a_cw, cb_cw, i * gdn::NC + c, i * 128 + ch, 1, 1);
        }
    }
    cb_reserve_back(cb_adt, 2);
    read_pages(a_adt, cb_adt, 0, 0, 2, 1);
    cb_reserve_back(cb_nw, 4);
    read_pages(a_nw, cb_nw, 0, 0, 4, 1);
    noc_async_read_barrier();
    if (h & 1) {
        // conv state of the shared q/k channels was read: the even sibling may overwrite it
        noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(SEM_CS)), 1);
    }
    cb_push_back(cb_cst, 76);
    cb_push_back(cb_x, gdn::NX);
    cb_push_back(cb_cs, 3 * gdn::NC);
    cb_push_back(cb_cw, 4 * gdn::NC);
    cb_push_back(cb_adt, 2);
    cb_push_back(cb_nw, 4);
    for (uint32_t b = 0; b < B; b++) {
        cb_reserve_back(cb_S, 16);
        read_pages(a_S, cb_S, 0, (b * 16 + h) * 16, 16, 1);
        noc_async_read_barrier();
        cb_push_back(cb_S, 16);
    }
    noc_async_atomic_barrier();
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t a_cs = get_common_arg_val<uint32_t>(1), a_S = get_common_arg_val<uint32_t>(6),
                   B = get_common_arg_val<uint32_t>(7), a_out = get_common_arg_val<uint32_t>(8);
    const uint32_t h = get_arg_val<uint32_t>(0);
    // conv state shift: tap0 <- old tap1, tap1 <- old tap2, tap2 <- x. Odd heads own only their v channels.
    cb_wait_front(cb_y, gdn::NC);
    if (!(h & 1)) {
        wait_sem(get_semaphore(SEM_CS), 1);
    }
    for (uint32_t c = (h & 1) ? 8 : 0; c < gdn::NC; c++) {
        const uint32_t ch = ch_tile(c, h);
        write_pages(a_cs, cb_cs, 1 * gdn::NC + c, 0 * 128 + ch, 1, 1);
        write_pages(a_cs, cb_cs, 2 * gdn::NC + c, 1 * 128 + ch, 1, 1);
        write_pages(a_cs, cb_x, c, 2 * 128 + ch, 1, 1);
    }
    for (uint32_t b = 0; b < B; b++) {
        cb_wait_front(cb_sn, 16);
        write_pages(a_S, cb_sn, 0, (b * 16 + h) * 16, 16, 1);
        noc_async_write_barrier();
        cb_pop_front(cb_sn, 16);
    }
    cb_wait_front(cb_out, 4);
    write_pages(a_out, cb_out, 0, h * 4, 4, 1);
    noc_async_write_barrier();
#elif defined(COMPILE_FOR_TRISC)
    const uint32_t eps_bits = get_common_arg_val<uint32_t>(0), B = get_common_arg_val<uint32_t>(1);
    const uint32_t h = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_cs, cb_cw, cb_y);
    gdn::conv<cb_x, cb_cs, cb_cw, cb_y>();
    gdn::qk_norm<cb_y, cb_cst, cb_sq, cb_rn, cb_qk>(eps_bits);
    gdn::gates<cb_x, cb_adt, cb_cst, cb_t, cb_gb>(h);
    cb_wait_front(cb_qk, 8);
    cb_wait_front(cb_y, gdn::NC);
    cb_wait_front(cb_gb, 2);
    for (uint32_t b = 0; b < B; b++) {
        gdn::user_step<
            cb_qk,
            cb_y,
            cb_cst,
            cb_gb,
            cb_qkv0,
            cb_t1,
            cb_sc,
            cb_S,
            cb_sv,
            cb_vr,
            cb_u,
            cb_kc,
            cb_sn,
            cb_snv,
            cb_o0,
            cb_O>(b, b == 0);
    }
    gdn::out_norm<cb_O, cb_x, cb_cst, cb_sq, cb_rn, cb_nw, cb_tmp, cb_out>(eps_bits);
#endif
}
