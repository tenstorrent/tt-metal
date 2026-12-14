// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Task 1874 fixture for control (a), not a production kernel. A multi-merge sum state
// l' = a * l + sum_e(exp_e) on one core, with compile-time fp32_dest_acc_en off:
//   MODE 0: bf16 state buffers, FPU rescale (what the ring op does today)
//   MODE 2: Float32 state buffers with the default unpack, FPU rescale (storage only)
//   MODE 1: Float32 state buffers unpacked to DST, SFPU rescale inside the run-time
//           enable_fp32_dest_acc() / disable_fp32_dest_acc() bracket
// EXPB 1 (MODE 1 only) also runs the exp accumulation inside the bracket.
// Input pages (c_0 Float32, c_1 bf16, same count): [check, M * (E exp + 1 factor), check].
// Output pages (c_16 Float32): [copy, add, round trip, state_0..state_{M-1}, copy, add].

#include <cstdint>
#include <type_traits>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"

using namespace ckernel;

constexpr uint32_t MODE = get_compile_time_arg_val(0);
constexpr uint32_t M = get_compile_time_arg_val(1);
constexpr uint32_t E = get_compile_time_arg_val(2);
constexpr uint32_t EXPB = get_compile_time_arg_val(3);

constexpr uint32_t cb_x = 0;
constexpr uint32_t cb_b = 1;
constexpr uint32_t cb_sa = 2;
constexpr uint32_t cb_sb = 3;
constexpr uint32_t cb_out = 16;

constexpr bool BR = (MODE == 1);   // arithmetic inside the fp32 bracket
constexpr bool RAW = (MODE != 0);  // Float32 state: dump the stored page as it is

// The host table gives Float16_b as the packer source of every buffer when fp32_dest_acc_en is
// off at compile time. Inside the bracket DST is 32 bit, so the packer is told so here.
#ifdef TRISC_PACK
inline void fx_pack_fp32_src_impl(uint32_t cb) {
    const uint32_t id = get_output_id(cb);
    using fmt_t = std::remove_cv_t<std::remove_reference_t<decltype(pack_src_format[0])>>;
    _llk_pack_reconfig_data_format_<true>(
        static_cast<fmt_t>(DataFormat::Float32),
        pack_dst_format[id],
        get_local_cb_interface(id).fifo_page_size,
        get_output_tile_c_dim(id),
        get_output_num_faces(id),
        false);
}
#endif
ALWI void fx_pack_fp32_src(uint32_t cb) { PACK((fx_pack_fp32_src_impl(cb))); }

ALWI void fx_bracket_off(uint32_t pack_cb) {
    disable_fp32_dest_acc();
    pack_reconfig_data_format<false, false>(pack_cb);
    pack_reconfig_l1_acc(0);
}

// The *_init calls go through the kernel-state tracker, which knows nothing of the bracket, so each helper
// sets the operand formats itself after its init.
// tile 0 of icb through the 16-bit DST to the reserved page of ocb
ALWI void fx_copy16(uint32_t icb, uint32_t ocb, bool l1_acc) {
    copy_init<false>(icb);
    reconfig_data_format_srca<false>(icb);
    pack_reconfig_data_format<false, false>(ocb);
    pack_reconfig_l1_acc(l1_acc ? 1 : 0);
    tile_regs_acquire();
    copy_tile<false>(icb, 0, 0);
    tile_regs_commit<false>();
    tile_regs_wait();
    pack_tile<true, false>(0, ocb, 0);
    tile_regs_release<false>();
    pack_reconfig_l1_acc(0);
}

// the same through the 32-bit DST; only inside the bracket
ALWI void fx_copy32(uint32_t icb, uint32_t ocb, bool l1_acc) {
    copy_init<true>(icb);
    reconfig_data_format_srca<true>(icb);
    fx_pack_fp32_src(ocb);
    pack_reconfig_l1_acc(l1_acc ? 1 : 0);
    tile_regs_acquire();
    copy_tile<true>(icb, 0, 0);
    tile_regs_commit<true>();
    tile_regs_wait();
    pack_tile<true, true>(0, ocb, 0);
    tile_regs_release<true>();
    pack_reconfig_l1_acc(0);
}

// cur += prev * fac on the FPU, 16-bit DST, packer L1 accumulation (the ring op's SALAD form)
ALWI void fx_rescale16(uint32_t prev, uint32_t fac, uint32_t cur) {
    mul_init(prev, fac);
    reconfig_data_format_srca<false>(prev);
    reconfig_data_format_srcb<false>(fac);
    pack_reconfig_data_format<false, false>(cur);
    pack_reconfig_l1_acc(1);
    tile_regs_acquire();
    mul_tiles(prev, fac, 0, 0, 0);
    tile_regs_commit<false>();
    tile_regs_wait();
    pack_tile<true, false>(0, cur, 0);
    tile_regs_release<false>();
    pack_reconfig_l1_acc(0);
}

// cur += prev * fac on the SFPU in the 32-bit DST; only inside the bracket
ALWI void fx_rescale32(uint32_t prev, uint32_t fac, uint32_t cur) {
    fx_pack_fp32_src(cur);
    pack_reconfig_l1_acc(1);
    tile_regs_acquire();
    copy_init<true>(prev);
    reconfig_data_format_srca<true>(prev);
    copy_tile<true>(prev, 0, 0);
    copy_init<true>(fac);
    reconfig_data_format_srca<true>(fac);
    copy_tile<true>(fac, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile<true>(0, 1, 0);
    tile_regs_commit<true>();
    tile_regs_wait();
    pack_tile<true, true>(0, cur, 0);
    tile_regs_release<true>();
    pack_reconfig_l1_acc(0);
}

// a bf16 copy and an FPU add of the front page of cb_b: two pages of cb_out
ALWI void fx_check16() {
    cb_reserve_back(cb_out, 1);
    fx_copy16(cb_b, cb_out, false);
    cb_push_back(cb_out, 1);

    cb_reserve_back(cb_out, 1);
    add_init(cb_b, cb_b);
    reconfig_data_format_srca<false>(cb_b);
    reconfig_data_format_srcb<false>(cb_b);
    pack_reconfig_data_format<false, false>(cb_out);
    pack_reconfig_l1_acc(0);
    tile_regs_acquire();
    add_tiles(cb_b, cb_b, 0, 0, 0);
    tile_regs_commit<false>();
    tile_regs_wait();
    pack_tile<true, false>(0, cb_out, 0);
    tile_regs_release<false>();
    cb_push_back(cb_out, 1);
}

// pack thread only: the page just packed to src_cb (reserved, not pushed) copied word for
// word to the reserved page of dst_cb
#ifdef TRISC_PACK
inline void fx_raw_page(uint32_t src_cb, uint32_t dst_cb, uint32_t nbytes) {
    tensix_sync();
    const volatile uint32_t* s =
        reinterpret_cast<const volatile uint32_t*>(get_local_cb_interface(src_cb).fifo_wr_ptr << cb_addr_shift);
    volatile uint32_t* d =
        reinterpret_cast<volatile uint32_t*>(get_local_cb_interface(dst_cb).fifo_wr_ptr << cb_addr_shift);
    for (uint32_t i = 0; i < nbytes / 4; i++) {
        d[i] = s[i];
    }
}
#endif

void kernel_main() {
    compute_kernel_hw_startup(cb_b, cb_b, cb_out);

    // page 0: checks on the 16-bit path before any bracket, then the Float32 round trip
    cb_wait_front(cb_x, 1);
    cb_wait_front(cb_b, 1);
    fx_check16();
    cb_reserve_back(cb_out, 1);
    if (BR) {
        enable_fp32_dest_acc();
        fx_copy32(cb_x, cb_out, false);
        fx_bracket_off(cb_out);
    } else {
        fx_copy16(cb_x, cb_out, false);
    }
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_x, 1);
    cb_pop_front(cb_b, 1);

    for (uint32_t m = 0; m < M; m++) {
        const uint32_t cur = (m & 1) ? cb_sb : cb_sa;
        const uint32_t prev = (m & 1) ? cb_sa : cb_sb;
        cb_reserve_back(cur, 1);

        if (BR && EXPB) {
            enable_fp32_dest_acc();
        }
        for (uint32_t e = 0; e < E; e++) {
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_b, 1);
            if (BR && EXPB) {
                fx_copy32(cb_b, cur, e > 0);
            } else {
                fx_copy16(cb_b, cur, e > 0);
            }
            cb_pop_front(cb_x, 1);
            cb_pop_front(cb_b, 1);
        }
        if (BR && EXPB) {
            fx_bracket_off(cur);
        }

        // the factor page (unused in merge 0)
        cb_wait_front(cb_x, 1);
        cb_wait_front(cb_b, 1);
        if (m > 0) {
            cb_wait_front(prev, 1);
            if (BR) {
                enable_fp32_dest_acc();
                fx_rescale32(prev, cb_b, cur);
                fx_bracket_off(cur);
            } else {
                fx_rescale16(prev, cb_b, cur);
            }
        }
        cb_pop_front(cb_x, 1);
        cb_pop_front(cb_b, 1);

        if (RAW) {
            cb_reserve_back(cb_out, 1);
            PACK((fx_raw_page(cur, cb_out, 4096)));
            cb_push_back(cb_out, 1);
        }
        cb_push_back(cur, 1);
        if (!RAW) {
            cb_wait_front(cur, 1);
            cb_reserve_back(cb_out, 1);
            fx_copy16(cur, cb_out, false);
            cb_push_back(cb_out, 1);
        }
        if (m > 0) {
            cb_pop_front(prev, 1);
        }
    }

    // last page: the same checks after every bracket
    cb_wait_front(cb_x, 1);
    cb_wait_front(cb_b, 1);
    fx_check16();
    cb_pop_front(cb_x, 1);
    cb_pop_front(cb_b, 1);
}
