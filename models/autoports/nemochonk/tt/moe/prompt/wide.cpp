// SPDX-License-Identifier: Apache-2.0
// Parallel per-row processing: dual wide readers, weighted expert sum,
// TP4 latent normalization and shared+routed three-stream residual update.
#include "../../gdp/connection/wide.hpp"
#include "weighted.hpp"
#ifdef NEMO_ROUTED_RMS
#include "../../kernels/routed_rms.hpp"
#endif
#if defined(NEMO_FEED) || defined(NEMO_STAGE_SHARED)
#include "api/compute/tilize.h"
#endif

namespace {
constexpr uint32_t latent = 17, gamma_latent = 16, normed = 15, expanded = 14;

void normalize_latent(uint32_t row) {
#ifndef NEMO_ROUTED_RMS
#ifdef NEMO_DISTINCT_RMS
    // CB8 is configured for SFPU reduction in the shortcut. The
    // 768-element latent reduction feeds SrcA instead.
    constexpr uint32_t latent_sq = 22;
#else
    constexpr uint32_t latent_sq = squares;
#endif
    compute_kernel_hw_startup(received, received, latent);
    cb_reserve_back(latent, 1);
#else
    compute_kernel_hw_startup(received, received, normed);
    cb_reserve_back(normed, 1);
#endif
    tile_regs_acquire();
    copy_init(received);
    for (uint32_t r = 0; r < 4; ++r) {
        copy_tile(received, row * 16 + r * 4 + 3, r);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
#ifdef NEMO_ROUTED_RMS
    normalize_routed_sum();
    emit(normed, 1);
    cb_push_back(normed, 1);
#else
    emit(latent, 1);
    cb_push_back(latent, 1);
    cb_wait_front(latent, 1);
    cb_reserve_back(latent_sq, 1);
    tile_regs_acquire();
    mul_init(latent, latent);
    mul_tiles(latent, latent, 0, 0, 0);
    emit(latent_sq, 1);
    cb_push_back(latent_sq, 1);
    cb_wait_front(latent_sq, 1);
    cb_reserve_back(inv, 1);
    compute_kernel_hw_startup(latent_sq, scaler, inv);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(latent_sq, scaler, inv);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(latent_sq, scaler, 0, 0, 0);
    reduce_uninit(latent_sq);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3aaaaaab);
    add_unary_tile(0, 0x3727c5ac);
    rsqrt_tile_init();
    rsqrt_tile(0);
    emit(inv, 1);
    cb_push_back(inv, 1);
    cb_pop_front(latent_sq, 1);
    cb_wait_front(inv, 1);
    cb_reserve_back(normed, 1);
    compute_kernel_hw_startup(latent, inv, normed);
    tile_regs_acquire();
    mul_bcast_scalar_init(latent, inv);
    mul_tiles_bcast_scalar(latent, inv, 0, 0, 0);
    copy_init(gamma_latent);
    copy_tile(gamma_latent, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    emit(normed, 1);
    cb_push_back(normed, 1);
    cb_pop_front(inv, 1);
    cb_pop_front(latent, 1);
#endif
}
}  // namespace
#ifdef NEMO_FOURTH_START
#include "fourth_compute.hpp"
#endif
void kernel_main() {
    const auto count = get_arg_val<uint32_t>(9);
    cb_wait_front(scaler, 1);
#ifdef NEMO_SIDE_SHORTCUT
    constexpr uint32_t first_pass = 1;
#else
    constexpr uint32_t first_pass = 0;
#endif
#ifdef NEMO_SHORTCUT_ONLY
    constexpr uint32_t passes = 1;
#else
    constexpr uint32_t passes = 2;
#endif
    // Both sets of workers handle the input mixes. Only the original
    // helpers consume TP packets and produce the final residual.
#if NEMO_EARLY_SHARED == 2 || defined(NEMO_ASSIST_INPUT)
    // The first 16 lanes have one more row than the eight helpers.
    static_assert(get_compile_time_arg_val(0) == 4096);
    constexpr auto mix_rows = 4096 / 24 + 1;
#elif defined(NEMO_TWIN_MAIN) || (defined(NEMO_EARLY_SHARED) && defined(NEMO_SHORTCUT_ONLY))
    const auto mix_rows = (count + 1) / 2;
#elif defined(NEMO_TWIN_SPARE)
    const auto mix_rows = count / 2;
#else
    const auto mix_rows = count;
#endif
    for (uint32_t pass = first_pass; pass < passes; ++pass) {
        cb_wait_front(gamma_w, 3);
        for (uint32_t i = 0; i < mix_rows; ++i) {
            if (pass == 0) {
                mix<10>();
            } else {
                mix<>();
            }
        }
        cb_pop_front(gamma_w, 3);
    }
#if defined(NEMO_SHORTCUT_ONLY) || defined(NEMO_TWIN_SPARE)
#if defined(NEMO_FEED) || defined(NEMO_STAGE_SHARED)
#ifdef NEMO_STAGE_SHARED
    constexpr uint32_t panels = (NEMO_STAGE_SHARED + 31) / 32;
#else
    uint32_t panels;
    UNPACK(panels = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(panels = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(panels = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#endif
    if (panels) {
        compute_kernel_hw_startup(25, 25, 27);
        fast_tilize_init_with_dt<true>(25, 6, 27);
        for (uint32_t i = 0; i < panels; ++i) {
            cb_wait_front(25, 6);
            cb_reserve_back(27, 6);
            fast_tilize_block<true>(25, 6, 27);
            cb_push_back(27, 6);
            cb_pop_front(25, 6);
        }
        fast_tilize_uninit<true>(25, 27, 6);
    }
#endif
#ifdef NEMO_FOURTH_START
    if (get_arg_val<uint32_t>(16) < 8) {
        fourth::compute<24>();
    } else {
        fourth::compute<32>();
    }
#endif
    return;
#endif
#ifndef NEMO_STREAM_TAIL
    for (uint32_t i = 0; i < count; ++i) {
        sum_projections();
    }
#endif
    cb_wait_front(gamma_latent, 1);
    constexpr uint32_t panel = NEMO_MOE_WINDOW / 16;
#ifdef NEMO_PAIR_TAIL
    // Two adjacent windows occupy exactly one turn of CB4. Normalize
    // the second while expansion consumes the first.
    constexpr uint32_t group = 2 * panel;
#else
    constexpr uint32_t group = panel;
#endif
    for (uint32_t base = 0; base < count; base += group) {
        const uint32_t window = count - base < group ? count - base : group;
#if defined(NEMO_STREAM_TAIL) && !defined(NEMO_OVERLAP_SUM)
        for (uint32_t i = 0; i < window; ++i) {
            sum_projections();
        }
#endif
#ifdef NEMO_MOE_HALF_RECEIVE
        static_assert(panel == 8 && group == panel);
        // Wait cumulatively for 4 then 8 rows. The CB4 read pointer
        // only advances inside combine(), in the original order.
        constexpr uint32_t arrival = 4;
        for (uint32_t start = 0; start < window; start += arrival) {
            const uint32_t end = start + arrival < window ? start + arrival : window;
#else
        for (uint32_t start = 0; start < window; start += panel) {
            const uint32_t end = start + panel < window ? start + panel : window;
#endif
            cb_wait_front(received, 16 * end);
            for (uint32_t i = start; i < end; ++i) {
                normalize_latent(i);
            }
        }
        compute_kernel_hw_startup(received, res, out);
        for (uint32_t i = 0; i < window; ++i) {
            cb_wait_front(expanded, 3);
            combine<true>();
            cb_pop_front(expanded, 3);
        }
    }
    cb_pop_front(gamma_latent, 1);
    cb_pop_front(scaler, 1);
}
