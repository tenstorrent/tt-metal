// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC sublayer boundary in one op (mhc_boundary.mhc_boundary), reader. Feeds compute_mhc_boundary.cpp's
// stages in its order, per iteration i of the group's rows (r(i) = j + i J):
//   P(i)      reader_mhc_post_stats.cpp's unit: the coefficient column tiles of h_res / h_post (CB_COL), the N stream
//             tiles and y of the chunk's columns (CB_X / CB_Y). Once: phi's chunk (CB_PHI) and the coefficient
//             constants (CB_CC).
//   C(i - 1)  leader: waits until the NQ chunks' partials have landed in CB_GP (sem GP), pushes them.
//   M(i - 2)  waits for the row's h_pre | h_post tile from its leader (ring slot (i - 2) % 3 of CB_HPRE, sem HP),
//             turns columns 0 .. N - 1 into column tiles (coefficient in column 0) in CB_PCOL.
//   S(i - 3)  leader: waits until the CT gathered pre-mix tiles have landed in CB_GX (sem GX), pushes them.
//   A(i - 4)  waits for the row's rs tile in its CB_RS slot (sem RS), pushes it; the row's modality flag (CB_FLAG)
//             and per column the weight tile (CB_W) as reader_norm_apply.cpp.
// Cross-core arrivals are counted by monotonic semaphores (never reset: one launch's counts start at 0); each wait is
// on work of an earlier iteration of every group core (compute_mhc_boundary.cpp), so the waits cannot cycle.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"
#include "work_split.hpp"
#include "row_runs.hpp"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t FP = 4096;  // fp32 tile bytes
// mask / weight scratch slots (fp32 tiles) in CB_MRAW
constexpr uint32_t S_MASK = 0, S_W = 3, S_ZERO = 6, S_COUNT = 7;
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t comb_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t post_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t phi_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t cc_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t wb_addr = get_common_arg_val<uint32_t>(6);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_y = get_compile_time_arg_val(1);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(2);
    constexpr uint32_t cb_col = get_compile_time_arg_val(3);
    constexpr uint32_t cb_phi = get_compile_time_arg_val(4);
    constexpr uint32_t N = get_compile_time_arg_val(5);
    constexpr uint32_t CT = get_compile_time_arg_val(6);  // column tiles of one stream
    constexpr uint32_t CC = get_compile_time_arg_val(7);
    constexpr uint32_t WT = get_compile_time_arg_val(8);
    constexpr uint32_t RT = get_compile_time_arg_val(9);
    constexpr uint32_t J = get_compile_time_arg_val(10);
    constexpr uint32_t POST_OFF = get_compile_time_arg_val(11);
    constexpr uint32_t NQ = get_compile_time_arg_val(12);
    constexpr uint32_t cb_cc = get_compile_time_arg_val(13);
    constexpr uint32_t NC = get_compile_time_arg_val(14);
    constexpr uint32_t cb_gp = get_compile_time_arg_val(15);
    constexpr uint32_t cb_hpre = get_compile_time_arg_val(16);
    constexpr uint32_t cb_pcol = get_compile_time_arg_val(17);
    constexpr uint32_t cb_gx = get_compile_time_arg_val(18);
    constexpr uint32_t cb_rs = get_compile_time_arg_val(19);
    constexpr uint32_t cb_flag = get_compile_time_arg_val(20);
    constexpr uint32_t cb_w = get_compile_time_arg_val(21);
    constexpr uint32_t cb_mraw = get_compile_time_arg_val(22);
    constexpr uint32_t M = get_compile_time_arg_val(23);    // the norm's modalities (1 without masks)
    constexpr uint32_t RTM = get_compile_time_arg_val(24);  // row tiles of the masks
    constexpr bool has_masks = get_compile_time_arg_val(25) != 0;
    constexpr uint32_t SEM_GP = get_compile_time_arg_val(26);
    constexpr uint32_t SEM_GX = get_compile_time_arg_val(27);
    constexpr uint32_t SEM_HP = get_compile_time_arg_val(28);  // 3 consecutive ids
    constexpr uint32_t SEM_RS = get_compile_time_arg_val(29);  // 3 consecutive ids
    constexpr auto x_args = TensorAccessorArgs<30>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<comb_args.next_compile_time_args_offset()>();
    constexpr auto phi_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr auto cc_args = TensorAccessorArgs<phi_args.next_compile_time_args_offset()>();
    constexpr auto wb_args = TensorAccessorArgs<cc_args.next_compile_time_args_offset()>();
    constexpr auto m0_args = TensorAccessorArgs<wb_args.next_compile_time_args_offset()>();
    constexpr auto m1_args = TensorAccessorArgs<m0_args.next_compile_time_args_offset()>();
    constexpr auto m2_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();
    constexpr uint32_t N_COMB = N * N;
    constexpr uint32_t N_COEF = N_COMB + N;
    constexpr uint32_t U = 1 + WT;

    const uint32_t core_i = core_index();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;
    const uint32_t rows = RT > j ? (RT - j + J - 1) / J : 0;

    const uint32_t x_page = get_local_cb_interface(cb_x).fifo_page_size;
    const uint32_t y_page = get_local_cb_interface(cb_y).fifo_page_size;
    const uint32_t raw_page = get_local_cb_interface(cb_raw).fifo_page_size;
    const uint32_t col_page = get_local_cb_interface(cb_col).fifo_page_size;
    const uint32_t phi_page = get_local_cb_interface(cb_phi).fifo_page_size;
    const uint32_t hpre_page = get_local_cb_interface(cb_hpre).fifo_page_size;
    const uint32_t pcol_page = get_local_cb_interface(cb_pcol).fifo_page_size;

    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_y = TensorAccessor(y_args, y_addr);
    const auto s_comb = TensorAccessor(comb_args, comb_addr);
    const auto s_post = TensorAccessor(post_args, post_addr);
    const auto s_phi = TensorAccessor(phi_args, phi_addr);
    const auto s_cc = TensorAccessor(cc_args, cc_addr);
    const auto s_wb = TensorAccessor(wb_args, wb_addr);
    const auto s_m0 = TensorAccessor(m0_args, get_common_arg_val<uint32_t>(7));
    const auto s_m1 = TensorAccessor(m1_args, get_common_arg_val<uint32_t>(8));
    const auto s_m2 = TensorAccessor(m2_args, get_common_arg_val<uint32_t>(9));

    Noc noc;
    CircularBuffer cbx(cb_x), cby(cb_y), cbraw(cb_raw), cbcol(cb_col), cbphi(cb_phi), cbcc(cb_cc), cbgp(cb_gp),
        cbhpre(cb_hpre), cbpcol(cb_pcol), cbgx(cb_gx), cbrs(cb_rs), cbflag(cb_flag), cbw(cb_w), cbmraw(cb_mraw);

    // once: phi's chunk in the compute kernel's order (o, cl, w), the coefficient constants
    cbphi.reserve_back(N * CC * WT);
    for (uint32_t o = 0; o < N; ++o) {
        for (uint32_t cl = 0; cl < CC; ++cl) {
            for (uint32_t w = 0; w < WT; ++w) {
                noc.async_read(s_phi, cbphi, phi_page, {.page_id = (o * CT + q * CC + cl) * WT + w},
                               {.offset_bytes = ((o * CC + cl) * WT + w) * phi_page});
            }
        }
    }
    cbcc.reserve_back(NC);
    for (uint32_t i = 0; i < NC; ++i) {
        noc.async_read(s_cc, cbcc, FP, {.page_id = i}, {.offset_bytes = i * FP});
    }
    noc.async_read_barrier();
    cbphi.push_back(N * CC * WT);
    cbcc.push_back(NC);

    // private scratch (reserved once, never pushed): the raw coefficient tiles, the h_pre ring (written by the
    // leaders), the mask / weight tiles
    cbraw.reserve_back(2);
    const uint32_t raw_base = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint16_t* comb_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base);
    volatile tt_l1_ptr uint16_t* post_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base + raw_page);
    cbhpre.reserve_back(3);
    const uint32_t hpre_base = get_write_ptr(cb_hpre);
    cbmraw.reserve_back(S_COUNT);
    const uint32_t mraw = get_write_ptr(cb_mraw);
    {
        volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mraw + S_ZERO * FP);
        for (uint32_t i = 0; i < 1024; ++i) {
            zero[i] = 0;
        }
    }
    const uint64_t zero_noc = get_noc_addr(mraw + S_ZERO * FP);
    // the column-tile CBs: columns other than 0 zero once (written per row in column 0 only)
    cbcol.reserve_back(N_COEF);
    noc.async_write_zeros(cbcol, N_COEF * col_page);
    cbpcol.reserve_back(N);
    noc.async_write_zeros(cbpcol, N * pcol_page);
    noc.write_zeros_l1_barrier();

    volatile tt_l1_ptr uint32_t* sem_gp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GP));
    volatile tt_l1_ptr uint32_t* sem_gx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GX));
    uint32_t led_c = 0, led_s = 0;  // rows led so far (C, S)

    uint8_t code[32] = {0};
    RowRuns rr;
    rr.n = 0;
    for (uint32_t i = 0; i < rows + 4; ++i) {
        DeviceZoneScopedN("MBR-IT");
        // ---- P(i)
        if (i < rows) {
            const uint32_t r = j + i * J;
            noc.async_read(s_comb, cbraw, raw_page, {.page_id = r}, {.offset_bytes = 0});
            noc.async_read(s_post, cbraw, raw_page, {.page_id = r}, {.offset_bytes = raw_page});
            noc.async_read_barrier();
            cbcol.reserve_back(N_COEF);
            const uint32_t col_base = get_write_ptr(cb_col);
            for (uint32_t k = 0; k < N_COEF; ++k) {
                volatile tt_l1_ptr uint16_t* src = (k < N_COMB) ? comb_w : post_w;
                const uint32_t kc = (k < N_COMB) ? k : k - N_COMB + POST_OFF;
                volatile tt_l1_ptr uint16_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(col_base + k * col_page);
                for (uint32_t t = 0; t < 32; ++t) {
                    dst[tile_word(t, 0)] = src[tile_word(t, kc)];
                }
            }
            cbcol.push_back(N_COEF);
            cbx.reserve_back(CC * N);
            cby.reserve_back(CC);
            for (uint32_t cl = 0; cl < CC; ++cl) {
                const uint32_t c = q * CC + cl;
                for (uint32_t s = 0; s < N; ++s) {
                    noc.async_read(s_x, cbx, x_page, {.page_id = (r * N + s) * CT + c},
                                   {.offset_bytes = (cl * N + s) * x_page});
                }
                noc.async_read(s_y, cby, y_page, {.page_id = r * CT + c}, {.offset_bytes = cl * y_page});
            }
            noc.async_read_barrier();
            cbx.push_back(CC * N);
            cby.push_back(CC);
        }
        // ---- C(i - 1): the gathered partials
        if (i >= 1 && i - 1 < rows && (i - 1) % NQ == q) {
            ++led_c;
            cbgp.reserve_back(NQ * U);
            noc_semaphore_wait_min(sem_gp, NQ * led_c);
            cbgp.push_back(NQ * U);
        }
        // ---- M(i - 2): h_pre as column tiles
        if (i >= 2 && i - 2 < rows) {
            const uint32_t m = i - 2, slot = m % 3;
            volatile tt_l1_ptr uint32_t* sem_hp =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_HP + slot));
            noc_semaphore_wait_min(sem_hp, m / 3 + 1);
            volatile tt_l1_ptr uint16_t* hp =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hpre_base + slot * hpre_page);
            cbpcol.reserve_back(N);
            const uint32_t pcol_base = get_write_ptr(cb_pcol);
            for (uint32_t k = 0; k < N; ++k) {
                volatile tt_l1_ptr uint16_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pcol_base + k * pcol_page);
                for (uint32_t t = 0; t < 32; ++t) {
                    dst[tile_word(t, 0)] = hp[tile_word(t, k)];
                }
            }
            cbpcol.push_back(N);
        }
        // ---- S(i - 3): the gathered pre-mix row
        if (i >= 3 && i - 3 < rows && (i - 3) % NQ == q) {
            ++led_s;
            cbgx.reserve_back(CT);
            noc_semaphore_wait_min(sem_gx, NQ * led_s);
            cbgx.push_back(CT);
        }
        // ---- A(i - 4): rs, the modality flag, the weights
        if (i >= 4 && i - 4 < rows) {
            const uint32_t m = i - 4, slot = m % 3, r = j + m * J;
            uint32_t ucode = 0;  // < M: every row modality ucode; M: no row has a modality; 0xFF: mixed
            if constexpr (has_masks) {
                const uint32_t rm = r % RTM;
                noc.async_read(s_m0, cbmraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 0) * FP});
                if constexpr (M > 1) {
                    noc.async_read(s_m1, cbmraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 1) * FP});
                }
                if constexpr (M > 2) {
                    noc.async_read(s_m2, cbmraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 2) * FP});
                }
                noc.async_read_barrier();
                for (uint32_t t = 0; t < 32; ++t) {
                    uint8_t cd = M;
                    for (uint32_t k = 0; k < M; ++k) {
                        volatile tt_l1_ptr uint32_t* mk =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mraw + (S_MASK + k) * FP);
                        if ((mk[tile_word(t, 0)] & 0x7FFFFFFFu) != 0) {
                            cd = k;
                        }
                    }
                    code[t] = cd;
                }
                ucode = code[0];
                for (uint32_t t = 1; t < 32; ++t) {
                    if (code[t] != ucode) {
                        ucode = 0xFF;
                    }
                }
                if (ucode == 0xFF) {
                    make_row_runs(code, rr);
                }
            }
            cbrs.reserve_back(1);  // slot m % 3 of the ring: where the leader wrote this row's rs
            volatile tt_l1_ptr uint32_t* sem_rs =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_RS + slot));
            noc_semaphore_wait_min(sem_rs, m / 3 + 1);
            cbrs.push_back(1);
            cbflag.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_flag)) = ucode == 0xFF ? 1 : 0;
            cbflag.push_back(1);
            for (uint32_t cl = 0; cl < CC; ++cl) {
                const uint32_t c = q * CC + cl;
                cbw.reserve_back(1);
                const uint32_t w_dst = get_write_ptr(cb_w);
                if (ucode < M) {
                    noc_async_read(s_wb.get_noc_addr(ucode * CT + c, 0), w_dst, 64);
                    noc_async_read(s_wb.get_noc_addr(ucode * CT + c, 1024), w_dst + 1024, 64);
                } else if (ucode == M) {
                    noc_async_read(zero_noc, w_dst, 64);
                    noc_async_read(zero_noc, w_dst + 1024, 64);
                } else {
                    for (uint32_t k = 0; k < M; ++k) {
                        noc.async_read(s_wb, cbmraw, FP, {.page_id = k * CT + c}, {.offset_bytes = (S_W + k) * FP});
                    }
                    noc.async_read_barrier();
                    for (uint32_t n = 0; n < rr.n; ++n) {
                        const uint32_t k = rr.code[n];
                        const uint32_t src = k < M ? mraw + (S_W + k) * FP : mraw + S_ZERO * FP;
                        copy_row_run<64>(src, w_dst, rr.start[n], rr.end[n]);
                    }
                }
                noc_async_read_barrier();
                cbw.push_back(1);
            }
        }
    }
}
