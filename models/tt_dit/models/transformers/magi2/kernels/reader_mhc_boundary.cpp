// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC sublayer boundary in one op (mhc_boundary.mhc_boundary), reader. Feeds compute_mhc_boundary.cpp's
// stages in its order, per iteration i of the group's rows (r(i) = j + i J):
//   P(i)      WT > 1 (an M-modality mHC norm): the rows' modality masks as WT fp32 tiles (column 0, from the row
//             codes; zero elsewhere) into CB_SEL for the projection's selection (mhc_coef(masks=...)).
//             The row's N + 1 compact coefficient tiles (hc pages r (N + 1) ..., mhc_compact's layout) in CB_COL:
//             read from DRAM once per group by core i % NQ (the row's leader) at the start of iteration i - 1 (row 0
//             in iteration 0), into its own CB_COL slot i % COL_SLOTS and from there into every group core's same
//             slot, then their COL semaphore of that slot + 1; here the reader waits for it. The N stream tiles and y
//             of the chunk's columns (CB_X / CB_Y). Once: phi's chunk (CB_PHI) and the
//             coefficient constants (CB_CC).
//   C(i - 1)  leader: waits until the NQ chunks' partials have landed in CB_GP (sem GP), pushes them.
//   M(i - 2)  waits for the row's compact h_pre tile from its leader (ring slot (i - 2) % 3 of CB_HPRE, sem HP),
//             copies it into CB_PCOL.
//   S(i - 3)  leader: waits until the CT gathered pre-mix tiles have landed in CB_GX (sem GX), pushes them.
//   A(i - 4)  waits for the row's rs tile in its CB_RS slot (sem RS), pushes it; the row's modality flag (CB_FLAG,
//             from the row codes of mhc_row_codes) and per column the weight tile (CB_W) as reader_norm_apply.cpp.
// MHC_B_SK: also the Sinkhorn's column-sum / row-sum matrices (CB_SK_K) once.
// Cross-core arrivals are counted by monotonic semaphores (never reset: one launch's counts start at 0); each wait is
// on work of an earlier iteration of every group core (compute_mhc_boundary.cpp), so the waits cannot cycle (the COL
// sends of iteration i - 1 wait on nothing of iteration i).
// CB_COL slot reuse: the sender of row i + 1 (iteration i) overwrites the slot of row i + 1 - COL_SLOTS = i - 3. It has
// passed M(i - 3), whose h_pre the leader sent after summing every group core's partials of row i - 3, which each core
// packs after unpacking its CB_COL tiles of that row: rows <= i - 3 are free on every group core. So COL_SLOTS >= 4.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"
#include "work_split.hpp"
#include "row_runs.hpp"

namespace {
constexpr uint32_t FP = 4096;  // fp32 tile bytes
// mask / weight scratch slots (fp32 tiles) in CB_MRAW
constexpr uint32_t S_MASK = 0, S_W = 3, S_ZERO = 6, S_COUNT = 7;
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t hc_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t phi_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t cc_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t wb_addr = get_common_arg_val<uint32_t>(5);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_y = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sel = get_compile_time_arg_val(2);
    constexpr uint32_t SEM_COL = get_compile_time_arg_val(11);  // COL_SLOTS consecutive ids
    constexpr uint32_t COL_SLOTS = 4;                            // CB_COL: COL_SLOTS rows (mhc_boundary.py)
    constexpr uint32_t cb_col = get_compile_time_arg_val(3);
    constexpr uint32_t cb_phi = get_compile_time_arg_val(4);
    constexpr uint32_t N = get_compile_time_arg_val(5);
    constexpr uint32_t CT = get_compile_time_arg_val(6);  // column tiles of one stream
    constexpr uint32_t CC = get_compile_time_arg_val(7);
    constexpr uint32_t WT = get_compile_time_arg_val(8);
    constexpr uint32_t RT = get_compile_time_arg_val(9);
    constexpr uint32_t J = get_compile_time_arg_val(10);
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
    constexpr uint32_t RTM = get_compile_time_arg_val(24);  // row tiles of the row codes
    constexpr bool has_masks = get_compile_time_arg_val(25) != 0;
    constexpr uint32_t SEM_GP = get_compile_time_arg_val(26);
    constexpr uint32_t SEM_GX = get_compile_time_arg_val(27);
    constexpr uint32_t SEM_HP = get_compile_time_arg_val(28);  // 3 consecutive ids
    constexpr uint32_t SEM_RS = get_compile_time_arg_val(29);  // 3 consecutive ids
    constexpr auto x_args = TensorAccessorArgs<30>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto hc_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto phi_args = TensorAccessorArgs<hc_args.next_compile_time_args_offset()>();
    constexpr auto cc_args = TensorAccessorArgs<phi_args.next_compile_time_args_offset()>();
    constexpr auto wb_args = TensorAccessorArgs<cc_args.next_compile_time_args_offset()>();
    constexpr auto codes_args = TensorAccessorArgs<wb_args.next_compile_time_args_offset()>();
    constexpr uint32_t N_COL = N + 1;
    constexpr uint32_t U = 2;  // partial tiles per chunk: squares, the (selected) projection

    const uint32_t core_i = core_index();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;
    const uint32_t rows = RT > j ? (RT - j + J - 1) / J : 0;

    const uint32_t x_page = get_local_cb_interface(cb_x).fifo_page_size;
    const uint32_t y_page = get_local_cb_interface(cb_y).fifo_page_size;
    const uint32_t col_page = get_local_cb_interface(cb_col).fifo_page_size;
    const uint32_t phi_page = get_local_cb_interface(cb_phi).fifo_page_size;
    const uint32_t hpre_page = get_local_cb_interface(cb_hpre).fifo_page_size;

    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_y = TensorAccessor(y_args, y_addr);
    const auto s_hc = TensorAccessor(hc_args, hc_addr);
    const auto s_phi = TensorAccessor(phi_args, phi_addr);
    const auto s_cc = TensorAccessor(cc_args, cc_addr);
    const auto s_wb = TensorAccessor(wb_args, wb_addr);
    const auto s_codes = TensorAccessor(codes_args, get_common_arg_val<uint32_t>(6));
    const uint32_t col_base = get_write_ptr(cb_col);  // CB_COL's slots: identical on every core of the program
    // NoC coordinates of the group's cores (group core g = core g J + j of the column-major order)
    uint8_t gx[NQ], gy[NQ];
    for (uint32_t g = 0; g < NQ; ++g) {
        const uint32_t ci = g * J + j + MHC_CORE_OFF;
        const coord_t v = get_virtual_coord_from_worker_logical_coord(ci / MHC_GRID_Y, ci % MHC_GRID_Y);
        gx[g] = v.x;
        gy[g] = v.y;
    }
    // the compact coefficient tiles of row m (this core its sender) from DRAM into every group core's CB_COL slot
    auto send_col = [&](uint32_t m) {
        const uint32_t slot = m % COL_SLOTS, addr = col_base + slot * N_COL * col_page, r = j + m * J;
        for (uint32_t k = 0; k < N_COL; ++k) {
            noc_async_read(s_hc.get_noc_addr(r * N_COL + k), addr + k * col_page, col_page);
        }
        noc_async_read_barrier();
        for (uint32_t g = 0; g < NQ; ++g) {
            if (g != q) {
                noc_async_write(addr, get_noc_addr(gx[g], gy[g], addr), N_COL * col_page);
            }
        }
        noc_async_write_barrier();
        const uint32_t sem = get_semaphore(SEM_COL + slot);
        for (uint32_t g = 0; g < NQ; ++g) {
            noc_semaphore_inc(get_noc_addr(gx[g], gy[g], sem), 1);
        }
    };

    Noc noc;
    CircularBuffer cbx(cb_x), cby(cb_y), cbcol(cb_col), cbphi(cb_phi), cbcc(cb_cc), cbgp(cb_gp),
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
#ifdef MHC_B_SK
    // the leaders' Sinkhorn: the column-sum and row-sum matrices (reader_mhc_sinkhorn.cpp)
    constexpr uint32_t cb_sk_k = get_compile_time_arg_val(codes_args.next_compile_time_args_offset());
    constexpr auto col_args = TensorAccessorArgs<codes_args.next_compile_time_args_offset() + 1>();
    constexpr auto row_args = TensorAccessorArgs<col_args.next_compile_time_args_offset()>();
    CircularBuffer cbskk(cb_sk_k);
    cbskk.reserve_back(2);
    noc.async_read(TensorAccessor(col_args, get_common_arg_val<uint32_t>(7)), cbskk, FP, {.page_id = 0},
                   {.offset_bytes = 0});
    noc.async_read(TensorAccessor(row_args, get_common_arg_val<uint32_t>(8)), cbskk, FP, {.page_id = 0},
                   {.offset_bytes = FP});
#endif
    noc.async_read_barrier();
    cbphi.push_back(N * CC * WT);
    cbcc.push_back(NC);
#ifdef MHC_B_SK
    cbskk.push_back(2);
#endif

    // private scratch (reserved once, never pushed): the h_pre ring (written by the leaders), the mask / weight tiles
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

    volatile tt_l1_ptr uint32_t* sem_gp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GP));
    volatile tt_l1_ptr uint32_t* sem_gx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_GX));
    uint32_t led_c = 0, led_s = 0;  // rows led so far (C, S)

    uint8_t code[32] = {0};
    static_assert(WT == 1 || (has_masks && WT == M), "the projection's selection takes the norm's row codes");
    if constexpr (WT > 1) {
        // the mask pages are zero but for column 0 (written per row below)
        CircularBuffer cbs(cb_sel);
        cbs.reserve_back(2 * WT);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sel));
        for (uint32_t k = 0; k < 2 * WT * 1024; ++k) {
            z[k] = 0;
        }
    }
    RowRuns rr;
    rr.n = 0;
    for (uint32_t i = 0; i < rows + 4; ++i) {
        DeviceZoneScopedN("MBR-IT");
        // ---- the compact coefficient tiles of row i + 1 (and row 0) to the group
        if (i == 0 && q == 0 && rows > 0) {
            send_col(0);
        }
        if (i + 1 < rows && (i + 1) % NQ == q) {
            send_col(i + 1);
        }
        // ---- P(i)
        if (i < rows) {
            const uint32_t r = j + i * J;
            if constexpr (WT > 1) {
                // mask m of row t = 1.0 if the row's code is m (one-hot masks: mhc_row_codes' rule)
                noc_async_read(s_codes.get_noc_addr(r % RTM), mraw + S_MASK * FP, 128);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mraw + S_MASK * FP);
                CircularBuffer cbs(cb_sel);
                cbs.reserve_back(WT);
                volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sel));
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t c = cw[t], e = (t >> 4) * 512 + (t & 15) * 16;  // face 2 (t >> 4), row t & 15
                    for (uint32_t m = 0; m < WT; ++m) {
                        mk[m * 1024 + e] = c == m ? 0x3F800000u : 0u;
                    }
                }
                cbs.push_back(WT);
            }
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
            cbcol.reserve_back(N_COL);  // slot i % COL_SLOTS (every core pushes N_COL per row)
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_COL + i % COL_SLOTS)),
                i / COL_SLOTS + 1);
            noc.async_read_barrier();
            cbcol.push_back(N_COL);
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
            cbpcol.reserve_back(1);
            noc_async_read(get_noc_addr(hpre_base + slot * hpre_page), get_write_ptr(cb_pcol), hpre_page);
            noc_async_read_barrier();
            cbpcol.push_back(1);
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
                // the row tile's modality codes (mhc_row_codes: one uint32 per row)
                noc_async_read(s_codes.get_noc_addr(r % RTM), mraw + S_MASK * FP, 128);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mraw + S_MASK * FP);
                for (uint32_t t = 0; t < 32; ++t) {
                    code[t] = static_cast<uint8_t>(cw[t]);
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
    noc_async_atomic_barrier();
}
