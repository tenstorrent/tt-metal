// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC sublayer boundary in one op (mhc_boundary.mhc_boundary), writer. Per iteration i of the group's rows
// (r(i) = j + i J; the leader of a row is group core i % NQ), in compute_mhc_boundary.cpp's stage order:
//   P(i)      the chunk's new stream tiles (CB_OUT2) to s' (pages (r N + o) CT + c); its U partial tiles (CB_PART) into
//             the leader's CB_GP at slot q, then the leader's GP semaphore + 1.
//   C(i - 1)  leader: h_pre | h_post (CB_HP, bf16) and the Sinkhorn logits (CB_HR, fp32, moved to columns 0-15 as
//             writer_mhc_coef.cpp) to page r of hp / hr; h_post as a compact tile to page r (N + 1) + N of hc (the
//             next boundary's coefficients; mhc_sinkhorn writes the h_res tiles); h_pre as a compact tile into every
//             group core's CB_HPRE ring slot (i - 1) % 3, then their HP semaphore of that slot + 1.
//   M(i - 2)  the chunk's CC pre-mix tiles (CB_XSEND) into the leader's CB_GX at tiles q CC ..., GX semaphore + 1.
//   S(i - 3)  leader: the row sums of squares (CB_SS, column 0) broadcast over the columns into CB_RB; then rs
//             (CB_RSOUT) into every group core's CB_RS ring slot (i - 3) % 3, their RS semaphore of that slot + 1.
//   A(i - 4)  the chunk's normed tiles (CB_OUTN) to x (pages r CT + c).
// MHC_B_SK (the Sinkhorn on the leaders, compute_mhc_boundary.cpp's stage K): in C the logits are not written but
// handed back to the compute kernel as the Sinkhorn's two half token-tiles (writer_mhc_coef.cpp MHC_SK: rows 16 u ...
// in face 0 of a CB_SK_IN_CP page, their row maxima in column 0 of a CB_SK_IN_MM page); at the end of iteration
// m + A + 1 (A as there) the leader writes row m's h_res (the third output, unit u in faces 2 u, 2 u + 1) and its 4
// compact tiles (hc' pages r (N + 1) + o, writer_mhc_sinkhorn.cpp SK_COMPACT) from CB_SK_OUT.
// Every remote data write is flushed (write barrier) before its semaphore increment. The remote CB addresses are this
// core's (the CBs are allocated alike on every core; this kernel never moves those CBs' pointers).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"
#include "work_split.hpp"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}

// a compact coefficient tile (element (t, c) = coefficient 2 (c / 16) + c % 2 of row t) from columns off .. off + 3 of
// the bf16 tile at src (off % 4 == 0, off + 3 < 16): per row two aligned words, each stored 8 times
FORCE_INLINE void compact_tile(uint32_t src_addr, uint32_t dst_addr, uint32_t off) {
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    for (uint32_t t = 0; t < 32; ++t) {
        volatile tt_l1_ptr uint32_t* row = src + (((t >> 4) * 2 * 256 + (t & 15) * 16 + off) >> 1);
        const uint32_t w0 = row[0], w1 = row[1];
        volatile tt_l1_ptr uint32_t* d0 = dst + ((t >> 4) * 2) * 128 + (t & 15) * 8;
        volatile tt_l1_ptr uint32_t* d1 = d0 + 128;
#pragma GCC unroll 8
        for (uint32_t w = 0; w < 8; ++w) {
            d0[w] = w0;
            d1[w] = w1;
        }
    }
}
}  // namespace

void kernel_main() {
    const uint32_t s_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t hp_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t hr_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t xn_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t hc_addr = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_out2 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_part = get_compile_time_arg_val(1);
    constexpr uint32_t cb_gp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_hp = get_compile_time_arg_val(3);
    constexpr uint32_t cb_hr = get_compile_time_arg_val(4);
    constexpr uint32_t cb_hpre = get_compile_time_arg_val(5);
    constexpr uint32_t cb_xsend = get_compile_time_arg_val(6);
    constexpr uint32_t cb_gx = get_compile_time_arg_val(7);
    constexpr uint32_t cb_ss = get_compile_time_arg_val(8);
    constexpr uint32_t cb_rb = get_compile_time_arg_val(9);
    constexpr uint32_t cb_rsout = get_compile_time_arg_val(10);
    constexpr uint32_t cb_rs = get_compile_time_arg_val(11);
    constexpr uint32_t cb_outn = get_compile_time_arg_val(12);
    constexpr uint32_t N = get_compile_time_arg_val(13);
    constexpr uint32_t CT = get_compile_time_arg_val(14);
    constexpr uint32_t CC = get_compile_time_arg_val(15);
    constexpr uint32_t U = get_compile_time_arg_val(16);  // partial tiles per chunk (squares, projection)
    constexpr uint32_t RT = get_compile_time_arg_val(17);
    constexpr uint32_t J = get_compile_time_arg_val(18);
    constexpr uint32_t NQ = get_compile_time_arg_val(19);
    constexpr uint32_t SEM_GP = get_compile_time_arg_val(20);
    constexpr uint32_t SEM_GX = get_compile_time_arg_val(21);
    constexpr uint32_t SEM_HP = get_compile_time_arg_val(22);
    constexpr uint32_t SEM_RS = get_compile_time_arg_val(23);
    constexpr auto s_args = TensorAccessorArgs<24>();
    constexpr auto hp_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto hr_args = TensorAccessorArgs<hp_args.next_compile_time_args_offset()>();
    constexpr auto xn_args = TensorAccessorArgs<hr_args.next_compile_time_args_offset()>();
    constexpr auto hc_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_cmp = get_compile_time_arg_val(hc_args.next_compile_time_args_offset());
    constexpr uint32_t POST_OFF = get_compile_time_arg_val(hc_args.next_compile_time_args_offset() + 1);
#ifdef MHC_B_SK
    constexpr uint32_t cb_sk_in_mm = get_compile_time_arg_val(hc_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t cb_sk_in_cp = get_compile_time_arg_val(hc_args.next_compile_time_args_offset() + 3);
    constexpr uint32_t cb_sk_out = get_compile_time_arg_val(hc_args.next_compile_time_args_offset() + 4);
    constexpr uint32_t FACE = 1024;  // fp32 face bytes
#endif

    const uint32_t core_i = core_index();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;
    const uint32_t rows = RT > j ? (RT - j + J - 1) / J : 0;

    const uint32_t out_page = get_local_cb_interface(cb_out2).fifo_page_size;
    const uint32_t part_page = get_local_cb_interface(cb_part).fifo_page_size;
    const uint32_t hp_page = get_local_cb_interface(cb_hp).fifo_page_size;
    [[maybe_unused]] const uint32_t hr_page = get_local_cb_interface(cb_hr).fifo_page_size;
    const uint32_t x_page = get_local_cb_interface(cb_xsend).fifo_page_size;
    const uint32_t rs_page = get_local_cb_interface(cb_rsout).fifo_page_size;
    const uint32_t outn_page = get_local_cb_interface(cb_outn).fifo_page_size;
    const auto s_s = TensorAccessor(s_args, s_addr);
    const auto s_hp = TensorAccessor(hp_args, hp_addr);
    const auto s_hr = TensorAccessor(hr_args, hr_addr);
    const auto s_xn = TensorAccessor(xn_args, xn_addr);
    const auto s_hc = TensorAccessor(hc_args, hc_addr);
    // private scratch (reserved once): the compact h_pre and h_post tiles of the led row
    CircularBuffer cbcmp(cb_cmp);
    cbcmp.reserve_back(2);
    const uint32_t cmp_base = get_write_ptr(cb_cmp);

    // the receive buffers' base addresses (identical on every core of the program)
    const uint32_t gp_base = get_write_ptr(cb_gp);
    const uint32_t hpre_base = get_write_ptr(cb_hpre);
    const uint32_t gx_base = get_write_ptr(cb_gx);
    const uint32_t rs_base = get_write_ptr(cb_rs);
#ifdef MHC_B_SK
    CircularBuffer cbskmm(cb_sk_in_mm), cbskcp(cb_sk_in_cp), cbsko(cb_sk_out);
    const uint32_t sk_half = get_local_cb_interface(cb_sk_out).fifo_page_size / 2;  // two bf16 faces
    // the Sinkhorn input pages' other faces are zeroed once and never written again
    cbskmm.reserve_back(2);
    cbskcp.reserve_back(2);
    {
        volatile tt_l1_ptr uint32_t* za = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sk_in_mm));
        volatile tt_l1_ptr uint32_t* zb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sk_in_cp));
        for (uint32_t i = 0; i < 2 * FACE; ++i) {
            za[i] = 0;
            zb[i] = 0;
        }
    }
    // the iteration after which row m's Sinkhorn is done (compute_mhc_boundary.cpp stage K)
    auto sk_end = [rows](uint32_t m) { return m + (rows + 3 - m < NQ ? rows + 3 - m : NQ); };
    const uint32_t iters = rows + 5;
#else
    const uint32_t iters = rows + 4;
#endif
    const uint32_t sem_gp = get_semaphore(SEM_GP);
    const uint32_t sem_gx = get_semaphore(SEM_GX);

    // NoC coordinates of the group's cores (group core g = core g J + j of the column-major order)
    uint8_t gx[NQ], gy[NQ];
    for (uint32_t g = 0; g < NQ; ++g) {
        const uint32_t ci = g * J + j + MHC_CORE_OFF;
        const coord_t v = get_virtual_coord_from_worker_logical_coord(ci / MHC_GRID_Y, ci % MHC_GRID_Y);
        gx[g] = v.x;
        gy[g] = v.y;
    }

    Noc noc;
    CircularBuffer cbo(cb_out2), cbp(cb_part), cbhp(cb_hp), cbhr(cb_hr), cbxs(cb_xsend), cbss(cb_ss), cbrb(cb_rb),
        cbro(cb_rsout), cbon(cb_outn);
    for (uint32_t i = 0; i < iters; ++i) {
        DeviceZoneScopedN("MBW-IT");
        // ---- P(i)
        if (i < rows) {
            const uint32_t r = j + i * J, L = i % NQ;
            cbo.wait_front(CC * N);
            for (uint32_t cl = 0; cl < CC; ++cl) {
                const uint32_t c = q * CC + cl;
                for (uint32_t o = 0; o < N; ++o) {
                    noc.async_write(cbo, s_s, out_page, {.offset_bytes = (cl * N + o) * out_page},
                                    {.page_id = (r * N + o) * CT + c});
                }
            }
            cbp.wait_front(U);
            noc_async_write(get_read_ptr(cb_part), get_noc_addr(gx[L], gy[L], gp_base + q * U * part_page),
                            U * part_page);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(gx[L], gy[L], sem_gp), 1);
            cbo.pop_front(CC * N);
            cbp.pop_front(U);
        }
        // ---- C(i - 1): leader
        if (i >= 1 && i - 1 < rows && (i - 1) % NQ == q) {
            const uint32_t m = i - 1, r = j + m * J, slot = m % 3;
            cbhp.wait_front(1);
            cbhr.wait_front(1);
            {
                // the Sinkhorn logits (columns 8-23) to columns 0-15, zeros in 16-31 (writer_mhc_coef.cpp)
                volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_hr));
                for (uint32_t hf = 0; hf < 2; ++hf) {
                    volatile tt_l1_ptr uint32_t* lo = t + (2 * hf) * 256;
                    volatile tt_l1_ptr uint32_t* hi = lo + 256;
                    for (uint32_t row = 0; row < 16; ++row) {
                        for (uint32_t c = 0; c < 8; ++c) {
                            lo[row * 16 + c] = lo[row * 16 + 8 + c];
                            lo[row * 16 + 8 + c] = hi[row * 16 + c];
                        }
                        for (uint32_t c = 0; c < 16; ++c) {
                            hi[row * 16 + c] = 0;
                        }
                    }
                }
            }
            noc.async_write(cbhp, s_hp, hp_page, {.offset_bytes = 0}, {.page_id = r});
#ifdef MHC_B_SK
            {
                volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_hr));
                for (uint32_t u = 0; u < 2; ++u) {
                    cbskmm.reserve_back(1);
                    cbskcp.reserve_back(1);
                    volatile tt_l1_ptr uint32_t* src = t + (2 * u) * 256;
                    auto* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sk_in_cp));
                    auto* mx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sk_in_mm));
                    for (uint32_t row = 0; row < 16; ++row) {
                        // fp32 order on the bit patterns, negative values reversed (reader_mhc_sinkhorn.cpp)
                        uint32_t best = src[row * 16], best_key = (best & 0x80000000u) ? ~best : (best | 0x80000000u);
                        cp[row * 16] = best;
                        for (uint32_t c = 1; c < 16; ++c) {
                            const uint32_t b = src[row * 16 + c];
                            cp[row * 16 + c] = b;
                            const uint32_t key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
                            if (key > best_key) {
                                best_key = key;
                                best = b;
                            }
                        }
                        mx[row * 16] = best;
                    }
                    cbskmm.push_back(1);
                    cbskcp.push_back(1);
                }
            }
#else
            noc.async_write(cbhr, s_hr, hr_page, {.offset_bytes = 0}, {.page_id = r});
#endif
            // compact h_pre (to the group) and h_post (tile N of the next boundary's hc row)
            compact_tile(get_read_ptr(cb_hp), cmp_base, 0);
            compact_tile(get_read_ptr(cb_hp), cmp_base + hp_page, POST_OFF);
            noc_async_write(cmp_base + hp_page, s_hc.get_noc_addr(r * (N + 1) + N), hp_page);
            const uint32_t src = cmp_base;
            for (uint32_t g = 0; g < NQ; ++g) {
                noc_async_write(src, get_noc_addr(gx[g], gy[g], hpre_base + slot * hp_page), hp_page);
            }
            noc_async_write_barrier();
            const uint32_t sem_hp = get_semaphore(SEM_HP + slot);
            for (uint32_t g = 0; g < NQ; ++g) {
                noc_semaphore_inc(get_noc_addr(gx[g], gy[g], sem_hp), 1);
            }
            cbhp.pop_front(1);
            cbhr.pop_front(1);
        }
        // ---- M(i - 2)
        if (i >= 2 && i - 2 < rows) {
            const uint32_t L = (i - 2) % NQ;
            cbxs.wait_front(CC);
            noc_async_write(get_read_ptr(cb_xsend), get_noc_addr(gx[L], gy[L], gx_base + q * CC * x_page),
                            CC * x_page);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(gx[L], gy[L], sem_gx), 1);
            cbxs.pop_front(CC);
        }
        // ---- S(i - 3): leader
        if (i >= 3 && i - 3 < rows && (i - 3) % NQ == q) {
            const uint32_t slot = (i - 3) % 3;
            cbss.wait_front(1);
            cbrb.reserve_back(1);
            {
                volatile tt_l1_ptr uint32_t* ss = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ss));
                volatile tt_l1_ptr uint32_t* rb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rb));
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t v = ss[tile_word(t, 0)];
                    const uint32_t b0 = ((t >> 4) * 2) * 256 + (t & 15) * 16;
                    for (uint32_t k = 0; k < 16; ++k) {
                        rb[b0 + k] = v;
                        rb[b0 + 256 + k] = v;
                    }
                }
            }
            cbrb.push_back(1);
            cbss.pop_front(1);
            cbro.wait_front(1);
            const uint32_t src = get_read_ptr(cb_rsout);
            for (uint32_t g = 0; g < NQ; ++g) {
                noc_async_write(src, get_noc_addr(gx[g], gy[g], rs_base + slot * rs_page), rs_page);
            }
            noc_async_write_barrier();
            const uint32_t sem_rs = get_semaphore(SEM_RS + slot);
            for (uint32_t g = 0; g < NQ; ++g) {
                noc_semaphore_inc(get_noc_addr(gx[g], gy[g], sem_rs), 1);
            }
            cbro.pop_front(1);
        }
        // ---- A(i - 4)
        if (i >= 4 && i - 4 < rows) {
            const uint32_t r = j + (i - 4) * J;
            cbon.wait_front(CC);
            for (uint32_t cl = 0; cl < CC; ++cl) {
                noc.async_write(cbon, s_xn, outn_page, {.offset_bytes = cl * outn_page},
                                {.page_id = r * CT + q * CC + cl});
            }
            noc_async_write_barrier();
            cbon.pop_front(CC);
        }
#ifdef MHC_B_SK
        // ---- K: h_res of the row whose Sinkhorn the compute kernel finished in iteration i - 1
        for (uint32_t m = q; m < rows; m += NQ) {
            if (sk_end(m) + 1 != i) {
                continue;
            }
            const uint32_t r = j + m * J;
            for (uint32_t u = 0; u < 2; ++u) {
                cbsko.wait_front(1);
                noc_async_write(get_read_ptr(cb_sk_out), s_hr.get_noc_addr(r, u * sk_half), sk_half);
                // the 4 compact h_res tiles' rows 16 u ... (element (t, c) = h_res[t, 4 o + 2 (c / 16) + c % 2])
                volatile tt_l1_ptr uint32_t* src =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_sk_out));
                for (uint32_t o = 0; o < N; ++o) {
                    volatile tt_l1_ptr uint32_t* dst =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmp_base + o * sk_half);
                    for (uint32_t t = 0; t < 16; ++t) {
                        const uint32_t w0 = src[(t * 16 + 4 * o) >> 1], w1 = src[(t * 16 + 4 * o + 2) >> 1];
#pragma GCC unroll 8
                        for (uint32_t w = 0; w < 8; ++w) {
                            dst[t * 8 + w] = w0;
                            dst[128 + t * 8 + w] = w1;
                        }
                    }
                    noc_async_write(cmp_base + o * sk_half, s_hc.get_noc_addr(r * (N + 1) + o, u * sk_half), sk_half);
                }
                noc_async_write_barrier();
                cbsko.pop_front(1);
            }
        }
#endif
    }
    noc_async_atomic_barrier();
}
