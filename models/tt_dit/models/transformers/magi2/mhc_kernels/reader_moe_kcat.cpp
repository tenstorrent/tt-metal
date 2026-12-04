// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 MoE layer output input (eltwise_kernel.moe_kcat): one bf16 row block per row-tile r of
//     out[r] = [ a head 0 | ... | a head H-1 | b | c * mask_0 | ... | c * mask_{M-1} ]   (Ct = H*Dt + Cb + M*Cc tiles)
// a [1, H, R, Dt*32] (the MoE heads as the reduce-scatter leaves them: page (h * Rt + r) * Dt + c), b [1, 1, R, Cb*32],
// c [1, 1, R, Cc*32]; c's block k keeps the rows of modality k (fp32 0/1 masks, mask row-tile r % RTM), zeros elsewhere,
// as reader_mask_kcat. Data movement only. Work unit: one row-tile (the Ct tiles of out's page r * Ct ... in one CB
// push; writer_mhc_mix with n_out = Ct).
//
// bf16 tile layout: datum (t, c) at halfword ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t FP = 4096, BP = 2048;
// scratch: masks (fp32) at 0 .. 2, then c (bf16) and a zero bf16 tile
constexpr uint32_t OFF_X = 3 * FP, OFF_ZERO = 3 * FP + BP, RAW_TILES = 5;  // in fp32 pages (rounded up)
// a52 (A52_REMAP): output row-tile r from source row-tile D0 + r (r < N0) or D1 + r - N0 of a, b, c and the masks
#ifdef A52_REMAP
FORCE_INLINE uint32_t src_row(uint32_t r) { return r < A52_N0 ? A52_D0 + r : A52_D1 + (r - A52_N0); }
#else
FORCE_INLINE uint32_t src_row(uint32_t r) { return r; }
#endif
}  // namespace

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m0_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t m1_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t m2_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_rows = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_row = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(1);
    constexpr uint32_t M = get_compile_time_arg_val(2);
    constexpr uint32_t H = get_compile_time_arg_val(3);
    constexpr uint32_t Dt = get_compile_time_arg_val(4);
    constexpr uint32_t Cb = get_compile_time_arg_val(5);
    constexpr uint32_t Cc = get_compile_time_arg_val(6);
    constexpr uint32_t Rt = get_compile_time_arg_val(7);
    constexpr uint32_t RTM = get_compile_time_arg_val(8);
    constexpr auto a_args = TensorAccessorArgs<9>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto m0_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto m1_args = TensorAccessorArgs<m0_args.next_compile_time_args_offset()>();
    constexpr auto m2_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();
    constexpr uint32_t CA = H * Dt, CAB = CA + Cb, Ct = CAB + M * Cc;

    const auto s_a = TensorAccessor(a_args, a_addr);
    const auto s_b = TensorAccessor(b_args, b_addr);
    const auto s_c = TensorAccessor(c_args, c_addr);
    const auto s_m0 = TensorAccessor(m0_args, m0_addr);
    const auto s_m1 = TensorAccessor(m1_args, m1_addr);
    const auto s_m2 = TensorAccessor(m2_args, m2_addr);

    Noc noc;
    CircularBuffer cbo(cb_out), cbraw(cb_raw);
    cbraw.reserve_back(RAW_TILES);
    const uint32_t raw = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + OFF_ZERO);
    for (uint32_t i = 0; i < BP / 4; ++i) {
        zero[i] = 0;
    }
    const uint64_t zero_noc = get_noc_addr(raw + OFF_ZERO);
    volatile tt_l1_ptr uint32_t* xs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + OFF_X);

    uint8_t code[32] = {0};
    for (uint32_t ro = start_row; ro < start_row + num_rows; ++ro) {
        const uint32_t r = src_row(ro);  // source row-tile (ro: the output's)
        const uint32_t rm = r % RTM;
        noc.async_read(s_m0, cbraw, FP, {.page_id = rm}, {.offset_bytes = 0});
        if constexpr (M > 1) {
            noc.async_read(s_m1, cbraw, FP, {.page_id = rm}, {.offset_bytes = FP});
        }
        if constexpr (M > 2) {
            noc.async_read(s_m2, cbraw, FP, {.page_id = rm}, {.offset_bytes = 2 * FP});
        }
        noc.async_read_barrier();
        for (uint32_t t = 0; t < 32; ++t) {
            uint8_t cd = M;
            for (uint32_t k = 0; k < M; ++k) {
                volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + k * FP);
                if ((mk[tile_word(t, 0)] & 0x7FFFFFFFu) != 0) {
                    cd = k;
                }
            }
            code[t] = cd;
        }
        uint32_t ucode = code[0];  // < M: every row modality ucode; M: none; 0xFF: mixed
        for (uint32_t t = 1; t < 32; ++t) {
            if (code[t] != ucode) {
                ucode = 0xFF;
            }
        }

        cbo.reserve_back(Ct);
        const uint32_t out_base = get_write_ptr(cb_out);
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t c = 0; c < Dt; ++c) {
                noc.async_read(s_a, cbo, BP, {.page_id = (h * Rt + r) * Dt + c},
                               {.offset_bytes = (h * Dt + c) * BP});
            }
        }
        for (uint32_t c = 0; c < Cb; ++c) {
            noc.async_read(s_b, cbo, BP, {.page_id = r * Cb + c}, {.offset_bytes = (CA + c) * BP});
        }
        for (uint32_t k = 0; k < M; ++k) {
            for (uint32_t c = 0; c < Cc; ++c) {
                const uint32_t off = (CAB + k * Cc + c) * BP;
                if (ucode == k) {
                    noc.async_read(s_c, cbo, BP, {.page_id = r * Cc + c}, {.offset_bytes = off});
                } else if (ucode != 0xFF) {
                    noc_async_read(zero_noc, out_base + off, BP);
                } else {
                    noc.async_read(s_c, cbraw, BP, {.page_id = r * Cc + c}, {.offset_bytes = OFF_X});
                    noc.async_read_barrier();
                    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_base + off);
                    for (uint32_t t = 0; t < 32; ++t) {
                        // row t: two face rows of 8 words each
                        const uint32_t b0 = (((t >> 4) * 2) * 256 + (t & 15) * 16) >> 1;
                        volatile tt_l1_ptr uint32_t* src = code[t] == k ? xs : zero;
                        for (uint32_t j = 0; j < 8; ++j) {
                            dst[b0 + j] = src[b0 + j];
                            dst[b0 + 128 + j] = src[b0 + 128 + j];
                        }
                    }
                }
            }
        }
        noc.async_read_barrier();
        noc_async_read_barrier();
        cbo.push_back(Ct);
    }
}
