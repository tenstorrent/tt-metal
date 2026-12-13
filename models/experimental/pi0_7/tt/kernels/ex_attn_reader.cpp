// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused expert attention: reader (NOC1): K chunk, mask chunk, ones / zero tiles. Core = kv head h, query tile rows
// [qr0, qr0 + RQ), key tiles [kt0, kt0 + KC); q arrives by multicast (ex_attn_writer.cpp).
// Runtime args: k_addr, mask_addr, h, qr0, kt0, rot; with PF also pf_addr, pf_bank, pf_offset, b0, b1: after its own
// reads, bytes [b0, b1) of a DRAM block go to the landing CB 31 for the next program (fused_ex_attn(prefetch=)).
// KVOUT: then kout_addr, enable: if enabled, the K chunk's tiles below key tile SO are also written to kout
// [1, n_kv, SO * 32, Dh] (DRAM interleaved; fused_ex_attn(kv_out=)).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/tensor_accessor.h"

// Reads pages [base, base + n) into consecutive tiles at dst, starting at page (base + rot % n) and wrapping: cores
// reading contiguous page ranges in lockstep would otherwise hit the same L1 bank at the same time.
template <typename Acc>
FORCE_INLINE void read_rotated(const Acc& acc, uint32_t base, uint32_t n, uint32_t dst, uint32_t tb, uint32_t rot) {
    uint32_t i = rot % n;
    for (uint32_t k = 0; k < n; ++k) {
        noc_async_read_page(base + i, acc, dst + i * tb);
        i = (i + 1 == n) ? 0 : i + 1;
    }
}

void kernel_main() {
    constexpr uint32_t KC = get_compile_time_arg_val(0);  // key tiles per core
    constexpr uint32_t Ht = get_compile_time_arg_val(1);  // head_dim / 32
    constexpr uint32_t St = get_compile_time_arg_val(2);  // key tiles in K / mask
    constexpr uint32_t RQ = get_compile_time_arg_val(3);  // query tile rows per core
    constexpr uint32_t MR = get_compile_time_arg_val(4);  // mask tile rows (stacked rows mod MR: shared by the heads)
    constexpr auto ta_k = TensorAccessorArgs<5>();
    constexpr auto ta_m = TensorAccessorArgs<ta_k.next_compile_time_args_offset()>();
#ifdef KVOUT
    constexpr uint32_t SO = get_compile_time_arg_val(ta_m.next_compile_time_args_offset());
    constexpr auto ta_ko = TensorAccessorArgs<ta_m.next_compile_time_args_offset() + 1>();
#endif

    const uint32_t k_addr = get_arg_val<uint32_t>(0);
    const uint32_t m_addr = get_arg_val<uint32_t>(1);
    const uint32_t h = get_arg_val<uint32_t>(2);
    const uint32_t qr0 = get_arg_val<uint32_t>(3);
    const uint32_t kt0 = get_arg_val<uint32_t>(4);
    const uint32_t rot = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_k = 1, cb_mask = 3, cb_ones = 4, cb_zero = 5;
    const uint32_t tb = get_tile_size(cb_mask), tbk = get_tile_size(cb_k);  // K may be bf8, the mask bf4
    const auto acc_k = TensorAccessor(ta_k, k_addr, tbk);
    const auto acc_m = TensorAccessor(ta_m, m_addr, tb);

    // zero tile (mask-add operand) and reduce scaler (1.0 in the first row of each face), by NoC zero-writes: scalar
    // stores from the data-movement core would take ~4 us per tile
    cb_reserve_back(cb_ones, 1);
    cb_reserve_back(cb_zero, 1);
    {
        Noc noc;
        noc.async_write_zeros(CircularBuffer(cb_ones), 2048);
        noc.write_zeros_l1_barrier();
        noc.async_write_zeros(CircularBuffer(cb_zero), 2048);
        noc.write_zeros_l1_barrier();
    }
    volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t i = 0; i < 8; ++i) {
            o32[f * 128 + i] = 0x3f803f80u;
        }
    }
    cb_push_back(cb_ones, 1);
    cb_push_back(cb_zero, 1);
    cb_reserve_back(cb_mask, RQ * KC);
    cb_reserve_back(cb_k, KC * Ht);
    const uint32_t k_base = get_write_ptr(cb_k);
    // each query tile row's mask chunk is KC consecutive pages; the K chunk KC * Ht
    for (uint32_t r = 0; r < RQ; ++r) {
        read_rotated(acc_m, ((qr0 + r) % MR) * St + kt0, KC, get_write_ptr(cb_mask) + r * KC * tb, tb, rot);
    }
    read_rotated(acc_k, (h * St + kt0) * Ht, KC * Ht, get_write_ptr(cb_k), tbk, rot);
    noc_async_read_barrier();
    cb_push_back(cb_mask, RQ * KC);
    cb_push_back(cb_k, KC * Ht);
#ifdef PF
    const uint32_t b0 = get_arg_val<uint32_t>(9), b1 = get_arg_val<uint32_t>(10);
    if (b1 > b0) {
        noc_async_read(
            get_noc_addr_from_bank_id<true>(
                get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(6) + get_arg_val<uint32_t>(8) + b0),
            get_write_ptr(31) + b0,
            b1 - b0);
        noc_async_read_barrier();
    }
#endif
#ifdef KVOUT
#ifdef PF
    constexpr uint32_t KA = 11;
#else
    constexpr uint32_t KA = 6;
#endif
    if (get_arg_val<uint32_t>(KA + 1)) {
        const auto acc_ko = TensorAccessor(ta_ko, get_arg_val<uint32_t>(KA), tbk);
        for (uint32_t i = 0; i < KC && kt0 + i < SO; ++i) {
            for (uint32_t d = 0; d < Ht; ++d) {
                noc_async_write_page((h * SO + kt0 + i) * Ht + d, acc_ko, k_base + (i * Ht + d) * tbk);
            }
        }
        noc_async_write_barrier();
    }
#endif
}
