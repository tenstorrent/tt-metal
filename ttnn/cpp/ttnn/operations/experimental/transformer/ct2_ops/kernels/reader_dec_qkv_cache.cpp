// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Ultra-fast dual-NOC fused decoder self-attention + BFP4/BFP8 cache-update reader (SEQS_PER_CORE >= 1):
// - Opposite NOC from BRISC on every core: rn = (my_y[0] & 1u) ^ 1u (zero NOC contention!).
// - Skips dead (pos < 0) EOS-finished slots completely across reader, compute, and writer via cb_alive bitmask!
// - Supports PRECOMPUTED_CS=1 (cos_q, sin_q, cos_k, sin_k pre-multiplied by QK-norm weights on host) to
//   algebraically eliminate Step 4 (norm = tmp * w) on TRISC!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void zero_l1_bytes_async(uint32_t base_addr, uint32_t nbytes, uint8_t rn) {
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE, rn);
    uint32_t off = 0;
    while (off + MEM_ZEROS_SIZE <= nbytes) {
        noc_async_read(zeros_noc, base_addr + off, MEM_ZEROS_SIZE, rn);
        off += MEM_ZEROS_SIZE;
    }
    if (off < nbytes) {
        noc_async_read(zeros_noc, base_addr + off, nbytes - off, rn);
    }
}

FORCE_INLINE void zero_4tiles_rows_4_31_async(uint32_t base_addr, uint8_t rn) {
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE, rn);
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t t = base_addr + k * 2048u;
        noc_async_read(zeros_noc, t + 128u, 384u, rn);
        noc_async_read(zeros_noc, t + 640u, 384u, rn);
        noc_async_read(zeros_noc, t + 1024u, 512u, rn);
        noc_async_read(zeros_noc, t + 1536u, 512u, rn);
    }
}

FORCE_INLINE void zero_4tiles_rows_8_31_async(uint32_t base_addr, uint8_t rn) {
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE, rn);
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t t = base_addr + k * 2048u;
        noc_async_read(zeros_noc, t + 256u, 256u, rn);
        noc_async_read(zeros_noc, t + 768u, 256u, rn);
        noc_async_read(zeros_noc, t + 1024u, 512u, rn);
        noc_async_read(zeros_noc, t + 1536u, 512u, rn);
    }
}

FORCE_INLINE void fill_words_fast(uint32_t addr, uint32_t n_u32, uint32_t val) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

template <uint32_t H, uint32_t KV, uint32_t WT_QKV, typename Acc>
FORCE_INLINE void read_v_async(const Acc& qkv_acc, uint32_t v_l1, uint32_t b, uint8_t rn) {
    constexpr uint32_t tile_bytes = 2048u;
    const uint32_t tr = b >> 5;
    const uint32_t r = b & 31u;
    const uint32_t src_off0 = (r < 16u) ? (r * 32u) : (1024u + (r - 16u) * 32u);
    const uint32_t src_off1 = src_off0 + 512u;
    const uint32_t row_base = tr * WT_QKV;
    const uint32_t h_off = (b >> 2);
    const uint32_t k_off = (b & 3u);
    for (uint32_t hi = 0; hi < KV; ++hi) {
        const uint32_t h = (hi + h_off) % KV;
        const uint32_t dst_r0 = h * 32u;
        const uint32_t dst_r1 = 512u + h * 32u;
        const uint32_t t_base = row_base + (H + KV + h) * 4u;
        for (uint32_t ki = 0; ki < 4u; ++ki) {
            const uint32_t k = (ki + k_off) & 3u;
            uint64_t src_noc = qkv_acc.get_noc_addr(t_base + k, 0, rn);
            uint32_t dst_t = v_l1 + k * tile_bytes;
            noc_async_read(src_noc + src_off0, dst_t + dst_r0, 32u, rn);
            noc_async_read(src_noc + src_off1, dst_t + dst_r1, 32u, rn);
        }
    }
}

template <uint32_t NROWS>
FORCE_INLINE void scatter_cos_sin_rows(
    uint32_t cos_rm_l1, uint32_t sin_rm_l1, uint32_t cos_l1, uint32_t sin_l1) {
    constexpr uint32_t tile_bytes = 2048u;
    const uint32_t* cos_src = reinterpret_cast<const uint32_t*>(cos_rm_l1);
    const uint32_t* sin_src = reinterpret_cast<const uint32_t*>(sin_rm_l1);
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t base = k * 16u;
        uint32_t c0 = cos_src[base + 0u], c1 = cos_src[base + 1u], c2 = cos_src[base + 2u], c3 = cos_src[base + 3u];
        uint32_t c4 = cos_src[base + 4u], c5 = cos_src[base + 5u], c6 = cos_src[base + 6u], c7 = cos_src[base + 7u];
        uint32_t c8 = cos_src[base + 8u], c9 = cos_src[base + 9u], c10 = cos_src[base + 10u], c11 = cos_src[base + 11u];
        uint32_t c12 = cos_src[base + 12u], c13 = cos_src[base + 13u], c14 = cos_src[base + 14u], c15 = cos_src[base + 15u];
        uint32_t* cf0 = reinterpret_cast<uint32_t*>(cos_l1 + k * tile_bytes);
        uint32_t* cf1 = reinterpret_cast<uint32_t*>(cos_l1 + k * tile_bytes + 512u);
        for (uint32_t row = 0; row < NROWS; ++row) {
            uint32_t* d0 = cf0 + row * 8u;
            uint32_t* d1 = cf1 + row * 8u;
            d0[0] = c0; d0[1] = c1; d0[2] = c2; d0[3] = c3; d0[4] = c4; d0[5] = c5; d0[6] = c6; d0[7] = c7;
            d1[0] = c8; d1[1] = c9; d1[2] = c10; d1[3] = c11; d1[4] = c12; d1[5] = c13; d1[6] = c14; d1[7] = c15;
        }
        uint32_t s0 = sin_src[base + 0u], s1 = sin_src[base + 1u], s2 = sin_src[base + 2u], s3 = sin_src[base + 3u];
        uint32_t s4 = sin_src[base + 4u], s5 = sin_src[base + 5u], s6 = sin_src[base + 6u], s7 = sin_src[base + 7u];
        uint32_t s8 = sin_src[base + 8u], s9 = sin_src[base + 9u], s10 = sin_src[base + 10u], s11 = sin_src[base + 11u];
        uint32_t s12 = sin_src[base + 12u], s13 = sin_src[base + 13u], s14 = sin_src[base + 14u], s15 = sin_src[base + 15u];
        uint32_t* sf0 = reinterpret_cast<uint32_t*>(sin_l1 + k * tile_bytes);
        uint32_t* sf1 = reinterpret_cast<uint32_t*>(sin_l1 + k * tile_bytes + 512u);
        for (uint32_t row = 0; row < NROWS; ++row) {
            uint32_t* d0 = sf0 + row * 8u;
            uint32_t* d1 = sf1 + row * 8u;
            d0[0] = s0; d0[1] = s1; d0[2] = s2; d0[3] = s3; d0[4] = s4; d0[5] = s5; d0[6] = s6; d0[7] = s7;
            d1[0] = s8; d1[1] = s9; d1[2] = s10; d1[3] = s11; d1[4] = s12; d1[5] = s13; d1[6] = s14; d1[7] = s15;
        }
    }
}

void kernel_main() {
    constexpr uint32_t H              = get_compile_time_arg_val(0);
    constexpr uint32_t KV             = get_compile_time_arg_val(1);
    constexpr uint32_t WT_QKV         = get_compile_time_arg_val(2);  // (H + 2*KV) * 4 = 64
    constexpr uint32_t POS_PAGE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t COS_PAGE_BYTES = get_compile_time_arg_val(4);  // 256
    constexpr uint32_t ONE_PAIR       = get_compile_time_arg_val(5);  // 0x3f803f80 = 1.0f
    constexpr uint32_t SEQS_PER_CORE  = get_compile_time_arg_val(6);
    constexpr uint32_t PRECOMPUTED_CS = get_compile_time_arg_val(7);
    constexpr uint32_t NUM_CORES      = get_compile_time_arg_val(8);

    constexpr auto qkv_args = TensorAccessorArgs<9>();
    constexpr auto sqn_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto skn_args = TensorAccessorArgs<sqn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<skn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tm_args  = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<tm_args.next_compile_time_args_offset()>();

    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t sqn_addr = get_arg_val<uint32_t>(1);  // cos_q when PRECOMPUTED_CS==1
    const uint32_t skn_addr = get_arg_val<uint32_t>(2);  // sin_q when PRECOMPUTED_CS==1
    const uint32_t cos_addr = get_arg_val<uint32_t>(3);  // cos_k when PRECOMPUTED_CS==1
    const uint32_t sin_addr = get_arg_val<uint32_t>(4);  // sin_k when PRECOMPUTED_CS==1
    const uint32_t tm_addr  = get_arg_val<uint32_t>(5);
    const uint32_t pos_addr = get_arg_val<uint32_t>(6);
    const uint32_t core_id  = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_q_in    = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in    = tt::CBIndex::c_1;
    constexpr uint32_t cb_qn      = tt::CBIndex::c_2;  // cb_cos_k when PRECOMPUTED_CS==1
    constexpr uint32_t cb_kn      = tt::CBIndex::c_3;  // cb_sin_k when PRECOMPUTED_CS==1
    constexpr uint32_t cb_cos     = tt::CBIndex::c_4;  // cb_cos_q when PRECOMPUTED_CS==1
    constexpr uint32_t cb_sin     = tt::CBIndex::c_5;  // cb_sin_q when PRECOMPUTED_CS==1
    constexpr uint32_t cb_tm      = tt::CBIndex::c_6;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_7;
    constexpr uint32_t cb_v_in    = tt::CBIndex::c_8;
    constexpr uint32_t cb_scratch = tt::CBIndex::c_9;
    constexpr uint32_t cb_alive   = tt::CBIndex::c_11;

    constexpr uint32_t tile_bytes = 2048u;
    constexpr uint32_t db_tiles   = (SEQS_PER_CORE > 1u) ? 8u : 4u;

    const uint8_t rn = static_cast<uint8_t>((my_y[0] & 1u) ^ 1u);

    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr, tile_bytes);
    const auto sqn_acc = TensorAccessor(sqn_args, sqn_addr, (PRECOMPUTED_CS != 0u) ? COS_PAGE_BYTES : tile_bytes);
    const auto skn_acc = TensorAccessor(skn_args, skn_addr, (PRECOMPUTED_CS != 0u) ? COS_PAGE_BYTES : tile_bytes);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr, COS_PAGE_BYTES);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr, COS_PAGE_BYTES);
    const auto tm_acc  = TensorAccessor(tm_args,  tm_addr,  tile_bytes);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr, POS_PAGE_BYTES);

    // 1. Issue shared pos, tm_one, (sqn/skn), s=0 V reads, AND zero cb_cos*/cb_sin* ONCE concurrently!
    cb_reserve_back(cb_scratch, 1);
    const uint32_t scratch_l1 = get_write_ptr(cb_scratch);
    noc_async_read(pos_acc.get_noc_addr(0, 0, rn), scratch_l1, POS_PAGE_BYTES, rn);

    cb_reserve_back(cb_tm, 1);
    noc_async_read(tm_acc.get_noc_addr(0, 0, rn), get_write_ptr(cb_tm), tile_bytes, rn);

    if constexpr (PRECOMPUTED_CS == 0u) {
        const uint32_t k_off0 = (core_id & 3u);
        cb_reserve_back(cb_kn, 4);
        uint32_t kn_l1 = get_write_ptr(cb_kn);
        for (uint32_t ki = 0; ki < 4u; ++ki) {
            const uint32_t k = (ki + k_off0) & 3u;
            noc_async_read(skn_acc.get_noc_addr(k, 0, rn), kn_l1 + k * tile_bytes, tile_bytes, rn);
        }
        cb_reserve_back(cb_qn, 4);
        uint32_t qn_l1 = get_write_ptr(cb_qn);
        for (uint32_t ki = 0; ki < 4u; ++ki) {
            const uint32_t k = (ki + k_off0) & 3u;
            noc_async_read(sqn_acc.get_noc_addr(k, 0, rn), qn_l1 + k * tile_bytes, tile_bytes, rn);
        }
    } else {
        zero_l1_bytes_async(get_write_ptr(cb_qn), db_tiles * tile_bytes, rn);
        zero_l1_bytes_async(get_write_ptr(cb_kn), db_tiles * tile_bytes, rn);
    }

    cb_reserve_back(cb_v_in, 4);
    read_v_async<H, KV, WT_QKV>(qkv_acc, get_write_ptr(cb_v_in), core_id, rn);

    zero_l1_bytes_async(get_write_ptr(cb_cos), db_tiles * tile_bytes, rn);
    zero_l1_bytes_async(get_write_ptr(cb_sin), db_tiles * tile_bytes, rn);

    cb_reserve_back(cb_scaler, 1);
    fill_words_fast(get_write_ptr(cb_scaler), 512, ONE_PAIR);
    cb_push_back(cb_scaler, 1);

    noc_async_read_barrier(rn);

    uint32_t p_arr[SEQS_PER_CORE];
    uint32_t alive_mask = 0u;
    const volatile tt_l1_ptr int32_t* pos_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(scratch_l1);
    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        const int32_t pv = pos_ptr[s * NUM_CORES + core_id];
        if (pv >= 0) {
            alive_mask |= (1u << s);
            p_arr[s] = static_cast<uint32_t>(pv);
        } else {
            p_arr[s] = 0u;
        }
    }

    cb_reserve_back(cb_alive, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_alive)) = alive_mask;
    cb_push_back(cb_alive, 1);

    cb_push_back(cb_tm, 1);
    if constexpr (PRECOMPUTED_CS == 0u) {
        cb_push_back(cb_kn, 4);
        cb_push_back(cb_qn, 4);
    }

    if (alive_mask == 0u) {
        return;
    }

    if (alive_mask & 1u) {
        cb_push_back(cb_v_in, 4);
    }

    // 2. Issue ALL alive cos + sin DRAM reads in ONE single burst!
    const uint32_t cos_base_l1  = scratch_l1;
    const uint32_t sin_base_l1  = scratch_l1 + SEQS_PER_CORE * COS_PAGE_BYTES;
    const uint32_t cosk_base_l1 = scratch_l1 + 2u * SEQS_PER_CORE * COS_PAGE_BYTES;
    const uint32_t sink_base_l1 = scratch_l1 + 3u * SEQS_PER_CORE * COS_PAGE_BYTES;
    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        if (!(alive_mask & (1u << s))) {
            continue;
        }
        const uint32_t p = p_arr[s];
        if constexpr (PRECOMPUTED_CS != 0u) {
            noc_async_read(sqn_acc.get_noc_addr(p, 0, rn), cos_base_l1  + s * COS_PAGE_BYTES, COS_PAGE_BYTES, rn);
            noc_async_read(skn_acc.get_noc_addr(p, 0, rn), sin_base_l1  + s * COS_PAGE_BYTES, COS_PAGE_BYTES, rn);
            noc_async_read(cos_acc.get_noc_addr(p, 0, rn), cosk_base_l1 + s * COS_PAGE_BYTES, COS_PAGE_BYTES, rn);
            noc_async_read(sin_acc.get_noc_addr(p, 0, rn), sink_base_l1 + s * COS_PAGE_BYTES, COS_PAGE_BYTES, rn);
        } else {
            noc_async_read(cos_acc.get_noc_addr(p, 0, rn), cos_base_l1 + s * COS_PAGE_BYTES, COS_PAGE_BYTES, rn);
            noc_async_read(sin_acc.get_noc_addr(p, 0, rn), sin_base_l1 + s * COS_PAGE_BYTES, COS_PAGE_BYTES, rn);
        }
    }

    bool cs_barrier_done = false;
    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        if (!(alive_mask & (1u << s))) {
            continue;
        }
        const uint32_t b = s * NUM_CORES + core_id;
        const uint32_t tr = b >> 5;
        const uint32_t r = b & 31u;
        const uint32_t src_off0 = (r < 16u) ? (r * 32u) : (1024u + (r - 16u) * 32u);
        const uint32_t src_off1 = src_off0 + 512u;
        const uint32_t row_base = tr * WT_QKV;
        const uint32_t h_off = (b >> 2);
        const uint32_t k_off = (b & 3u);

        if (s > 0u) {
            cb_reserve_back(cb_v_in, 4);
            read_v_async<H, KV, WT_QKV>(qkv_acc, get_write_ptr(cb_v_in), b, rn);
        }

        cb_reserve_back(cb_k_in, 4);
        uint32_t k_l1 = get_write_ptr(cb_k_in);
        if constexpr (KV == 4u) {
            zero_4tiles_rows_4_31_async(k_l1, rn);
        } else {
            zero_l1_bytes_async(k_l1, 4u * tile_bytes, rn);
            noc_async_read_barrier(rn);
        }
        for (uint32_t hi = 0; hi < KV; ++hi) {
            const uint32_t h = (hi + h_off) % KV;
            const uint32_t dst_r0 = h * 32u;
            const uint32_t dst_r1 = 512u + h * 32u;
            const uint32_t t_base = row_base + (H + h) * 4u;
            for (uint32_t ki = 0; ki < 4u; ++ki) {
                const uint32_t k = (ki + k_off) & 3u;
                uint64_t src_noc = qkv_acc.get_noc_addr(t_base + k, 0, rn);
                uint32_t dst_t = k_l1 + k * tile_bytes;
                noc_async_read(src_noc + src_off0, dst_t + dst_r0, 32u, rn);
                noc_async_read(src_noc + src_off1, dst_t + dst_r1, 32u, rn);
            }
        }

        cb_reserve_back(cb_q_in, 4);
        uint32_t q_l1 = get_write_ptr(cb_q_in);
        if constexpr (H == 8u) {
            zero_4tiles_rows_8_31_async(q_l1, rn);
        } else {
            zero_l1_bytes_async(q_l1, 4u * tile_bytes, rn);
            noc_async_read_barrier(rn);
        }
        for (uint32_t hi = 0; hi < H; ++hi) {
            const uint32_t h = (hi + h_off) % H;
            const uint32_t dst_r0 = h * 32u;
            const uint32_t dst_r1 = 512u + h * 32u;
            const uint32_t t_base = row_base + h * 4u;
            for (uint32_t ki = 0; ki < 4u; ++ki) {
                const uint32_t k = (ki + k_off) & 3u;
                uint64_t src_noc = qkv_acc.get_noc_addr(t_base + k, 0, rn);
                uint32_t dst_t = q_l1 + k * tile_bytes;
                noc_async_read(src_noc + src_off0, dst_t + dst_r0, 32u, rn);
                noc_async_read(src_noc + src_off1, dst_t + dst_r1, 32u, rn);
            }
        }

        cb_reserve_back(cb_cos, 4);
        cb_reserve_back(cb_sin, 4);
        const uint32_t cos_l1 = get_write_ptr(cb_cos);
        const uint32_t sin_l1 = get_write_ptr(cb_sin);
        uint32_t cosk_l1 = 0u, sink_l1 = 0u;
        if constexpr (PRECOMPUTED_CS != 0u) {
            cb_reserve_back(cb_qn, 4);
            cb_reserve_back(cb_kn, 4);
            cosk_l1 = get_write_ptr(cb_qn);
            sink_l1 = get_write_ptr(cb_kn);
        }

        if (cs_barrier_done) {
            scatter_cos_sin_rows<H>(
                cos_base_l1 + s * COS_PAGE_BYTES, sin_base_l1 + s * COS_PAGE_BYTES, cos_l1, sin_l1);
            if constexpr (PRECOMPUTED_CS != 0u) {
                scatter_cos_sin_rows<KV>(
                    cosk_base_l1 + s * COS_PAGE_BYTES, sink_base_l1 + s * COS_PAGE_BYTES, cosk_l1, sink_l1);
            }
            noc_async_read_barrier(rn);
            if (s > 0u) {
                cb_push_back(cb_v_in, 4);
            }
        } else {
            noc_async_read_barrier(rn);
            cs_barrier_done = true;
            if (s > 0u) {
                cb_push_back(cb_v_in, 4);
            }
            scatter_cos_sin_rows<H>(
                cos_base_l1 + s * COS_PAGE_BYTES, sin_base_l1 + s * COS_PAGE_BYTES, cos_l1, sin_l1);
            if constexpr (PRECOMPUTED_CS != 0u) {
                scatter_cos_sin_rows<KV>(
                    cosk_base_l1 + s * COS_PAGE_BYTES, sink_base_l1 + s * COS_PAGE_BYTES, cosk_l1, sink_l1);
            }
        }

        cb_push_back(cb_k_in, 4);
        cb_push_back(cb_q_in, 4);
        cb_push_back(cb_cos, 4);
        cb_push_back(cb_sin, 4);
        if constexpr (PRECOMPUTED_CS != 0u) {
            cb_push_back(cb_qn, 4);
            cb_push_back(cb_kn, 4);
        }
    }
}
