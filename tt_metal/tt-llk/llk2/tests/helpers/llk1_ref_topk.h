// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY. LLK 1.0 TopK building blocks (the tt-metal compute API calls, expanded on the thread they run on) for
// the LLK1-only variants of the LLK 2.0 vec_topk_* tests (CONTRACT.md OP-SFPU-TOPK-*). Companion of llk1_ref.h
// (include that first).
//
// Bitonic topk (api/compute/topk.h; Qwen sampling.cpp: stable_sort = true, DST_ACCUM_MODE = false, fused = false,
// rank_stamped = false, TopkTieOrder::Descending, K = 32, logk = 5):
//   topk_init                 topk_tile_init<false, false, 16>()                                       (math)
//   topk_canonicalize         topk_canonicalize_negzero_values<DST_ACCUM_MODE>(idst)
//   topk_local_sort<stable>   topk_local_sort<stable, DST_ACCUM_MODE, false, false, Descending>(idst, idir, logk-1)
//   topk_merge<stable>        topk_merge<false, stable, DST_ACCUM_MODE, false, false, Descending>(idst, m_iter, k)
//   topk_rebuild<stable>      topk_rebuild<stable, DST_ACCUM_MODE, false, false, Descending>(idst, a, m_iter, k,
//                             logk, skip_second)
// TopK-XL epilogue / stamp (api/compute/experimental/topk_xl.h; Qwen topk_large_indices compute.cpp, 32-bit Dest):
//   xl_add_lsb_indices_init   topk_xl_add_lsb_indices_init()
//   xl_add_lsb_indices<K, id> topk_xl_add_lsb_indices<K, core_id>(idst)            (column-major stamp)
//   xl_add_lsb_indices_rt<K>  topk_xl_add_lsb_indices_rt<K>(idst, chunk_id)
//   xl_separate_init_static   topk_xl_separate_indices_row_major_init_static<0, 0>()
//   xl_separate_reinit        topk_xl_separate_indices_row_major_reinit()
//   xl_separate<K>            topk_xl_separate_indices_row_major<K>(idst)
//   xl_advance_chunk_base<K>  topk_xl_separate_indices_row_major_advance_chunk_base<K>()
//   xl_mark_neginf<K>         topk_large_indices_mark_neginf_indices_init() + _indices<K>(idst)
// Plus the per-format copy / pack used around them (values and indices have different formats in one kernel):
// the reconfig calls tt-llk's own tests/sources/topk_test.cpp makes (LLK1 reconfig_data_format_srca /
// pack_reconfig_data_format).

#pragma once

#include <cstdint>

#include "llk1_ref_sfpu.h" // llk1_ref.h, copy_done

#ifdef LLK_TRISC_MATH
#include "ckernel_sfpu.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#define DST_SYNC_MODE  llk1_ref::sync
#define DST_ACCUM_MODE is_fp32_dest_acc_en
#include "llk_sfpu/ckernel_sfpu_topk.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
#undef DST_SYNC_MODE
#undef DST_ACCUM_MODE
#include "sfpu/experimental/ckernel_sfpu_topk_xl.h"
#endif

namespace llk1_ref
{

inline constexpr std::uint32_t topk_tile_bytes16 = 16 * 16 * 4; // the tile_size tt-llk topk_test.cpp passes to the reconfigs

// ---------------------------------------------------------------------------------------------------------------
// Copy / pack with an explicit format (LLK1 reconfig_data_format_srca + copy_init / pack_reconfig_data_format).
// ---------------------------------------------------------------------------------------------------------------

template <bool transpose = false>
inline void copy_init_fmt(DataFormat src, DataFormat dst)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE, false>(
        ckernel::to_underlying(src), ckernel::to_underlying(dst), topk_tile_bytes16);
    _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
        transpose ? 1 : 0, transpose ? 1 : 0, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::to_underlying(src), ckernel::to_underlying(dst));
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_reconfig_data_format_srca_<is_fp32_dest_acc_en, false>(ckernel::to_underlying(dst));
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, ckernel::to_underlying(dst));
#endif
    (void)src;
    (void)dst;
}

inline void copy_tile_fmt(std::uint32_t src_addr, std::uint32_t dst_index, DataFormat src, DataFormat dst)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
        L1_ADDRESS(src_addr), ckernel::to_underlying(src), ckernel::to_underlying(dst));
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DstSync::SyncHalf, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
        dst_index, ckernel::to_underlying(dst), ckernel::to_underlying(dst));
#endif
    (void)src_addr;
    (void)dst_index;
    (void)src;
    (void)dst;
}

inline void pack_reconfig(DataFormat src, DataFormat dst)
{
#ifdef LLK_TRISC_PACK
    _llk_pack_reconfig_data_format_wrapper_<is_fp32_dest_acc_en, false>(ckernel::to_underlying(src), ckernel::to_underlying(dst), topk_tile_bytes16);
    _llk_pack_init_wrapper_<PackMode::Default, false>(ckernel::to_underlying(dst));
#endif
    (void)src;
    (void)dst;
}

// ---------------------------------------------------------------------------------------------------------------
// Bitonic topk (Descending tie order, unfused, not rank-stamped), VectorMode::RC_custom, idst = the 4-tile group
// [values 0, values 1, indices 0, indices 1].
// ---------------------------------------------------------------------------------------------------------------

inline void topk_init()
{
#ifdef LLK_TRISC_MATH
    SFPU_UNARY_INIT_FN(topk_local_sort, sfpu::topk_init, (true, false, false, 16));
#endif
}

inline void topk_canonicalize(std::uint32_t idst)
{
#ifdef LLK_TRISC_MATH
    SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_topk_canonicalize_negzero, (true, is_fp32_dest_acc_en), idst, VectorMode::RC_custom);
#endif
    (void)idst;
}

#ifdef LLK_TRISC_MATH
inline constexpr auto topk_tie = ckernel::sfpu::TopkTieOrder::Descending;
#endif

template <bool stable>
inline void topk_local_sort(std::uint32_t idst, int idir, int i_end_phase)
{
#ifdef LLK_TRISC_MATH
    SFPU_UNARY_CALL(
        sync,
        is_fp32_dest_acc_en,
        calculate_bitonic_topk_phases_steps,
        (true, is_fp32_dest_acc_en, stable, false, false, topk_tie),
        idst,
        VectorMode::RC_custom,
        idir,
        i_end_phase,
        0,
        0,
        0);
#endif
    (void)idst;
    (void)idir;
    (void)i_end_phase;
}

template <bool stable>
inline void topk_merge(std::uint32_t idst, int m_iter, int k)
{
#ifdef LLK_TRISC_MATH
    SFPU_UNARY_CALL(
        sync,
        is_fp32_dest_acc_en,
        calculate_bitonic_topk_merge,
        (true, is_fp32_dest_acc_en, false, stable, false, false, topk_tie, 16),
        idst,
        VectorMode::RC_custom,
        m_iter,
        k);
#endif
    (void)idst;
    (void)m_iter;
    (void)k;
}

template <bool stable>
inline void topk_rebuild(std::uint32_t idst, bool idir, int m_iter, int k, int logk, int skip_second)
{
#ifdef LLK_TRISC_MATH
    SFPU_UNARY_CALL(
        sync,
        is_fp32_dest_acc_en,
        calculate_bitonic_topk_rebuild,
        (true, is_fp32_dest_acc_en, stable, false, false, topk_tie),
        idst,
        VectorMode::RC_custom,
        idir,
        m_iter,
        k,
        logk,
        skip_second);
#endif
    (void)idst;
    (void)idir;
    (void)m_iter;
    (void)k;
    (void)logk;
    (void)skip_second;
}

// ---------------------------------------------------------------------------------------------------------------
// TopK-XL stamp / split / -inf marks (32-bit Dest; raw 32-bit words).
// ---------------------------------------------------------------------------------------------------------------

/// The generic SFPU init (topk_xl's init path runs it before any epilogue routine; ADDR_MOD_7 = 0).
inline void xl_sfpu_init()
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
#endif
}

inline void xl_add_lsb_indices_init()
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_add_lsb_indices_init_();
#endif
}

template <std::uint32_t K, std::uint32_t core_id>
inline void xl_add_lsb_indices(std::uint32_t idst)
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_add_lsb_indices_<K, core_id, false>, idst, VectorMode::RC_custom);
#endif
    (void)idst;
}

template <std::uint32_t K>
inline void xl_add_lsb_indices_rt(std::uint32_t idst, std::uint32_t chunk_id)
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_add_lsb_indices_rt_<K>, idst, VectorMode::RC_custom, chunk_id);
#endif
    (void)idst;
    (void)chunk_id;
}

inline void xl_separate_init_static()
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_separate_indices_row_major_init_static_<0, 0>();
#endif
}

inline void xl_separate_reinit()
{
#ifdef LLK_TRISC_MATH
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::sfpu::_topk_xl_separate_indices_row_major_reinit_();
#endif
}

template <std::uint32_t K>
inline void xl_separate(std::uint32_t idst)
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_separate_indices_row_major_<K>, idst, VectorMode::RC_custom);
#endif
    (void)idst;
}

template <std::uint32_t K>
inline void xl_advance_chunk_base()
{
#ifdef LLK_TRISC_MATH
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::sfpu::_topk_xl_separate_indices_row_major_advance_chunk_base_<K>();
#endif
}

template <std::uint32_t K>
inline void xl_mark_neginf(std::uint32_t idst)
{
#ifdef LLK_TRISC_MATH
    ckernel::sfpu::_topk_large_indices_mark_neginf_indices_init_();
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_large_indices_mark_neginf_indices_<K>, idst, VectorMode::RC_custom);
#endif
    (void)idst;
}

} // namespace llk1_ref
