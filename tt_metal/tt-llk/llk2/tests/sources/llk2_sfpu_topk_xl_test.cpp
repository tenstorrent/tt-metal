// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-TOPK-{ADD-LSB-INDICES, SEPARATE-INDICES, MARK-NEGINF-INDICES}: the TopK-XL epilogue / stamp vec_ calls
// (Qwen experimental topk_large_indices compute.cpp, api/compute/experimental/topk_xl.h) on raw 32-bit words.
// All tiles are UInt32: unpacked straight to a 32-bit Dest, packed raw, so every golden is bitwise. Per block b
// (BLOCKS of them) the kernel copies buffer_A[4b .. 4b+3] into Dest tiles 0..3, runs the stage and packs Dest tiles
// 0..3 to buffer_Res[4b .. 4b+3] (tiles the stage does not own must come back unchanged).
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy, the topk_xl_* call (llk1_ref_topk.h), pack
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copies, llk::vec_topk_* on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy into llk::dest_part views of one Dest-ring group (D-20),
//                     llk::vec_topk_*, llk::pack
//
// STAGE: 0 add_lsb_indices, core id a compile-time constant (CHUNK_ID); 1 add_lsb_indices, chunk id a runtime value
//        (CHUNK_ID); 2 separate_indices, block b with chunk base b * K (LLK1: init_static<0, 0>, then reinit +
//        separate + advance_chunk_base per block; LLK2: the explicit rt chunk_base, D-21); 3 mark_neginf_indices.
// TOPK_K: 512, 1024 or 2048 (sequence tiles: 1, 1, 2; the indices sit that many tiles after the keys).

#include <cstdint>

#include "llk1_ref_topk.h" // llk1_ref.h, params.h: formats, STAGE, TOPK_K, CHUNK_ID, BLOCKS

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr std::uint32_t seq_tiles = TOPK_K == 2048 ? 2 : 1;
constexpr std::uint32_t group     = 4; // Dest tiles copied / packed per block

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat word_fmt = DataFormat::UInt32;

inline constexpr auto& l1_grp_spec            = llk::l1_spec<32, 32 * group, word_fmt>;
inline constexpr auto& group_spec             = llk::dst_spec<32, 32 * group, word_fmt>;
inline constexpr auto& seq_spec               = llk::dst_spec<32, 32 * seq_tiles, word_fmt>; // keys / values / indices
inline constexpr std::uint32_t idx_row_offset = 64 * seq_tiles;                              // indices: seq_tiles tiles on

inline constexpr llk::vec_modifiers mods {.topk_k = TOPK_K};

template <class Keys, class Idx>
inline void run_stage(const Keys& keys, const Idx& idx, std::uint32_t block)
{
    if constexpr (STAGE == 0)
    {
        (void)llk::vec_topk_add_lsb_indices<mods>(keys, llk::ct<CHUNK_ID> {});
    }
    else if constexpr (STAGE == 1)
    {
        const std::uint32_t chunk_id = CHUNK_ID;
        (void)llk::vec_topk_add_lsb_indices<mods>(keys, chunk_id);
    }
    else if constexpr (STAGE == 2)
    {
        (void)llk::vec_topk_separate_indices<mods>(keys, idx, block * TOPK_K);
    }
    else
    {
        (void)llk::vec_topk_mark_neginf_indices<mods>(keys, idx);
    }
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if LLK2_TEST_IMPL == 2
    using Ring = llk::DestRing<group_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto grp = llk::reserve_back<Ring>();
        const auto all = llk::copy(llk::Tensor<l1_grp_spec>(params.buffer_A[group * b]), grp);
        run_stage(llk::dest_part<seq_spec>(all, 0), llk::dest_part<seq_spec>(all, seq_tiles), b);
        llk::pack(all, llk::Tensor<l1_grp_spec>(params.buffer_Res[group * b]));
        llk::release(grp);
    }
#else
    llk1_ref::hw_configure(params.TILE_SIZE_PACK);
#if LLK2_TEST_IMPL == 0
    if constexpr (STAGE == 2)
    {
        llk1_ref::xl_separate_init_static(); // compute.cpp: chunk base 0 before the first chunk
    }
#endif
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init();
        for (std::uint32_t t = 0; t < group; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[group * b + t], t);
        }
        llk1_ref::copy_done();
#if LLK2_TEST_IMPL == 0
        if constexpr (STAGE == 0)
        {
            llk1_ref::xl_add_lsb_indices_init();
            llk1_ref::xl_add_lsb_indices<TOPK_K, CHUNK_ID>(0);
        }
        else if constexpr (STAGE == 1)
        {
            llk1_ref::xl_add_lsb_indices_init();
            llk1_ref::xl_add_lsb_indices_rt<TOPK_K>(0, CHUNK_ID);
        }
        else if constexpr (STAGE == 2)
        {
            llk1_ref::xl_separate_reinit();
            llk1_ref::xl_separate<TOPK_K>(0);
            llk1_ref::xl_advance_chunk_base<TOPK_K>();
        }
        else
        {
            llk1_ref::xl_sfpu_init();
            llk1_ref::xl_mark_neginf<TOPK_K>(0);
        }
#else
        {
            const std::uint32_t base = llk1_ref::section_row(b);
            run_stage(llk::Tensor<seq_spec>(base), llk::Tensor<seq_spec>(base + idx_row_offset), b);
        }
#endif
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        for (std::uint32_t t = 0; t < group; ++t)
        {
            llk1_ref::pack_tile(t, params.buffer_Res[group * b + t]);
        }
        llk1_ref::tile_regs_release();
    }
#endif
}
