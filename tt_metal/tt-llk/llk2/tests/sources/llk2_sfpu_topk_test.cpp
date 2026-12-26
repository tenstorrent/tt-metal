// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-TOPK-{LOCAL-SORT, MERGE, REBUILD, CANONICALIZE-NEGZERO-VALUES}: the bitonic topk vec_ calls on one Dest
// group [values tile 0, values tile 1, indices tile 0, indices tile 1] (4 Dest tiles, indices 128 Dest rows after
// values), between a copy of the four L1 tiles (buffer_A[0..3]) and a pack of the four Dest tiles (buffer_Res[0..3]).
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy (transposed when TRANSPOSE, as sampling.cpp's transpose_tile), topk_tile_init,
//                     the stage's topk_* calls (llk1_ref_topk.h), pack with per-stage format reconfig
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copies, llk::vec_topk_* on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy into llk::dest_part views of one Dest-ring group (D-20),
//                     llk::vec_topk_*, llk::pack
//
// STAGE: 0 local sort (k = 2^LOGK), 1 merge (M_ITER, k = 32), 2 rebuild (M_ITER, k = 32, logk 5, SKIP_SECOND),
//        3 Qwen iteration (local sort k = 32, merge m_iter 0, rebuild skip_second 1), 4 canonicalize -0.0 only.
// STABLE: comparator-stable network (Descending tie order). IDX_UINT16: index tiles are UInt16 (else the values'
// format: STAGE 4 runs one format).

#include <cstdint>

#include "llk1_ref_topk.h" // llk1_ref.h, params.h: formats, STAGE, TRANSPOSE, STABLE, LOGK, M_ITER, SKIP_SECOND, IDX_UINT16

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr DataFormat val_l1    = static_cast<DataFormat>(formats.unpack_A_src);
constexpr DataFormat val_reg   = static_cast<DataFormat>(formats.unpack_A_dst);
constexpr DataFormat idx_fmt   = IDX_UINT16 ? DataFormat::UInt16 : val_l1;
constexpr DataFormat idx_reg   = IDX_UINT16 ? DataFormat::UInt16 : val_reg;
constexpr std::uint32_t topk_k = 32;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat dest_val = llk::kernel_dest_format;
constexpr DataFormat dest_idx = IDX_UINT16 ? DataFormat::UInt16 : dest_val;

inline constexpr auto& l1_val_spec            = llk::l1_spec<32, 64, val_l1>;
inline constexpr auto& l1_idx_spec            = llk::l1_spec<32, 64, idx_fmt>;
inline constexpr auto& val_spec               = llk::dst_spec<32, 64, dest_val>;
inline constexpr auto& idx_spec               = llk::dst_spec<32, 64, dest_idx>;
inline constexpr auto& group_spec             = llk::dst_spec<32, 128, dest_val>;
inline constexpr std::uint32_t idx_row_offset = 128; // indices: two tiles (2 x 64 Dest rows) after values

inline constexpr llk::vec_modifiers mods {.topk_order = llk::TopkOrder::Descending, .topk_stable = STABLE};
inline constexpr llk::copy_modifiers load {.transpose = TRANSPOSE};

template <class V, class I>
inline auto run_stage(const V& v, const I& i)
{
    if constexpr (STAGE == 0)
    {
        return llk::vec_topk_local_sort<mods>(v, i, 1u << LOGK);
    }
    else if constexpr (STAGE == 1)
    {
        return llk::vec_topk_merge<mods>(v, i, M_ITER, topk_k);
    }
    else if constexpr (STAGE == 2)
    {
        return llk::vec_topk_rebuild<mods>(v, i, M_ITER, topk_k, SKIP_SECOND);
    }
    else if constexpr (STAGE == 3)
    {
        const auto pipeline = [](const auto& vv, const auto& ii)
        {
            const auto s = llk::vec_topk_local_sort<mods>(vv, ii, topk_k);
            const auto m = llk::vec_topk_merge<mods>(s.values, s.indices, 0u, topk_k);
            return llk::vec_topk_rebuild<mods>(m.values, m.indices, 0u, topk_k, 1u);
        };
        if constexpr (STABLE)
        {
            return pipeline(llk::vec_topk_canonicalize_negzero_values(v), i); // sampling.cpp order
        }
        else
        {
            return pipeline(v, i);
        }
    }
    else
    {
        return llk::TopkTensors<V, I> {llk::vec_topk_canonicalize_negzero_values(v), i};
    }
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using Ring     = llk::DestRing<group_spec>;
    const auto grp = llk::reserve_back<Ring>();
    const auto v   = llk::copy<load>(llk::Tensor<l1_val_spec>(params.buffer_A[0]), llk::dest_part<val_spec>(grp, 0));
    const auto i   = llk::copy<load>(llk::Tensor<l1_idx_spec>(params.buffer_A[2]), llk::dest_part<idx_spec>(grp, 2));
    const auto r   = run_stage(v, i);
    llk::pack(r.values, llk::Tensor<l1_val_spec>(params.buffer_Res[0]));
    llk::pack(r.indices, llk::Tensor<l1_idx_spec>(params.buffer_Res[2]));
    llk::release(grp);
#else
    llk1_ref::hw_configure(tile_out);
    llk1_ref::tile_regs_acquire();
    if constexpr (IDX_UINT16)
    {
        llk1_ref::copy_init_fmt<TRANSPOSE>(val_l1, val_reg);
        llk1_ref::copy_tile_fmt(params.buffer_A[0], 0, val_l1, val_reg);
        llk1_ref::copy_tile_fmt(params.buffer_A[1], 1, val_l1, val_reg);
        llk1_ref::copy_init_fmt<TRANSPOSE>(idx_fmt, idx_reg);
        llk1_ref::copy_tile_fmt(params.buffer_A[2], 2, idx_fmt, idx_reg);
        llk1_ref::copy_tile_fmt(params.buffer_A[3], 3, idx_fmt, idx_reg);
    }
    else
    {
        llk1_ref::copy_init<TRANSPOSE>();
        for (std::uint32_t t = 0; t < 4; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[t], t);
        }
    }
    llk1_ref::copy_done();
#if LLK2_TEST_IMPL == 0
    llk1_ref::topk_init();
    if constexpr (STAGE == 0)
    {
        llk1_ref::topk_local_sort<STABLE>(0, 0, LOGK - 1);
    }
    else if constexpr (STAGE == 1)
    {
        llk1_ref::topk_merge<STABLE>(0, M_ITER, topk_k);
    }
    else if constexpr (STAGE == 2)
    {
        llk1_ref::topk_rebuild<STABLE>(0, false, M_ITER, topk_k, 5, SKIP_SECOND);
    }
    else if constexpr (STAGE == 3)
    {
        if constexpr (STABLE)
        {
            llk1_ref::topk_canonicalize(0); // sampling.cpp: before the stable local sort
        }
        llk1_ref::topk_local_sort<STABLE>(0, 0, 4);
        llk1_ref::topk_merge<STABLE>(0, 0, topk_k);
        llk1_ref::topk_rebuild<STABLE>(0, false, 0, topk_k, 5, 1);
    }
    else
    {
        llk1_ref::topk_canonicalize(0);
    }
#else
    {
        const std::uint32_t base = llk1_ref::section_row(0);
        run_stage(llk::Tensor<val_spec>(base), llk::Tensor<idx_spec>(base + idx_row_offset));
    }
#endif
    llk1_ref::tile_regs_commit();
    llk1_ref::tile_regs_wait();
    if constexpr (IDX_UINT16)
    {
        llk1_ref::pack_reconfig(val_reg, val_l1);
    }
    llk1_ref::pack_tile(0, params.buffer_Res[0]);
    llk1_ref::pack_tile(1, params.buffer_Res[1]);
    if constexpr (IDX_UINT16)
    {
        llk1_ref::pack_reconfig(idx_reg, idx_fmt);
    }
    llk1_ref::pack_tile(2, params.buffer_Res[2]);
    llk1_ref::pack_tile(3, params.buffer_Res[3]);
    llk1_ref::tile_regs_release();
#endif
    (void)tile_out;
}
