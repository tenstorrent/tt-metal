// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY. LLK 1.0 building blocks for the matmul / reduce / pack / pack-untilize / unpack-tilize LLK 2.0 tests,
// in the style of llk1_ref.h (one kernel body for all three threads; each block runs only on its own thread).
// Call sequences are the tt-llk harness's own LLK 1.0 tests: tests/sources/matmul_test.cpp, reduce_test.cpp,
// pack_test.cpp (relu), pack_l1_acc_test.cpp, pack_untilize_test.cpp, unpack_tilize_test.cpp.

#pragma once

#include <cstdint>

#include "llk1_ref.h"

#ifdef LLK_TRISC_UNPACK
#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_AB_reduce.h"
#include "llk_unpack_tilize.h"
#endif
#ifdef LLK_TRISC_MATH
#include "llk_math_matmul.h"
#include "llk_math_reduce.h"
#endif
#ifdef LLK_TRISC_PACK
#include "llk_pack_untilize.h"
#endif

namespace llk1_ref
{

// ---------------------------------------------------------------------------------------------------------------
// Pack configure variants (LLK1 pack_relu_config / pack_reconfig_l1_acc / untilize and tilize pack modes).
// ---------------------------------------------------------------------------------------------------------------

/// hw_configure with the unpackers' tile sizes (bytes) in the tile-size GPRs, which the matmul unpack MOP strides
/// by (matmul_test.cpp passes them; llk1_ref::hw_configure leaves them 0).
inline void hw_configure_sized(std::uint32_t tile_size_pack, std::uint32_t tile_a, std::uint32_t tile_b)
{
    hw_configure(tile_size_pack);
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, 4, 4, tile_a, tile_b);
#endif
    (void)tile_a;
    (void)tile_b;
}

/// hw_configure with a pack relu config word (pack_relu_config: mode in bits 0..1, 1 = ZERO_RELU).
inline void hw_configure_relu(std::uint32_t tile_size_pack, std::uint32_t relu_config)
{
    hw_configure(tile_size_pack);
#ifdef LLK_TRISC_PACK
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
        formats.pack_src, formats.pack_dst, tile_size_pack, FACE_R_DIM, TILE_C_DIM, 4, false, false, relu_config);
    _llk_pack_init_wrapper_<PackMode::Default, false>(formats.pack_dst);
#endif
    (void)relu_config;
}

/// pack_reconfig_l1_acc: subsequent packs add into L1 (1) or overwrite it (0).
inline void pack_l1_acc(std::uint32_t enable)
{
#ifdef LLK_TRISC_PACK
    _llk_pack_reconfig_l1_acc_(enable);
#endif
    (void)enable;
}

// ---------------------------------------------------------------------------------------------------------------
// matmul (LLK1 mm_block_init + matmul_block): in0 [RT, KT] tiles x in1 [KT, CT] tiles, accumulated over KT into
// Dest tiles 0 .. RT*CT-1 (row-major). transpose: in1 tiles transposed (mm_init's transpose).
// ---------------------------------------------------------------------------------------------------------------

template <ckernel::MathFidelity fidelity>
inline void matmul_init(bool transpose, std::uint32_t ct, std::uint32_t rt, std::uint32_t kt)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_AB_matmul_init_<>(transpose ? 1 : 0, ct, rt, kt, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_matmul_init_<fidelity, 0>(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, transpose ? 1 : 0, ct, rt);
#endif
    (void)transpose;
    (void)ct;
    (void)rt;
    (void)kt;
}

/// One K step k of the block: in0 tile column k, in1 tile row k (byte base addresses of the whole operands).
template <ckernel::MathFidelity fidelity>
inline void matmul_step(
    std::uint32_t in0, std::uint32_t in1, std::uint32_t k, std::uint32_t tile_a, std::uint32_t tile_b, std::uint32_t ct, std::uint32_t rt, std::uint32_t kt)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_AB_matmul_<>(
        L1_ADDRESS(in0), L1_ADDRESS(in1), k, k * ct, tile_a, tile_b, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE, ct, rt, kt);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_matmul_<fidelity, 0>(0, ct, rt);
#endif
    (void)in0;
    (void)in1;
    (void)k;
    (void)tile_a;
    (void)tile_b;
    (void)ct;
    (void)rt;
    (void)kt;
}

inline void matmul_uninit()
{
#ifdef LLK_TRISC_MATH
    _llk_math_matmul_uninit_();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// reduce (LLK1 reduce_init / reduce_tile / reduce_uninit) with the pack reduce mask.
// ---------------------------------------------------------------------------------------------------------------

template <ckernel::PoolType pool, ckernel::ReduceDim dim, ckernel::MathFidelity fidelity>
inline void reduce_init()
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_AB_reduce_init_<pool, dim>(ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_reduce_init_<pool, dim, is_fp32_dest_acc_en, fidelity>(ckernel::DEFAULT_TENSOR_SHAPE);
#endif
#ifdef LLK_TRISC_PACK
    _llk_pack_reduce_mask_config_<dim>(ckernel::DEFAULT_TENSOR_SHAPE);
#endif
}

/// reduce_tile: Dest tile dst_index folds in the data tile at byte address in, times the scaler tile.
template <ckernel::PoolType pool, ckernel::ReduceDim dim, ckernel::MathFidelity fidelity>
inline void reduce_tile(std::uint32_t in, std::uint32_t scaler, std::uint32_t dst_index)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_AB_reduce_<pool, dim>(L1_ADDRESS(in), L1_ADDRESS(scaler));
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_reduce_<pool, dim, is_fp32_dest_acc_en, fidelity, false>(dst_index, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
    (void)in;
    (void)scaler;
    (void)dst_index;
}

inline void reduce_pack_mask_clear()
{
#ifdef LLK_TRISC_PACK
    _llk_pack_reduce_mask_clear_();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// pack untilize (LLK1 pack_untilize_init<block_ct_dim, full_ct_dim> / pack_untilize_block / _uninit). The math side
// sets Blackhole's Dest remap (pack_untilize_init's configure_remap) before the producer writes Dest.
// ---------------------------------------------------------------------------------------------------------------

/// unpack + math configure as hw_configure; pack configured for PackMode::Untilize (untilize_init follows).
inline void hw_configure_untilize(std::uint32_t tile_size_pack, bool configure_pack)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, 4, 4);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_pack_sync_init_<sync, is_fp32_dest_acc_en>();
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
#endif
#ifdef LLK_TRISC_PACK
    if (configure_pack)
    {
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Untilize>(formats.pack_src, formats.pack_dst, tile_size_pack);
    }
    _llk_pack_dest_init_<sync, is_fp32_dest_acc_en>();
#endif
    (void)tile_size_pack;
    (void)configure_pack;
}

inline void dest_remap(bool enable)
{
#ifdef LLK_TRISC_MATH
    _llk_math_reconfig_remap_wrapper_(enable);
#endif
    (void)enable;
}

template <std::uint32_t block_ct, std::uint32_t full_ct>
inline void untilize_init()
{
#ifdef LLK_TRISC_PACK
    _llk_pack_untilize_init_wrapper_<block_ct, full_ct>(formats.pack_src, formats.pack_dst, FACE_R_DIM, 4);
#endif
}

/// Dest tiles 0 .. block_ct-1 -> 32 rows of block_ct*32 datums at byte address dst (row stride full_ct*32).
template <std::uint32_t block_ct, std::uint32_t full_ct>
inline void untilize_block(std::uint32_t dst)
{
#ifdef LLK_TRISC_PACK
    _llk_pack_untilize_wrapper_<block_ct, full_ct>(L1_ADDRESS(dst), formats.pack_dst, FACE_R_DIM, 4, 0);
#endif
    (void)dst;
}

inline void untilize_uninit()
{
#ifdef LLK_TRISC_PACK
    _llk_pack_untilize_uninit_wrapper_(formats.pack_src);
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// unpack tilize (LLK1 tilize_init / tilize_block / tilize_uninit). On Blackhole the math datacopy and the packer
// run in PackMode::Tilize (as the harness's unpack_tilize_test does); tilized_pack = false keeps the pack in the
// default mode (hybrid: the LLK 2.0 copy leaves a canonical tiled Dest).
// ---------------------------------------------------------------------------------------------------------------

template <bool tilized_pack>
inline void hw_configure_tilize(std::uint32_t tile_size_pack, std::uint32_t ct)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, 4, 4);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_pack_sync_init_<sync, is_fp32_dest_acc_en>();
#endif
#ifdef LLK_TRISC_PACK
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, tile_size_pack);
    if constexpr (tilized_pack)
    {
        _llk_pack_init_with_src_wrapper_<PackMode::Tilize, false>(
            formats.pack_src, formats.pack_dst, FACE_R_DIM, TILE_C_DIM, 4, false, false, 1, _llk_pack_skip_bh_tilize_workaround_wrapper_(formats.unpack_A_src));
    }
    else
    {
        _llk_pack_init_wrapper_<PackMode::Default, false>(formats.pack_dst);
    }
    _llk_pack_dest_init_<sync, is_fp32_dest_acc_en>();
#endif
    (void)tile_size_pack;
    (void)ct;
}

/// tilize_init(icb, ct): unpack tilize of rows ct tiles wide; math datacopy in tilize mode.
inline void tilize_init(std::uint32_t ct)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_tilize_init_wrapper_(formats.unpack_A_src, formats.unpack_A_dst, ct, FACE_R_DIM, false, 4);
#endif
#ifdef LLK_TRISC_MATH
    constexpr bool is_int = formats.math == ckernel::to_underlying(DataFormat::Int32) || formats.math == ckernel::to_underlying(DataFormat::UInt32) ||
                            formats.math == ckernel::to_underlying(DataFormat::UInt16);
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, is_int, PackMode::Tilize>(
        ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4), formats.math);
#endif
    (void)ct;
}

/// Tile j of the tile row whose first datum is at byte address row (row stride: tilize_init's ct tiles).
inline void tilize_tile(std::uint32_t row, std::uint32_t j, std::uint32_t dst_index)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_tilize_wrapper_(L1_ADDRESS(row), j, formats.unpack_A_src, formats.unpack_A_dst, 0, FACE_R_DIM, 4, false);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
        dst_index, formats.math, formats.math, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4));
#endif
    (void)row;
    (void)j;
    (void)dst_index;
}

inline void tilize_uninit()
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_tilize_uninit_wrapper_(formats.unpack_A_dst, 4);
#endif
}

} // namespace llk1_ref
