// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test of Dest views with a run-time length (llk-regen extension llk2.ext.dest_views_rt,
// tensor/tensor.h): ops on n tiles of a Dest ring tensor from tile s, n and s known only at run time (harness runtime
// parameters COUNT and START), and views of the Dest tensor those ops return (it holds the count). One kernel body for
// all three threads, one build for every (s, n). Per round, with acc a Dest tensor of N tiles, A and B N tiles in L1:
//
//   acc        = A                              copy, tile by tile (tile(acc, i))
//   y          = A[s, s+n) + B[s, s+n)          add into the view cols_up_to<N>(acc, s, n) (KIND 0: acc is [1 x N])
//                                               or rows_up_to<N>(acc, s, n) (KIND 1: acc is [N x 1])
//   e          = exp(y)                         vec_exp on the view: the count comes from y
//   out[0, N)  = rejoin(acc, e)                 the whole acc: A outside [s, s+n), exp(A + B) inside
//   out[N, N+n)        = e                      pack of the run-time view, to n tiles (a run-time L1 view)
//   out[N+n]           = tile n-1 of e          a view of a Dest tensor holding a count (KIND 1: row(e, n-1))
//
// ROUNDS rounds, each through its own ring section.

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"

// ckernel_globals.h declares these extern; unp_cfg_context is the unpack context unpack.h flips.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#define LLK2_DEST_FP32 is_fp32_dest_acc_en
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "compute_api/sync.h"
#include "compute_api/vec.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t tile    = llk::default_tile_dim;

// KIND 0: one tile row of N tiles; KIND 1: one tile column of N tiles (the same bytes in L1, tile after tile).
constexpr std::uint32_t grid_h = KIND == 0 ? tile : N_TILES * tile;
constexpr std::uint32_t grid_w = KIND == 0 ? N_TILES * tile : tile;

inline constexpr auto& in_spec  = llk::l1_spec<grid_h, grid_w, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<grid_h, grid_w, out_format>;
inline constexpr auto& one_out  = llk::l1_spec<tile, tile, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<grid_h, grid_w, llk::kernel_dest_format>;

using InTensor  = llk::Tensor<in_spec>; // named outside the template: a reference spec is a valid argument only here (C++17)
using OutTensor = llk::Tensor<out_spec>;
using OneTensor = llk::Tensor<one_out>;

/// n tiles of t from tile s, along the tile grid's one long dim: a view with a run-time length.
template <class T>
inline __attribute__((always_inline)) auto run_of(const T& t, std::uint32_t s, std::uint32_t n)
{
    if constexpr (KIND == 0)
    {
        return llk::cols_up_to<N_TILES>(t, s, n);
    }
    else
    {
        return llk::rows_up_to<N_TILES>(t, s, n);
    }
}

/// Tile i of a tensor holding a count: tile(t, i), or for a column of tiles row(t, i) (a narrow along its run-time dim).
template <class T>
inline __attribute__((always_inline)) auto held_tile(const T& t, std::uint32_t i)
{
    if constexpr (KIND == 0)
    {
        return llk::tile(t, i);
    }
    else
    {
        return llk::row(t, i);
    }
}

/// One round: a template on the tensors, so that only KIND's branch is instantiated (in a plain function, or on
/// non-dependent arguments, both branches of an if constexpr are).
template <class Acc, class In>
inline __attribute__((always_inline)) void round_body(const Acc& acc, const In& a, const In& b, RUNTIME_PARAMETERS params, std::uint32_t out_at)
{
    const std::uint32_t s = params.START;
    const std::uint32_t n = params.COUNT;
    for (std::uint32_t i = 0; i < N_TILES; ++i)
    {
        if constexpr (KIND == 0)
        {
            llk::copy(llk::cols<1>(a, i), llk::tile(acc, i));
        }
        else
        {
            llk::copy(llk::tile(a, i), llk::tile(acc, i));
        }
    }
    const auto y = llk::add(run_of(a, s, n), run_of(b, s, n), run_of(acc, s, n)); // into a Dest view of n tiles
    const auto e = llk::vec_exp(y);                                               // n tiles: y's count
    llk::pack(llk::rejoin(acc, e), OutTensor(params.buffer_Res[out_at]));
    llk::pack(e, run_of(OutTensor(params.buffer_Res[out_at + N_TILES]), 0, n));
    llk::pack(held_tile(e, n - 1), OneTensor(params.buffer_Res[out_at + N_TILES + n]));
}

void run_kernel(RUNTIME_PARAMETERS params)
{
    using AccRing = llk::DestRing<acc_spec>;
    const InTensor a(params.buffer_A[0]);
    const InTensor b(params.buffer_B[0]);
    const std::uint32_t per_round = N_TILES + params.COUNT + 1;
    for (std::uint32_t round = 0; round < ROUNDS; ++round)
    {
        const auto acc = llk::reserve_back<AccRing>(); // 1.0: tile_regs_acquire
        round_body(acc, a, b, params, round * per_round);
        llk::release(acc); // 1.0: tile_regs_release
    }
}
