// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test of the Dest views (llk-regen extension llk2.ext.dest_views, tensor/tensor.h): ops on single tiles
// of one Dest ring tensor, named by tile index as LLK 1.0 kernels do (copy_tile(cb, i, k), add_tiles(.., k),
// exp_tile(k), pack_tile(k, cb)). One kernel body for all three threads. Per round, with acc = [1 x N] Dest tiles:
//
//   acc[N-1-i] = A_i                  copy into tile(acc, N-1-i), i = 0..N-1 (reversed: the index is honoured)
//   acc[0]     = A_0 + B_0            add into tile(acc, 0) (overwrites what the copies put there)
//   acc[1]     = exp(acc[1])          vec_exp on tile(acc, 1), on the math thread (VEC_ON_PACK: the pack thread)
//   out        = acc                  PACK_MODE 0: one pack of rejoin(acc, e) (all N tiles at once)
//                                     PACK_MODE 1: pack(tiles<N>(acc, 0)) after rejoin, as a view of the whole
//                                     PACK_MODE 2: one pack per tile, in reverse order, each tile's own hand-off
//
// ROUNDS rounds, each through its own ring section, so both sections and the release order are exercised.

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

inline constexpr auto& in_spec  = llk::l1_spec<tile, N_TILES * tile, in_format>;  // A or B: one tile row of N tiles
inline constexpr auto& out_spec = llk::l1_spec<tile, N_TILES * tile, out_format>; // acc packed
inline constexpr auto& one_out  = llk::l1_spec<tile, tile, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<tile, N_TILES * tile, llk::kernel_dest_format>;

using OutTensor = llk::Tensor<out_spec>; // named outside the template: a reference spec is a valid argument only here (C++17)
using OneTensor = llk::Tensor<one_out>;

constexpr llk::vec_modifiers vec_mods {.thread = VEC_ON_PACK ? llk::Thread::Pack : llk::Thread::Math};
static_assert(!(VEC_ON_PACK && PACK_MODE != 2), "a rejoin joins parts written on one thread: with the SFPU on pack, pack each tile");

/// One round: a template, so that only the pack form PackMode names is instantiated (in a plain function, both
/// branches of an if constexpr are, and rejoin refuses parts written on two threads at compile time).
template <std::uint32_t PackMode, class Acc, class In>
inline __attribute__((always_inline)) void round_body(const Acc& acc, const In& a, const In& b, RUNTIME_PARAMETERS params, std::uint32_t out_at)
{
    for (std::uint32_t i = 0; i < N_TILES; ++i)
    {
        llk::copy(llk::cols<1>(a, i), llk::tile(acc, N_TILES - 1 - i)); // 1.0: copy_tile(cb_a, i, N-1-i)
    }
    llk::add(llk::cols<1>(a, 0), llk::cols<1>(b, 0), llk::tile(acc, 0)); // 1.0: add_tiles(cb_a, cb_b, 0, 0, 0)
    const auto e = llk::vec_exp<vec_mods>(llk::tile(acc, 1));           // 1.0: exp_tile(1)
    if constexpr (PackMode == 0)
    {
        llk::pack(llk::rejoin(acc, e), OutTensor(params.buffer_Res[out_at])); // 1.0: pack_tile per tile
    }
    else if constexpr (PackMode == 1)
    {
        llk::pack(llk::tiles<N_TILES>(llk::rejoin(acc, e), 0), OutTensor(params.buffer_Res[out_at]));
    }
    else
    {
        for (std::uint32_t k = N_TILES; k-- > 0;) // 1.0: pack_tile(k, cb_out, k)
        {
            if (k == 1)
            {
                llk::pack(e, OneTensor(params.buffer_Res[out_at + k])); // the SFPU's result: its hand-off
            }
            else
            {
                llk::pack(llk::tile(acc, k), OneTensor(params.buffer_Res[out_at + k]));
            }
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
    using AccRing = llk::DestRing<acc_spec>;
    const auto a  = llk::Tensor<in_spec>(params.buffer_A[0]);
    const auto b  = llk::Tensor<in_spec>(params.buffer_B[0]);
    for (std::uint32_t round = 0; round < ROUNDS; ++round)
    {
        const auto acc = llk::reserve_back<AccRing>(); // 1.0: tile_regs_acquire
        round_body<PACK_MODE>(acc, a, b, params, round * N_TILES);
        llk::release(acc); // 1.0: tile_regs_release
    }
}
