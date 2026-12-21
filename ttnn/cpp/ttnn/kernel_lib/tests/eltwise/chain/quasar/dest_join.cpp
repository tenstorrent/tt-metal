// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 compute kernel for tests/ttnn/unit_tests/kernel_lib/quasar/test_chain_dest_join_quasar.py: an
// eltwise_chain joining a DEST window the kernel acquired (DestWindow::Join / JoinAndPack). Tile k of the chain's
// walk lives in DEST slot k, where the kernel put it.
//
// Exactly one CASE_* define picks the kernel:
//   CASE_MATMUL    bmm_metal2.cpp with its commit / pack / release replaced by a JoinAndPack chain. Per output
//                  sub-block of sub_h rows x Nt columns, the kernel accumulates each tile over Kt into slot k, then
//                  calls JoinAndPack(grid(sub_h, Nt).block_size(block), ACT, PackTile). ACT_RELU, ACT_GELU or
//                  ACT_SILU picks the activation. The reader delivers output tiles row by row, so a sub-block of
//                  whole rows is consecutive. CT args: Mt, Kt, Nt, sub_h, block.
//   CASE_BIAS      out = relu(a @ w + bias's first row), one 32x32 matmul (K = 1) per output tile, group tiles per
//                  window: Join(UnaryBcast<Row, bias>) fills slot k, the kernel re-inits matmul and accumulates
//                  a @ w into slot k, then JoinAndPack(PackTile with PackRelu::Zero). CT args: num_tiles, group.
//   CASE_PARTIALS  out = a @ w + p: the kernel's matmul into slot k, then JoinAndPack(DestReuseBinary<Add, p,
//                  DEST_TO_SRCA>, PackTile). CT args: num_tiles, group.
//   CASE_COPY      out = exp(a): the kernel's copy_tile into slot k, then Join(Exp) and the kernel's own pack
//                  (join_and_pack 0), or JoinAndPack(Exp, PackTile) (join_and_pack 1). CT args: num_tiles, group,
//                  join_and_pack.
// The kernel re-inits its own op after a chain, because the chain's inits re-program unpack and math.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/activations.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"

using namespace compute_kernel_lib;

void kernel_main() {
#if defined(CASE_MATMUL)
#if defined(ACT_GELU)
    using Act = Gelu<>;
#elif defined(ACT_SILU)
    using Act = Silu<>;
#else
    using Act = Relu<>;
#endif
    const uint32_t Mt = get_arg(args::Mt);
    const uint32_t Kt = get_arg(args::Kt);
    const uint32_t Nt = get_arg(args::Nt);
    const uint32_t sub_h = get_arg(args::sub_h);
    const uint32_t block = get_arg(args::block);
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    for (uint32_t mt = 0; mt < Mt; mt += sub_h) {
        matmul_init(dfb::in0, dfb::in1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < sub_h * Nt; ++k) {
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                in0.wait_front(1);
                in1.wait_front(1);
                matmul_tiles(dfb::in0, dfb::in1, 0, 0, k);
                in0.pop_front(1);
                in1.pop_front(1);
            }
        }
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
            IterationShape::grid(sub_h, Nt).block_size(block),
            Act{},
            PackTile<output(dfb::out, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize)>{out});
    }

#elif defined(CASE_BIAS) || defined(CASE_PARTIALS)
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t group = get_arg(args::group);
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer in2(dfb::in2);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
    for (uint32_t t = 0; t < num_tiles; t += group) {
        tile_regs_acquire();
#if defined(CASE_BIAS)
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::Join>(
            IterationShape::tiles(group), UnaryBcast<BroadcastDim::Row, input(dfb::in2)>{in2});
#endif
        matmul_init(dfb::in0, dfb::in1);
        for (uint32_t k = 0; k < group; ++k) {
            in0.wait_front(1);
            in1.wait_front(1);
            matmul_tiles(dfb::in0, dfb::in1, 0, 0, k);
            in0.pop_front(1);
            in1.pop_front(1);
        }
#if defined(CASE_BIAS)
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
            IterationShape::tiles(group),
            PackTile<output(
                dfb::out,
                ReservePolicy::PerTile,
                PushPolicy::PerTile,
                DataFormatReconfig::Enabled,
                TileAddressing::Direct,
                DestAccumulation::Disabled,
                L1Accumulation::Disabled,
                PackRelu::Zero)>{out});
#else
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
            IterationShape::tiles(group),
            DestReuseBinary<BinaryFpuOp::Add, input(dfb::in2), DestReuseType::DEST_TO_SRCA>{in2},
            PackTile<output(dfb::out)>{out});
#endif
    }

#elif defined(CASE_COPY)
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t group = get_arg(args::group);
    const uint32_t join_and_pack = get_arg(args::join_and_pack);
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in0, dfb::out);
    for (uint32_t t = 0; t < num_tiles; t += group) {
        copy_init(dfb::in0);
        in0.wait_front(group);
        tile_regs_acquire();
        for (uint32_t k = 0; k < group; ++k) {
            copy_tile(dfb::in0, k, k);
        }
        in0.pop_front(group);
        if (join_and_pack) {
            eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
                IterationShape::tiles(group), Exp<>{}, PackTile<output(dfb::out)>{out});
        } else {
            eltwise_chain<InitReconfigOwner::Chain, DestWindow::Join>(IterationShape::tiles(group), Exp<>{});
            tile_regs_commit();
            out.reserve_back(group);
            tile_regs_wait();
            for (uint32_t k = 0; k < group; ++k) {
                pack_tile(k, dfb::out);
            }
            tile_regs_release();
            out.push_back(group);
        }
    }

#else
#error "dest_join.cpp: define one CASE_*"
#endif
}
