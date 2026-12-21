// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// eltwise_chain joining a DEST window the kernel acquired (DestWindow::Join / JoinAndPack), for
// tests/ttnn/unit_tests/kernel_lib/test_chain_dest_join.py. Tile k of the Ht x Wt walk lives in DEST slot k.
//
// CT args: [mode, Ht, Wt, block]. Inputs a (c_0) and b (c_1) and the output (c_16) each hold Ht * Wt tiles.
//   0  copy_tile a into slots 0..n-1, then JoinAndPack(Exp, PackTile)                       out = exp(a)
//   1  copy_tile a into slots 0..n-1, then Join(Exp), then the kernel packs                 out = exp(a)
//   2  copy_tile a into slots 0..n-1, then JoinAndPack(DestReuseBinary<Mul, b>, PackTile)   out = a * b
//   3  Join(CopyTile a), then the kernel's add_reuse_dest_tiles of b, then
//      JoinAndPack(Exp, PackTile)                                                           out = exp(a + b)
// Modes 10..15 must fail to compile (one static_assert each):
//   10 Join with a PackTile           11 JoinAndPack without a PackTile     12 lane width 2
//   13 DEST accumulation              14 a PerOuter output                  15 L1 accumulation

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"

void kernel_main() {
    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_b = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t Wt = get_compile_time_arg_val(2);
    constexpr uint32_t block = get_compile_time_arg_val(3);
    constexpr uint32_t n = Ht * Wt;

    using namespace compute_kernel_lib;
    DataflowBuffer a(cb_a);
    DataflowBuffer b(cb_b);
    DataflowBuffer out(cb_out);
    compute_kernel_hw_startup(cb_a, cb_b, cb_out);

    const IterationShape shape = IterationShape::grid(Ht, Wt).block_size(block);
    using Out = PackTile<output(cb_out, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize)>;

    // The kernel's own fill: a's tiles into slots 0..n-1 of a window it acquires.
    auto copy_fill = [&]() {
        copy_init(cb_a);
        a.wait_front(n);
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; ++k) {
            copy_tile(cb_a, k, k);
        }
        a.pop_front(n);
    };

    if constexpr (mode == 0) {
        copy_fill();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(shape, Exp<>{}, Out{out});
    } else if constexpr (mode == 1) {
        copy_fill();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::Join>(shape, Exp<>{});
        tile_regs_commit();
        out.reserve_back(n);
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile(k, cb_out);
        }
        tile_regs_release();
        out.push_back(n);
    } else if constexpr (mode == 2) {
        copy_fill();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
            shape, DestReuseBinary<BinaryFpuOp::Mul, input(cb_b), DestReuseType::DEST_TO_SRCA>{b}, Out{out});
    } else if constexpr (mode == 3) {
        tile_regs_acquire();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::Join>(shape, CopyTile<input(cb_a)>{a});
        // The chain left the unpacker and math on its copy, so the kernel re-inits its own op.
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_b);
        b.wait_front(n);
        for (uint32_t k = 0; k < n; ++k) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_b, k, k);
        }
        b.pop_front(n);
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(shape, Exp<>{}, Out{out});
    } else if constexpr (mode == 10) {
        tile_regs_acquire();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::Join>(shape, CopyTile<input(cb_a)>{a}, Out{out});
    } else if constexpr (mode == 11) {
        tile_regs_acquire();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(shape, CopyTile<input(cb_a)>{a});
    } else if constexpr (mode == 12) {
        tile_regs_acquire();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
            shape, CopyTile<input(cb_a), Dst::D1>{a}, PackTile<output(cb_out), Dst::D1>{out});
    } else if constexpr (mode == 13) {
        tile_regs_acquire();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
            shape,
            BinaryFpu<
                BinaryFpuOp::Add,
                input(cb_a, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                input(cb_b, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block),
                Dst::D0,
                DestAccumulation::WholeShape>{a, b},
            PackTile<output(
                cb_out,
                ReservePolicy::None,
                PushPolicy::None,
                DataFormatReconfig::Enabled,
                TileAddressing::Direct,
                DestAccumulation::WholeShape)>{out});
    } else if constexpr (mode == 14) {
        tile_regs_acquire();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
            shape,
            CopyTile<input(cb_a)>{a},
            PackTile<output(cb_out, ReservePolicy::PerOuter, PushPolicy::PerOuter)>{out});
    } else if constexpr (mode == 15) {
        tile_regs_acquire();
        eltwise_chain<InitReconfigOwner::Chain, DestWindow::JoinAndPack>(
            shape,
            CopyTile<input(cb_a)>{a},
            PackTile<output(
                cb_out,
                ReservePolicy::OneUpfront,
                PushPolicy::OneAtEnd,
                DataFormatReconfig::Enabled,
                TileAddressing::Direct,
                DestAccumulation::Disabled,
                L1Accumulation::Enabled)>{out});
    } else {
        static_assert(mode <= 3, "dest_join.cpp: unknown mode");
    }
}
