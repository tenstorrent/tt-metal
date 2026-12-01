// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X4 decoupled reduce-scatter worker, compute (xrd_common.h): stage 0 copies each P_0 pair to cb_o (the sender ships
// it), stages 1..NST-1 add the received R_{k-1} pair to this die's P_k pair (packed bf16).
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "xrd_common.h"

// X4: B packets (2 B tiles) per Dst acquire: the per-call costs (CB waits / pops / pushes on three TRISCs, the Dst
// handshake) were ~0.23 us per packet with one packet per call, above the reader's and sender's loops (profile with
// AMM_XRD_ACCT, wo 2048). bf16 Dst (fp32_dest_acc_en off): each hop's sum is packed to bf16 anyway, so an fp32 Dst
// changes no result bit that survives the pack, and the bf16 half-Dst holds 8 tiles.

void kernel_main() {
    using namespace xrd;
    constexpr uint32_t T = 2 * B;  // tiles per call
    compute_kernel_hw_startup(CB_P, CB_R, CB_O);
    copy_init(CB_P);
    for (uint32_t i = 0; i < (K0 == 0 ? N : 0); i += B) {
        cb_wait_front(CB_P, T);
        tile_regs_acquire();
        for (uint32_t t = 0; t < T; ++t) {
            copy_tile(CB_P, t, t);
        }
        tile_regs_commit();
        cb_pop_front(CB_P, T);
        cb_reserve_back(CB_O, T);
        tile_regs_wait();
        for (uint32_t t = 0; t < T; ++t) {
            pack_tile(t, CB_O);
        }
        tile_regs_release();
        cb_push_back(CB_O, T);
    }
    constexpr uint32_t KA = K0 == 0 ? 1 : K0;  // the add stages [KA, K1)
    if constexpr (K1 > KA) {
        add_init(CB_P, CB_R);
        for (uint32_t i = 0; i < (K1 - KA) * N; i += B) {
            cb_wait_front(CB_P, T);
            cb_wait_front(CB_R, T);
            tile_regs_acquire();
#ifdef XRD_DELAY
            MATH((riscv_wait(XRD_DELAY * B)));  // slack probe (host AMM_XRD_ADD_DELAY): cycles per packet on the math RISC
#endif
            for (uint32_t t = 0; t < T; ++t) {
                add_tiles(CB_P, CB_R, t, t, t);
            }
            tile_regs_commit();
            cb_pop_front(CB_P, T);
            cb_pop_front(CB_R, T);
            cb_reserve_back(CB_O, T);
            tile_regs_wait();
            for (uint32_t t = 0; t < T; ++t) {
                pack_tile(t, CB_O);
            }
            tile_regs_release();
            cb_push_back(CB_O, T);
        }
    }
}
