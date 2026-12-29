// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Copy-path dispatch shared by the Quasar 2.0 test kernels: a Float32 source takes the direct (unpack-to-dest) path
// under one Dest borrow per block (the gtests run it at a 32-bit Dest only); the 16-bit formats go through SrcA.

#include <cstdint>

#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/tile_move_copy.h"

template <typename In>
constexpr bool DIRECT = In::descriptor.format == DataFormat::Float32;

template <typename In>
void copy_init(In in) {
    if constexpr (DIRECT<In>) {
        ckernel::experimental::copy_direct_to_dest_init(in);
    } else {
        ckernel::experimental::copy_src_to_dest_init(in);
    }
}

template <std::uint32_t N, typename In>
void copy_block(In in, std::uint32_t start_itile = 0, std::uint32_t start_idst = 0) {
    if constexpr (DIRECT<In>) {
        // One Dest loan for the whole block; the copies do not borrow.
        ckernel::experimental::tile_regs_borrow<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
        ckernel::experimental::copy_direct_to_dest_block<N, 1>(in, start_itile, start_idst);
        ckernel::experimental::tile_regs_return<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
    } else {
        ckernel::experimental::copy_src_to_dest_block<N, 1>(in, start_itile, start_idst);
    }
}
