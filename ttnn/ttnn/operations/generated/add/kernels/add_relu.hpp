// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, fused activations: the RELU on an operand's DEST slot, as a chain element of the kernel library (a
// DEST-only unary op on the library's UnaryOp base), so the chain keeps owning the ring handshakes, the DEST section
// and the init.
//
// Why not the library's compute_kernel_lib::Relu: it is declared in kernel_lib/eltwise/unary/activations.hpp, whose
// .inl includes and instantiates every activation of the family, and on Quasar two of them do not compile
// (gelu_derivative_tile_init / gelu_derivative_tile and leaky_relu_tile_init / leaky_relu_tile are not declared for
// this part). This element is that library element's body, verbatim, over api/compute/eltwise_unary/relu.h alone.
// What would close the gap: activations.inl guarding the Quasar-absent activations (or one header per activation).

#pragma once

#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/relu.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"

namespace add_relu {

namespace ckl = compute_kernel_lib;

// D[Slot] = max(D[Slot], 0), in place.
template <ckl::Dst Slot = ckl::Dst::D0>
struct Relu : ckl::UnaryOp<Relu<Slot>, Slot> {
    static ALWI void init() { ckernel::relu_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { ckernel::relu_tile(ckl::to_u32(Slot) + slot_offset); }
};

// D0 = relu?(D0) + relu?(D1): the operand RELUs and the vector unit's add of the operand-RELU path as
// one chain element, so the chain issues one SFPU init per DEST group instead of three (Relu<D0>, Relu<D1> and
// AddBinary are three distinct SFPU elements, which the chain re-inits per group). On Quasar relu_tile_init() and
// add_binary_tile_init() are the same plain SFPU init (_llk_math_eltwise_sfpu_init_, no op-specific state), so one
// init serves the three calls; on another architecture the element re-inits before each op, as the three elements
// would. The add is AddBinary's (default rounding, the kernel's DEST mode).
template <bool ReluIn0, bool ReluIn1>
struct ReluAdd : ckl::BinaryOp<ReluAdd<ReluIn0, ReluIn1>, ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0> {
    static ALWI void init() { ckernel::add_binary_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        constexpr uint32_t d0 = ckl::to_u32(ckl::Dst::D0), d1 = ckl::to_u32(ckl::Dst::D1);
#if !defined(ARCH_QUASAR)
        if constexpr (ReluIn0 || ReluIn1) {
            ckernel::relu_tile_init();
        }
#endif
        if constexpr (ReluIn0) {
            ckernel::relu_tile(d0 + slot_offset);
        }
        if constexpr (ReluIn1) {
            ckernel::relu_tile(d1 + slot_offset);
        }
#if !defined(ARCH_QUASAR)
        ckernel::add_binary_tile_init();
#endif
        ckernel::add_binary_tile(d0 + slot_offset, d1 + slot_offset, d0 + slot_offset);
    }
};

}  // namespace add_relu
