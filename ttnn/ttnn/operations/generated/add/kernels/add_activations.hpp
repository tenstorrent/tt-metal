// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, fused activations: RELU, SILU, GELU, TANH, SIGMOID and SQUARE as DEST-only chain elements, and the
// three lists of a call (on the sum, on tensor parameter "a", on "b") as compile-time lists of them, which the compute
// kernel splices into its eltwise_chain: out = act(act_a(a) + act_b(b)), one chain element per activation, so the
// chain keeps owning the ring handshakes, the DEST section and the per-element init (once per DEST group, or once at
// boot where the chain's SFPU elements are all one type).
//
// The host passes each list as a define of activation ids (add_program_artifacts.ACTIVATION_IDS): ADD_ACTS_SUM,
// ADD_ACTS_A, ADD_ACTS_B, e.g. "4,6" for tanh then square; an absent define is the empty list.
//
// Why not the library's compute_kernel_lib::{Relu, Sigmoid, Tanh, Gelu} (eltwise/unary/activations.hpp) and Square
// (misc.hpp): activations.inl includes and instantiates every activation of its family, and on Quasar two of them do
// not compile (gelu_derivative_tile_init / gelu_derivative_tile and leaky_relu_tile_init / leaky_relu_tile are not
// declared for this part); the library has no SILU element at all. Each element below is the library element's body
// over the single API header of its activation (relu.h, gelu.h, compute_kernel_api.h). One difference: GELU, TANH and
// SIGMOID take the call's math_approx_mode (APPROX: passed through, never checked) where the library's Gelu
// hard-codes the fast form. What would close the gap: activations.inl guarding the Quasar-absent activations (or one
// header per activation) and a Silu element.

#pragma once

#include <tuple>
#include <type_traits>

#include "api/compute/compute_kernel_api.h"  // sigmoid_tile, silu_tile, tanh_tile, square_tile
#include "api/compute/eltwise_unary/gelu.h"
#include "add_relu.hpp"

namespace add_act {

namespace ckl = compute_kernel_lib;

// The call's math_approx_mode. The JIT build declares APPROX on the math thread only, where the activation calls
// below run (each is MATH(...) alone); elsewhere the value is never read.
#if defined(TRISC_MATH)
constexpr bool approx = APPROX;
#else
constexpr bool approx = false;
#endif

// Activation ids: add_program_artifacts.ACTIVATION_IDS. GELU16 is the host's choice for a GELU that ends the sum's list
// of a result narrower than float32 (NARROW_LAST_GELU), not an activation of its own.
enum : uint32_t { RELU = 1, SILU = 2, GELU = 3, TANH = 4, SIGMOID = 5, SQUARE = 6, GELU16 = 7 };

template <ckl::Dst Slot>
struct Silu : ckl::UnaryOp<Silu<Slot>, Slot> {
    static ALWI void init() { ckernel::silu_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { ckernel::silu_tile(ckl::to_u32(Slot) + slot_offset); }
};

// Wide: the GELU of the DEST's width (DST_ACCUM_MODE; with a 32-bit DEST the rational erf and a Newton reciprocal per
// element, within 1 float32 ulp). Not Wide: the 16-bit GELU (the piecewise CDF polynomial, within 1 bfloat16 ulp of
// GELU, rounded to bfloat16 in DEST), for a result that the pack stores in 16 bits or fewer anyway: the same values
// at a fraction of the vector unit's work. The DEST tile index is the same in both (the call's DEST mode is the
// hardware's; the template argument picks the arithmetic only).
template <ckl::Dst Slot, bool Wide = true>
struct Gelu : ckl::UnaryOp<Gelu<Slot, Wide>, Slot> {
    static constexpr bool wide = Wide && DST_ACCUM_MODE;
    static ALWI void init() { ckernel::gelu_tile_init<approx, wide>(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        ckernel::gelu_tile<approx, wide>(ckl::to_u32(Slot) + slot_offset);
    }
};

template <ckl::Dst Slot>
struct Tanh : ckl::UnaryOp<Tanh<Slot>, Slot> {
    static ALWI void init() { ckernel::tanh_tile_init<approx>(); }
    static ALWI void exec_impl(uint32_t slot_offset) { ckernel::tanh_tile<approx>(ckl::to_u32(Slot) + slot_offset); }
};

template <ckl::Dst Slot>
struct Sigmoid : ckl::UnaryOp<Sigmoid<Slot>, Slot> {
    static ALWI void init() { ckernel::sigmoid_tile_init<approx>(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        ckernel::sigmoid_tile<VectorMode::RC, approx>(ckl::to_u32(Slot) + slot_offset);
    }
};

template <ckl::Dst Slot>
struct Square : ckl::UnaryOp<Square<Slot>, Slot> {
    static ALWI void init() { ckernel::square_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { ckernel::square_tile(ckl::to_u32(Slot) + slot_offset); }
};

// The chain element of activation id K on DEST slot Slot.
template <uint32_t K, ckl::Dst Slot>
struct Element;
template <ckl::Dst Slot>
struct Element<RELU, Slot> {
    using type = add_relu::Relu<Slot>;
};
template <ckl::Dst Slot>
struct Element<SILU, Slot> {
    using type = Silu<Slot>;
};
template <ckl::Dst Slot>
struct Element<GELU, Slot> {
    using type = Gelu<Slot>;
};
template <ckl::Dst Slot>
struct Element<GELU16, Slot> {
    using type = Gelu<Slot, false>;
};
template <ckl::Dst Slot>
struct Element<TANH, Slot> {
    using type = Tanh<Slot>;
};
template <ckl::Dst Slot>
struct Element<SIGMOID, Slot> {
    using type = Sigmoid<Slot>;
};
template <ckl::Dst Slot>
struct Element<SQUARE, Slot> {
    using type = Square<Slot>;
};

// A list of activations, applied in order. `on<Slot>` is its chain elements on that slot, a tuple that chain()
// splices in place (the empty list splices nothing).
template <uint32_t... Ks>
struct List {
    static constexpr uint32_t size = sizeof...(Ks);
    // exactly one RELU: the packer's clamp on the sum, the fused add_relu::ReluAdd on an operand
    static constexpr bool is_relu = std::is_same_v<List, List<RELU>>;
    template <ckl::Dst Slot>
    using on = std::tuple<typename Element<Ks, Slot>::type...>;
};

namespace detail {
template <class E>
ALWI auto as_tuple(E e) {
    return std::make_tuple(e);
}
template <class... Es>
ALWI auto as_tuple(std::tuple<Es...> t) {
    return t;
}
}  // namespace detail

// eltwise_chain(shape, elements...) where an argument may also be a tuple of elements (an activation list's `on<>`),
// spliced in place: chain(shape, Load{a}, ActsA::on<D0>{}, Add{}, ActsSum::on<D0>{}, Pack{out}).
template <class... Args>
ALWI void chain(ckl::IterationShape shape, Args... args) {
    std::apply(
        [&](auto... elements) { ckl::eltwise_chain(shape, elements...); },
        std::tuple_cat(detail::as_tuple(args)...));
}

}  // namespace add_act

#ifndef ADD_ACTS_SUM
#define ADD_ACTS_SUM
#endif
#ifndef ADD_ACTS_A
#define ADD_ACTS_A
#endif
#ifndef ADD_ACTS_B
#define ADD_ACTS_B
#endif
