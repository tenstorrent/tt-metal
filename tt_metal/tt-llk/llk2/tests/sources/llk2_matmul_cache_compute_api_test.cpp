// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test: back-to-back matmuls whose Plans differ in one field of the configuration, or not at all, so that a
// matmul that wrongly reused the math thread's or the unpackers' configuration (llk_lib/matmul.h matmul_configure_once,
// llk_lib/unpack.h unpack_configure_once) computes what the previous call's configuration says.
//
// Call i of sequence SEQ writes slot i of the output (SLOT_TILES tiles from tile SLOT_TILES * i). SOLO < 0 runs every
// call of the sequence; SOLO = i runs call i alone, so it is the launch's first matmul and configures: the test's
// oracle for slot i. Sequences (x = buffer A, w = buffer B, both [2 x 2] tiles; formats UNPACK_A_IN and UNPACK_B_IN):
//   0 transpose  x@w, x@w^T (transpose_in1), x@w, x@w^T, x@w^T (a reuse of the same Plan)
//   1 shape      [1x1]@[1x2], [2x1]@[1x1] (in1 held), [1x1]@[1x2], [1x2]@[2x2] (only K differs from the call before:
//                math's configuration is the same), [1x1]@[1x1] (one output column), [1x1]@[1x2], [2x1]@[1x1] as rows
//                of x taken as a window (a different in0 walk)
//   2 formats    x@w, w@x (the two Src formats swapped), x@x, w@w, x@w (needs UNPACK_A_IN != UNPACK_B_IN)
//   3 integers   the bytes of x as UInt8 and as Int8 (sign and magnitude): u@u, u@u, s@s, s@s, u@u, s@u
//   4 tiny       x@w, x0@w with x0 one row of 1x32 tiles (a tiny in0), x@w, x0@w, x0@w
// Another op between two matmuls of the same Plan, x@w, X, x@w: the second matmul finds the math thread holding the
// first one's configuration only if X forgot it (math_forget_configuration through its configure). Slot 1 is X's result;
// slot 3's first word says whether the math thread's record still named call 0's configuration right after X.
//   5 copy       X = copy of x through SrcA (configure_math_formats, set_addr_mod)
//   6 copy_dest  X = copy of x unpacked straight to Dest (needs a 32-bit x and Dest)
//   7 vec_silu   X = silu of a matmul's result, in Dest (an SFPI loop: the compiler's own replay records, math_common.h)
//   8 vec_exp    X = exp of a matmul's result, in Dest (exp's replay records, vec/exp.h)
//   9 reduce     X = row sum of x scaled by w (reduce's replay records and address modifiers; needs A and B of one format)
//  10 silu_glu   x@[w0 w1], X = vec_silu_glu of the two tiles of x@[w0 w1] (pm4's SwiGLU), x@[w0 w1]
//  11 triangle_solve  x@[w0 w1], X = vec_triangle_solve(L = x, rhs = tile 0, out = tile 1) of x@[w0 w1], x@[w0 w1]

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"

// ckernel_globals.h declares these extern; unp_cfg_context is the unpack context unpack.h flips.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY static_cast<std::uint32_t>(MATH_FIDELITY)
#include "compute_api/dest.h"
#include "compute_api/matmul.h"
#include "compute_api/copy.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/sync.h"
#include "compute_api/vec.h"
#include "compute_api/vec_binary.h"
#include "compute_api/vec_triangle_solve.h"

constexpr DataFormat a_format   = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat b_format   = static_cast<DataFormat>(UNPACK_B_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t T       = llk::default_tile_dim;

// Dest rings of the output shapes the sequences use (namespace scope: a reference spec is not a template argument
// inside a template body).
using Ring11 = llk::DestRing<llk::dst_spec<T, T, llk::kernel_dest_format>>;
using Ring12 = llk::DestRing<llk::dst_spec<T, 2 * T, llk::kernel_dest_format>>;
using Ring21 = llk::DestRing<llk::dst_spec<2 * T, T, llk::kernel_dest_format>>;
using RingI  = llk::DestRing<llk::dst_spec<T, T, DataFormat::Int32>>; // integer matmuls accumulate in Int32

inline constexpr llk::matmul_modifiers plain {};
inline constexpr llk::matmul_modifiers transposed {.transpose_in1 = true};

/// One call: acc = in0 @ in1 in a fresh [Rows x Cols] Dest tensor of Ring, packed to slot I. Runs when SOLO says so.
template <std::uint32_t I, class Ring, std::uint32_t Rows, std::uint32_t Cols, llk::matmul_modifiers Mods = plain, class In0, class In1, class Slot>
inline __attribute__((always_inline)) void call(const In0& in0, const In1& in1, const Slot& slot)
{
    if constexpr (SOLO < 0 || SOLO == static_cast<int>(I))
    {
        const auto y = llk::matmul<Mods>(in0, in1, llk::reserve_back<Ring>());
        llk::pack(y, llk::l1_tensor<Rows, Cols, out_format>(slot(I)));
        llk::release(y);
    }
}

/// triangle_solve's L: buffer A's first tile, an FP32 tile at a buffer's front, the unpackers' (as wait_front gives it).
/// Namespace scope: a reference spec is not a template argument inside a template body.
using TriangleL = llk::Tensor<llk::owned_by<llk::l1_spec<T, T, DataFormat::Float32>, llk::Thread::Unpack, llk::Exu::Unpacker>>;

/// Slot 3 of sequences 5..11, first word: written by the math thread after X (white box, see between()).
inline constexpr std::uint32_t probe_forgotten = 0x3F803F80; // two bf16 1.0s: the record no longer names call 0's configuration
inline constexpr std::uint32_t probe_held      = 0x40004000; // two bf16 2.0s: the record still names call 0's configuration

/// Call I = X, an op other than matmul, into slot I. Runs when SOLO says so.
template <std::uint32_t I, class Op, class Slot>
inline __attribute__((always_inline)) void other(const Op& op, const Slot& slot)
{
    if constexpr (SOLO < 0 || SOLO == static_cast<int>(I))
    {
        const auto y = op();
        llk::pack(y, llk::l1_tensor<T, T, out_format>(slot(I)));
        llk::release(y);
    }
}

/// Sequences 5..11: x@w, X, x@w. The formats are template parameters so that nothing here is instantiated for a
/// sequence that does not run (copy and reduce refuse the integer formats).
template <std::uint32_t Seq, DataFormat A, DataFormat B, class Slot>
inline __attribute__((always_inline)) void between(std::uint32_t a, std::uint32_t b, const Slot& slot)
{
    // Calls 0 and 2 (and the matmul inside X for the vec sequences): one Plan, x@w; silu_glu's X needs two tiles, so
    // there w is [w0 w1] and every matmul of the sequence makes [1 x 2] tiles.
    constexpr bool pair = Seq == 10 || Seq == 11;
    constexpr std::uint32_t N = pair ? 2 * T : T;
    using RingM  = std::conditional_t<pair, Ring12, Ring11>;
    const auto x = llk::l1_tensor<T, T, A>(a);
    const auto w = llk::l1_tensor<T, N, B>(b);
    call<0, RingM, T, N>(x, w, slot);
#ifdef LLK_TRISC_MATH
    const void* const held = llk::llk_lib::math_programmed_for; // call 0's configuration (white box, below)
    static_cast<void>(held);                                    // read only when SOLO < 0
#endif
    if constexpr (Seq == 5)
    {
        other<1>([&] { return llk::copy(x, llk::reserve_back<Ring11>()); }, slot);
    }
    else if constexpr (Seq == 6)
    {
        static_assert(A == DataFormat::Float32 && LLK2_DEST_FP32, "a copy straight to Dest: Float32 into a 32-bit Dest");
        const auto xd = llk::l1_tensor<T, T, llk::L1Format {.format = A, .unpack_to_dest = true}>(a);
        other<1>([&] { return llk::copy(xd, llk::reserve_back<Ring11>()); }, slot);
    }
    else if constexpr (Seq == 7)
    {
        other<1>([&] { return llk::vec_silu(llk::matmul(x, w, llk::reserve_back<RingM>())); }, slot);
    }
    else if constexpr (Seq == 8)
    {
        other<1>([&] { return llk::vec_exp(llk::matmul(x, w, llk::reserve_back<RingM>())); }, slot);
    }
    else if constexpr (Seq == 10)
    {
        // pm4's SwiGLU epilogue: silu_glu of the two tiles of x@[w0 w1] (call 0's Plan), into tile 0. Its SFPI loop is the one whose
        // compiler-inserted replay record (ttreplay 0,32,1,1) covers matmul's slots 16..31.
        static_assert(LLK2_DEST_FP32, "vec_silu_glu needs a 32-bit Dest");
        if constexpr (SOLO < 0 || SOLO == 1)
        {
            const auto acc  = llk::matmul(x, w, llk::reserve_back<RingM>());
            const auto last = llk::vec_silu_glu(llk::tile(acc, 0), llk::tile(acc, 1), llk::tile(acc, 0));
            llk::pack(llk::tiles<1>(llk::rejoin(acc, last), 0), llk::l1_tensor<T, T, out_format>(slot(1)));
            llk::release(acc);
        }
    }
    else if constexpr (Seq == 11)
    {
        // triangle_solve: L = x read by the math RISC in place, rhs = tile 0 of x@[w0 w1] (call 0's Plan), out = tile 1.
        static_assert(LLK2_DEST_FP32 && A == DataFormat::Float32, "vec_triangle_solve: an FP32 L and a 32-bit Dest");
        if constexpr (SOLO < 0 || SOLO == 1)
        {
            const auto acc  = llk::matmul(x, w, llk::reserve_back<RingM>());
            const auto last = llk::vec_triangle_solve(TriangleL(a), llk::tile(acc, 0), llk::tile(acc, 1));
            llk::pack(llk::tiles<1>(llk::rejoin(acc, last), 1), llk::l1_tensor<T, T, out_format>(slot(1)));
            llk::release(acc);
        }
    }
    else
    {
        static_assert(A == B, "reduce: the scaler in x's format");
        const auto scaler = llk::l1_tensor<T, T, A>(b);
        other<1>([&] { return llk::reduce<llk::reduce_modifiers {.kind = llk::ReduceKind::Sum}>(x, scaler, llk::reserve_back<Ring11>()); }, slot);
    }
#ifdef LLK_TRISC_MATH
    if constexpr (SOLO < 0)
    {
        // White box, slot 3: after X the math thread no longer holds call 0's configuration: X's configure forgot it
        // (math_common.h), or X is itself a matmul with its own key (reduce by product). Whether a stale
        // record shows in slot 2 depends on what X leaves in the FPU state, e.g. where the compiler put its replay
        // records in X's SFPI loop (pm4's silu_glu: over matmul's slots; here it may not be); this check does not.
        *reinterpret_cast<volatile std::uint32_t*>(slot(3)) = llk::llk_lib::math_programmed_for != held ? probe_forgotten : probe_held;
    }
#endif
    call<2, RingM, T, N>(x, w, slot);
}

/// Sequence Seq. A template, so that only its branch is instantiated (the integer and tiny sequences do not compile
/// with every format). l1_tensor, not Tensor<spec>: inside a template body the SFPI compiler refuses a reference spec as
/// a template argument.
template <std::uint32_t Seq, class Slot>
inline __attribute__((always_inline)) void sequence(std::uint32_t a, std::uint32_t b, const Slot& slot)
{
    if constexpr (Seq == 0)
    {
        const auto x = llk::l1_tensor<T, T, a_format>(a);
        const auto w = llk::l1_tensor<T, T, b_format>(b);
        call<0, Ring11, T, T>(x, w, slot);
        call<1, Ring11, T, T, transposed>(x, w, slot);
        call<2, Ring11, T, T>(x, w, slot);
        call<3, Ring11, T, T, transposed>(x, w, slot);
        call<4, Ring11, T, T, transposed>(x, w, slot);
    }
    else if constexpr (Seq == 1)
    {
        const auto x11 = llk::l1_tensor<T, T, a_format>(a);
        const auto x21 = llk::l1_tensor<2 * T, T, a_format>(a);
        const auto x12 = llk::l1_tensor<T, 2 * T, a_format>(a);
        const auto x22 = llk::l1_tensor<2 * T, 2 * T, a_format>(a);
        const auto w11 = llk::l1_tensor<T, T, b_format>(b);
        const auto w12 = llk::l1_tensor<T, 2 * T, b_format>(b);
        const auto w22 = llk::l1_tensor<2 * T, 2 * T, b_format>(b);
        call<0, Ring12, T, 2 * T>(x11, w12, slot);
        call<1, Ring21, 2 * T, T>(x21, w11, slot);
        call<2, Ring12, T, 2 * T>(x11, w12, slot);
        call<3, Ring12, T, 2 * T>(x12, w22, slot);
        call<4, Ring11, T, T>(x11, w11, slot);
        call<5, Ring12, T, 2 * T>(x11, w12, slot);
        call<6, Ring21, 2 * T, T>(llk::cols<1>(x22, 0), w11, slot); // x's first tile column, a window of the 2 x 2 grid
    }
    else if constexpr (Seq == 2)
    {
        const auto x = llk::l1_tensor<T, T, a_format>(a);
        const auto w = llk::l1_tensor<T, T, b_format>(b);
        call<0, Ring11, T, T>(x, w, slot);
        call<1, Ring11, T, T>(w, x, slot);
        call<2, Ring11, T, T>(x, x, slot);
        call<3, Ring11, T, T>(w, w, slot);
        call<4, Ring11, T, T>(x, w, slot);
    }
    else if constexpr (Seq == 3)
    {
        static_assert(a_format == DataFormat::UInt8, "the integer sequence reads buffer A's bytes as UInt8 and as Int8");
        const auto u = llk::l1_tensor<T, T, DataFormat::UInt8>(a);
        const auto s = llk::l1_tensor<T, T, DataFormat::Int8>(a);
        call<0, RingI, T, T>(u, u, slot);
        call<1, RingI, T, T>(u, u, slot);
        call<2, RingI, T, T>(s, s, slot);
        call<3, RingI, T, T>(s, s, slot);
        call<4, RingI, T, T>(u, u, slot);
        call<5, RingI, T, T>(s, u, slot);
    }
    else if constexpr (Seq >= 5)
    {
        between<Seq, a_format, b_format>(a, b, slot);
    }
    else
    {
        const auto x  = llk::l1_tensor<T, T, a_format>(a);
        const auto x0 = llk::l1_tensor<1, T, a_format, 1, T>(a); // one 1x32 tile: x's first row (tiny in0)
        const auto w  = llk::l1_tensor<T, T, b_format>(b);
        call<0, Ring11, T, T>(x, w, slot);
        call<1, Ring11, T, T>(x0, w, slot);
        call<2, Ring11, T, T>(x, w, slot);
        call<3, Ring11, T, T>(x0, w, slot);
        call<4, Ring11, T, T>(x0, w, slot);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
    const auto slot = [&](std::uint32_t i) { return params.buffer_Res[SLOT_TILES * i]; };
    sequence<SEQ>(params.buffer_A[0], params.buffer_B[0], slot);
}
