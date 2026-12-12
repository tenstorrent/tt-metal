// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Must-not-compile cases (CONTRACT.md: every "Sentence"). Each -DCASE=<n> holds one call the Compute API must refuse;
// python_tests/test_llk2_host.py builds it (-fsyntax-only) and checks that the build fails and that the compiler
// output contains the case's sentence (the table there maps CASE -> op id -> sentence). CASE=0 holds only accepted
// calls and must compile (positive control: a header that refuses everything fails it).

#include <cstdint>

#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/sync.h"
#include "compute_api/vec.h"

using namespace llk;
using F = DataFormat;

namespace
{

/// The DataflowBuffer interface the Compute API needs (CONTRACT.md OP-DATAFLOW); never runs (syntax only).
struct FakeBuffer
{
    std::uint32_t get_read_ptr() const
    {
        return 0x1000;
    }

    std::uint32_t get_write_ptr() const
    {
        return 0x1000;
    }

    void wait_front(std::uint16_t) const
    {
    }

    void pop_front(std::uint16_t)
    {
    }

    void reserve_back(std::uint16_t) const
    {
    }

    void push_back(std::uint16_t)
    {
    }
};

template <std::uint32_t H, std::uint32_t W, F Fmt>
auto l1(std::uint32_t a = 0x10000)
{
    return l1_tensor<H, W, Fmt>(a);
}

template <std::uint32_t H, std::uint32_t W, F Fmt>
auto dst(std::uint32_t r = 0)
{
    return dst_tensor<H, W, Fmt>(r);
}

constexpr F D = kernel_dest_format;

} // namespace

void kernel()
{
    FakeBuffer buf;
    (void)buf;
#if CASE == 0 // positive control: accepted calls
    const auto y = copy(l1<64, 128, F::Float16_b>(), dst<64, 128, D>());
    pack(y, l1<64, 128, F::Float16_b>());
    add<eltwise_binary_modifiers {.bcast = Broadcast::Row}>(l1<64, 128, F::Float16_b>(), l1<32, 128, F::Float16_b>(), dst<64, 128, D>());
    matmul(l1<64, 96, F::Float16_b>(), l1<96, 128, F::Float16_b>(), dst<64, 128, D>());
#elif CASE == 1  // OP-INFRA-TENSOR: not whole tiles
    (void)l1<48, 32, F::Float16_b>();
#elif CASE == 2  // OP-INFRA-TENSOR: view of Dest
    (void)cols<2>(dst<32, 128, D>(), 0);
#elif CASE == 3  // OP-SYNC: no waiting thread
    complete<Thread::None>(as_owned<Thread::Pack, Exu::Packer>(l1<32, 32, F::Float16_b>()));
#elif CASE == 4  // OP-SYNC: pack -> unpack has no semaphore
    complete<Thread::Unpack>(as_owned<Thread::Pack, Exu::Packer>(l1<32, 32, F::Float16_b>()));
#elif CASE == 5  // OP-DEST-RING: an L1 spec
    (void)reserve_back<DestRing<l1_spec<32, 32, F::Float16_b> > >();
#elif CASE == 6  // OP-DEST-RING: Float32 in a 16-bit Dest
    (void)reserve_back<DestRing<dst_spec<32, 32, F::Float32> > >();
#elif CASE == 7  // OP-DEST-RING: 9 tiles do not fit a 16-bit section of 8
    (void)reserve_back<DestRing<dst_spec<96, 96, F::Float16_b> > >();
#elif CASE == 8  // OP-DATAFLOW: run-time spec without a count
    (void)wait_front<runtime_cols<l1_spec<32, 128, F::Float16_b> > >(buf);
#elif CASE == 9  // OP-READ-VALUE: not from a buffer
    (void)read_value(l1<32, 32, F::UInt32>(), 0);
#elif CASE == 10 // OP-READ-VALUE: signed T
    (void)read_value<std::int32_t>(as_owned<Thread::Unpack, Exu::Unpacker>(l1<32, 32, F::UInt32>()), 0);
#elif CASE == 11 // OP-PACK: L1 src
    pack(l1<32, 32, F::Float16_b>(), l1<32, 32, F::Float16_b>());
#elif CASE == 12 // OP-PACK-UNTILIZE: .untilize with a tiled dst
    pack<pack_modifiers {.untilize = true}>(dst<32, 64, D>(), l1<32, 64, F::Float16_b>());
#elif CASE == 13 // OP-PACK-UNTILIZE: .untilize with l1_acc
    pack<pack_modifiers {.l1_acc = Toggle::On, .untilize = true}>(dst<32, 64, D>(), Tensor<l1_row_major_spec<32, 64, F::Float16_b> >(0x10000));
#elif CASE == 14 // OP-PACK: l1_acc into Bfp8_b
    pack<pack_modifiers {.l1_acc = Toggle::On}>(dst<32, 64, D>(), l1<32, 64, F::Bfp8_b>());
#elif CASE == 15 // OP-COPY: a window
    copy(cols<2>(l1<32, 128, F::Float16_b>(), 0), dst<32, 64, D>());
#elif CASE == 16 // OP-COPY: Int32 in a 16-bit Dest
    copy(l1<32, 32, F::Int32>(), dst<32, 32, F::Int32>());
#elif CASE == 17 // OP-COPY: acc of the wrong shape
    copy(l1<32, 64, F::Float16_b>(), dst<32, 32, D>());
#elif CASE == 18 // OP-UNPACK-TILIZE: transpose of a row-major src
    copy<copy_modifiers {.transpose = true}>(Tensor<l1_row_major_spec<32, 64, F::Float16_b> >(0x10000), dst<32, 64, D>());
#elif CASE == 19 // OP-COPY-BCAST: Row with a column-shaped src
    copy<copy_modifiers {.bcast = Broadcast::Row}>(l1<64, 32, F::Float16_b>(), dst<64, 128, D>());
#elif CASE == 20 // OP-COPY-BCAST: bcast and transpose
    copy<copy_modifiers {.transpose = true, .bcast = Broadcast::Row}>(l1<32, 128, F::Float16_b>(), dst<64, 128, D>());
#elif CASE == 21 // OP-MATH-ELTWISE-BINARY: integers
    add(l1<32, 32, F::Int32>(), l1<32, 32, F::Int32>(), dst<32, 32, D>());
#elif CASE == 22 // OP-MATH-ELTWISE-BINARY: .accumulate on add
    add<eltwise_binary_modifiers {.accumulate = true}>(l1<32, 32, F::Float16_b>(), l1<32, 32, F::Float16_b>(), dst<32, 32, D>());
#elif CASE == 23 // OP-MATH-ELTWISE-BINARY: in1 shape
    add(l1<64, 128, F::Float16_b>(), l1<32, 32, F::Float16_b>(), dst<64, 128, D>());
#elif CASE == 24 // OP-...-DEST-REUSE: broadcast with a Dest operand
    {
        const auto d = dst<32, 32, D>();
        mul<eltwise_binary_modifiers {.bcast = Broadcast::Scalar}>(d, l1<32, 32, F::Float16_b>(), d);
    }
#elif CASE == 25 // OP-MATH-REDUCE: scaler of two tiles
    reduce(l1<64, 128, F::Float16_b>(), l1<32, 64, F::Float16_b>(), dst<64, 32, D>());
#elif CASE == 26 // OP-MATH-REDUCE: column reduce
    reduce<reduce_modifiers {.dim = ReduceDim::Col}>(l1<64, 128, F::Float16_b>(), l1<32, 32, F::Float16_b>(), dst<64, 32, D>());
#elif CASE == 27 // OP-MATH-MATMUL: K mismatch
    matmul(l1<64, 96, F::Float16_b>(), l1<64, 128, F::Float16_b>(), dst<64, 128, D>());
#elif CASE == 28 // OP-MATH-MATMUL: overwrite
    matmul<matmul_modifiers {.accumulate = false}>(l1<64, 96, F::Float16_b>(), l1<96, 128, F::Float16_b>(), dst<64, 128, D>());
#elif CASE == 29 // OP-VEC-CORE: L1 tensor
    vec_exp(l1<32, 32, F::Float16_b>());
#elif CASE == 30 // OP-VEC-CORE: input_scale on a function other than exp
    vec_add<vec_modifiers {.input_scale = 0x40000000u}>(dst<32, 32, D>(), dst<32, 32, D>(64));
#elif CASE == 31 // OP-VEC-BINARY-CORE: other of another shape
    vec_add(dst<32, 64, D>(), dst<32, 32, D>(128));
#elif CASE == 32 // OP-VEC-TERNARY-CORE: third operand of another format
    vec_where(dst<32, 32, D>(), dst<32, 32, D>(64), dst<32, 32, F::UInt16>(128));
#elif CASE == 33 // OP-VEC-FORMATS (built with LLK2_DEST_FP32=1): exp has no integer body
    vec_exp(dst<32, 32, F::Int32>());
#elif CASE == 34 // OP-DATAFLOW: a bool where the count goes on a run-time spec
    (void)wait_front<runtime_cols<l1_spec<32, 128, F::Float16_b> > >(buf, true);
#endif
}
