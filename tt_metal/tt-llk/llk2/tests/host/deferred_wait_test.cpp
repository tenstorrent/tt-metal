// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Hardware-free test of deferred waits (inc/common/compute_api/deferred.h, wait_front_deferred). No board, no
// simulator.
//
// Host build (C++20, deferred.h alone): main() runs the handle against a buffer that counts its calls. A handle waits
// for its pages once, at the first of: an op's arrive (detail::arrive, what every op that takes one calls between its
// unpack configure and its execute) or its release; release then pops them. Nothing waits at wait_front_deferred.
//
// Device build (-DDEVICE_OPS, the device compiler with the kernels' include roots, -fsyntax-only): the ops that take a
// handle (add, sub, mul, matmul, reduce, copy) accept it as any L1 input, with the result type they give for Tensors;
// a call with Tensors only still takes the op's own overload.
//
// -DEXPECT_FAIL=<n> adds one statement that must NOT compile (the cases at the end): RISC-side access to a handle's
// data, its views, the forms not ported, an op that does not take a handle, copying a handle, and the library's own
// path to the handle's tensor (detail::DeferredAccess::tensor, detail::operand_tensor: they need a DeferredKey, which
// only the ops' deferred entries can make, and which a forged key cannot stand in for: it is taken by value and
// cannot be copied or moved). The driver
// tests/hardware_free/kernels/test_llk2_deferred_wait.py builds each and checks the compiler's message.

#include <cstdint>
#include <type_traits>
#include <utility>

#if defined(DEVICE_OPS)
// ckernel_globals.h declares it extern; the unpack context unpack.h flips (a kernel defines it).
extern std::uint32_t unp_cfg_context;
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/sync.h"
#endif
#include "compute_api/dataflow.h"
#include "compute_api/deferred.h"

namespace
{
using namespace llk;

inline constexpr const auto& x_spec  = l1_spec<32, 2 * 32, DataFormat::Float16_b>; // [1, 2] tiles
inline constexpr const auto& w_spec  = l1_spec<2 * 32, 2 * 32, DataFormat::Float16_b>;
inline constexpr const auto& rt_spec = runtime_cols<l1_spec<32, 8 * 32, DataFormat::Float16_b>>; // [1, <= 8]

/// A dataflow buffer as compute_api/dataflow.h needs one: it counts its calls and the pages asked for.
struct Buffer
{
    std::uint32_t waits = 0, waited = 0, pops = 0, popped = 0;

    void wait_front(std::uint32_t pages)
    {
        ++waits;
        waited += pages;
    }

    void pop_front(std::uint32_t pages)
    {
        ++pops;
        popped += pages;
    }

    void reserve_back(std::uint32_t)
    {
    }

    void push_back(std::uint32_t)
    {
    }

    std::uint32_t get_read_ptr() const
    {
        return 0x100;
    }

    std::uint32_t get_write_ptr() const
    {
        return 0x200;
    }
};

using Handle = decltype(wait_front_deferred<x_spec>(std::declval<Buffer&>()));

/// Whether T has a member `address` (a Tensor does; a handle must not).
template <class T, class = void>
inline constexpr bool has_address = false;
template <class T>
inline constexpr bool has_address<T, std::void_t<decltype(std::declval<const T&>().address)>> = true;

// The handle: not a Tensor, no address, the unpackers' L1 spec of x_spec's shape.
static_assert(is_deferred_front<Handle> && !std::is_same_v<Handle, Tensor<Handle::spec>>);
static_assert(!has_address<Handle> && has_address<Tensor<x_spec>>, "a handle gives no address");
// Move-only: one handle per wait.
static_assert(!std::is_copy_constructible_v<Handle> && !std::is_copy_assignable_v<Handle>, "a handle is not copied");
static_assert(std::is_move_constructible_v<Handle> && !std::is_move_assignable_v<Handle>, "a handle is moved into a new one");
// The key: neither copied nor moved nor bit-copied, so only a fresh one (made by the ops' deferred entries) is a key.
static_assert(!std::is_copy_constructible_v<detail::DeferredKey> && !std::is_move_constructible_v<detail::DeferredKey>, "a key is not copied");
static_assert(!std::is_copy_assignable_v<detail::DeferredKey> && !std::is_move_assignable_v<detail::DeferredKey>, "a key is not assigned");
static_assert(!std::is_trivially_copyable_v<detail::DeferredKey> && !std::is_default_constructible_v<detail::DeferredKey>, "no key from outside");
static_assert(Handle::spec.storage == Storage::L1 && Handle::spec.thread == Thread::Unpack && Handle::spec.shape.sizes[TileX] == 2);
// The ops' deferred overloads: on when some operand is a handle and every one is a Tensor or a handle.
template <class... T>
inline constexpr bool deferred_enabled = std::is_same_v<if_deferred_operands<T...>, int>;
template <class, class = void>
inline constexpr bool sfinae_on = false;
template <class T>
inline constexpr bool sfinae_on<T, std::void_t<if_deferred_operands<T>>> = true;
static_assert(deferred_enabled<Handle, Tensor<x_spec>> && deferred_enabled<Tensor<x_spec>, Handle> && deferred_enabled<Handle, Handle>);
static_assert(!sfinae_on<Tensor<x_spec>> && !sfinae_on<int> && sfinae_on<Handle>, "Tensors only: the op's own overload");

#if defined(DEVICE_OPS)
inline constexpr const auto& acc_spec = dst_spec<32, 2 * 32, kernel_dest_format>;
inline constexpr const auto& one_spec = dst_spec<32, 32, kernel_dest_format>;
inline constexpr const auto& s_spec   = l1_spec<32, 32, DataFormat::Float16_b>;
using Acc                             = Tensor<owned_by<acc_spec, Thread::Math, Exu::Fpu>>;
using One                             = Tensor<owned_by<one_spec, Thread::Math, Exu::Fpu>>;
using X                               = Tensor<owned_by<x_spec, Thread::Unpack, Exu::Unpacker>>;
using W                               = Tensor<owned_by<w_spec, Thread::Unpack, Exu::Unpacker>>;
using S                               = Tensor<owned_by<s_spec, Thread::Unpack, Exu::Unpacker>>;
using HW                              = decltype(wait_front_deferred<w_spec>(std::declval<Buffer&>()));
using HS                              = decltype(wait_front_deferred<s_spec>(std::declval<Buffer&>()));

template <class T>
const T& v();

// A handle in any L1 input gives the op's result for Tensors.
static_assert(std::is_same_v<decltype(add(v<Handle>(), v<X>(), v<Acc>())), decltype(add(v<X>(), v<X>(), v<Acc>()))>);
static_assert(std::is_same_v<decltype(sub(v<X>(), v<Handle>(), v<Acc>())), decltype(sub(v<X>(), v<X>(), v<Acc>()))>);
static_assert(std::is_same_v<decltype(mul(v<Handle>(), v<Handle>(), v<Acc>())), decltype(mul(v<X>(), v<X>(), v<Acc>()))>);
static_assert(std::is_same_v<decltype(matmul(v<Handle>(), v<HW>(), v<Acc>())), decltype(matmul(v<X>(), v<W>(), v<Acc>()))>);
static_assert(std::is_same_v<decltype(reduce(v<Handle>(), v<HS>(), v<One>())), decltype(reduce(v<X>(), v<S>(), v<One>()))>);
static_assert(std::is_same_v<decltype(copy(v<Handle>(), v<Acc>())), decltype(copy(v<X>(), v<Acc>()))>);
#endif

} // namespace

#if defined(DEVICE_OPS) && defined(EMIT_ORDER)
// The order an op issues its work in, observed in the code (the driver disassembles the unpack thread's build): with
// handles, add's unpack configure (the configure-once check of unpack_programmed_for, then the configure) comes before
// the buffers' waits (calls of buffer_wait), and the first UNPACR after them; with wait_front the waits come first.
extern "C" void buffer_wait(std::uint32_t pages);
extern "C" void buffer_pop(std::uint32_t pages);

/// A buffer whose wait and pop are calls the listing shows.
struct MarkedBuffer
{
    void wait_front(std::uint32_t pages) const
    {
        buffer_wait(pages);
    }

    void pop_front(std::uint32_t pages)
    {
        buffer_pop(pages);
    }

    std::uint32_t get_read_ptr() const
    {
        return 0x1000;
    }
};

extern "C" void add_deferred(MarkedBuffer& a, MarkedBuffer& b, const Acc& acc)
{
    const auto x = wait_front_deferred<x_spec>(a);
    const auto y = wait_front_deferred<x_spec>(b);
    static_cast<void>(add(x, y, acc));
    release(x);
    release(y);
}

extern "C" void add_wait_front(MarkedBuffer& a, MarkedBuffer& b, const Acc& acc)
{
    const auto x = wait_front<x_spec>(a);
    const auto y = wait_front<x_spec>(b);
    static_cast<void>(add(x, y, acc));
    release(x);
    release(y);
}

// The same for matmul (in0 and in1 handles) and reduce (in and scaler handles): each op's both waits between its
// configure and its first UNPACR.
extern "C" void matmul_deferred(MarkedBuffer& a, MarkedBuffer& b, const Acc& acc)
{
    const auto x = wait_front_deferred<x_spec>(a);
    const auto w = wait_front_deferred<w_spec>(b);
    static_cast<void>(matmul(x, w, acc));
    release(x);
    release(w);
}

extern "C" void matmul_wait_front(MarkedBuffer& a, MarkedBuffer& b, const Acc& acc)
{
    const auto x = wait_front<x_spec>(a);
    const auto w = wait_front<w_spec>(b);
    static_cast<void>(matmul(x, w, acc));
    release(x);
    release(w);
}

extern "C" void reduce_deferred(MarkedBuffer& a, MarkedBuffer& b, const One& acc)
{
    const auto x = wait_front_deferred<x_spec>(a);
    const auto s = wait_front_deferred<s_spec>(b);
    static_cast<void>(reduce<reduce_modifiers {.kind = ReduceKind::Max}>(x, s, acc));
    release(x);
    release(s);
}

// An op on a moved-from handle, asserts compiled out (this build has no ENABLE_LLK_ASSERT): the trap (an ebreak)
// before the op's waits and unpacks, not an unpack of the address the empty handle held.
extern "C" void add_after_move(MarkedBuffer& a, MarkedBuffer& b, const Acc& acc)
{
    auto x       = wait_front_deferred<x_spec>(a);
    const auto y = wait_front_deferred<x_spec>(b);
    const auto z = std::move(x);
    static_cast<void>(add(x, y, acc)); // x is empty
    release(z);
    release(y);
}

// The same after release (the handle is empty): an op on a released handle (attn2 mutant A5: the pages popped before
// the op reads them) traps before its UNPACR; a second release traps before a second pop.
extern "C" void add_after_release(MarkedBuffer& a, MarkedBuffer& b, const Acc& acc)
{
    const auto x = wait_front_deferred<x_spec>(a);
    const auto y = wait_front_deferred<x_spec>(b);
    release(x);
    static_cast<void>(add(x, y, acc)); // x is empty
    release(y);
}

extern "C" void double_release(MarkedBuffer& a)
{
    const auto x = wait_front_deferred<x_spec>(a);
    release(x);
    release(x); // x is empty
}

extern "C" void reduce_wait_front(MarkedBuffer& a, MarkedBuffer& b, const One& acc)
{
    const auto x = wait_front<x_spec>(a);
    const auto s = wait_front<s_spec>(b);
    static_cast<void>(reduce<reduce_modifiers {.kind = ReduceKind::Max}>(x, s, acc));
    release(x);
    release(s);
}
#endif

namespace
{

#if defined(EXPECT_FAIL)
[[maybe_unused]] void must_not_compile(Buffer& buffer, std::uint32_t n)
{
    const auto h = wait_front_deferred<x_spec>(buffer);
    static_cast<void>(h);
    static_cast<void>(n);
#if EXPECT_FAIL == 1
    static_cast<void>(h.address); // no address: the pages may not be there
#elif EXPECT_FAIL == 2
    static_cast<void>(read_value(h, 0));
#elif EXPECT_FAIL == 3
    row(h, 0);
#elif EXPECT_FAIL == 4
    rows<1>(h, 0);
#elif EXPECT_FAIL == 5
    cols<1>(h, n);
#elif EXPECT_FAIL == 6
    tile(h, 1);
#elif EXPECT_FAIL == 7
    tiles<2>(h, 0);
#elif EXPECT_FAIL == 8
    narrow<Cols, 1>(h, 1);
#elif EXPECT_FAIL == 9
    narrow<Cols, 1, 0>(h);
#elif EXPECT_FAIL == 10
    select<Rows>(h, 0);
#elif EXPECT_FAIL == 11
    cols_up_to<2>(h, 0, n);
#elif EXPECT_FAIL == 12
    rows_up_to<1>(h, 0, n);
#elif EXPECT_FAIL == 13
    narrow_up_to<Cols, 2>(h, 0, n);
#elif EXPECT_FAIL == 14
    tiles<2, 0>(h);
#elif EXPECT_FAIL == 15
    row_major_cols<1>(h, 0);
#elif EXPECT_FAIL == 16
    wait_front_deferred<x_spec>(buffer, n == 0); // a conditional deferred wait
#elif EXPECT_FAIL == 17
    AbsentBuffer none(0);
    wait_front_deferred<x_spec>(none);
#elif EXPECT_FAIL == 18
    wait_front_deferred<rt_spec>(buffer); // a run-time size without its count
#elif EXPECT_FAIL == 19
    wait_front_deferred<x_spec>(buffer, n); // a count for a spec without a run-time size
#elif EXPECT_FAIL == 20
    const Tensor<x_spec> t = h; // not a Tensor
    static_cast<void>(t);
#elif EXPECT_FAIL == 21
#if defined(DEVICE_OPS)
    pack(h, reserve_back<x_spec>(buffer)); // an op that takes no handle (pack reads Dest)
#else
#error "case 21 needs DEVICE_OPS"
#endif
#elif EXPECT_FAIL == 22
#if defined(DEVICE_OPS)
    const auto acc = Tensor<owned_by<dst_spec<32, 2 * 32, kernel_dest_format>, Thread::Math, Exu::Fpu>>(0);
    add(h, 1u, acc); // an operand that is neither a Tensor nor a handle
#else
#error "case 22 needs DEVICE_OPS"
#endif
#elif EXPECT_FAIL == 23
    const auto copy = h; // a second handle for the same wait
    static_cast<void>(copy);
#elif EXPECT_FAIL == 24
    auto other = wait_front_deferred<x_spec>(buffer);
    other      = h; // copy assignment
#elif EXPECT_FAIL == 25
    auto other = wait_front_deferred<x_spec>(buffer);
    auto moved = wait_front_deferred<x_spec>(buffer);
    other      = std::move(moved); // move assignment: other's pending pages would be dropped
#elif EXPECT_FAIL == 26
    [](auto by_value) { static_cast<void>(by_value); }(h); // passed by value: a copy
#elif EXPECT_FAIL == 27
    static_cast<void>(detail::DeferredAccess::tensor(h).address); // the library's path: needs a DeferredKey
#elif EXPECT_FAIL == 28
    static_cast<void>(detail::operand_tensor(h).address); // the same through operand_tensor
#elif EXPECT_FAIL == 29
    static_cast<void>(detail::DeferredAccess::tensor(detail::DeferredKey {}, h).address); // no key from outside
#elif EXPECT_FAIL == 30
    static_cast<void>(detail::operand_tensor({}, h).address); // nor by copy-list-initialization
#elif EXPECT_FAIL == 31
    // a forged key (an object that is not a key, reinterpreted): taken by value, it would have to be copied
    static_cast<void>(detail::DeferredAccess::tensor(*reinterpret_cast<const detail::DeferredKey*>(&n), h).address);
#elif EXPECT_FAIL == 32
    static_cast<void>(detail::operand_tensor(*reinterpret_cast<const detail::DeferredKey*>(&n), h).address); // the same through operand_tensor
#elif EXPECT_FAIL == 33
    // nor moved from (a forged rvalue)
    static_cast<void>(detail::DeferredAccess::tensor(std::move(*reinterpret_cast<detail::DeferredKey*>(&n)), h).address);
#elif EXPECT_FAIL == 34
    // nor bit-cast from another object's bytes into a fresh key (not trivially copyable)
    static_cast<void>(detail::DeferredAccess::tensor(__builtin_bit_cast(detail::DeferredKey, static_cast<char>(n)), h).address);
#else
#error "EXPECT_FAIL: no such case"
#endif
}
#endif

} // namespace

#if !defined(DEVICE_OPS)
int main()
{
    int failed = 0;

    // Nothing waits at wait_front_deferred. (The handle's address, the read pointer's, reaches only the op: the device
    // tests check the op reads the right pages.)
    {
        Buffer in;
        const auto h = wait_front_deferred<x_spec>(in);
        failed += in.waits != 0 || in.pops != 0;
        // An op's arrive waits once (two inputs of one op on the same handle: still once); release pops, no wait.
        detail::arrive(h);
        detail::arrive(h);
        failed += in.waits != 1 || in.waited != 2 || in.pops != 0;
        release(h);
        failed += in.waits != 1 || in.pops != 1 || in.popped != 2;
    }
    // Released unconsumed: release waits, then pops.
    {
        Buffer in;
        release(wait_front_deferred<x_spec>(in));
        failed += in.waits != 1 || in.waited != 2 || in.pops != 1 || in.popped != 2;
    }
    // A run-time size: the count's pages.
    {
        Buffer in;
        volatile std::uint32_t three = 3;
        const auto h                 = wait_front_deferred<rt_spec>(in, three);
        failed += in.waits != 0;
        release(h);
        failed += in.waits != 1 || in.waited != 3 || in.popped != 3;
    }
    // Moved: the new handle waits and pops; the moved-from one is empty, and an op's arrive on it or its release is an
    // LLK_ASSERT and the always-on trap (asserts compiled out: still the trap), with no wait or pop.
    {
        Buffer in;
        auto h            = wait_front_deferred<x_spec>(in);
        const int asserts = llk_assert_failures;
        const int traps   = llk_deferred_traps;
        auto moved        = std::move(h);
        detail::arrive(moved); // waited before the move or after: the record moves with the pages
        detail::arrive(h);
        failed += llk_deferred_traps != traps + 1;
        release(h);
        failed += llk_assert_failures != asserts + 2 || llk_deferred_traps != traps + 2 || in.waits != 1 || in.pops != 0;
        release(moved);
        failed += in.waits != 1 || in.pops != 1 || in.popped != 2 || llk_assert_failures != asserts + 2 || llk_deferred_traps != traps + 2;
        // Moved after an op waited: the new handle does not wait again.
        auto w = wait_front_deferred<x_spec>(in);
        detail::arrive(w);
        auto w2 = std::move(w);
        release(w2);
        failed += in.waits != 2 || in.pops != 2 || llk_assert_failures != asserts + 2 || llk_deferred_traps != traps + 2;
    }
    // Released: the handle is empty, as a moved-from one. An op's arrive on it afterwards (a use after the pop) or a
    // second release is an LLK_ASSERT and the always-on trap, with no wait and no second pop; a const handle too.
    {
        Buffer in;
        const auto h      = wait_front_deferred<x_spec>(in);
        const int asserts = llk_assert_failures;
        const int traps   = llk_deferred_traps;
        detail::arrive(h);
        release(h);
        failed += in.waits != 1 || in.pops != 1 || in.popped != 2 || llk_deferred_traps != traps;
        detail::arrive(h); // use after release
        failed += llk_assert_failures != asserts + 1 || llk_deferred_traps != traps + 1 || in.waits != 1 || in.pops != 1;
        release(h); // double release
        failed += llk_assert_failures != asserts + 2 || llk_deferred_traps != traps + 2 || in.waits != 1 || in.pops != 1 || in.popped != 2;
        // Released unconsumed (release waited): an op afterwards still traps, nothing waits again.
        const auto u = wait_front_deferred<x_spec>(in);
        release(u);
        failed += in.waits != 2 || in.pops != 2;
        detail::arrive(u);
        failed += llk_assert_failures != asserts + 3 || llk_deferred_traps != traps + 3 || in.waits != 2 || in.pops != 2;
        // A moved-into handle released: empty too; the moved-from one stays empty.
        auto v  = wait_front_deferred<x_spec>(in);
        auto v2 = std::move(v);
        release(v2);
        release(v2);
        failed += llk_assert_failures != asserts + 4 || llk_deferred_traps != traps + 4 || in.waits != 3 || in.pops != 3;
    }
    // A Tensor operand: arrive is nothing.
    {
        Buffer in;
        const auto t = wait_front<x_spec>(in);
        detail::arrive(t);
        failed += in.waits != 1;
        release(t);
    }
    return failed;
}
#endif
