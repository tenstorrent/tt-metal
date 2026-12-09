// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compile-only test of what the Compute API makes of Dest views (llk2.ext.dest_views, llk2.ext.dest_views_rt): the
// type rejoin(t, parts...) returns (compute_api/sync.h), and the result types of ops on Dest views with a run-time
// length. Every check is a static_assert on a decltype, so building this file with the device compiler and the
// kernels' include roots is the test (tests/hardware_free/kernels/test_llk2_dest_views_ops.py; no card, no simulator).
// -DEXPECT_FAIL=<n> adds one statement that must NOT compile; the driver checks the compiler's message.
//
// rejoin's synchronisation (the STALLWAIT until the thread's units are idle) is not observable on functional ttsim;
// what this file pins down is its contract in the type: the result is t (its address and release) owned as the last
// part, and parts written on two threads are refused.

#include <cstdint>
#include <type_traits>
#include <utility>

// ckernel_globals.h declares it extern; the unpack context unpack.h flips (a kernel defines it).
extern std::uint32_t unp_cfg_context;

#include "compute_api/copy.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/sync.h"
#include "compute_api/vec.h"

namespace
{
using namespace llk;

constexpr DataFormat bf16 = DataFormat::Float16_b;

/// A release action of its own, to see that rejoin keeps t's.
struct SectionRelease
{
    void operator()() const
    {
    }
};

inline constexpr const auto& acc_spec = dst_spec<32, 4 * 32, kernel_dest_format>; // [1 x 4]
inline constexpr const auto& one_spec = dst_spec<32, 32, kernel_dest_format>;
inline constexpr const auto& in_spec  = l1_spec<32, 4 * 32, bf16>;
inline constexpr const auto& col_spec = dst_spec<4 * 32, 32, kernel_dest_format>; // [4 x 1]

template <const auto& S, Thread T, Exu E, class R = NoRelease>
using Owned = Tensor<owned_by<S, T, E>, R>;

using AccMath   = Owned<acc_spec, Thread::Math, Exu::Fpu, SectionRelease>; // as reserve_back returns it
using AccNobody = Tensor<acc_spec, SectionRelease>;
using TileFpu   = Owned<one_spec, Thread::Math, Exu::Fpu>;
using TileSfpu  = Owned<one_spec, Thread::Math, Exu::Sfpu>;
using TilePackS = Owned<one_spec, Thread::Pack, Exu::Sfpu>; // vec on the pack thread
using TileNone  = Tensor<one_spec>;

template <class T>
const T& v()
{
    return std::declval<const T&>();
}

// ---- rejoin: t, owned as the last part ------------------------------------------------------------------------------

using J1 = decltype(rejoin(v<AccMath>(), v<TileSfpu>()));
static_assert(&J1::spec == &owned_by<acc_spec, Thread::Math, Exu::Sfpu>, "rejoin(acc, e): acc owned as e (math, SFPU)");
static_assert(std::is_base_of_v<SectionRelease, J1>, "rejoin keeps t's release");
static_assert(!std::is_base_of_v<RuntimeCount<true>, J1>);

using J2 = decltype(rejoin(v<AccMath>(), v<TileSfpu>(), v<TileFpu>()));
static_assert(&J2::spec == &owned_by<acc_spec, Thread::Math, Exu::Fpu>, "the LAST part's owner, not the first's");

using J3 = decltype(rejoin(v<AccMath>(), v<TileFpu>(), v<TileSfpu>()));
static_assert(&J3::spec == &owned_by<acc_spec, Thread::Math, Exu::Sfpu>);

using J4 = decltype(rejoin(v<AccNobody>(), v<TilePackS>()));
static_assert(&J4::spec == &owned_by<acc_spec, Thread::Pack, Exu::Sfpu>, "t nobody's: the parts' thread (pack)");

using J5 = decltype(rejoin(v<AccMath>(), v<TileNone>(), v<TileSfpu>()));
static_assert(&J5::spec == &owned_by<acc_spec, Thread::Math, Exu::Sfpu>, "a part nobody wrote is not an owner");

// A Dest tensor holding a count comes back holding it.
using AccRt = Owned<runtime_cols<acc_spec>, Thread::Math, Exu::Fpu, SectionRelease>;
using J6    = decltype(rejoin(v<AccRt>(), v<TileSfpu>()));
static_assert(&J6::spec == &owned_by<runtime_cols<acc_spec>, Thread::Math, Exu::Sfpu> && std::is_base_of_v<RuntimeCount<true>, J6>);

// ---- ops on Dest views with a run-time length (llk2.ext.dest_views_rt) ----------------------------------------------

using InRt  = decltype(cols_up_to<4>(v<Tensor<in_spec>>(), 0, 1));
using AccV  = decltype(cols_up_to<4>(v<AccMath>(), 0, 1));
using AddY  = decltype(add(v<InRt>(), v<InRt>(), v<AccV>()));
static_assert(&AccV::spec == &owned_by<runtime_cols<acc_spec>, Thread::Math, Exu::Fpu> && std::is_base_of_v<NoRelease, AccV>);
static_assert(&AddY::spec == &owned_by<runtime_cols<acc_spec>, Thread::Math, Exu::Fpu>, "add into the view: the view, the FPU's");
using ExpY = decltype(vec_exp(v<AddY>()));
static_assert(&ExpY::spec == &owned_by<runtime_cols<acc_spec>, Thread::Math, Exu::Sfpu>);
using OutRt = decltype(cols_up_to<4>(v<Tensor<l1_spec<32, 4 * 32, bf16>>>(), 0, 1));
using Out   = decltype(pack(v<ExpY>(), v<OutRt>()));
static_assert(&Out::spec == &owned_by<runtime_cols<l1_spec<32, 4 * 32, bf16>>, Thread::Pack, Exu::Packer>);
// Tile rows: rows_up_to of a column of Dest tiles.
using ColV  = decltype(rows_up_to<4>(v<Owned<col_spec, Thread::Math, Exu::Fpu>>(), 1, 2));
using InCol = decltype(rows_up_to<4>(v<Tensor<l1_spec<4 * 32, 32, bf16>>>(), 1, 2));
using AddC  = decltype(add(v<InCol>(), v<InCol>(), v<ColV>()));
static_assert(&AddC::spec == &owned_by<runtime_rows<col_spec>, Thread::Math, Exu::Fpu>);
// A tile of the result (a view of a Dest tensor holding a count) is a plain tile, and packs as one.
using LastTile = decltype(tile(v<ExpY>(), 0));
static_assert(&LastTile::spec == &owned_by<one_spec, Thread::Math, Exu::Sfpu>);
static_assert(std::is_same_v<decltype(pack(v<LastTile>(), v<Tensor<l1_spec<32, 32, bf16>>>())), Tensor<owned_by<l1_spec<32, 32, bf16>, Thread::Pack, Exu::Packer>>>);

#if defined(EMIT_REJOIN)
// rejoin's wait, as code: built for one thread (-DLLK_TRISC_MATH or -DLLK_TRISC_PACK, -O2 -c), each function is
// exactly what rejoin emits there. The driver disassembles them: on its own thread a rejoin is one STALLWAIT on every
// target until the units that thread drives are idle (math: FPU and SFPU; pack: SFPU and packer), on the other
// thread nothing. A rejoin that only re-owns (no wait) fails it.
extern "C" void rejoin_on_math(const AccMath& acc, const TileSfpu& e)
{
    (void)rejoin(acc, e);
}

extern "C" void rejoin_on_pack(const AccNobody& acc, const TilePackS& e)
{
    (void)rejoin(acc, e);
}
#endif

#if defined(EXPECT_FAIL)
#if EXPECT_FAIL == 1
using F = decltype(rejoin(v<AccMath>(), v<TilePackS>())); // acc is math's, the part pack's: two threads
#elif EXPECT_FAIL == 2
using F = decltype(rejoin(v<AccNobody>(), v<TileSfpu>(), v<TilePackS>())); // parts on math and on pack
#elif EXPECT_FAIL == 3
using F = decltype(rejoin(v<AccMath>(), v<TileNone>())); // the last part: nothing wrote it
#elif EXPECT_FAIL == 4
using F = decltype(rejoin(v<AccMath>())); // no part
#elif EXPECT_FAIL == 5
using F = decltype(rejoin(v<AccMath>(), v<Tensor<in_spec>>())); // an L1 part
#elif EXPECT_FAIL == 6
using F = decltype(copy(v<Tensor<in_spec>>(), v<AccV>())); // a fixed-size op into a view holding a run-time count
#elif EXPECT_FAIL == 7
using F = decltype(add(v<Tensor<in_spec>>(), v<Tensor<in_spec>>(), v<AccV>())); // fixed-size add into a run-time view
#elif EXPECT_FAIL == 8
using F = decltype(matmul(v<Tensor<l1_spec<32, 2 * 32, bf16>>>(), v<Tensor<l1_spec<2 * 32, 4 * 32, bf16>>>(), v<AccV>())); // fixed-size matmul
#elif EXPECT_FAIL == 10
// a block-float tiny (1x32) in0: refused by matmul's tiles part (unit U15, verification F1)
using F = decltype(matmul(v<Tensor<l1_spec<1, 2 * 32, DataFormat::Bfp8_b, 1, 32>>>(), v<Tensor<l1_spec<2 * 32, 4 * 32, bf16>>>(), v<Tensor<dst_spec<32, 4 * 32, kernel_dest_format>>>()));
#elif EXPECT_FAIL == 9
// reduce of [2 x 4] tiles writes 2 tiles (one per tile row): not into a view holding a run-time number of tile rows
using F = decltype(reduce(
    v<Tensor<l1_spec<2 * 32, 4 * 32, bf16>>>(),
    v<Tensor<l1_spec<32, 32, bf16>>>(),
    rows_up_to<2>(v<Owned<dst_spec<2 * 32, 32, kernel_dest_format>, Thread::Math, Exu::Fpu>>(), 0, 1)));
#else
#error "EXPECT_FAIL: no such case"
#endif
#endif

} // namespace
