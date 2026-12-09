// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Host-only test of the Dest views (llk-regen extension llk2.ext.dest_views, inc/common/tensor/tensor.h): tile(t, i),
// tiles<N>(t, i0), and narrow / rows / cols / row on Dest tensors. No board, no simulator.
//
//   g++ -std=c++20 -Wall -Wextra -Werror -DTENSIX_FIRMWARE -Istubs -I../../inc/common
//       -I<tt-metal>/tt_metal/hw/inc/internal/tt-1xx/blackhole dest_views_test.cpp -o dest_views_test && ./dest_views_test
//
// What holds at compile time is static_asserts below; main() checks what only a run can: that a run-time first tile
// past the tensor reaches LLK_ASSERT (counted by stubs/llk_assert.h). -DEXPECT_FAIL=<n> adds one statement that must
// NOT compile; tests/hardware_free/kernels/test_llk2_dest_views.py builds each and checks the compiler's message.

#include <cstdint>
#include <type_traits>

#include "tensor/tensor.h"

namespace
{
using namespace llk;

constexpr DataFormat bf16 = DataFormat::Float16_b;

inline constexpr const auto& row8_spec = dst_spec<32, 8 * 32, bf16>;              // [1 x 8]: a 16-bit two-section section
inline constexpr const auto& grid_spec = dst_spec<2 * 32, 4 * 32, bf16>;          // [2 x 4]
inline constexpr const auto& fp32_spec = dst_spec<32, 4 * 32, DataFormat::Float32>; // [1 x 4]: a 32-bit section
inline constexpr const auto& l1_row    = l1_spec<32, 4 * 32, bf16>;

/// The math thread's FPU owns it, as reserve_back returns it.
inline constexpr const auto& owned_row8 = owned_by<row8_spec, Thread::Math, Exu::Fpu>;

constexpr std::uint32_t base = 512; // the second 16-bit section

// A tile of a Dest tensor is the 32x32 Dest tensor 64 rows per tile in, owner kept, no release.
constexpr Tensor<owned_row8> acc(base);
static_assert(dest_rows_per_tile(row8_spec) == 64 && dest_rows_per_tile(fp32_spec) == 64);
static_assert(tile(acc, 3).address == base + 3 * 64);
static_assert(same_except_owner(decltype(tile(acc, 3))::spec, dst_spec<32, 32, bf16>));
static_assert(decltype(tile(acc, 3))::spec.thread == Thread::Math && decltype(tile(acc, 3))::spec.exu == Exu::Fpu);
static_assert(std::is_base_of_v<NoRelease, decltype(tile(acc, 3))>);
// A run of tiles is one tile row of them, Dest-strided: the same spec as the ring would give a [1 x N] tensor.
static_assert(tiles<4>(acc, 2).address == base + 2 * 64);
static_assert(same_except_owner(decltype(tiles<4>(acc, 2))::spec, dst_spec<32, 4 * 32, bf16>));
static_assert(tiles<2, 6>(acc).address == base + 6 * 64);
// Equal runs are one spec (one Tensor type), whatever they were cut from.
static_assert(&decltype(tiles<2>(acc, 0))::spec == &decltype(tiles<2>(tiles<4>(acc, 2), 1))::spec);
// A view of a view.
static_assert(tile(tiles<4>(acc, 2), 1).address == base + 3 * 64);

// A [2 x 4] Dest tensor: tile i is row-major, as 1.0's Dest tile index; a tile row is a contiguous view.
constexpr Tensor<grid_spec> grid(0);
static_assert(tile(grid, 5).address == 5 * 64);
static_assert(row(grid, 1).address == 4 * 64 && same(decltype(row(grid, 1))::spec, dst_spec<32, 4 * 32, bf16>));
static_assert(rows<2>(grid, 0).address == 0 && same(decltype(rows<2>(grid, 0))::spec, grid_spec));
static_assert(cols<4>(grid, 0).address == 0);                                                      // all columns: contiguous
static_assert(cols<2>(row(grid, 1), 2).address == 4 * 64 + 2 * 64);                               // columns of one tile row
static_assert(same(decltype(cols<2>(row(grid, 1), 2))::spec, dst_spec<32, 2 * 32, bf16>));
static_assert(narrow<Cols, 3, 1>(row(grid, 0)).address == 64);
static_assert(tiles<4>(grid, 4).address == row(grid, 1).address);

// 32-bit Dest: 64 rows a tile too (a Dest row holds 16 datums of either width).
constexpr Tensor<fp32_spec> wide(256);
static_assert(tile(wide, 2).address == 256 + 128 && decltype(tile(wide, 2))::spec.format == DataFormat::Float32);

// Run-time lengths (llk2.ext.dest_views_rt): the bound's block in the spec, the dim marked run time, the length in the
// Tensor. Tile rows of any Dest tensor; tile columns of one tile row.
constexpr std::uint32_t three = 3;
static_assert(cols_up_to<4>(acc, 2, three).address == base + 2 * 64 && cols_up_to<4>(acc, 2, three).count == 3);
static_assert(same_except_owner(decltype(cols_up_to<4>(acc, 2, three))::spec, runtime_cols<dst_spec<32, 4 * 32, bf16>>));
static_assert(&decltype(cols_up_to<4>(acc, 2, three))::spec == &owned_by<runtime_cols<dst_spec<32, 4 * 32, bf16>>, Thread::Math, Exu::Fpu>);
static_assert(std::is_base_of_v<NoRelease, decltype(cols_up_to<4>(acc, 2, three))>);
static_assert(rows_up_to<2>(grid, 1, 1).address == 4 * 64 && rows_up_to<2>(grid, 1, 1).count == 1);
static_assert(&decltype(rows_up_to<2>(grid, 0, 1))::spec == &runtime_rows<grid_spec>); // the whole grid as bound
static_assert(is_dest_laid_out(decltype(rows_up_to<1>(grid, 1, 1))::spec));            // pack's layout holds by construction
static_assert(narrow_up_to<Cols, 2>(row(grid, 1), 1, 2).address == 4 * 64 + 64);
static_assert(cols_up_to<2>(wide, 1, 2).address == 256 + 64);                           // 32-bit Dest: 64 rows a tile
// A bound may reach past the parent's end: only the run-time length must fit (checked in main()).
static_assert(cols_up_to<8>(acc, 7, 1).address == base + 7 * 64);

// Views of a Dest tensor holding a count (an op's result on a run-time size, or a view with a run-time length): of
// the bound's layout, along the run-time dim; tile / tiles index the tiles it holds, the first in Dest's order.
inline constexpr const auto& rt_row = runtime_cols<row8_spec>;  // [1 x <=8]
inline constexpr const auto& rt_grid = runtime_rows<grid_spec>; // [<=2 x 4]
constexpr Tensor<rt_row> rcols(base, NoRelease {}, 5);
constexpr Tensor<rt_grid> rrows(0, NoRelease {}, 1);
static_assert(tile(rcols, 4).address == base + 4 * 64 && same(decltype(tile(rcols, 4))::spec, dst_spec<32, 32, bf16>));
static_assert(tiles<3>(rcols, 2).address == base + 2 * 64 && same(decltype(tiles<3>(rcols, 2))::spec, dst_spec<32, 3 * 32, bf16>));
static_assert(tile(rrows, 3).address == 3 * 64);                                       // the one tile row it holds
static_assert(cols<2>(rcols, 3).address == base + 3 * 64 && same(decltype(cols<2>(rcols, 3))::spec, dst_spec<32, 2 * 32, bf16>));
static_assert(row(rrows, 0).address == 0 && same(decltype(row(rrows, 0))::spec, dst_spec<32, 4 * 32, bf16>));
static_assert(cols_up_to<4>(rcols, 1, 4).address == base + 64 && cols_up_to<4>(rcols, 1, 4).count == 4);
static_assert(&decltype(cols_up_to<4>(rcols, 1, 4))::spec == &runtime_cols<dst_spec<32, 4 * 32, bf16>>);
// A view of a view with a run-time length: the same spec as the one cut directly.
static_assert(&decltype(tile(cols_up_to<4>(acc, 2, three), 2))::spec == &decltype(tile(acc, 4))::spec);
static_assert(tile(cols_up_to<4>(acc, 2, three), 2).address == tile(acc, 4).address);
// The owner travels with the count (as_owned), and a Dest tensor holding a count keeps it through rejoin's re-own.
static_assert(as_owned<Thread::Math, Exu::Sfpu>(rcols).count == 5);

// L1 views are unchanged: tile(t, i) of a one-tile-wide L1 tensor, byte addresses.
constexpr Tensor<l1_spec<4 * 32, 32, bf16>> l1_col(0x1000);
static_assert(tile(l1_col, 2).address == 0x1000 + 2 * 2048);
static_assert(cols<2>(Tensor<l1_row>(0x2000), 1).address == 0x2000 + 2048);

#if defined(EXPECT_FAIL)
[[maybe_unused]] void must_not_compile([[maybe_unused]] std::uint32_t n)
{
#if EXPECT_FAIL == 1
    cols<2>(grid, 0); // two columns of two tile rows: a window, not contiguous in Dest
#elif EXPECT_FAIL == 2
    tiles<9>(acc, 0); // more tiles than the tensor has
#elif EXPECT_FAIL == 3
    tiles<2, 7>(acc); // past the last tile
#elif EXPECT_FAIL == 4
    tiles<1>(Tensor<l1_row>(0), 0); // a run of tiles is of a Dest tensor
#elif EXPECT_FAIL == 5
    cols_up_to<2>(grid, 0, n); // a run-time number of columns of two tile rows: a window
#elif EXPECT_FAIL == 6
    tile(Tensor<runtime_cols<grid_spec>>(0, NoRelease {}, n), 0); // run-time columns of several tile rows: not a prefix
#elif EXPECT_FAIL == 7
    rows_up_to<1>(Tensor<rt_row>(0, NoRelease {}, n), 0, n); // a second run-time size
#elif EXPECT_FAIL == 8
    row(Tensor<rt_row>(0, NoRelease {}, n), 0); // a view across the other dim of a run-time-size Dest tensor
#elif EXPECT_FAIL == 9
    cols_up_to<9>(acc, 0, n); // a bound past the tensor's size
#elif EXPECT_FAIL == 10
    rows_up_to<2>(Tensor<runtime_rows<l1_spec<4 * 32, 32, bf16>>>(0, NoRelease {}, n), 0, n); // L1 unchanged: refused
#else
#error "EXPECT_FAIL: no such case"
#endif
}
#endif

} // namespace

int main()
{
    int failed                = 0;
    volatile std::uint32_t six = 6; // genuinely run time
    const std::uint32_t i      = six;

    // Inside the tensor: no assert.
    failed += tile(acc, i + 1).address != base + 7 * 64 || tiles<2>(acc, i).address != base + 6 * 64 || llk_assert_failures != 0;
    // A run-time first tile past the end: one assert each.
    tile(acc, i + 2);
    failed += llk_assert_failures != 1;
    tiles<3>(acc, i);
    failed += llk_assert_failures != 2;
    row(grid, i - 4);
    failed += llk_assert_failures != 3;

    // Run-time lengths: inside the tensor, no assert; past it, or past the bound, or 0, one each.
    const std::uint32_t two = i - 4;
    failed += cols_up_to<4>(acc, i - 2, two).address != base + 4 * 64 || cols_up_to<4>(acc, i - 2, two).count != 2 || llk_assert_failures != 3;
    cols_up_to<4>(acc, i, two + 1); // 6 + 3 > 8
    failed += llk_assert_failures != 4;
    cols_up_to<2>(acc, 0, two + 1); // 3 > the bound 2
    failed += llk_assert_failures != 5;
    rows_up_to<2>(grid, 0, i - 6); // 0
    failed += llk_assert_failures != 6;

    // A Dest tensor holding a count: views inside the count, no assert; past it (inside the bound), one each.
    const Tensor<rt_row> held(base, NoRelease {}, two + 1); // 3 of 8
    failed += tile(held, two).address != base + 2 * 64 || tiles<3>(held, 0).address != base || llk_assert_failures != 6;
    tile(held, two + 1);
    failed += llk_assert_failures != 7;
    tiles<2>(held, two);
    failed += llk_assert_failures != 8;
    cols_up_to<8>(held, 1, two + 1); // 1 + 3 > 3
    failed += llk_assert_failures != 9;
    const Tensor<rt_grid> held_rows(0, NoRelease {}, 1); // 1 of 2 tile rows: tiles 0..3
    failed += tile(held_rows, 3).address != 3 * 64 || llk_assert_failures != 9;
    tile(held_rows, 4);
    failed += llk_assert_failures != 10;
    row(held_rows, 1);
    failed += llk_assert_failures != 11;
    return failed;
}
