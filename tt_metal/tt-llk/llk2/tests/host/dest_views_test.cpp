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
    cols_up_to<2>(acc, 0, n); // a Dest view with a run-time length
#elif EXPECT_FAIL == 6
    tile(Tensor<runtime_cols<row8_spec>>(0, NoRelease {}, n), 0); // a view of a Dest tensor with a run-time size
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
    return failed;
}
