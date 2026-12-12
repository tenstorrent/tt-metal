// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Welford's online mean and variance on the SFPU (1.0's welford_init / welford_update / welford_save_state /
// welford_restore_state / welford_finalize_to_row), with the running state in a Dest tensor: 2.0 keeps no state
// between ops, so every call loads the state from Dest and stores it back.
//
//   auto lut = share_l1_address(wait_front<recip_spec>(recip_buf));      // once per kernel: the table on math
//   stats = vec_welford<{.accumulate = false}>(x0, stats, lut, 0);        // first tile(s) of a row: from zero
//   stats = vec_welford(x1, stats, lut, 32);                              // next: samples 32 .. 63
//   stats = vec_welford_finalize(stats, lut, 32 * tiles);                 // mean -> row 0 of tile 0, var -> tile 1
//
//   vec_welford<M>(x, stats, recip, start)   every row of every tile of x is one sample per column: x's tile t
//                                            holds samples start + 32 t .. + 31 (each row's reciprocal is word
//                                            start + 32 t + row of recip). Returns stats owned by Math·Sfpu.
//   vec_welford<M>(x, stats, start)          the same with each reciprocal 1 / (n + 1) computed by a float division
//                                            on the math RISC-V (1.0's welford_update with an empty table)
//   vec_welford_finalize(stats, recip, n)    mean in row 0 of stats' first tile, M2 * word n - 1 of recip (the
//                                            population variance, M2 / n) in row 0 of its second, both in column
//                                            order; rows 1..3 of faces 0 and 1 of both tiles become zero
//   vec_welford_finalize(stats, n)           the same with 1 / n by division
//   share_l1_address(t)                      t with unpack's address on every thread (1.0's get_tile_address)
//
// Operands:
//   x       Dest, Float32 (the kernel's 32-bit Dest), contiguous, any compile-time number of 32x32 tiles, taken in
//           row-major tile order: typically each a transposed input tile, so a row of x is one feature of 32
//           tokens and the statistics are per token
//   stats   Dest, Float32, one tile row of two tiles: the mean tile and the M2 tile (1.0's mean_dst_idx and the
//           next tile). Between calls they hold 1.0's saved-state layout (welford_save_state): the 32 values in
//           rows 0..3 of face 0, even columns. .accumulate = false ignores what they hold.
//   recip   an L1 tensor of 32-bit words (words_spec<N, Float32>, or tiles read as their words in L1 order): word
//           i is 1 / (i + 1). Its address must be valid on math: pass it through share_l1_address once.
//
// Modifiers (vec_welford_modifiers, resolver/vec_welford_call.h): .accumulate (default true; false = 1.0's
// welford_init ClearStats before the first update).
//
// Synchronization: like every vec_ call, the inputs are acquired for the SFPU (after a copy into x: a STALLWAIT for
// the FPU). Overwriting x (the next copy into the same Dest tile) is write-after-read: complete<Thread::Math>(t)
// on x re-owned by Sfpu first, or use another tile.
//
// Departures, in the run's spec-feedback ("New API: vec_welford"): math reads the table in L1; the address reaches
// math through the mailbox (share_l1_address, a read_value of an address).

#include <cstdint>

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/sync.h"
#include "llk_lib/vec_welford.h"
#include "resolver/vec_welford.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

namespace detail
{

// A table of 32-bit words in L1, read by address.
template <const auto& T>
inline constexpr bool is_word_table = T.storage == Storage::L1 && is_32bit_format(T.format) && is_contiguous(T) && T.layout == Layout::Tiled;

template <const auto& T>
inline constexpr std::uint32_t table_words =
    T.shape.sizes[TileY] * T.shape.sizes[TileX] * T.shape.sizes[FaceY] * T.shape.sizes[FaceX] * T.shape.sizes[DatumY] * T.shape.sizes[DatumX];

template <vec_welford_call Call, const auto& S0, const auto& S1>
inline constexpr bool check_welford()
{
    constexpr Accepts ok = accepted_parts<vec_welford_op, S0, S1, Call>;
    static_assert(ok.storage, "vec_welford takes x and stats in Dest");
    static_assert(ok.tiles, "vec_welford takes 32x32 tiles");
    static_assert(ok.shapes, "vec_welford: stats is one tile row of two tiles (mean, M2); finalize takes stats alone");
    static_assert(ok.layout, "vec_welford takes contiguous Dest tensors. Not ported: windows of a wider Dest grid");
    static_assert(ok.formats, "vec_welford takes Float32 x and stats");
    static_assert(ok.modifiers, "vec_welford: Welford or WelfordFinalize; finalize has no .accumulate = false");
    static_assert(ok.dest_mode, "vec_welford needs a 32-bit Dest (LLK2_DEST_FP32): the state is stored in Dest between calls");
    static_assert(ok.runtime, "vec_welford takes compile-time sizes");
    return true;
}

template <vec_welford_call Call, const auto& SX, class RX, const auto& SS, class RS>
inline auto vec_welford(const Tensor<SX, RX>& x, const Tensor<SS, RS>& stats, const std::uint32_t table, const std::uint32_t start)
{
    static_assert(check_welford<Call, SX, SS>());
    constexpr const Resolved& r = resolved<vec_welford_op, SX, SS, Call>;

    llk_lib::acquire<Thread::Math, Exu::Sfpu, SX>();
    llk_lib::acquire<Thread::Math, Exu::Sfpu, SS>();
    const auto counts = work_counts<r.work>(x, stats);
    llk_lib::vec_welford<Thread::Math, r.plan>(counts, x.address, stats.address, table, start);
    return as_owned<Thread::Math, Exu::Sfpu>(stats);
}

template <vec_welford_call Call, const auto& SS, class RS>
inline auto vec_welford_finalize(const Tensor<SS, RS>& stats, const std::uint32_t table, const std::uint32_t n)
{
    static_assert(check_welford<Call, SS, SS>());
    constexpr const Resolved& r = resolved<vec_welford_op, SS, SS, Call>;
    LLK2_ASSERT(n >= 1, "vec_welford_finalize: at least one sample");

    llk_lib::acquire<Thread::Math, Exu::Sfpu, SS>();
    llk_lib::vec_welford_finalize<Thread::Math, r.plan>(stats.address, table, n);
    return as_owned<Thread::Math, Exu::Sfpu>(stats);
}

} // namespace detail

// Fold every row of x into stats; reciprocals from the table recip.
template <vec_welford_modifiers M = vec_welford_modifiers {}, const auto& SX, class RX, const auto& SS, class RS, const auto& ST, class RT>
inline auto vec_welford(const Tensor<SX, RX>& x, const Tensor<SS, RS>& stats, const Tensor<ST, RT>& recip, const std::uint32_t start)
{
    static_assert(detail::is_word_table<ST>, "vec_welford: recip is an L1 tensor of 32-bit words");
    LLK2_ASSERT(start + tile_count(SX.shape) * 32 <= detail::table_words<ST>, "vec_welford: samples past the end of the reciprocal table");
    return detail::vec_welford<vec_welford_call {VecFunction::Welford, M, true}>(x, stats, recip.address, start);
}

// Fold every row of x into stats; reciprocals by division.
template <vec_welford_modifiers M = vec_welford_modifiers {}, const auto& SX, class RX, const auto& SS, class RS>
inline auto vec_welford(const Tensor<SX, RX>& x, const Tensor<SS, RS>& stats, const std::uint32_t start)
{
    return detail::vec_welford<vec_welford_call {VecFunction::Welford, M, false}>(x, stats, 0, start);
}

// Mean and variance over n samples into row 0 of stats' two tiles; 1 / n from the table recip.
template <const auto& SS, class RS, const auto& ST, class RT>
inline auto vec_welford_finalize(const Tensor<SS, RS>& stats, const Tensor<ST, RT>& recip, const std::uint32_t n)
{
    static_assert(detail::is_word_table<ST>, "vec_welford_finalize: recip is an L1 tensor of 32-bit words");
    LLK2_ASSERT(n <= detail::table_words<ST>, "vec_welford_finalize: n past the end of the reciprocal table");
    return detail::vec_welford_finalize<vec_welford_call {VecFunction::WelfordFinalize, {}, true}>(stats, recip.address, n);
}

// Mean and variance over n samples; 1 / n by division.
template <const auto& SS, class RS>
inline auto vec_welford_finalize(const Tensor<SS, RS>& stats, const std::uint32_t n)
{
    return detail::vec_welford_finalize<vec_welford_call {VecFunction::WelfordFinalize, {}, false}>(stats, 0, n);
}

// t with the address unpack sees, on every thread (math's and pack's buffer pointers are not valid). Every thread
// must make the call (it is a mailbox hand-off). For tables that stay in L1 while math reads them.
template <const auto& S, class R>
inline Tensor<S, R> share_l1_address(const Tensor<S, R>& t)
{
    static_assert(S.storage == Storage::L1, "share_l1_address: an L1 tensor");
    static_assert(!has_runtime_size(S), "share_l1_address: a compile-time size");
    return Tensor<S, R>(llk_lib::share_l1_address(t.address), t.release_action());
}

} // namespace llk
