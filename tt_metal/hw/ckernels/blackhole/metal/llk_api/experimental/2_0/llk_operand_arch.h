// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Blackhole half of the 2.0 operand: the operand type, its tile addressing, the init base check, and the Blackhole-only
// binary inits that take operand A alone. Included by api/compute/experimental/2_0/llk_operand.h, on every TRISC;
// Quasar has its own file under the same name.

#include <cstdint>

#include "api/compute/common_globals.h"    // DataFormat enum, ALWI
#include "experimental/2_0/llk_formats.h"  // tile_stride_words; LLKMemDescriptor (internal/llk_descriptor.h)

namespace ckernel {
namespace experimental {

// clang-format off
/**
 * The public id-free operand every 2.0 compute op consumes. Bundles the compile-time "what" (Format + Shape as
 * NTTPs) with the single runtime "where" (l1_address). ::descriptor packs Format+Shape into the LLKMemDescriptor
 * the LLK layer takes as an NTTP. Construct at the call site from an address (e.g. cb_read_address(cb, tile)).
 *
 * | Param Type | Name   | Description                               | Type        | Valid Range | Required |
 * |------------|--------|-------------------------------------------|-------------|-------------|----------|
 * | Template   | Format | Buffer L1 data format                     | DataFormat  | N/A         | True     |
 * | Template   | Shape  | Tile geometry                             | TensorShape | N/A         | True     |
 * | Function   | addr   | Absolute L1 tile base address (16B words) | uint32_t    | N/A         | True     |
 */
// clang-format on
template <DataFormat Format, TensorShape Shape>
struct LLKOperand {
    std::uint32_t l1_address;  // runtime "where"; Format/Shape are the compile-time "what"
    constexpr explicit LLKOperand(std::uint32_t addr) : l1_address(addr) {}

    // The descriptor the LLK APIs accept (buffer L1 format + geometry).
    static constexpr LLKMemDescriptor descriptor = LLKMemDescriptor{Format, Shape};
};

namespace detail {
// The per-tile "where" an LLK exec call takes for tile `tile_index` of operand `op`: the absolute L1 base of the tile
// (16B words). The stride folds to a compile-time constant via tile_stride_words (one tile's L1 size).
template <DataFormat Format, TensorShape Shape>
ALWI std::uint32_t tile_address(LLKOperand<Format, Shape> op, std::uint32_t tile_index) {
    constexpr std::uint32_t stride = tile_stride_words(Format, Shape);
    return op.l1_address + tile_index * stride;
}

// True iff consecutive tiles of `op` are adjacent in L1. Blackhole always addresses tiles at base + i * stride, so
// they always are.
template <DataFormat Format, TensorShape Shape>
ALWI bool contiguous([[maybe_unused]] LLKOperand<Format, Shape> op) {
    return true;
}
}  // namespace detail

// -----------------------------------------------------------------------------------------------------
// Blackhole-only inits that take operand A alone, for the two-operand eltwise ops (add / sub / mul) and the binary
// broadcasts. Blackhole needs only operand A at init, so each forwards to its two-operand form with A in both places
// (api/compute/experimental/2_0/eltwise_binary.h and bcast.h; found at the call through the operand's namespace).
// Quasar programs operand B's buffer descriptor at init, so it has no such form.
// -----------------------------------------------------------------------------------------------------

// clang-format off
/**
 * Paired init for add_tiles (ELWADD). Configures MATH + the AB unpacker from operand A's descriptor;
 * compute_kernel_hw_startup(a, b, out) must already have programmed the formats. Only operand A is needed at
 * init (A.shape == B.shape is assumed, enforced at add_tiles).
 * Blackhole only: Quasar programs operand B's buffer descriptor at init, so it needs the two-operand form.
 * New code should call the two-operand add_init(a, b), which is the portable form (Blackhole and Quasar).
 *
 * | Param Type | Name           | Description                              | Type                   | Valid Range | Required |
 * |------------|----------------|------------------------------------------|------------------------|-------------|----------|
 * | Template   | AFormat/AShape | Operand A L1 format + geometry (deduced) | DataFormat/TensorShape | N/A         | True     |
 * | Function   | a              | Operand A (drives geometry)              | LLKOperand             | N/A         | True     |
 * | Function   | acc_to_dest    | Accumulate the result into DST           | bool                   | N/A         | False    |
 */
// clang-format on
template <DataFormat AFormat, TensorShape AShape>
ALWI void add_init(LLKOperand<AFormat, AShape> a, bool acc_to_dest = false) {
    add_init(a, a, acc_to_dest);
}

// clang-format off
/**
 * Paired init for sub_tiles (ELWSUB). Configures MATH + the AB unpacker from operand A's descriptor;
 * compute_kernel_hw_startup(a, b, out) must already have programmed the formats. Only operand A is needed at
 * init (A.shape == B.shape is assumed, enforced at sub_tiles).
 * Blackhole only: Quasar programs operand B's buffer descriptor at init, so it needs the two-operand form.
 * New code should call the two-operand sub_init(a, b), which is the portable form (Blackhole and Quasar).
 *
 * | Param Type | Name           | Description                              | Type                   | Valid Range | Required |
 * |------------|----------------|------------------------------------------|------------------------|-------------|----------|
 * | Template   | AFormat/AShape | Operand A L1 format + geometry (deduced) | DataFormat/TensorShape | N/A         | True     |
 * | Function   | a              | Operand A (drives geometry)              | LLKOperand             | N/A         | True     |
 * | Function   | acc_to_dest    | Accumulate the result into DST           | bool                   | N/A         | False    |
 */
// clang-format on
template <DataFormat AFormat, TensorShape AShape>
ALWI void sub_init(LLKOperand<AFormat, AShape> a, bool acc_to_dest = false) {
    sub_init(a, a, acc_to_dest);
}

// clang-format off
/**
 * Paired init for mul_tiles (ELWMUL). Configures MATH + the AB unpacker from operand A's descriptor;
 * compute_kernel_hw_startup(a, b, out) must already have programmed the formats. Only operand A is needed at
 * init (A.shape == B.shape is assumed, enforced at mul_tiles).
 * Blackhole only: Quasar programs operand B's buffer descriptor at init, so it needs the two-operand form.
 * New code should call the two-operand mul_init(a, b), which is the portable form (Blackhole and Quasar).
 *
 * | Param Type | Name           | Description                              | Type                   | Valid Range | Required |
 * |------------|----------------|------------------------------------------|------------------------|-------------|----------|
 * | Template   | AFormat/AShape | Operand A L1 format + geometry (deduced) | DataFormat/TensorShape | N/A         | True     |
 * | Function   | a              | Operand A (drives geometry)              | LLKOperand             | N/A         | True     |
 * | Function   | acc_to_dest    | Accumulate the result into DST (no-op for ELWMUL) | bool          | N/A         | False    |
 */
// clang-format on
template <DataFormat AFormat, TensorShape AShape>
ALWI void mul_init(LLKOperand<AFormat, AShape> a, bool acc_to_dest = false) {
    mul_init(a, a, acc_to_dest);
}

// clang-format off
/**
 * Paired init for any_tiles_bcast (generic op/dim). Configures MATH + the AB unpacker; call before
 * any_tiles_bcast. compute_kernel_hw_startup(a, b, out) must already have run. Geometry comes from operand
 * A (A.shape == B.shape assumed for the non-broadcast dims).
 * Blackhole only. New code should call the two-operand bcast_init<op, dim>(a, b), which is the portable form
 * (Blackhole and Quasar).
 *
 * | Param Type | Name      | Description                                                  | Type              | Valid Range | Required |
 * |------------|-----------|--------------------------------------------------------------|-------------------|-------------|----------|
 * | Template   | tBcastOp  | The binary op (ELWADD / ELWSUB / ELWMUL)                     | EltwiseBinaryType | N/A         | True     |
 * | Template   | tBcastDim | The broadcast dim (ROW / COL / SCALAR)                       | BroadcastType     | N/A         | True     |
 * | Template   | AFormat   | Operand A L1 data format (deduced from the LLKOperand)       | DataFormat        | N/A         | True     |
 * | Template   | AShape    | Operand A tile geometry (deduced from the LLKOperand)        | TensorShape       | N/A         | True     |
 * | Function   | a         | Operand A (drives geometry; address unused here)            | LLKOperand        | N/A         | True     |
 */
// clang-format on
template <EltwiseBinaryType tBcastOp, BroadcastType tBcastDim, DataFormat AFormat, TensorShape AShape>
ALWI void bcast_init(LLKOperand<AFormat, AShape> a) {
    static_assert(tBcastDim != BroadcastType::NONE, "bcast_init: use add/sub/mul_init for BroadcastType::NONE.");
    bcast_init<tBcastOp, tBcastDim>(a, a);
}

}  // namespace experimental
}  // namespace ckernel

// Debug check at the start of an op that operand `op` is based where the last init programmed its engine. Quasar
// needs it (it addresses tiles relative to that base); no code on Blackhole.
#define LLK_CHECK_INIT_BASE(TRISC, engine, op)
