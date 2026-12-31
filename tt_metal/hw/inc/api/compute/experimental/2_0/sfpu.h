// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "api/compute/experimental/2_0/reg_api.h"  // experimental::tile_regs_borrow / tile_regs_return
#include "experimental/2_0/llk_sfpu.h"             // per-arch: op tags (ckernel::op), llk_sfpu_supported, the LLK calls

// The SFPU thread's MATH / UNPACK / PACK (same definition as api/compute/compute_kernel_api.h).
#ifdef TRISC_ISOLATE_SFPU
#define SFPU(...) __VA_ARGS__
#else
#define SFPU(...)
#endif

// =====================================================================================================
// Id-free (2.0) SFPU ops. One set of functions serves every op: the op is named by its tag (ckernel::op, e.g.
// op::Exp<true>, op::Silu, op::ReluMax, op::Add<>; ckernel_sfpu_ops.h lists them), and the route by the function.
//
//   Route | Inputs                 | Output  | Functions
//   ------|------------------------|---------|--------------------------------------------------------------
//   Dest  | one Dest tile, or none | in place| sfpu_dest_init,      sfpu_dest_tile
//   Dest  | two Dest tiles         | Dest    | sfpu_dest_init,      sfpu_dest_tiles
//   SrcS  | one L1 tile            | L1      | sfpu_srcs_init,      sfpu_srcs_tile
//   SrcS  | two L1 tiles           | L1      | sfpu_srcs_init,      sfpu_srcs_tiles
//   mixed | a Dest tile, an L1 tile| L1      | sfpu_dest_srcs_init, sfpu_dest_srcs_tile (sfpu_dest_srcs_reinit)
//
// Call every function on every thread, like the other compute calls; only the SFPU thread does work.
//
// Values: an op tag's doc lists the values the op takes, in order. They are uint32_t and may be run-time values (a
// float as its fp32 bits; op::Fill takes a float). Most ops take them on every tile call (e.g. op::ReluMax its
// threshold, op::Clamp its min and max); a few take them on the init instead (op::Fmod, op::Remainder, op::Quant).
// The wrong number or type of values is a compile-time error.
//
// Dest ownership: a Dest op and a mixed op read or write the current Dest section, so the SFPU thread must hold it:
// wrap them in experimental::tile_regs_borrow<FROM, DstClient::SFPU>() / tile_regs_return<FROM, DstClient::SFPU>(),
// FROM = MATH (before tile_regs_commit) or PACK (after tile_regs_wait). One loan can hold several ops. A SrcS op does
// not touch Dest and needs no loan.
//
// L1 operands: a SrcS or mixed op reads and writes L1 on the SFPU thread, so the host must hand those DataflowBuffer
// ends to the SFPU pipeline (ComputeHardwareConfig: sfpu_pipeline_consumed_dfbs / sfpu_pipeline_produced_dfbs).
// wait_front / reserve_back / push_back / pop_front on such a buffer then run on the SFPU thread.
//
// Inits: an init programs everything the SFPU thread needs for its op. Call it again before the op after any other
// SFPU init ran (checked in builds with LLK asserts). No uninit.
//
// Quasar only: on Blackhole every function here is a compile-time error.
// =====================================================================================================

namespace ckernel {
namespace experimental {

namespace detail {
// Every function here checks this first. It depends on OP so that it fires where a kernel calls the function.
template <typename OP>
constexpr void sfpu_check() {
    static_assert(llk_sfpu_supported<OP>(), "2.0 SFPU ops: Quasar only (Blackhole has no 2.0 SFPU op yet).");
}

template <typename OP, TensorShape Shape>
constexpr void sfpu_dest_check() {
    sfpu_check<OP>();
    static_assert(
        is_legal_tile_shape(Shape), "SFPU Dest op: illegal tile shape (face_r_dim 1/2/4/8/16, total faces 1/2/4).");
}

// 16B L1 address of tile `tile_index` of an operand: the SrcS pipeline programs its buffer descriptors per tile.
template <DataFormat Format, TensorShape Shape>
ALWI std::uint32_t sfpu_l1_tile(LLKOperand<Format, Shape> op, std::uint32_t tile_index) {
    return op.l1_address + op.tile(tile_index) * LLKOperand<Format, Shape>::tile_words;
}
}  // namespace detail

// clang-format off
/**
 * Init of an SFPU op that runs on Dest tiles: sets the SFPU's Dest width from the kernel's fp32_dest_acc_en, the SFPU
 * state and the op's own constants. One init serves sfpu_dest_tile (one-input op) and sfpu_dest_tiles (two-input op).
 *
 * The shape is a template parameter, not an operand: a Dest op has no L1 operand, and the shape must be known at
 * compile time (it sets the unrolled row loop and the faces walked). Only the shape is needed, not the L1 format: a
 * float tile sits in Dest as Float32 at a 32-bit Dest and as Float16_b otherwise.
 *
 * Quasar: float tiles in, float tiles out (Dest at either width); an op whose result is not a float tile (a cast to
 * an integer, a quantization) is a compile-time error. Re-init after any other SFPU init. No uninit.
 *
 * | Param Type | Name   | Description                                  | Type        | Valid Range                        | Required |
 * |------------|--------|----------------------------------------------|-------------|------------------------------------|----------|
 * | Template   | OP     | Op tag                                       | ckernel::op | An op that takes float tiles       | True     |
 * | Template   | Shape  | Shape of the tiles in Dest                   | TensorShape | Any legal tile shape               | True     |
 * | Function   | values | The init values of the op, in its tag's order| uint32_t    | As the op tag lists them           | Per op   |
 */
// clang-format on
template <typename OP, TensorShape Shape, typename... VALUES>
ALWI void sfpu_dest_init([[maybe_unused]] VALUES... values) {
    detail::sfpu_dest_check<OP, Shape>();
    SFPU((llk_sfpu_dest_init<OP, Shape, DST_ACCUM_MODE>(values...)));
}

// clang-format off
/**
 * Runs a one-input SFPU op on DST[idst], in place (or a fill, an op with no input, into it), over the rows a tile of
 * Shape holds: total faces x face_r_dim rows from the start of the tile, rounded up to a multiple of 4 (the SFPU steps
 * 4 rows at a time), so up to 3 rows after the shape's last row are also computed. Later rows of the Dest tile are not
 * touched. Pair with sfpu_dest_init<OP, Shape>.
 *
 * The SFPU thread must hold the Dest loan: experimental::tile_regs_borrow<FROM, DstClient::SFPU>().
 *
 * | Param Type | Name  | Description                                   | Type        | Valid Range                        | Required |
 * |------------|-------|-----------------------------------------------|-------------|------------------------------------|----------|
 * | Template   | OP     | Op tag                                       | ckernel::op | A one-input op or a fill, on float tiles | True |
 * | Template   | Shape  | Shape of the tile in Dest                    | TensorShape | Any legal tile shape               | True     |
 * | Function   | idst   | DST register index of the tile               | uint32_t    | Must be less than the size of the DST register buffer | True |
 * | Function   | values | The run-time values of the op, in its tag's order | uint32_t (op::Fill: float) | As the op tag lists them | Per op |
 */
// clang-format on
template <typename OP, TensorShape Shape, typename... VALUES>
ALWI void sfpu_dest_tile([[maybe_unused]] std::uint32_t idst, [[maybe_unused]] VALUES... values) {
    detail::sfpu_dest_check<OP, Shape>();
    SFPU((llk_sfpu_dest_tile<OP, Shape, DST_ACCUM_MODE>(idst, values...)));
}

// clang-format off
/**
 * Runs a two-input SFPU op on two Dest tiles into a third: DST[odst] = OP(DST[idst0], DST[idst1]), over the rows a
 * tile of Shape holds (see sfpu_dest_tile). odst may be one of the inputs. Pair with sfpu_dest_init<OP, Shape>.
 *
 * The SFPU thread must hold the Dest loan: experimental::tile_regs_borrow<FROM, DstClient::SFPU>().
 *
 * | Param Type | Name          | Description                           | Type        | Valid Range                        | Required |
 * |------------|---------------|---------------------------------------|-------------|------------------------------------|----------|
 * | Template   | OP            | Op tag                                | ckernel::op | A two-input op on float tiles      | True     |
 * | Template   | Shape         | Shape of the tiles in Dest            | TensorShape | Any legal tile shape               | True     |
 * | Function   | idst0 / idst1 | DST register indices of the inputs    | uint32_t    | Must be less than the size of the DST register buffer | True |
 * | Function   | odst          | DST register index of the result      | uint32_t    | Must be less than the size of the DST register buffer | True |
 * | Function   | values        | The run-time values of the op, in its tag's order | uint32_t | As the op tag lists them      | Per op   |
 */
// clang-format on
template <typename OP, TensorShape Shape, typename... VALUES>
ALWI void sfpu_dest_tiles(
    [[maybe_unused]] std::uint32_t idst0,
    [[maybe_unused]] std::uint32_t idst1,
    [[maybe_unused]] std::uint32_t odst,
    [[maybe_unused]] VALUES... values) {
    detail::sfpu_dest_check<OP, Shape>();
    SFPU((llk_sfpu_dest_tiles<OP, Shape, DST_ACCUM_MODE>(idst0, idst1, odst, values...)));
}

// clang-format off
/**
 * Init of a one-input SFPU op that runs L1 -> L1 on the SFPU thread, without Dest: sets the SFPU thread's unpacker and
 * packer for the operands' formats, the SFPU state and the op's own constants. The operands give the formats only:
 * the per-tile call takes the addresses.
 *
 * Quasar: 32x32 tiles. Input Float16, Float16_b, Float32, Int32 (two's complement) or an MX format, for an op that
 * takes that type; the output any format the packer converts the op's result to. op::Requant and op::Dequant run on
 * Dest only. Re-init after any other SFPU init. No uninit.
 *
 * | Param Type | Name | Description                                        | Type        | Valid Range                          | Required |
 * |------------|------|----------------------------------------------------|-------------|--------------------------------------|----------|
 * | Template   | OP   | Op tag                                             | ckernel::op | A one-input op on the input's format | True     |
 * | Function   | in     | Input operand (e.g. DataflowBuffer::front)       | LLKOperand  | 32x32 tiles                          | True     |
 * | Function   | out    | Output operand (e.g. DataflowBuffer::back)       | LLKOperand  | 32x32 tiles                          | True     |
 * | Function   | values | The init values of the op, in its tag's order    | uint32_t    | As the op tag lists them             | Per op   |
 */
// clang-format on
template <
    typename OP,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape,
    typename... VALUES>
ALWI void sfpu_srcs_init(
    [[maybe_unused]] LLKOperand<InFormat, InShape> in,
    [[maybe_unused]] LLKOperand<OutFormat, OutShape> out,
    [[maybe_unused]] VALUES... values) {
    detail::sfpu_check<OP>();
    SFPU(
        (llk_sfpu_srcs_init<OP, LLKOperand<OutFormat, OutShape>::descriptor, LLKOperand<InFormat, InShape>::descriptor>(
            values...)));
}

// clang-format off
/**
 * Init of a two-input SFPU op that runs L1 -> L1 on the SFPU thread, without Dest. As the one-input sfpu_srcs_init;
 * the two inputs must have the same L1 format.
 *
 * | Param Type | Name      | Description                                   | Type        | Valid Range                           | Required |
 * |------------|-----------|-----------------------------------------------|-------------|---------------------------------------|----------|
 * | Template   | OP        | Op tag                                        | ckernel::op | A two-input op on the inputs' format  | True     |
 * | Function   | in0 / in1 | Input operands (e.g. DataflowBuffer::front)   | LLKOperand  | 32x32 tiles, same format              | True     |
 * | Function   | out       | Output operand (e.g. DataflowBuffer::back)    | LLKOperand  | 32x32 tiles                           | True     |
 * | Function   | values    | The init values of the op, in its tag's order | uint32_t    | As the op tag lists them              | Per op   |
 */
// clang-format on
template <
    typename OP,
    DataFormat In0Format,
    TensorShape In0Shape,
    DataFormat In1Format,
    TensorShape In1Shape,
    DataFormat OutFormat,
    TensorShape OutShape,
    typename... VALUES>
ALWI void sfpu_srcs_init(
    [[maybe_unused]] LLKOperand<In0Format, In0Shape> in0,
    [[maybe_unused]] LLKOperand<In1Format, In1Shape> in1,
    [[maybe_unused]] LLKOperand<OutFormat, OutShape> out,
    [[maybe_unused]] VALUES... values) {
    detail::sfpu_check<OP>();
    SFPU((llk_sfpu_srcs_init<
          OP,
          LLKOperand<OutFormat, OutShape>::descriptor,
          LLKOperand<In0Format, In0Shape>::descriptor,
          LLKOperand<In1Format, In1Shape>::descriptor>(values...)));
}

// clang-format off
/**
 * Runs a one-input SFPU op on one tile, L1 -> L1: out[otile] = OP(in[itile]). The SFPU thread unpacks the tile, runs
 * the op and packs the result; Dest is not used and no loan is needed. Pair with sfpu_srcs_init<OP>(in, out).
 *
 * | Param Type | Name  | Description                                       | Type        | Valid Range | Required |
 * |------------|-------|---------------------------------------------------|-------------|-------------|----------|
 * | Template   | OP    | Op tag                                            | ckernel::op | As the init | True     |
 * | Function   | in    | Input operand (e.g. DataflowBuffer::front)        | LLKOperand  | As the init | True     |
 * | Function   | itile | Tile index within in                              | uint32_t    | N/A         | True     |
 * | Function   | out   | Output operand (e.g. DataflowBuffer::back)        | LLKOperand  | As the init | True     |
 * | Function   | otile | Tile index within out                             | uint32_t    | N/A         | True     |
 * | Function   | values| The run-time values of the op, in its tag's order | uint32_t    | As the op tag lists them | Per op |
 */
// clang-format on
template <
    typename OP,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape,
    typename... VALUES>
ALWI void sfpu_srcs_tile(
    [[maybe_unused]] LLKOperand<InFormat, InShape> in,
    [[maybe_unused]] std::uint32_t itile,
    [[maybe_unused]] LLKOperand<OutFormat, OutShape> out,
    [[maybe_unused]] std::uint32_t otile,
    [[maybe_unused]] VALUES... values) {
    detail::sfpu_check<OP>();
    SFPU(
        (llk_sfpu_srcs_tile<OP, LLKOperand<OutFormat, OutShape>::descriptor, LLKOperand<InFormat, InShape>::descriptor>(
            detail::sfpu_l1_tile(in, itile), detail::sfpu_l1_tile(out, otile), values...)));
}

// clang-format off
/**
 * Runs a two-input SFPU op on one tile pair, L1 -> L1: out[otile] = OP(in0[itile0], in1[itile1]). Dest is not used and
 * no loan is needed. Pair with sfpu_srcs_init<OP>(in0, in1, out).
 *
 * | Param Type | Name            | Description                                 | Type        | Valid Range | Required |
 * |------------|-----------------|---------------------------------------------|-------------|-------------|----------|
 * | Template   | OP              | Op tag                                      | ckernel::op | As the init | True     |
 * | Function   | in0 / in1       | Input operands (e.g. DataflowBuffer::front) | LLKOperand  | As the init | True     |
 * | Function   | itile0 / itile1 | Tile indices within in0 / in1               | uint32_t    | N/A         | True     |
 * | Function   | out             | Output operand (e.g. DataflowBuffer::back)  | LLKOperand  | As the init | True     |
 * | Function   | otile           | Tile index within out                       | uint32_t    | N/A         | True     |
 * | Function   | values          | The run-time values of the op, in its tag's order | uint32_t | As the op tag lists them | Per op |
 */
// clang-format on
template <
    typename OP,
    DataFormat In0Format,
    TensorShape In0Shape,
    DataFormat In1Format,
    TensorShape In1Shape,
    DataFormat OutFormat,
    TensorShape OutShape,
    typename... VALUES>
ALWI void sfpu_srcs_tiles(
    [[maybe_unused]] LLKOperand<In0Format, In0Shape> in0,
    [[maybe_unused]] LLKOperand<In1Format, In1Shape> in1,
    [[maybe_unused]] std::uint32_t itile0,
    [[maybe_unused]] std::uint32_t itile1,
    [[maybe_unused]] LLKOperand<OutFormat, OutShape> out,
    [[maybe_unused]] std::uint32_t otile,
    [[maybe_unused]] VALUES... values) {
    detail::sfpu_check<OP>();
    SFPU((llk_sfpu_srcs_tiles<
          OP,
          LLKOperand<OutFormat, OutShape>::descriptor,
          LLKOperand<In0Format, In0Shape>::descriptor,
          LLKOperand<In1Format, In1Shape>::descriptor>(
        detail::sfpu_l1_tile(in0, itile0),
        detail::sfpu_l1_tile(in1, itile1),
        detail::sfpu_l1_tile(out, otile),
        values...)));
}

// clang-format off
/**
 * Init of a two-input SFPU op whose input 0 is a Dest tile, input 1 an L1 tile, and whose result goes to L1 (e.g. the
 * result of an FPU op in Dest plus a second tensor, without a second Dest tile). Sets the SFPU's Dest width, the SFPU
 * thread's unpacker and packer for the operands' formats, the SFPU state and the op's own constants.
 *
 * Quasar: float ops only; 32x32 tiles; in1 Float16, Float16_b, Float32 or an MX format. Re-init after any other SFPU
 * init (sfpu_dest_srcs_reinit is enough after a Dest op's init). No uninit.
 *
 * | Param Type | Name   | Description                                      | Type        | Valid Range                    | Required |
 * |------------|--------|--------------------------------------------------|-------------|--------------------------------|----------|
 * | Template   | OP     | Op tag                                           | ckernel::op | A two-input op on float tiles  | True     |
 * | Function   | in1    | Input 1 operand (e.g. DataflowBuffer::front)     | LLKOperand  | 32x32 float tiles              | True     |
 * | Function   | out    | Output operand (e.g. DataflowBuffer::back)       | LLKOperand  | 32x32 tiles                    | True     |
 * | Function   | values | The init values of the op, in its tag's order    | uint32_t    | As the op tag lists them       | Per op   |
 */
// clang-format on
template <
    typename OP,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape,
    typename... VALUES>
ALWI void sfpu_dest_srcs_init(
    [[maybe_unused]] LLKOperand<InFormat, InShape> in1,
    [[maybe_unused]] LLKOperand<OutFormat, OutShape> out,
    [[maybe_unused]] VALUES... values) {
    detail::sfpu_check<OP>();
    SFPU((llk_sfpu_dest_srcs_init<
          OP,
          LLKOperand<InFormat, InShape>::descriptor,
          LLKOperand<OutFormat, OutShape>::descriptor,
          DST_ACCUM_MODE>(values...)));
}

// clang-format off
/**
 * Re-init of a mixed op after a Dest op's init: the SFPU part of sfpu_dest_srcs_init<OP>(in1, out) (the SFPU state and
 * the op's own constants), without the SFPU thread's unpacker and packer, which a Dest op's init leaves as they were.
 * For a kernel that runs a Dest op and a mixed op per tile: sfpu_dest_srcs_init once, then per tile sfpu_dest_init,
 * the Dest op, sfpu_dest_srcs_reinit, the mixed op. After a SrcS or another mixed op's init, call sfpu_dest_srcs_init.
 *
 * | Param Type | Name   | Description                                      | Type        | Valid Range | Required |
 * |------------|--------|--------------------------------------------------|-------------|-------------|----------|
 * | Template   | OP     | Op tag                                           | ckernel::op | As the init | True     |
 * | Function   | in1    | Input 1 operand (e.g. DataflowBuffer::front)     | LLKOperand  | As the init | True     |
 * | Function   | out    | Output operand (e.g. DataflowBuffer::back)       | LLKOperand  | As the init | True     |
 * | Function   | values | The init values of the op, in its tag's order    | uint32_t    | As the op tag lists them | Per op |
 */
// clang-format on
template <
    typename OP,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape,
    typename... VALUES>
ALWI void sfpu_dest_srcs_reinit(
    [[maybe_unused]] LLKOperand<InFormat, InShape> in1,
    [[maybe_unused]] LLKOperand<OutFormat, OutShape> out,
    [[maybe_unused]] VALUES... values) {
    detail::sfpu_check<OP>();
    SFPU((llk_sfpu_dest_srcs_reinit<
          OP,
          LLKOperand<InFormat, InShape>::descriptor,
          LLKOperand<OutFormat, OutShape>::descriptor,
          DST_ACCUM_MODE>(values...)));
}

// clang-format off
/**
 * Runs a two-input SFPU op on a Dest tile and an L1 tile into L1: out[otile] = OP(DST[idst], in1[itile1]). DST[idst]
 * is read only. Pair with sfpu_dest_srcs_init<OP>(in1, out).
 *
 * The SFPU thread must hold the Dest loan: experimental::tile_regs_borrow<FROM, DstClient::SFPU>().
 *
 * | Param Type | Name   | Description                                      | Type        | Valid Range | Required |
 * |------------|--------|--------------------------------------------------|-------------|-------------|----------|
 * | Template   | OP     | Op tag                                           | ckernel::op | As the init | True     |
 * | Function   | idst   | DST register index of input 0                    | uint32_t    | Must be less than the size of the DST register buffer | True |
 * | Function   | in1    | Input 1 operand (e.g. DataflowBuffer::front)     | LLKOperand  | As the init | True     |
 * | Function   | itile1 | Tile index within in1                            | uint32_t    | N/A         | True     |
 * | Function   | out    | Output operand (e.g. DataflowBuffer::back)       | LLKOperand  | As the init | True     |
 * | Function   | otile  | Tile index within out                            | uint32_t    | N/A         | True     |
 * | Function   | values | The run-time values of the op, in its tag's order| uint32_t    | As the op tag lists them | Per op |
 */
// clang-format on
template <
    typename OP,
    DataFormat InFormat,
    TensorShape InShape,
    DataFormat OutFormat,
    TensorShape OutShape,
    typename... VALUES>
ALWI void sfpu_dest_srcs_tile(
    [[maybe_unused]] std::uint32_t idst,
    [[maybe_unused]] LLKOperand<InFormat, InShape> in1,
    [[maybe_unused]] std::uint32_t itile1,
    [[maybe_unused]] LLKOperand<OutFormat, OutShape> out,
    [[maybe_unused]] std::uint32_t otile,
    [[maybe_unused]] VALUES... values) {
    detail::sfpu_check<OP>();
    SFPU((llk_sfpu_dest_srcs_tile<
          OP,
          LLKOperand<InFormat, InShape>::descriptor,
          LLKOperand<OutFormat, OutShape>::descriptor,
          DST_ACCUM_MODE>(idst, detail::sfpu_l1_tile(in1, itile1), detail::sfpu_l1_tile(out, otile), values...)));
}

}  // namespace experimental
}  // namespace ckernel
