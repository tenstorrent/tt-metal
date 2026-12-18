// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @brief Public umbrella header for Quasar Vector Unit (SFPU) instructions (`hal::sfpu`), ISA level 4.0:
 *        register-file access, lane predication, integer and compare arithmetic, bit and FP32 field
 *        manipulation, the MAD unit, conversion, moves and permutes, configuration and LOADMACRO.
 *
 * Descriptors are NTTP aggregates (`-ftt-nttp`) validated by `static_assert`. `hal::sfpu::name<...>()`
 * issues; `hal::sfpu::operation::name<...>()` encodes without issuing, to a `hal::Operation` for a single
 * instruction or a `hal::Sequence` for a planned helper (`load_constant32`, `program_register`,
 * `program_instruction`, `program_sequence`). Only the value of @ref hal::sfpu::LoadImmediate may be
 * given at run time; row offsets step through the RWC counters and address modifiers.
 *
 * @code
 * #include "hal/rwc/addr_mod.h" // for hal::rwc::addr_mod<0..7>
 * #include "hal/sequence.h"     // for hal::sequence
 * #include "hal/sfpu.h"
 *
 * namespace sfpu = hal::sfpu;
 * namespace rwc  = hal::rwc;
 * namespace op   = hal::sfpu::operation;
 *
 * // dest[row] = max(dest[row], 0) * 0.5
 * constexpr auto body = hal::sequence<
 *     op::load<sfpu::Load {.dest = sfpu::LReg::L0, .address_modifier = rwc::addr_mod<7>}>(),
 *     op::nonlinear<sfpu::Nonlinear {.function = sfpu::NonlinearFunction::Relu, .dest = sfpu::LReg::L0, .source = sfpu::LReg::L0}>(),
 *     op::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Add, .dest = sfpu::LReg::L0, .source = sfpu::LReg::L0, .immediate = -1}>(),
 *     op::store<sfpu::Store {.source = sfpu::LReg::L0, .address_modifier = rwc::addr_mod<0>}>()>;
 * hal::run(body);
 *
 * sfpu::load_immediate<sfpu::LoadImmediate {.dest = sfpu::LReg::L1, .format = sfpu::ImmediateFormat::Fp16b}>(runtime_bf16);
 * @endcode
 *
 * @note Geometry: Quasar's SFPU is half-sized, 8 slices of 4 rows. One load or store moves 4
 *       register-file rows of either the even or the odd columns (@ref hal::sfpu::Columns), so row
 *       offsets are multiples of 4.
 * @note No waits, format CFG writes or spacing instructions are emitted by this HAL. The pure issue
 *       bubble is `hal::nop::vector()` (`hal/nop.h`).
 * @note Destinations are `LReg` only: an instruction whose destination index is `12..15` is not
 *       executed but captured into a LOADMACRO instruction register, which this HAL exposes solely
 *       through `hal::sfpu::capture`.
 * @note Quasar A0 errata: some instructions need one other instruction, such as `hal::nop::vector()`,
 *       between them and a preceding 2-cycle instruction (every MAD-unit instruction among them). The
 *       cases are noted on `IntAdd`, `Shift`, `Swap`, `Nonlinear`, `Shift2` and `Config`.
 */
#include "sfpu/arithmetic.h"
#include "sfpu/bits.h"
#include "sfpu/condition.h"
#include "sfpu/config.h"
#include "sfpu/convert.h"
#include "sfpu/loadmacro.h"
#include "sfpu/mad.h"
#include "sfpu/memory.h"
#include "sfpu/move.h"
#include "sfpu/types.h"
