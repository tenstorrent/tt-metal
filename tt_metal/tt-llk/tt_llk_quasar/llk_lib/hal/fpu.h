// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @brief Public umbrella header for Quasar Matrix Unit (FPU) compute instructions (`hal::fpu`):
 *        elementwise arithmetic (`ELWADD`, `ELWSUB`, `ELWMUL` and `*DI`), matrix multiply
 *        (`MVMUL`, `MVMULDI`), global pooling (`GAPOOL`, `GMPOOL`), and horizontal `SrcB` row
 *        shift (`SHIFTXB`).
 *
 * All descriptors are compile-time NTTP aggregates (`-ftt-nttp`) validated at compile time via
 * `static_assert`. Each descriptor can be issued directly (`hal::fpu::*`), encoded to a
 * `constexpr hal::Operation` (`hal::fpu::operation::*`) for MOP or runtime selection, and those
 * operations compose into a static sequence (`hal::sequence<...>`) for `hal::run` and `hal::replay::record`.
 *
 * @code
 * #include "hal/fpu.h"
 * #include "hal/replay.h"       // for hal::replay::record
 * #include "hal/rwc/addr_mod.h" // for hal::rwc::addr_mod<0..7>
 * #include "hal/sequence.h"     // for hal::sequence
 *
 * namespace fpu = hal::fpu;
 * namespace rwc = hal::rwc;
 *
 * fpu::eltwise<fpu::Eltwise {
 *     .operation        = fpu::EltwiseOperation::Add,
 *     .address_modifier = rwc::addr_mod<0>,
 *     .clear_dvalid     = rwc::ClearDvalid::Both,
 * }>();
 *
 * constexpr auto di_op = fpu::operation::matmul_di<fpu::MatmulDi {
 *     .address_modifier = rwc::addr_mod<1>,
 *     .src_a_row_offset = 16u,
 *     .src_b_row_offset = 32u,
 *     .dest_row_offset  = 48u,
 * }>();
 *
 * constexpr auto body = hal::sequence<
 *     fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<0>}>(),
 *     fpu::operation::matmul<fpu::Matmul {.address_modifier = rwc::addr_mod<1>, .clear_dvalid = rwc::ClearDvalid::SrcA}>()>;
 * const auto image = hal::replay::record<0>(body);
 * @endcode
 *
 * @note Synchronization & format configuration (no waits or ALU CFG writes are emitted by this HAL):
 *       - `clear_dvalid` releases the selected `SrcA`/`SrcB` bank(s) back to the unpackers upon
 *         retirement (subject to per-thread `CLR_DVALID_*_Disable` CFG bits).
 *       - Quasar A0 `SrcB` first-read erratum: after unpacking into `SrcB` (notably small tiles or
 *         random-index unpack), the first FPU read can observe stale unpacker data; issue an
 *         explicit `hal::sync::wait::stall` (e.g. `FpuIdle` + `SrcBValid`) before affected reads.
 * @note See `fpu/eltwise.h`, `fpu/matmul.h`, `fpu/pool.h`, and `fpu/shift.h` for instruction-specific
 *       hardware contracts.
 */
#include "fpu/eltwise.h"
#include "fpu/matmul.h"
#include "fpu/pool.h"
#include "fpu/shift.h"
#include "fpu/types.h"
