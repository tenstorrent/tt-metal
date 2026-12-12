// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-INFRA-SETTINGS (CONTRACT.md §2): kernel_settings.h and the ct / rt wrapper. Compiling is the test; the
// driver builds it with the defines of each case (EXPECT_* below give what the case set).

#include <cstdint>
#include <type_traits>

#include "kernel_settings.h"
#include "wrapper/wrapper.h"

#ifndef EXPECT_DEST_FP32
#define EXPECT_DEST_FP32 0
#endif
#ifndef EXPECT_FIDELITY
#define EXPECT_FIDELITY 0
#endif
#ifndef EXPECT_SECTIONS
#define EXPECT_SECTIONS 2
#endif

static_assert(llk::kernel_settings.dest_fp32 == (EXPECT_DEST_FP32 != 0), "LLK2_DEST_FP32 is read into kernel_settings");
static_assert(llk::kernel_settings.math_fidelity == EXPECT_FIDELITY, "LLK2_MATH_FIDELITY is read into kernel_settings");
static_assert(llk::kernel_dest_sections == EXPECT_SECTIONS, "LLK2_DEST_SECTIONS is read into kernel_dest_sections");
static_assert(llk::kernel_dest_format == (EXPECT_DEST_FP32 ? DataFormat::Float32 : DataFormat::Float16_b), "kernel_dest_format follows the Dest mode");
static_assert(llk::math_fidelity_lofi == 0);

// fits_dest_mode (D-04 adds UInt32 for a 32-bit Dest)
static_assert(llk::fits_dest_mode(DataFormat::Float32, true) && llk::fits_dest_mode(DataFormat::Int32, true) && llk::fits_dest_mode(DataFormat::UInt32, true));
static_assert(!llk::fits_dest_mode(DataFormat::Float16_b, true) && !llk::fits_dest_mode(DataFormat::UInt16, true));
static_assert(
    llk::fits_dest_mode(DataFormat::Float16_b, false) && llk::fits_dest_mode(DataFormat::Float16, false) && llk::fits_dest_mode(DataFormat::UInt16, false));
static_assert(!llk::fits_dest_mode(DataFormat::Float32, false) && !llk::fits_dest_mode(DataFormat::Int32, false));

// The wrapper: a ct holds its value in its type (empty), an rt holds it.
static_assert(std::is_empty_v<llk::ct<3u>>, "ct<V> is empty: the value is in the type");
static_assert(!std::is_empty_v<llk::rt<std::uint32_t>>, "rt<T> holds a value");
static_assert(sizeof(llk::rt<std::uint32_t>) == sizeof(std::uint32_t));
