// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The host-test driver checks itself, with no LLK 2.0 header: the device compiler with the kernels' flags builds
// this file (-fsyntax-only), and with -DEXPECT_FAIL=1 the build must stop with the static_assert sentence below.
// That proves a must-not-compile expectation can be observed (negative control of the driver).

#include <cstdint>

#include "tensix_types.h" // DataFormat, as every LLK 2.0 header includes it

struct Spec
{
    std::uint32_t rows;
    DataFormat format;
};

template <Spec S>
inline constexpr bool is_bf16 = S.format == DataFormat::Float16_b; // a class-type NTTP: needs -ftt-nttp

static_assert(is_bf16<Spec {32, DataFormat::Float16_b}>, "class-type template arguments work under -ftt-nttp");
#if defined(EXPECT_FAIL) && EXPECT_FAIL == 1
static_assert(is_bf16<Spec {32, DataFormat::Float32}>, "driver self-check: this sentence must appear in the compiler output");
#endif
