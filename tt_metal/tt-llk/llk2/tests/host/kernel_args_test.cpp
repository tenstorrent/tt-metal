// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-KERNEL-ARGS (CONTRACT.md §3): LLK2_CB_FORMAT("cb") reads the named compile-time arg "cb_format" as a DataFormat,
// at compile time (usable in a Spec). tt-metal's generated get_named_compile_time_arg_val is replaced by a stand-in
// table. Compiling is the test (python_tests/test_llk2_host.py). EXPECT_FAIL=3: a wrong expected format must fail.

#include <cstdint>
#include <string_view>

#include "tensix_types.h"

namespace
{
struct NamedArg
{
    std::string_view name;
    std::uint32_t value;
};

inline constexpr NamedArg named_args[] = {
    {"cb_in0_format", static_cast<std::uint32_t>(DataFormat::Bfp8_b)},
    {"cb_out_format", static_cast<std::uint32_t>(DataFormat::Float16_b)},
    {"cb_idx_format", static_cast<std::uint32_t>(DataFormat::UInt32)},
};
} // namespace

constexpr std::uint32_t get_named_compile_time_arg_val(std::string_view name)
{
    for (const NamedArg& a : named_args)
    {
        if (a.name == name)
        {
            return a.value;
        }
    }
    return 0xffffffffu;
}

#include "kernel_args.h"
#include "tensor/tensor.h"

static_assert(LLK2_CB_FORMAT("cb_in0") == DataFormat::Bfp8_b);
static_assert(LLK2_CB_FORMAT("cb_idx") == DataFormat::UInt32);
#if defined(EXPECT_FAIL) && EXPECT_FAIL == 3
static_assert(LLK2_CB_FORMAT("cb_out") == DataFormat::Float32, "kernel_args negative control: this must not compile");
#else
static_assert(LLK2_CB_FORMAT("cb_out") == DataFormat::Float16_b);
#endif
// usable where a Spec needs it, at compile time
inline constexpr const auto& in_spec = llk::l1_spec<32, 64, LLK2_CB_FORMAT("cb_in0")>;
static_assert(in_spec.format == DataFormat::Bfp8_b && llk::tile_bytes(in_spec) == 1088);
