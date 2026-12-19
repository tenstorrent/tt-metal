// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace group_batch {
static_assert(NEMO_GROUP_BATCH == 2 || NEMO_GROUP_BATCH == 4);
static_assert(MOE_AHEAD == 8 && MOE_GROUP == 32 && MOE_PAYLOAD && get_compile_time_arg_val(2) == 4096);
// The W2 tilizer still primes the first eight latents immediately. From
// group eight it collects one row group per GEMM. Consume and release
// each complete batch, including the final short one, at the same GEMM.
// W1 can similarly coalesce CB16 notifications, starting at group zero.
constexpr uint32_t take(uint32_t i, uint32_t total) {
    const uint32_t n = 1 + i % NEMO_GROUP_BATCH;
    return i < total && (i + 1 == total || n == NEMO_GROUP_BATCH) ? n : 0;
}
}  // namespace group_batch
