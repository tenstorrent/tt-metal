// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host exercise of the exact sampler arithmetic, without opening a device.
#include "../tt/kernels/sample_math.hpp"

extern "C" void tail_keys(uint32_t* out, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = cascade_sample::centered_tail_key(i);
    }
}

extern "C" void draws(uint32_t* out, const uint64_t* seeds, uint32_t streams, uint32_t length) {
    for (uint32_t i = 0; i < streams; ++i) {
        for (uint32_t position = 0; position < length; ++position) {
            out[i * length + position] = cascade_sample::draw(uint32_t(seeds[i]), uint32_t(seeds[i] >> 32), position);
        }
    }
}

extern "C" void rates(
    uint64_t* out, const uint16_t* bits, uint32_t elements, int32_t max_q, uint32_t scale, const uint32_t* lut) {
    for (uint32_t i = 0; i < elements; ++i) {
        out[i] = cascade_sample::weight(cascade_sample::ordered(bits[i]), max_q, scale, lut);
    }
}
