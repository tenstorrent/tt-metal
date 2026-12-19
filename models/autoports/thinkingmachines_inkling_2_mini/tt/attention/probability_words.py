# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive CPU test of the last probability tile's 15-bit residual encoding."""

import numpy as np


def check_probability_words():
    # The softmax clamps smaller magnitudes to zero before this conversion.
    # Process every FP32 bit pattern in [2^-28, 1] in bounded chunks.
    first = (127 - 28) << 23
    stop = (127 << 23) + 1
    count = 0
    for begin in range(first, stop, 1 << 19):
        bits = np.arange(begin, min(begin + (1 << 19), stop), dtype=np.uint32)
        scaled = bits.view(np.float32) * np.float32(1 << 14)
        high = scaled.astype(np.float16)
        residual = scaled - high.astype(np.float32)
        # Preserve the sign of corrections below the normal FP16 threshold.
        small = np.abs(residual) < np.float32(2**-14)
        residual[small] = np.copysign(np.float32(0), residual[small])
        low = residual.astype(np.float16).view(np.uint16)
        mag = low & 0x7FFF
        code = ((mag & 0x3FFF) + (mag >> 14)) | ((low >> 1) & 0x4000)
        assert np.all(code < 0x8000)
        # Both BF16 truncation and round-to-nearest preserve the high word.
        raw = (high.view(np.uint16).astype(np.uint32) << 16) | code
        assert np.array_equal((raw + 0x8000) >> 16, high.view(np.uint16))
        received = raw.astype(np.uint16)
        mag = received & 0x3FFF
        restore = (raw >= 0x68000000) & ((mag - 1) < 0x401)
        mag[restore] += 0x3FFF
        decoded = mag | ((received & 0x4000) << 1)
        assert np.array_equal(decoded, low)
        count += len(bits)
    assert count == 234881025
    return count


if __name__ == "__main__":
    print("Exact FP32 probability words checked", check_probability_words())
