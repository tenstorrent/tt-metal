# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host check of paired probability conversion without ttnn."""

import numpy as np


def check(first, last):
    shift = np.uint32(3)
    bias = np.uint32(98 << 23)
    p = np.arange(first, last, dtype=np.uint32)

    def convert(mag):
        align = (mag - bias) << shift
        return (align + 32767 + ((align >> 16) & 1)) & np.uint32(0xFFFF0000)

    rounded = (p + 4095 + ((p >> 13) & 1)) & np.uint32(0xFFFFE000)
    high = (rounded - bias) << 3
    native = convert(p)
    assert (native == high).all()
    assert ((native >> 3) + bias == rounded).all()
    diff = (p.view(np.float32) - rounded.view(np.float32)).view(np.uint32)
    mag = diff & np.uint32(0x7FFFFFFF)
    low = ((mag + 4095 - bias + ((mag >> 13) & 1)) >> 13) & 65535
    low[mag < 99 << 23] = 0
    native_low = convert(mag) >> 16
    native_low[mag < 99 << 23] = 0
    assert (low == native_low).all()


if __name__ == "__main__":
    first = 99 << 23
    stop = (127 << 23) + 1
    for i in range(first, stop, 1 << 20):
        check(i, min(stop, i + (1 << 20)))
    print("Verified", stop - first, "probabilities")
