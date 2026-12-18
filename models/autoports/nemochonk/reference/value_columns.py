# SPDX-License-Identifier: Apache-2.0
"""Keep one worker per DRAM bank in BF16 for optional mixed GDP weights.

Projection workers own 160 columns. For the six 784-channel heads per
rank, V occupies offsets [512,704). Picking the largest intersection
in each bank preserves 1008 of 1152 V columns. Ties go to the lower slot.
"""


def value_slots():
    def values(worker):
        return sum(512 <= i % 784 < 704 for i in range(worker * 160, min((worker + 1) * 160, 6 * 784)))

    return tuple(max(range(4), key=lambda r: values(bank * 4 + r)) for bank in range(8))


VALUE_SLOTS = value_slots()
