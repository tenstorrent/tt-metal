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


def reduced_columns(protect_v, *, shadow_panel_width=False):
    """Count useful columns read from BFP8_B, excluding the 12 zero channels per head.

    Set shadow_panel_width only for a mixed W1 prompt with four tiles per
    reader. Its eight BF16 tiles per bank include three rounded copies.
    Decode and five-tile readers consume the original streams.
    """
    if shadow_panel_width:
        if not protect_v:
            raise ValueError("GDP shadow panels require protected value columns")
        return sum(i % 784 < 772 and not shadow_panel(i // 640, i // 128 % 5)[0] for i in range(6 * 784))
    return sum(i % 784 < 772 and (not protect_v or VALUE_SLOTS[i // 640] != i // 160 % 4) for i in range(6 * 784))


def shadow_source_columns(bank):
    """Low-precision offsets for the three padded BF16 slots, in storage order."""
    slot = VALUE_SLOTS[bank]
    # Circular order at width eight, starting with the five original
    # protected columns. Omit those five when indexing the BFP8_B stream.
    return tuple(4 * slot + (slot + i) % 3 for i in range(3))


def shadow_panel(bank, worker):
    """Return the stream and first column of a four-column W1 group.

    High columns wrap modulo eight. Low columns are contiguous.
    """
    slot = VALUE_SLOTS[bank]
    if slot <= worker <= slot + 1:
        return 1, (4 * worker - 5 * slot) % 8
    return 0, 4 * worker - (5 if worker > slot else 0)


def append_shadows(low, high):
    """Extend protected weights on the host without changing the decode prefix."""
    import torch

    from .bfp import rounded

    ranks, _, k = low.shape
    by_bank = low.reshape(ranks, 8, 15, 32, k)
    columns = torch.stack([by_bank[:, b, list(shadow_source_columns(b))] for b in range(8)], dim=1)
    shadows = rounded(columns.reshape(-1, k).float()).to(high.dtype).reshape(ranks, 8, 3 * 32, k)
    return torch.cat((high.reshape(ranks, 8, 5 * 32, k), shadows), dim=2).reshape(ranks, -1, k)
