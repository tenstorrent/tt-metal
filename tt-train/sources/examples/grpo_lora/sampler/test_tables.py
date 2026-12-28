# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host tests for the draw's exponential table, read the way its kernel reads it. No device."""

import math

import numpy as np
import pytest
import torch

from grpo_lora.sampler.tables import FRACTION, HELDOUT, TRAIN, exp_table

PAGES, WORDS = 24, 512
FIRST, LAST = 0x3000, 0x4800  # the bfloat16 magnitudes the table covers: 2**-31 up to 2**17
SIGN = LAST - FIRST  # entries per sign, the kernel's 0x1800


def entry(table, bits):
    """The word ``blocks_one.cpp`` reads for a bfloat16 logit, or None where it reads none."""
    flat = table.reshape(-1)
    magnitude = bits & 0x7FFF
    index = magnitude - FIRST
    if index >= SIGN:
        return None
    return int(flat[(bits >> 15) * SIGN + index])


def decode(word):
    """A table word is a base-two exponent biased by 512 and a Q22 mantissa, so it stands for 2**e * (1 + m)."""
    return float(2.0 ** (int(word >> FRACTION) - 512) * (1.0 + (int(word) & ((1 << FRACTION) - 1)) / (1 << FRACTION)))


@pytest.mark.parametrize("temperature", [TRAIN, HELDOUT])
def test_the_table_has_a_page_per_two_hundred_and_fifty_six_tiles(temperature):
    table = exp_table(temperature)
    assert table.shape == (PAGES, WORDS) and table.dtype == torch.uint32
    assert PAGES * WORDS == 2 * SIGN


@pytest.mark.parametrize("temperature", [TRAIN, HELDOUT])
def test_every_entry_decodes_to_the_softmax_weight_of_its_logit(temperature):
    table = exp_table(temperature)
    worst = 0.0
    for bits in [*range(FIRST, LAST, 7), *range(0x8000 | FIRST, 0x8000 | LAST, 7)]:
        logit = float(torch.tensor([bits - 0x10000 if bits >> 15 else bits], dtype=torch.int16).view(torch.bfloat16)[0])
        log2 = logit / temperature / math.log(2)
        if not -511 <= math.floor(log2) < 512:
            continue  # the kernel reads a zero here and reports the row invalid
        want = 2.0**log2
        got = decode(entry(table, bits))
        # The mantissa is truncated to its 22 bits, so an entry is at most one part in 2**22 light.
        assert 0 <= (want - got) / want < 2.0**-FRACTION
        worst = max(worst, (want - got) / want)
    assert worst > 0  # the comparison is tight enough to see the truncation


def test_a_logit_outside_the_exponent_range_is_refused():
    """``blocks_one.cpp`` treats a zero word as an invalid row and reports no token for it."""
    table = exp_table(TRAIN)
    # 2**17, the first magnitude past the table, is read as zero by the kernel's own bounds check.
    assert entry(table, 0x4800) is None
    biggest = torch.tensor([2.0**16], dtype=torch.bfloat16).view(torch.int16).item() & 0xFFFF
    assert entry(table, biggest) == 0  # 2 ** (65536) overflows the biased exponent
    assert entry(table, biggest | 0x8000) == 0


def test_a_colder_temperature_sharpens_the_same_logits():
    train, heldout = exp_table(TRAIN), exp_table(HELDOUT)
    bits = torch.tensor([1.0, 2.0], dtype=torch.bfloat16).view(torch.int16).numpy().astype(np.int64) & 0xFFFF
    ratio = [decode(entry(heldout, int(b))) / decode(entry(train, int(b))) for b in bits]
    assert ratio[0] < ratio[1]  # the larger logit gains more weight as the temperature falls
    assert np.isclose(decode(entry(heldout, int(bits[0]))), math.exp(1.0 / HELDOUT), rtol=2.0**-FRACTION)
