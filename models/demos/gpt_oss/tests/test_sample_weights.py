# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host check (no device) of the DFlash sampler's weights (fused_decode/kernels/sample_row.hpp row_weights, mirrored
by tests/test_lane_lev.py _weights) against a floating-point softmax of the same BF16 logits. The weights take the
logit differences at BF16 precision and round only after the temperature, so low temperatures sample the requested
distribution (the error left: the Q8 rounding of x / T and of its log2, under 0.6% relative).

    pytest models/demos/gpt_oss/tests/test_sample_weights.py
"""

import pytest
import torch

from models.demos.gpt_oss.tests.test_lane_lev import _weights
from models.demos.gpt_oss.tests.test_lane_sample import _bf16_key


def _check(logits, temp, top_k=32):
    x = torch.tensor(logits, dtype=torch.float32).bfloat16().float()
    keys = [_bf16_key(a) for a in x.tolist()]
    inv_t = max(1, min(0xFFFFFFFF, int(round(65536.0 / temp))))
    ti, tw = _weights(keys, list(range(len(keys))), inv_t, top_k, 65536)
    t_eff = 65536.0 / inv_t
    ref = torch.softmax(x.double()[ti] / t_eff, 0)
    got = torch.tensor(tw, dtype=torch.float64) / sum(tw)
    err = ((got - ref).abs() / (ref + 2e-4)).max().item()
    return got, ref, err


def test_low_temperature_two_logits():
    # logits [2^-9, 0] at T 2^-6: softmax 53.12 / 46.88 (a Q8 logit would make both 0: 50 / 50)
    got, ref, err = _check([0.001953125, 0.0], 0.015625, top_k=2)
    print(f"got {got.tolist()} ref {ref.tolist()}")
    assert abs(got[0].item() - 0.53121) < 5e-4 and err < 8e-3


@pytest.mark.parametrize("temp", [1.0, 0.7, 0.1, 0.02, 0.003])
@pytest.mark.parametrize("scale", [0.01, 0.3, 3.0])
def test_random_rows(temp, scale):
    g = torch.Generator().manual_seed(int(temp * 1000) + int(scale * 100))
    for _ in range(20):
        x = (torch.randn(40, generator=g) * scale + torch.randn(1, generator=g) * scale * 10).tolist()
        _, _, err = _check(x, temp)
        assert err < 8e-3, (x, temp, err)
