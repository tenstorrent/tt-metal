# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn

from tests.ttnn.statistical_tests.operations.test_bernoulli import run_bernoulli


def test_bernoulli_counts_bfloat16_successes_exactly(monkeypatch):
    trials = 262144
    successes = 130876
    sample = torch.zeros(trials, dtype=torch.bfloat16)
    sample[:successes] = 1

    monkeypatch.setattr(ttnn, "from_torch", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(ttnn, "bernoulli", lambda *args, **kwargs: sample)
    monkeypatch.setattr(ttnn, "to_torch", lambda tensor: tensor)

    run_bernoulli((trials,), "bfloat16", "bfloat16", device=None, p_value=successes / trials)
