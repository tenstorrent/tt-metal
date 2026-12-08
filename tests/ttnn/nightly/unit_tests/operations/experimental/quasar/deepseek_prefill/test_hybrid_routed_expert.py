# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.deepseek_prefill.test_hybrid_routed_expert import (  # noqa: F401
    _idx_tensor,
    pytestmark,
    test_hybrid_routed_expert_threshold_zero,
)


# The copy keeps only the unified half: the fused half (hybrid_token_threshold > 0), the overlap with combine and the
# weight table only the fused pass read are gone, so the original's threshold-0 case is the one that applies. The
# copy binds its own RoutedExpertActivation type.
@pytest.fixture(autouse=True)
def _hybrid_copy(monkeypatch):
    copy = ttnn.experimental.quasar.deepseek_prefill.hybrid_routed_expert_moe

    def call(*args, activation, weight_address_table=None, **kwargs):
        activation = getattr(ttnn._ttnn.operations.experimental.quasar.RoutedExpertActivation, activation.name)
        return copy(*args, activation=activation, **kwargs)

    monkeypatch.setattr(ttnn.experimental.deepseek_prefill, "hybrid_routed_expert_moe", call)


def test_hybrid_routed_expert_rejects_threshold(device, expect_error):
    x = ttnn.from_torch(torch.zeros(32, 64), layout=ttnn.ROW_MAJOR_LAYOUT, device=device, dtype=ttnn.bfloat16)
    w = ttnn.from_torch(torch.zeros(64, 64), layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.bfloat16)
    with expect_error(RuntimeError, "must be 0: this copy runs every expert on the unified half"):
        ttnn.experimental.quasar.deepseek_prefill.hybrid_routed_expert_moe(
            x,
            _idx_tensor(device, [0]),
            _idx_tensor(device, [32]),
            _idx_tensor(device, [0]),
            [w],
            [w],
            [w],
            max_dispatched_tokens_per_expert=32,
            hybrid_token_threshold=16,
        )
