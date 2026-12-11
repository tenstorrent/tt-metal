# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.deepseek_prefill.test_hybrid_routed_expert import (  # noqa: F401
    test_hybrid_routed_expert_config_fits_default_ring,
    test_hybrid_routed_expert_functional,
    test_hybrid_routed_expert_isl_sweep,
    test_hybrid_routed_expert_k3_saturated,
    test_hybrid_routed_expert_k3_sweep,
    test_hybrid_routed_expert_multi_expert,
    test_hybrid_routed_expert_threshold_zero,
)

# Not the original's pytestmark: its CI pruning (the op has no production counterpart) would also drop the copy's
# kernel-config fit and cache-hit tests from CI.
pytestmark = pytest.mark.use_module_device


# The original's cases, run against the copy. The copy has no overlap with combine (multi-chip, step 13) and no
# weight table: its weights reach the kernels as tensor binding sequences. It binds its own RoutedExpertActivation
# type.
@pytest.fixture(autouse=True)
def _hybrid_copy(monkeypatch):
    copy = ttnn.experimental.quasar.deepseek_prefill.hybrid_routed_expert_moe

    def call(*args, activation, weight_address_table=None, **kwargs):
        activation = getattr(ttnn._ttnn.operations.experimental.quasar.RoutedExpertActivation, activation.name)
        return copy(*args, activation=activation, **kwargs)

    monkeypatch.setattr(ttnn.experimental.deepseek_prefill, "hybrid_routed_expert_moe", call)
