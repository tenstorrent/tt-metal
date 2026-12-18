# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reduced topology experiment for the MiMo port. The official tests still require a 2 x 4 mesh."""

import pytest
import ttnn

from eval.golden_tests.swa_halo_attention import reference
from eval.golden_tests.swa_halo_attention.feature_spec import CLUSTER_AXIS, NUM_LINKS


@pytest.fixture(autouse=True)
def _two_tp_columns(monkeypatch, mesh_device):
    # SP neighbors exchange within a single TP column. Keep all per-chip tensors, both links,
    # both SP rows, both slots, the 128-row window and the pinned golden comparator.
    assert tuple(mesh_device.shape) == (2, 2)
    assert reference.SP == 2 and reference.TP == 4
    assert CLUSTER_AXIS == 0 and NUM_LINKS == 2
    monkeypatch.setattr(reference, "TP", 2)
    yield
    ttnn.synchronize_device(mesh_device)
