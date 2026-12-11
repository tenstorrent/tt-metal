# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of MLP._routed_padded_rows (GPT_OSS_PREFILL_GPTQ pads any prefill into the routed experts): the
padded rows per user must be a shape the routed path takes (RoutedPrefillExperts.supports) and, with B > 1 users, one
whose per-user reduce-scatter (batched_prefill.per_user_reduce) splits each user's tiles evenly over the mesh row:
reduce_scatter_minimal_direct rejects e.g. 64 rows (2 tiles) over 4 devices. No device is needed."""

import types

import pytest

import ttnn
from models.demos.gpt_oss.tt.experts.prefill_routed import ROUTED_PREFILL_SEQ_MULTIPLE, RoutedPrefillExperts
from models.demos.gpt_oss.tt.mlp import MLP

from ..test_factory import skip_on_single_device


pytestmark = skip_on_single_device

H = 2880


def _mlp(monkeypatch, num_devices, min_seq=128):
    monkeypatch.setenv("GPT_OSS_PREFILL_GPTQ", "1")
    routed = types.SimpleNamespace(num_devices=num_devices, min_seq=min_seq)
    routed.supports = types.MethodType(RoutedPrefillExperts.supports, routed)
    return types.SimpleNamespace(routed_prefill=routed)


@pytest.mark.parametrize("num_devices", [2, 4, 8])
@pytest.mark.parametrize("batch_size", [1, 2, 3, 4, 32])
@pytest.mark.parametrize("user_rows", [1, 32, 64, 100, 128, 200, 1000, 1024])
def test_padded_rows_fit_routed_path_and_reduction(monkeypatch, num_devices, batch_size, user_rows):
    m = _mlp(monkeypatch, num_devices)
    per_user = MLP._routed_padded_rows(m, [1, 1, batch_size * user_rows, H], batch_size)
    assert per_user is not None and per_user >= user_rows
    assert m.routed_prefill.supports([1, 1, batch_size * per_user, H])
    assert per_user % ROUTED_PREFILL_SEQ_MULTIPLE == 0
    if batch_size > 1:
        assert (per_user // ttnn.TILE_SIZE) % num_devices == 0, per_user


def test_short_batch_is_padded_to_whole_tiles_per_device(monkeypatch):
    """[1, 1, 64, 2880] of 2 users on 1x4: 128 rows per user (4 tiles), not 64 (2 tiles over 4 devices)."""
    assert MLP._routed_padded_rows(_mlp(monkeypatch, 4), [1, 1, 64, H], 2) == 128
    assert MLP._routed_padded_rows(_mlp(monkeypatch, 4), [1, 1, 64, H], 1) == 128  # batch 1: the routed minimum
    assert MLP._routed_padded_rows(_mlp(monkeypatch, 4), [1, 1, 1024, H], 1) == 1024  # batch 1: multiples of 64
    assert MLP._routed_padded_rows(_mlp(monkeypatch, 4), [1, 1, 2 * 1088, H], 2) == 1152
