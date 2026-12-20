# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from models.demos.glm53_flash.tests.test_serving_prefix_cache_host import _apc_adapter, _greedy


def test_prefix_hit_preserves_other_row_prefill_cursor(monkeypatch):
    from models.demos.glm53_flash.tt.functional_decoder import FunctionalDecoder
    from models.demos.glm53_flash.tt.mesh_model import GLM53MeshModel

    monkeypatch.delenv("GLM53_VLLM_APC_HIT_ALIGN", raising=False)
    adapter, model = _apc_adapter(independent=True)
    hit_position = adapter.apc.hit_align
    live_position = 2048
    prompt = (torch.arange(hit_position + 64, dtype=torch.int32) % 60 + 1).unsqueeze(0)
    adapter.apc.begin(0, 0, 0)
    adapter.apc.record_prefill(0, 0, 0, prompt[0, :hit_position])
    entry = adapter.apc.plan_snapshot(0, 0, hit_position, "prefill")
    assert entry is not None
    adapter.apc.release(0, 0)
    adapter.slots.allocate(1, at=(1, 0)).prefilled_to = live_position

    decoder = object.__new__(FunctionalDecoder)
    decoder.mesh = SimpleNamespace(rows=2)
    decoder.next_start = [0]
    decoder.next_start_rows = [[0], [live_position]]
    model.layers = [decoder]
    model.kda_snapshots.load = Mock()
    model.rewind_user = GLM53MeshModel.rewind_user.__get__(model)
    model.restore_kda = GLM53MeshModel.restore_kda.__get__(model)

    adapter.prefill_forward(
        prompt,
        prompt_lens=[prompt.shape[1]],
        start_pos=torch.tensor([hit_position]),
        empty_slots=[0],
        sampling_params=_greedy(1),
    )

    model.kda_snapshots.load.assert_called_once_with(0, entry)
    assert decoder.next_start_rows == [[hit_position], [live_position]]
    assert decoder.next_start == [0]
