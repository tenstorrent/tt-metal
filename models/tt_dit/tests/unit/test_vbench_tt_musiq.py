# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from models.tt_dit.vbench_tt.tt import musiq


@pytest.mark.parametrize(
    "spatial,scale,mask,expected_bias",
    [
        pytest.param([1, 0], [0, 0], [True, True], [20.0, 10.0], id="spatial"),
        pytest.param([0, 1], [0, 1], [True, True], [10.0, 21.0], id="scale"),
        pytest.param([0, 1], [0, 0], [True, False], [10.0, 20.0], id="mask"),
    ],
)
def test_token_tables_cache_by_geometry(monkeypatch, spatial, scale, mask, expected_bias):
    monkeypatch.setattr(musiq.ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    monkeypatch.setattr(musiq.ttnn, "from_torch", lambda tensor, **kwargs: tensor)

    scorer = musiq.TTMusiq.__new__(musiq.TTMusiq)
    scorer.mesh = None
    scorer._geometry = {}
    scorer.model = SimpleNamespace(
        transformer_encoder=SimpleNamespace(
            cls=torch.zeros(1, 1, 1),
            posembed_input=SimpleNamespace(position_emb=torch.tensor([[[10.0], [20.0]]])),
            use_scale_emb=True,
            scaleembed_input=SimpleNamespace(scale_emb=torch.tensor([[0.0], [1.0]])),
        )
    )
    original = (torch.tensor([0.0, 1.0]), torch.zeros(2), torch.tensor([True, True]))
    original_tables = scorer._token_tables(original, 2)

    geometry = (
        torch.tensor(spatial, dtype=torch.float32),
        torch.tensor(scale, dtype=torch.float32),
        torch.tensor(mask),
    )
    tables = scorer._token_tables(geometry, 2)
    _, bias, _, attn = tables

    assert bias[0, 1:3, 0].tolist() == expected_bias
    assert (attn[0, 0, 0, 1:3] == 0).tolist() == mask
    assert scorer._token_tables(tuple(values.clone() for values in geometry), 2) is tables
    assert scorer._token_tables(original, 2) is original_tables
