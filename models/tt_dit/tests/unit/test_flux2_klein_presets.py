# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn
from models.tt_dit.pipelines.flux2.pipeline_flux2 import _PRESETS_BH, _PRESETS_WH, Flux2KleinPipeline


@pytest.mark.parametrize("blackhole", [True, False], ids=["blackhole", "wormhole"])
def test_klein_runs_without_fsdp_or_per_stage_loading(blackhole: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Host only: Klein's get_pipeline_config turns both off on every preset shape."""
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: blackhole)
    shapes = _PRESETS_BH if blackhole else _PRESETS_WH
    assert shapes
    for shape in shapes:
        config = Flux2KleinPipeline.get_pipeline_config(shape)
        assert config["is_fsdp"] is False and config["dynamic_load"] is False, shape
