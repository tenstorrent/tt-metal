# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host tests for the shared fabric settings, test rows and device-param keys (no device)."""

import pytest

import ttnn
from models.tt_dit.pipelines.flux1.pipeline_flux1 import _PRESETS_BH, _PRESETS_WH, Flux1Pipeline
from models.tt_dit.pipelines.pipeline_api import (
    DEVICE_PARAM_KEYS,
    PipelineAPIMixin,
    fabric_params,
    with_device_overrides,
)
from models.tt_dit.utils.test import REQ_EXACT, preset_row

_PRESETS = {(2, 4): {"sp": (2, 0), "tp": (4, 1), "num_links": 1, "topology": ttnn.Topology.Linear}}


class _Pipeline(PipelineAPIMixin):
    @classmethod
    def get_pipeline_config(cls, mesh_shape, **overrides):
        if tuple(mesh_shape) not in _PRESETS:
            raise ValueError(f"{cls.__name__} has no preset for a {tuple(mesh_shape)} mesh")
        return {**_PRESETS[tuple(mesh_shape)], **overrides}

    @classmethod
    def get_device_params(cls, mesh_shape, **overrides):
        return with_device_overrides(
            {"l1_small_size": 32768, **fabric_params(mesh_shape, ttnn.Topology.Linear)}, overrides
        )


def test_fabric_params_follow_the_topology():
    assert fabric_params((2, 4), ttnn.Topology.Linear)["fabric_config"] == ttnn.FabricConfig.FABRIC_1D
    assert fabric_params((2, 4), ttnn.Topology.Ring)["fabric_config"] == ttnn.FabricConfig.FABRIC_1D_RING
    assert "fabric_config" not in fabric_params((1, 1), ttnn.Topology.Ring)


def test_device_overrides_go_last_and_must_be_device_params(expect_error):
    params = _Pipeline.get_device_params((2, 4), l1_small_size=1, fabric_config=ttnn.FabricConfig.FABRIC_1D_RING)
    assert params == {"l1_small_size": 1, "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}
    with expect_error(ValueError, "topology"):
        _Pipeline.get_device_params((2, 4), topology=ttnn.Topology.Ring)


def test_preset_row_builds_a_row_or_skips_a_missing_preset(expect_error):
    ring = {"topology": ttnn.Topology.Ring}
    device = {**REQ_EXACT, "l1_small_size": 1, "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}
    row = preset_row(_Pipeline, (2, 4), id="ring", config=ring, device=device, extra=(True,))
    mesh_shape, device_params, pipeline_config, traced = row.values
    assert (mesh_shape, row.id, traced, device_params["l1_small_size"]) == ((2, 4), "ring", True, 1)
    assert device_params["fabric_config"] == ttnn.FabricConfig.FABRIC_1D_RING
    assert device_params["require_exact_physical_num_devices"] is True
    assert pipeline_config["topology"] == ttnn.Topology.Ring
    unset = preset_row(_Pipeline, (2, 4), id="unset", device={"l1_small_size": None})
    assert "l1_small_size" not in unset.values[1]
    with expect_error(ValueError, "l1_smal_size"):
        preset_row(_Pipeline, (2, 4), id="typo", device={"l1_smal_size": 1})
    skipped = preset_row(_Pipeline, (4, 8), id="missing")
    assert skipped.id == "missing" and [mark.name for mark in skipped.marks] == ["skip"]


@pytest.mark.parametrize(
    "blackhole, presets", [(True, _PRESETS_BH), (False, _PRESETS_WH)], ids=["blackhole", "wormhole"]
)
def test_flux1_device_params_are_device_param_keys(blackhole, presets, monkeypatch):
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: blackhole)
    for mesh_shape in presets:
        assert set(Flux1Pipeline.get_device_params(mesh_shape)) <= set(DEVICE_PARAM_KEYS), mesh_shape
