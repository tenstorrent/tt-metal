# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host tests for the shared fabric settings and test rows (no device)."""

import pytest

import ttnn
from models.tt_dit.pipelines.pipeline_api import PipelineAPIMixin, fabric_params
from models.tt_dit.utils.test import preset_row

_PRESETS = {(2, 4): {"sp": (2, 0), "tp": (4, 1), "num_links": 1, "topology": ttnn.Topology.Linear}}


class _Pipeline(PipelineAPIMixin):
    @classmethod
    def get_pipeline_config(cls, mesh_shape, **overrides):
        if tuple(mesh_shape) not in _PRESETS:
            raise ValueError(f"{cls.__name__} has no preset for a {tuple(mesh_shape)} mesh")
        return {**_PRESETS[tuple(mesh_shape)], **overrides}

    @classmethod
    def get_device_params(cls, mesh_shape, pipeline_config=None):
        if pipeline_config is None:
            pipeline_config = cls.get_pipeline_config(mesh_shape)
        return {"l1_small_size": 32768, **fabric_params(mesh_shape, pipeline_config["topology"])}


@pytest.fixture(params=[True, False], ids=["blackhole", "wormhole"])
def blackhole(request, monkeypatch):
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: request.param)
    return request.param


def test_fabric_params_follow_the_topology(blackhole):
    assert fabric_params((2, 4), ttnn.Topology.Linear)["fabric_config"] == ttnn.FabricConfig.FABRIC_1D
    assert fabric_params((2, 4), ttnn.Topology.Ring)["fabric_config"] == ttnn.FabricConfig.FABRIC_1D_RING
    assert "fabric_config" not in fabric_params((1, 1), ttnn.Topology.Ring)


def test_fabric_params_set_the_blackhole_router_payload(blackhole):
    router = fabric_params((2, 4), ttnn.Topology.Linear).get("fabric_router_config")
    if blackhole:
        assert router.max_packet_payload_size_bytes == 8192
    else:
        assert router is None


def test_preset_row_builds_a_row_or_skips_a_missing_preset(blackhole):
    ring = {"topology": ttnn.Topology.Ring}
    row = preset_row(_Pipeline, (2, 4), id="ring", config=ring, device={"l1_small_size": 1}, extra=(True,))
    mesh_shape, device_params, pipeline_config, traced = row.values
    assert (mesh_shape, row.id, traced, device_params["l1_small_size"]) == ((2, 4), "ring", True, 1)
    assert device_params["fabric_config"] == ttnn.FabricConfig.FABRIC_1D_RING
    assert pipeline_config["topology"] == ttnn.Topology.Ring
    skipped = preset_row(_Pipeline, (4, 8), id="missing")
    assert skipped.id == "missing" and [mark.name for mark in skipped.marks] == ["skip"]
