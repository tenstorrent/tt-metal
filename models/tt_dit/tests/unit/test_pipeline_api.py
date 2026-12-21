# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host tests for the shared pipeline API's lookups and refusals (no device)."""

import pytest

import ttnn
from models.tt_dit.pipelines.pipeline_api import (
    MissingPresetError,
    PipelineAPIMixin,
    build_device_params,
    build_pipeline_config,
)
from models.tt_dit.utils.test import preset_row

_LINEAR = {"sp": (1, 0), "tp": (4, 1), "topology": ttnn.Topology.Linear}
_PRESETS_WH = {(2, 4): {**_LINEAR, "num_links": 1}}
_PRESETS_BH = {(4, 8): {**_LINEAR, "num_links": 2}}


def _consumer(*, sp, tp, num_links, topology):
    pass


class _Pipeline(PipelineAPIMixin):
    @classmethod
    def get_pipeline_config(cls, mesh_shape, **overrides):
        return build_pipeline_config(
            mesh_shape, overrides, wh=_PRESETS_WH, bh=_PRESETS_BH, pipeline=cls, consumer=_consumer
        )

    @classmethod
    def get_device_params(cls, mesh_shape, pipeline_config=None, **overrides):
        if pipeline_config is None:
            pipeline_config = cls.get_pipeline_config(mesh_shape)
        return build_device_params(mesh_shape, pipeline_config, {"l1_small_size": 32768}, overrides)


@pytest.fixture(params=[True, False], ids=["blackhole", "wormhole"])
def shapes(request, monkeypatch):
    """(a shape this chip type has a preset for, a shape only the other chip type has)."""
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: request.param)
    return ((4, 8), (2, 4)) if request.param else ((2, 4), (4, 8))


def test_get_pipeline_config_reads_this_chip_types_presets_only(shapes, expect_error):
    here, other = shapes
    assert _Pipeline.get_pipeline_config(here).keys() == {"sp", "tp", "num_links", "topology"}
    with expect_error(MissingPresetError, "no _Pipeline preset for mesh shape"):
        _Pipeline.get_pipeline_config(other)


def test_get_pipeline_config_refuses_a_key_the_config_does_not_take(shapes, expect_error):
    here, _ = shapes
    assert _Pipeline.get_pipeline_config(here, num_links=3)["num_links"] == 3
    with expect_error(TypeError, "takes no cfg"):
        _Pipeline.get_pipeline_config(here, cfg=(2, 1))


def test_device_params_follow_the_topology(shapes, expect_error):
    here, _ = shapes
    params = _Pipeline.get_device_params(here)
    assert params["fabric_config"] == ttnn.FabricConfig.FABRIC_1D and params["l1_small_size"] == 32768
    ring = _Pipeline.get_pipeline_config(here, topology=ttnn.Topology.Ring)
    assert _Pipeline.get_device_params(here, ring)["fabric_config"] == ttnn.FabricConfig.FABRIC_1D_RING
    with expect_error(ValueError, "no fabric for topology"):
        _Pipeline.get_device_params(here, {"topology": ttnn.Topology.Mesh})


@pytest.mark.parametrize("topology", [ttnn.Topology.Linear, ttnn.Topology.Ring])
def test_a_single_device_mesh_opens_no_fabric(shapes, topology):
    assert "fabric_config" not in _Pipeline.get_device_params((1, 1), {"topology": topology})


def test_device_params_set_the_blackhole_router_payload(shapes):
    here, _ = shapes
    router = _Pipeline.get_device_params(here).get("fabric_router_config")
    if ttnn.device.is_blackhole():
        assert router.max_packet_payload_size_bytes == 8192
    else:
        assert router is None


def test_device_params_refuse_a_fabric_override_and_unknown_keys(shapes, expect_error):
    here, _ = shapes
    with expect_error(TypeError, "fabric_config follows"):
        _Pipeline.get_device_params(here, fabric_config=ttnn.FabricConfig.FABRIC_1D)
    with expect_error(TypeError, "unknown device params: l1_size"):
        _Pipeline.get_device_params(here, l1_size=0)
    params = _Pipeline.get_device_params(here, l1_small_size=1, trace_region_size=1)
    assert (params["l1_small_size"], params["trace_region_size"]) == (1, 1) and "offset" not in params


def test_preset_row_builds_a_row_or_skips_a_missing_preset(shapes):
    here, other = shapes
    row = preset_row(_Pipeline, here, config={"topology": ttnn.Topology.Ring}, extra=(True,), id="ring")
    mesh_shape, device_params, pipeline_config, traced = row.values
    assert (mesh_shape, row.id, traced) == (here, "ring", True)
    assert device_params["fabric_config"] == ttnn.FabricConfig.FABRIC_1D_RING
    skipped = preset_row(_Pipeline, other, id="missing")
    assert skipped.id == "missing" and [mark.name for mark in skipped.marks] == ["skip"]


def test_preset_row_takes_one_mark_or_several(shapes):
    here, other = shapes
    mark = pytest.mark.skipif(False, reason="kept")
    assert [m.name for m in preset_row(_Pipeline, here, marks=mark).marks] == ["skipif"]
    assert [m.name for m in preset_row(_Pipeline, other, marks=mark).marks] == ["skipif", "skip"]
    assert [m.name for m in preset_row(_Pipeline, other, marks=[mark]).marks] == ["skipif", "skip"]
