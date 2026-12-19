# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host tests for the shared pipeline API's lookups and refusals (no device)."""

import pytest

import ttnn
from models.tt_dit.pipelines.pipeline_api import (
    BASE_DEVICE_PARAMS,
    MissingPresetError,
    build_pipeline_config,
    fabric_config_for,
    finish_device_params,
    lookup_preset,
)
from models.tt_dit.utils.test import preset_row

_PRESETS_WH = {(2, 4): {"num_links": 1}}
_PRESETS_BH = {(4, 8): {"num_links": 2}}


def _consumer(*, sp, tp, num_links, topology):
    pass


class _Pipeline:
    @classmethod
    def get_pipeline_config(cls, mesh_shape, **overrides):
        return build_pipeline_config(
            mesh_shape, overrides, wh=_PRESETS_WH, bh=_PRESETS_BH, pipeline="Test", consumer=_consumer
        )

    @classmethod
    def get_device_params(cls, mesh_shape, pipeline_config=None, **overrides):
        config = pipeline_config if pipeline_config is not None else cls.get_pipeline_config(mesh_shape)
        params = {**BASE_DEVICE_PARAMS, "fabric_config": fabric_config_for(config["topology"], mesh_shape)}
        return finish_device_params(params, overrides)


@pytest.fixture(params=[True, False], ids=["blackhole", "wormhole"])
def shapes(request, monkeypatch):
    """(a shape this chip type has a preset for, a shape only the other chip type has)."""
    monkeypatch.setattr(ttnn.device, "is_blackhole", lambda: request.param)
    return ((4, 8), (2, 4)) if request.param else ((2, 4), (4, 8))


def test_lookup_preset_reads_this_chip_types_table_only(shapes, expect_error):
    here, other = shapes
    assert lookup_preset(here, wh=_PRESETS_WH, bh=_PRESETS_BH, pipeline="Test")["num_links"] in (1, 2)
    with expect_error(MissingPresetError, "no Test preset for mesh shape"):
        lookup_preset(other, wh=_PRESETS_WH, bh=_PRESETS_BH, pipeline="Test")


def test_build_pipeline_config_refuses_a_key_the_consumer_does_not_take(shapes, expect_error):
    here, _ = shapes
    assert _Pipeline.get_pipeline_config(here).keys() == {"sp", "tp", "num_links", "topology"}
    with expect_error(TypeError, "takes no cfg"):
        _Pipeline.get_pipeline_config(here, cfg=(2, 1))


def test_fabric_follows_the_topology(expect_error):
    assert fabric_config_for(ttnn.Topology.Linear, (2, 4)) == ttnn.FabricConfig.FABRIC_1D
    assert fabric_config_for(ttnn.Topology.Linear) == ttnn.FabricConfig.FABRIC_1D
    assert fabric_config_for(ttnn.Topology.Ring, (4, 8)) == ttnn.FabricConfig.FABRIC_1D_RING
    with expect_error(ValueError, "no fabric for topology"):
        fabric_config_for(ttnn.Topology.Mesh, (2, 4))


@pytest.mark.parametrize("topology", [ttnn.Topology.Linear, ttnn.Topology.Ring])
def test_a_single_device_mesh_opens_no_fabric(topology):
    assert fabric_config_for(topology, (1, 1)) is None
    params = finish_device_params({**BASE_DEVICE_PARAMS, "fabric_config": fabric_config_for(topology, (1, 1))}, {})
    assert "fabric_config" not in params


def test_finish_device_params_refuses_a_fabric_override_and_unknown_keys(expect_error):
    with expect_error(TypeError, "fabric_config follows"):
        finish_device_params(dict(BASE_DEVICE_PARAMS), {"fabric_config": ttnn.FabricConfig.FABRIC_1D})
    with expect_error(TypeError, "unknown device params: l1_size"):
        finish_device_params(dict(BASE_DEVICE_PARAMS), {"l1_size": 0})
    params = finish_device_params(dict(BASE_DEVICE_PARAMS), {"trace_region_size": 1})
    assert params["trace_region_size"] == 1 and "fabric_config" not in params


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
