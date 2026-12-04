# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.indexer_fused on a Blackhole Galaxy 4x4 stage, under every 2D fabric each 4x4 layout opens.

run_galaxy_4x4.sh picks the layout through TT_MESH_GRAPH_DESC_PATH, one pytest process per layout:
    tray      a tray half, [LINE, RING]: FABRIC_2D and FABRIC_2D_TORUS_X (the 4x4 prefill stage runs TORUS_X with SP on
              axis 1, so TP on the axis-0 line)
    subtorus  the 16-chip sub-torus, [RING, RING]: FABRIC_2D_TORUS_X, FABRIC_2D_TORUS_Y, FABRIC_2D_TORUS_XY (FABRIC_2D
              leaves its ring links unused: the tray half covers it)
Each cell is one model at the stage's 2560-token chunk (640 rows per SP chip, four TP groups of four side by side),
SP on either axis, production precision and fabric packet payload:
- test_galaxy_4x4: Linear along the TP axis, and Ring where the fabric wraps it. Accuracy over the chunk schedule, then
  a captured trace replayed and checked; the device time of back-to-back replays is logged as INDEXER-FUSED-PERF where
  the real-time profiler is active (no gate yet).
- test_galaxy_4x4_row_blocks: the layout's last fabric's cells at the 40960-token chunk (10240 rows per SP chip, more
  than one row block), accuracy over the chunk schedule.
- test_galaxy_4x4_ring_refused: Ring along a TP axis the fabric does not wrap is refused.
Without a 4x4 descriptor every test skips.
"""

from __future__ import annotations

import os
import re

import pytest
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from tests.ttnn.unit_tests.operations.experimental.indexer_fused.indexer_fused_test_utils import (
    FABRIC_WRAP_AXES,
    IndexerCase,
    tp_axis_of,
)
from tests.ttnn.unit_tests.operations.experimental.indexer_fused.test_indexer_fused_perf_bh import (
    REPLAYS,
    traced_device_ns,
)
from tt_py_test_utils_common.utility_functions import skip_with_llk_assert, skip_with_watcher

pytestmark = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="indexer_fused is Blackhole-only")

MESH = (4, 4)
F = ttnn.FabricConfig
LAYOUTS = {
    ("LINE", "RING"): ("tray", [F.FABRIC_2D, F.FABRIC_2D_TORUS_X]),
    ("RING", "RING"): ("subtorus", [F.FABRIC_2D_TORUS_X, F.FABRIC_2D_TORUS_Y, F.FABRIC_2D_TORUS_XY]),
}
# model: (per-device (hidden_states, wq_b) shapes, variant)
MODELS = {
    "kimi_k3_1": (((1, 1, 640, 1792), (1536, 4096)), "nope"),
    "glm_5_3": (((1, 1, 640, 1536), (2048, 4096)), "rope_hadamard"),
}


def layout():
    """dim_types of the 4x4 descriptor in TT_MESH_GRAPH_DESC_PATH, else None."""
    path = os.environ.get("TT_MESH_GRAPH_DESC_PATH", "")
    if not os.path.isfile(path):
        return None
    m = re.search(r"dims:\s*\[\s*4\s*,\s*4\s*\]\s*dim_types:\s*\[\s*(\w+)\s*,\s*(\w+)\s*\]", open(path).read())
    return (m.group(1), m.group(2)) if m else None


_LAYOUT = layout()
_NO_LAYOUT = pytest.mark.skip(reason="needs TT_MESH_GRAPH_DESC_PATH naming a 4x4 Galaxy descriptor (run_galaxy_4x4.sh)")


def _cells(refused, last_fabric_only=False):
    """Runnable cells (refused=False) or Ring refusals (refused=True) of the current layout."""
    name, fabrics = LAYOUTS.get(_LAYOUT, ("none", LAYOUTS[("RING", "RING")][1]))
    if last_fabric_only:
        fabrics = fabrics[-1:]
    marks = [] if _LAYOUT in LAYOUTS else [_NO_LAYOUT]
    cases = []
    for fabric in fabrics:
        for model, (_, variant) in MODELS.items():
            if refused and model != "kimi_k3_1":
                continue
            for sp_axis in (0, 1):
                wraps = tp_axis_of(sp_axis) in FABRIC_WRAP_AXES[fabric]
                for topology in (ttnn.Topology.Linear, ttnn.Topology.Ring):
                    is_refused = topology == ttnn.Topology.Ring and not wraps
                    if is_refused != refused:
                        continue
                    axes = {
                        "dtype": ttnn.bfloat16,
                        "weight_dtype": ttnn.bfloat8_b,
                        "layout": ttnn.TILE_LAYOUT,
                        "variant": variant,
                        "fp32_dest_acc_en": True,
                        "sp_axis": sp_axis,
                        "topology": topology,
                        "num_links": 2,
                    }
                    cases.append(
                        pytest.param(
                            fabric,
                            model_fabric_payload(model),
                            MESH,
                            model,
                            axes,
                            marks=marks,
                            id=f"{name}-{str(fabric).split('.')[-1]}-{model}-sp{sp_axis}-{topology.name.lower()}",
                        )
                    )
    return cases


@pytest.fixture
def mesh_device(indexer_fused_mesh):
    return indexer_fused_mesh


@skip_with_llk_assert("LLK asserts perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.trace_region
@pytest.mark.parametrize("fabric_config,fabric_payload,mesh_shape,model,axes", _cells(refused=False))
def test_galaxy_4x4(fabric_config, fabric_payload, mesh_shape, model, axes, mesh_device):
    assert ttnn.get_fabric_config(mesh_device) == fabric_config
    case = IndexerCase(MODELS[model][0], mesh_device=mesh_device, **axes)
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        case.check(case.call(), chunk, before)
    case.load_chunk(0)
    before = case.read_cache()
    what = (
        f"galaxy 4x4 {LAYOUTS[_LAYOUT][0]} {str(fabric_config).split('.')[-1]} sp{axes['sp_axis']} "
        f"tp-{axes['topology'].name.lower()} {model}"
    )
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        traced = case.call()
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        try:
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        finally:
            ttnn.release_trace(mesh_device, tid)
        case.check(traced, 0, before)
        logger.info(f"INDEXER-FUSED-PERF {what}: not measured (real-time profiler not active)")
        return
    median_ns, durations, traced = traced_device_ns(mesh_device, case.call)
    case.check(traced, 0, before)
    logger.info(
        f"INDEXER-FUSED-PERF {what}: median {median_ns / 1e3:.2f} us over {REPLAYS} replays "
        f"(min {min(durations) / 1e3:.2f}, max {max(durations) / 1e3:.2f})"
    )


ROW_BLOCK_ROWS = 10240  # the 40960-token stage chunk per SP chip


@pytest.mark.parametrize(
    "fabric_config,fabric_payload,mesh_shape,model,axes", _cells(refused=False, last_fabric_only=True)
)
def test_galaxy_4x4_row_blocks(fabric_config, fabric_payload, mesh_shape, model, axes, mesh_device):
    assert ttnn.get_fabric_config(mesh_device) == fabric_config
    (hidden, wq_b), _ = MODELS[model]
    case = IndexerCase(((*hidden[:2], ROW_BLOCK_ROWS, hidden[3]), wq_b), mesh_device=mesh_device, **axes)
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        case.check(case.call(), chunk, before)


@pytest.mark.parametrize("fabric_config,fabric_payload,mesh_shape,model,axes", _cells(refused=True))
def test_galaxy_4x4_ring_refused(fabric_config, fabric_payload, mesh_shape, model, axes, mesh_device, expect_error):
    assert ttnn.get_fabric_config(mesh_device) == fabric_config
    case = IndexerCase(MODELS[model][0], mesh_device=mesh_device, **axes)
    with expect_error(ValueError, "topology=Ring needs a fabric that wraps the TP axis"):
        case.call()
