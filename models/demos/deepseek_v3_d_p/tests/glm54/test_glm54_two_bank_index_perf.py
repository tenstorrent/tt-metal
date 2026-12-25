# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Report traced and untraced host times for the GLM-5.4 window and joint list.

Use a sorted causal top-k on an 8x4 mesh with 51,200 cached tokens and a 5,120-token chunk.
These measurements have no performance targets.
"""

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.common.prefill.runners.runner_utils import SP_AXIS
from models.demos.deepseek_v3_d_p.tests import _reuse
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import replicated_uint32_scalar
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import two_bank_mesh_params
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_reduced_config
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.gate import gate
from models.demos.deepseek_v3_d_p.tests.measure.report import report_timings
from models.demos.deepseek_v3_d_p.tests.measure.timing import free, time_untraced
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, time_traced
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import BOX, CHUNK_TOKENS, WARM_CACHE_TOKENS
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import TwoBankIndex
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

PERF_TARGETS_MS: dict = {}
MARGIN_OVERRIDES: dict = {}

_ACTIVE_KV_BASE = WARM_CACHE_TOKENS + CHUNK_TOKENS  # the index math does not depend on where the active KV range starts
INDEX_CASE = {"joint_list": "glm_5_4-two_bank_joint_list", "start_chunk": "glm_5_4-two_bank_start_chunk"}
INDEX_SCENARIO = "warm"


pytestmark = [
    skip_with_llk_assert("LLK assertions perturb kernel timing"),
    skip_with_watcher("Watcher perturbs kernel timing"),
    pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh"),
    pytest.mark.timeout(900),
    pytest.mark.parametrize(
        "mesh_device, device_params",
        two_bank_mesh_params(),
        indirect=["mesh_device"],
        scope="function" if _reuse.reuse_enabled() else "module",
    ),
]


@pytest.fixture
def index_inputs(request, mesh_device):
    require_high_power("GLM-5.4 two-bank index perf")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    config = glm54_reduced_config(_ACTIVE_KV_BASE)
    sp, tp = tuple(mesh_device.shape)
    index = TwoBankIndex(
        mesh_device,
        active_kv_base=_ACTIVE_KV_BASE,
        window=config.loop_window_size,
        chunk_global=CHUNK_TOKENS,
        query_rows=CHUNK_TOKENS // (sp * tp),
        topk=config.index_topk,
        sp_axis=SP_AXIS,
        tp_sequence_sharded=True,
    )
    start = replicated_uint32_scalar(mesh_device, WARM_CACHE_TOKENS)
    end = replicated_uint32_scalar(mesh_device, _ACTIVE_KV_BASE)
    metadata = (replicated_uint32_scalar(mesh_device, 0), start, end)
    yield index, metadata
    free(metadata)


def _report_index_build(device_params, mesh_device, name, step, output):
    """Report host times and check traced output against eager output."""
    # The step overwrites a persistent buffer. Snapshot it outside the timed section.
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 1), mesh_shape=tuple(mesh_device.shape))
    untraced, _ = time_untraced(step, lambda: ttnn.synchronize_device(mesh_device))
    eager = ttnn.to_torch(output, mesh_composer=composer)
    with TracedStep(mesh_device, step, compile_runs=0) as capture:
        capture.capture()
        traced = time_traced(capture)
        assert_equal(eager, ttnn.to_torch(output, mesh_composer=composer), name=name)

    case = INDEX_CASE[name]
    label = f"{case} two-bank {BOX.name} {INDEX_SCENARIO}"
    results = report_timings(
        label,
        key=(case, BOX.name, INDEX_SCENARIO),
        samples={"untraced": untraced, "traced": traced},
        targets=PERF_TARGETS_MS,
        margins=MARGIN_OVERRIDES,
        metadata={
            "mesh": "8x4",
            "sp_axis": SP_AXIS,
            "chunk_tokens": CHUNK_TOKENS,
            "cache_tokens": _ACTIVE_KV_BASE - CHUNK_TOKENS,
            "fabric": device_params["fabric_config"].name,
            "fabric_payload_bytes": model_fabric_payload("glm_5_4"),
        },
    )
    gate(label, results)


def test_glm54_two_bank_joint_list_perf(mesh_device, device_params, index_inputs):
    """Time the joint list build once per top-k group, with the window already prepared."""
    index, metadata = index_inputs
    sp, tp = tuple(mesh_device.shape)
    host = torch.arange(index.topk, dtype=torch.int32) + torch.arange(CHUNK_TOKENS, dtype=torch.int32).reshape(
        sp, tp, index.query_rows, 1
    )
    topk = ttnn.from_torch(
        host,
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(0, 1)),
    )
    index.start_chunk(metadata)

    def step():
        index.drop_joint()
        index.joint_for(0, topk)

    _report_index_build(device_params, mesh_device, "joint_list", step, index._joint_buffer)
    free(topk)


def test_glm54_two_bank_start_chunk_perf(mesh_device, device_params, index_inputs):
    """Time the window setup that runs once per chunk."""
    index, metadata = index_inputs

    def step():
        index.start_chunk(metadata)

    _report_index_build(device_params, mesh_device, "start_chunk", step, index._window_outputs[0])
