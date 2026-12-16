# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Report traced and untraced host times for the GLM-5.4 window and joint list.

Use a seeded median top-k on an 8x4 mesh with 51,200 cached tokens and a 5,120-token chunk.
These measurements have no performance targets.
"""

import numpy as np
import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.common.prefill.runners.runner_utils import SP_AXIS
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import (
    replicated_uint32_scalar,
    synthetic_topk,
    two_bank_mesh_params,
)
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_reduced_config
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, MODES, band_failure, gate
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.measure.trace import measure_host
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import BOX, CHUNK_TOKENS, WARM_CACHE_TOKENS
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import TwoBankIndex, ring_rows
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

PERF_TARGETS_MS: dict = {}
MARGIN_OVERRIDES: dict = {}

_INDEX_RING_BASE = WARM_CACHE_TOKENS + CHUNK_TOKENS  # the index math does not depend on where the ring starts
INDEX_CASE = {"joint_list": "glm_5_4-two_bank_joint_list", "start_chunk": "glm_5_4-two_bank_start_chunk"}
INDEX_SCENARIO = "warm"


class _IndexBuild:
    """Share the warm-cache setup between the two index benchmarks."""

    def __init__(self, mesh_device):
        self.mesh = mesh_device
        config = glm54_reduced_config(_INDEX_RING_BASE + ring_rows(CHUNK_TOKENS))
        sp, tp = tuple(mesh_device.shape)
        rows, topk = CHUNK_TOKENS // (sp * tp), config.index_topk
        self.index = TwoBankIndex(
            mesh_device,
            ring_base=_INDEX_RING_BASE,
            window=config.loop_window_size,
            chunk_global=CHUNK_TOKENS,
            query_rows=rows,
            topk=topk,
            sp_axis=SP_AXIS,
            tp_sequence_sharded=True,
        )
        start = _INDEX_RING_BASE - CHUNK_TOKENS
        self.chunk_start = replicated_uint32_scalar(mesh_device, start)
        self.chunk_end = replicated_uint32_scalar(mesh_device, start + CHUNK_TOKENS)
        host = synthetic_topk(start, sp, tp, rows, topk, "median", seed=17)
        self.topk_set = ttnn.from_torch(
            torch.from_numpy(host.view(np.int32)),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(0, 1)),
        )
        self.index.start_chunk(self.chunk_start, self.chunk_end)  # joint_list needs the chunk's window

    def start_chunk(self):
        self.index.start_chunk(self.chunk_start, self.chunk_end)

    def joint_list(self):
        return self.index.joint_list(self.topk_set)

    def free(self):
        free([self.chunk_start, self.chunk_end, self.topk_set])


def _report_index_build(device_params, mesh_device, name, step):
    """Report host times and check traced output against eager output."""
    untraced, traced, pcc = measure_host(mesh_device, step, check_output=assert_equal)
    case, results = INDEX_CASE[name], {}
    label = f"{case} two-bank {BOX.name} {INDEX_SCENARIO}"
    for mode, samples in zip(MODES, (untraced, traced)):
        measured_ms, target = min(samples), PERF_TARGETS_MS.get((case, BOX.name, INDEX_SCENARIO, mode))
        margin = MARGIN_OVERRIDES.get((case, BOX.name, INDEX_SCENARIO, mode), MARGIN[mode])
        results[mode] = (samples, measured_ms, target, margin)
        emit_perf_metrics(
            f"{case.replace('-', '_')}_{BOX.name.lower()}_{INDEX_SCENARIO}_{mode}",
            f"{label} ({mode})",
            {
                "box": BOX.name,
                "mesh": "8x4",
                "sp_axis": SP_AXIS,
                "scenario": INDEX_SCENARIO,
                "mode": mode,
                "chunk_tokens": CHUNK_TOKENS,
                "cache_tokens": _INDEX_RING_BASE - CHUNK_TOKENS,
                "fabric": device_params["fabric_config"].name,
                "fabric_payload_bytes": model_fabric_payload("glm_5_4"),
                "samples_ms": samples,
                "measured_ms": measured_ms,
                "target_ms": target,
                "margin_pct": margin * 100.0,
                "within_band": target is not None and band_failure(mode, measured_ms, target, margin) is None,
                "gated": False,
                "trace_pcc": pcc,
            },
        )
    gate(label, results, trace_pcc=pcc)


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
def test_glm54_two_bank_joint_list_perf(request, mesh_device, device_params):
    """Time the joint list build once per top-k group, with the window already prepared."""
    require_high_power("GLM-5.4 two-bank joint_list perf")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    case = _IndexBuild(mesh_device)
    _report_index_build(device_params, mesh_device, "joint_list", case.joint_list)
    case.free()


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
def test_glm54_two_bank_start_chunk_perf(request, mesh_device, device_params):
    """Time the window setup that runs once per chunk.

    Since start_chunk returns nothing, the timing includes a [query rows, 256]
    uint32 copy of the permutation for the trace comparison.
    """
    require_high_power("GLM-5.4 two-bank start_chunk perf")
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    case = _IndexBuild(mesh_device)

    def step():
        case.start_chunk()
        return ttnn.clone(case.index._perm)

    _report_index_build(device_params, mesh_device, "start_chunk", step)
    case.free()
