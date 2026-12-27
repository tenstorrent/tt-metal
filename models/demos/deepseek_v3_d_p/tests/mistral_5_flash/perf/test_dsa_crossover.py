# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compare the two Flash transports at the common cutoff and at long context."""

import json
from statistics import median
from unittest.mock import patch

import pytest
import torch

import ttnn
from models.common.utility_functions import skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.scripts.mistral_5_flash.operation_cost import dsa_row_counts
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import flash_stage_mesh
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import M5_REAL_DATA_LAYERS, REAL_DATA_CASES
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash import dsa_attention
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.indexer import SPARSE_DISPATCH_FROM
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH
from tt_py_test_utils_common.measure.trace import time_traced
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

from ..dsa_data import flash_prefixes, global_ids, transport_traces
from .projection_plans import selected_rows


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "i,starts,synthetic",
    [
        pytest.param(
            i,
            [SPARSE_DISPATCH_FROM + j * CHUNK for j in (-1, 0, 1)],
            False,
            id=f"stage{i // 26}-layer{i}-switch",
        )
        for i in FlashConfig.DSA_LAYERS
    ]
    + [
        pytest.param(i, starts, synthetic, id=f"stage{i // 26}-layer{i}-long-{kind}")
        for i in M5_REAL_DATA_LAYERS.values()
        for starts, synthetic, kind in (
            ([REAL_DATA_CASES["512k"]], False, "code-debug-512k"),
            ([REAL_DATA_CASES["512k"], (DEPTH // CHUNK - 1) * CHUNK], True, "synthetic-512k-1m"),
        )
    ],
)
@flash_stage_mesh(trace_region_size=64 << 20)
def test_dsa_crossover(mesh_device, device_params, request, i, starts, synthetic):
    """Compare flat top-k beside HBAG and two-level top-k followed by dispatch. Report only."""
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    inputs = flash_prefixes(mesh_device, request, i, starts, synthetic=synthetic, crossover=True)
    for start, args in zip(starts, inputs, strict=True):
        _compare(i, start, *args)


def _compare(i, start, att, source, cache, slot, x, step):
    mesh = att.mesh
    end = start + CHUNK
    # Force the two-level search also on the chunk just before the production
    # switch. The gather branch always uses flat top-k. Ties can select different
    # keys, so compare each trace with its own host-addressed result.
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
    expected, result = {}, dict(layer=i, start=start, synthetic=source is None)
    with patch.object(dsa_attention, "TWO_LEVEL_FROM", min(end, FlashConfig.TWO_LEVEL_FROM)):
        for flag, key in enumerate(("gather", "dispatch")):
            with selected_rows(att) as picks:
                out = att._forward(x, cache, slot, start, end, None, compact=bool(flag))
            ids = global_ids(mesh, picks[0])
            counts = dsa_row_counts(ids.numpy(), start)
            result[key] = dict(history=counts["historical"], current=counts["current"], samples=[])
            expected[flag] = ttnn.to_torch(out, mesh_composer=composer).clone()
            ttnn.deallocate(out)
        with transport_traces(att, step) as traces:
            for flag, trace in traces.items():
                trace.replay()
                actual = ttnn.to_torch(trace.output, mesh_composer=composer)
                torch.testing.assert_close(actual, expected[flag], rtol=0, atol=0)
            for j in range(15):
                for flag in (j % 2, 1 - j % 2):
                    ms = time_traced(traces[flag])[0]
                    if j >= 2:
                        result["dispatch" if flag else "gather"]["samples"].append(ms)
    for name in ("gather", "dispatch"):
        result[name]["ms"] = median(result[name]["samples"])
    print("Flash DSA crossover", json.dumps(result), flush=True)
