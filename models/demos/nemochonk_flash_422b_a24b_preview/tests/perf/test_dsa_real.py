# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash DSA on the same coding prompt, prior KV depths and timing method as K3.1 and GLM 5.3."""

import json
import os
from functools import partial
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import ttnn
from models.common.utility_functions import skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tests.measure.gate import MODES, gate
from models.demos.deepseek_v3_d_p.tests.measure.report import report_timings
from models.demos.deepseek_v3_d_p.tests.measure.trace import measure_host
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import REAL_DATA_CASES, REAL_GATED, prefix_chunk_input
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.measure.trace import time_traced
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

from ...reference.model import NemoChonkReference
from ...scripts.operation_cost import dsa_row_counts
from ...tt import dsa_attention
from ...tt.dsa_attention import FlashDsa
from ...tt.indexer import SPARSE_DISPATCH_FROM
from ...tt.kv_cache import AttentionCache
from ...tt.model_config import FlashConfig
from ...tt.stage import CHUNK, DEPTH, FlashStage
from ..mesh import stage_mesh
from .dsa_data import FlashInputs, global_ids, transport_traces
from .projection_plans import selected_rows

# Upper median and most distinct historical rows per chip at both 256k and 512k.
LAYERS = {"L23-median": 23, "L32-max": 32}
# Same two-sided gate as the other sparse MLA models. Each pair is
# (minimum eager, one traced replay), in milliseconds at 61,440 and
# 512,000 prior tokens. 128k and 256k report timings only.
_TARGETS = {
    "L23-median": ((1.77, 1.49), (4.04, 3.73)),
    "L32-max": ((1.77, 1.49), (4.41, 4.11)),
}
TARGETS_MS = {
    ("mistral_5_flash", "Galaxy 4x4", f"real_{layer}_{depth}", mode): ms
    for layer, targets in _TARGETS.items()
    for depth, pair in zip(REAL_GATED, targets, strict=True)
    for mode, ms in zip(MODES, pair, strict=True)
}


def _prefixes(mesh, request, i, starts, *, synthetic=False, crossover=False):
    """Advance one cache per layer and input source. Only prefix writes run between probes."""
    if not synthetic and not (root := os.environ.get("M5_DSA_TRACE")):
        pytest.skip("Set M5_DSA_TRACE to the 517,120-token Flash code_debug capture")
    require_high_power(f"mistral_5_flash sparse MLA Galaxy 4x4 L{i} starts={starts}")
    source = None if synthetic else FlashInputs(Path(root), i)
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[i]
    )
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, i // 26, forward_chunks=1, users=FlashConfig.MAX_USERS)
    layout = stage.layout
    slots = stage.token_slots()
    slot = slots - 1
    att = FlashDsa(
        mesh,
        ref.cfg,
        ref.w[i],
        layer_idx=i,
        first_layer_idx=layout.layers[0],
        layer_num=len(layout.layers),
        seq_len=layout.padded_extent,
        slots=slots,
    )
    request.addfinalizer(att.release_sparse_mla_overlap_manager)
    assert att._dispatch is not None and att.local == layout.dsa.index(i)
    cache = AttentionCache.allocate(mesh, extent=layout.padded_extent, layers=len(layout.dsa), slots=slots)
    if crossover:
        # Only the forced HBAG control needs the longer buffer. Reserve once before first use.
        att.tt_ccl.reserve_mla_sparse_kv_gather_rows(**att._sparse_kv_gather_spec, rows=starts[-1] + CHUNK)
    request.addfinalizer(lambda: setattr(att._dispatch, "full_layers_dispatch", False))
    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    config = SimpleNamespace(hidden_size=ref.H)
    # Match the populated synthetic prefix in sparse_mla.perf_cases beyond the capture.
    direction = torch.randn(ref.H, generator=torch.Generator().manual_seed(999)) if synthetic else None
    for pos in range(0, starts[-1] + CHUNK, CHUNK):
        x = prefix_chunk_input(
            mesh, config, pos, chunk=CHUNK, shard_dims=[-2, -1], real_data=source, prompt_direction=direction
        )
        if pos in starts:
            words = (slot, pos, pos + CHUNK)
            metadata = tuple(_metadata_msg(mesh, (w,)) for w in words), _metadata_msg(mesh, words)
            step = partial(att, x, cache, slot=0, start=0, end=CHUNK, device_chunk=metadata)
            yield att, source, cache, slot, x, step
            if pos == starts[-1]:
                break
        # Rewrite even a measured row through the canonical prefix writers. The next
        # probe must never depend on which transport replayed last at this position.
        att.indexer.write_k(x, CHUNK // 4, pos, cache_user_id=slot, index_kbuf=cache.index_key, actual_end=pos + CHUNK)
        ttnn.deallocate(att.write_kv(x, cache, slot, pos, pos + CHUNK))
        ttnn.deallocate(x)


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("layer", LAYERS)
@stage_mesh(trace_region_size=32 << 20)
def test_dsa_real_data_perf(mesh_device, device_params, request, layer):
    cases = sorted(REAL_DATA_CASES, key=REAL_DATA_CASES.get)
    inputs = _prefixes(mesh_device, request, LAYERS[layer], [REAL_DATA_CASES[k] for k in cases])
    reports = [_measure_real(layer, device_params, data, *args) for data, args in zip(cases, inputs, strict=True)]
    # Preserve every depth's timing report even when the first target needs investigation.
    for label, results, pcc in reports:
        gate(label, results, trace_pcc=pcc)


def _measure_real(layer, device_params, data, att, source, cache, slot, x, step):
    label = f"mistral_5_flash sparse MLA Galaxy 4x4 real {layer} {data}"
    mesh = att.mesh
    start = REAL_DATA_CASES[data]
    # Only prefix writes above. Check absolute IDs and the host-selected path before timing
    # the same call with replay-safe slot, start and end scalars.
    with selected_rows(att) as selected:
        ref_out = att(x, cache, slot=slot, start=start, end=start + CHUNK)
    ids = global_ids(mesh, selected[0])
    torch.testing.assert_close(ids, source.selection(start), rtol=0, atol=0)
    counts = dsa_row_counts(ids.numpy(), start)["historical"]
    att._dispatch.full_layers_dispatch = att._full_layer_dispatches(start, None)

    actual = step()
    for a, b in zip(ttnn.get_device_tensors(actual), ttnn.get_device_tensors(ref_out), strict=True):
        torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), atol=0, rtol=0)
    ttnn.deallocate(actual)
    ttnn.deallocate(ref_out)
    eager, traced, pcc = measure_host(
        mesh, step, attach=att.set_trace_controller, detach=lambda: att.set_trace_controller(None)
    )
    key = ("mistral_5_flash", "Galaxy 4x4", f"real_{layer}_{data}")
    results = report_timings(
        label,
        key=key,
        samples=dict(untraced=eager, traced=traced),
        targets=TARGETS_MS,
        margins={},
        metadata=dict(
            mesh="4x4",
            sp_axis=0,
            chunk_tokens=CHUNK,
            cache_tokens=start,
            weights="pretrained",
            fabric=device_params["fabric_config"].name,
            fabric_payload_bytes=FlashConfig.FABRIC_PAYLOAD_SIZE,
            kv_cache_format="scaled_fp8",
            distinct_historical_rows_chip0=counts[0],
            mean_historical_rows=sum(counts) / 16,
            dispatch=att._dispatch.full_layers_dispatch,
        ),
    )
    return label, results, pcc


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
        for i in LAYERS.values()
        for starts, synthetic, kind in (
            ([REAL_DATA_CASES["512k"]], False, "code-debug-512k"),
            ([REAL_DATA_CASES["512k"], (DEPTH // CHUNK - 1) * CHUNK], True, "synthetic-512k-1m"),
        )
    ],
)
@stage_mesh(trace_region_size=64 << 20)
def test_dsa_crossover(mesh_device, device_params, request, i, starts, synthetic):
    """Compare flat top-k beside HBAG and two-level top-k followed by dispatch. Report only."""
    inputs = _prefixes(mesh_device, request, i, starts, synthetic=synthetic, crossover=True)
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
                out = att._forward(x, cache, slot, start, end, None, None, compact=bool(flag))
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
