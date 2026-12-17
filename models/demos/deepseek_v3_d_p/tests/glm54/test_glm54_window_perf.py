# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated G2 allocation and synchronized ABBA trace measurements.
The model-level gates still require both runner placements and the full suite.
"""

import json
import time
from contextlib import ExitStack

import numpy as np
import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_shared_window import LIMIT, _state
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_two_bank import CHUNK, _config, _scalar
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import two_bank_mesh_params
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import WINDOW_FORMATS, TwoBankIndex
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import get_num_dram_banks, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power


def _usage(mesh):
    ttnn.synchronize_device(mesh)
    return {
        name: ttnn.get_memory_view(mesh, getattr(ttnn.BufferType, name)).total_bytes_allocated_per_bank
        for name in ("DRAM", "L1", "L1_SMALL")
    }


def _allocate(mesh, capacity):
    return init_mla_kv_cache(
        cache_format=WINDOW_FORMATS["scaled_fp8"],
        hf_config=_config("scaled_fp8"),
        mesh_device=mesh,
        seq_len=capacity,
        mesh_shape=list(mesh.shape),
        sp_axis=0,
        tp_axis=1,
        num_kvpe_cache_layers=28,
        num_users=33,
    ).storage


@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(600)
def test_window_allocation(mesh_device):
    mesh = mesh_device
    banks = get_num_dram_banks(mesh)
    # Both stages own the same communication buffers before choosing a layout.
    get_tt_ccl(mesh)
    start = _usage(mesh)
    cache = _allocate(mesh, LIMIT + 4 * CHUNK)
    baseline = _usage(mesh)
    stride = cache.buffer_aligned_page_size()
    ttnn.deallocate(cache)
    released = _usage(mesh)
    cache = _allocate(mesh, LIMIT)
    bank_a = _usage(mesh)
    state = _state(mesh)
    candidate = _usage(mesh)
    assert (
        stride
        == cache.buffer_aligned_page_size()
        == state.workspace.buffer_aligned_page_size()
        == state.history.buffer_aligned_page_size()
    )
    saving = (baseline["DRAM"] - start["DRAM"] - candidate["DRAM"] + released["DRAM"]) * banks
    print(
        "G2_ALLOCATION",
        json.dumps(
            dict(
                banks=banks,
                stride=stride,
                start=start,
                baseline=baseline,
                released=released,
                bank_a=bank_a,
                candidate=candidate,
                saving_bytes=saving,
                local_history=state.layout.local_history,
                history_rows=state.layout.history_rows,
                history=None if state.layout.local_history else list(state.shards(32, 27)),
            )
        ),
    )
    assert saving > 0
    assert candidate["L1"] == baseline["L1"] and candidate["L1_SMALL"] == baseline["L1_SMALL"]


@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(600)
def test_window_update_perf(mesh_device, monkeypatch):
    """Measure both writes versus restore + writer + save, including device metadata.
    The same chunk repeats for timing only. Attention never consumes the replayed state.
    """
    require_high_power("shared window comparison")
    mesh = mesh_device
    monkeypatch.setenv("TT_GLM54_EXPERIMENTAL_SHARED_WINDOW", "1")
    cache = _allocate(mesh, LIMIT + 4 * CHUNK)
    state = _state(mesh)
    index = TwoBankIndex(
        mesh,
        ring_base=LIMIT,
        window=128,
        chunk_global=CHUNK,
        query_rows=160,
        topk=2048,
        sp_axis=0,
        tp_sequence_sharded=True,
    )
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(8, 4), dims=(2, None))
    gen = torch.Generator().manual_seed(54)
    values = tuple(
        ttnn.from_torch(
            torch.randn(1, 1, CHUNK, d, generator=gen, dtype=torch.bfloat16),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper,
        )
        for d in (512, 64)
    )
    slot, layer = 32, 27
    mode = ttnn.experimental.WindowTransfer
    meta = [_scalar(mesh, v) for v in (slot, LIMIT - CHUNK, LIMIT)]

    def ring(layer=layer):
        for m in index.ring_write_metadata(meta):
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache,
                values[0],
                m[0],
                m[1],
                valid_global=m[2],
                layer_idx=layer,
                num_layers=28,
                cluster_axis=0,
                tp_axis=1,
                rope=values[1],
            )

    def shared(layer=layer):
        state.transfer(meta, layer, mode.RESTORE)
        state.write(values, index.workspace_metadata(meta), 1)
        state.transfer(meta, layer, mode.SAVE)

    def stage(fused, *, reuse_metadata=False):
        extent = index.workspace_metadata(meta) if reuse_metadata else None
        state.transfer(meta, 0, mode.RESTORE)
        for i in range(28):
            state.write(values, extent if reuse_metadata else index.workspace_metadata(meta), 1)
            if i == 27:
                state.transfer(meta, i, mode.SAVE)
            elif fused:
                state.transfer(meta, i, mode.SAVE_RESTORE)
            else:
                state.transfer(meta, i, mode.SAVE)
                state.transfer(meta, i + 1, mode.RESTORE)

    def ring_stage():
        for i in range(28):
            ring(i)

    def separate():
        state.transfer(meta, 26, mode.SAVE)
        state.transfer(meta, 27, mode.RESTORE)

    def measure(tid, replays):
        t0 = time.perf_counter_ns()
        for _ in range(replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        return (time.perf_counter_ns() - t0) / (replays * 1000)

    def report(label, samples, replays):
        low, median, p95, high = np.percentile(samples, [0, 50, 95, 100])
        print(
            "WINDOW_US",
            json.dumps(
                dict(
                    label=label,
                    min=low,
                    median=median,
                    p95=p95,
                    max=high,
                    n=len(samples),
                    replays=replays,
                    samples=samples,
                )
            ),
        )

    empty = [_scalar(mesh, v) for v in (slot, CHUNK, CHUNK)]
    programs = dict(
        ring=ring,
        shared=shared,
        restore=lambda: state.transfer(meta, layer, mode.RESTORE),
        save=lambda: state.transfer(meta, layer, mode.SAVE),
        separate=separate,
        paired=lambda: state.transfer(meta, 26, mode.SAVE_RESTORE),
        ring_stage=ring_stage,
        serial_stage=lambda: stage(False),
        pair_only_stage=lambda: stage(True),
        fused_stage=lambda: stage(True, reuse_metadata=True),
        empty_save=lambda: state.transfer(empty, layer, mode.SAVE),
    )
    with ExitStack() as stack:
        traces = {}
        for name, fn in programs.items():
            fn()
            ttnn.synchronize_device(mesh)
            print(name, "before trace", _usage(mesh))
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            fn()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            traces[name] = tid
            stack.callback(ttnn.release_trace, mesh, tid)
            print(name, "after trace", _usage(mesh))
        for label, s, n in [("aligned", LIMIT - CHUNK, CHUNK), ("rotated", 5216, CHUNK), ("short", 5088, 129)]:
            for tensor, v in zip(meta, (slot, s, s + n)):
                ttnn.copy(_scalar(mesh, v), tensor)
            for tid in traces.values():
                measure(tid, 20)
            # Keep synchronous single-replay tails separate from amortized
            # timings, where only the final replay waits on the host.
            for replays in (1, 20):
                samples = {k: [] for k in programs}
                # Standalone overlap pays every transfer. Never subtract SDPA
                # time here. Each stage sample includes one host completion.
                order = list(programs)
                for i in range(24):
                    for name in order if i % 2 == 0 else reversed(order):
                        samples[name].append(measure(traces[name], replays))
                for name, x in samples.items():
                    report(label + " " + name, x, replays)
                    if name.endswith("_stage"):
                        report(label + " " + name + "_per_layer", [v / 28 for v in x], replays)
