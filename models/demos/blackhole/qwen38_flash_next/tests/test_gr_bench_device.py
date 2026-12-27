# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""GR knob forms timed against each other in one process, interleaved.

Two traced chains per form, both on layer 0's weights: ``gr`` = 16 GR read + write pairs (attention and MLP GR
alternating, the block standing in for the sub-layer output) and ``half`` = 8 GDN layer halves (attention GR read ->
GDN decode -> attention GR write -> MLP GR read and write). After one untimed warm-up replay of every trace, each round
replays every trace once in a rotated form order; the test prints per form and chain the median / quartiles / range of
µs per instance and the median of the per-round paired deltas against the first form. Every form's eager outputs of
both chains must equal the first form's bit for bit, and so must one GR read_rows + write_rows at 1, 2 and 5 rows.

Env:  QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT (as test_layer_tp); QWEN38_GR_BENCH_FORMS (comma-separated names
of FORMS in test_gr_stamps_context_device, default "default,i3_off,default2"); QWEN38_GR_BENCH_ROUNDS (default 12).
"""

import contextlib
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_gr_stamps_context_device import FORMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

GR_PAIRS = 16
HALVES = 8
_PARAMS = {**DEVICE_PARAMS, "trace_region_size": 128_000_000}
# kernel-config ring growths (KB, comma-separated; 0 = the default ring) the interleaved bench opens the mesh with; the
# model grows it by gdn_core.RING_GROWTH (48 KB)
_BH_WORKER_L1 = 1_460_288
_RINGS = [int(k) for k in os.environ.get("QWEN38_GR_BENCH_RINGS", "0").split(",") if k]
_RING_PARAMS = [{**_PARAMS, "worker_l1_size": _BH_WORKER_L1 - k * 1024} if k else _PARAMS for k in _RINGS]
_FORMS = [f for f in os.environ.get("QWEN38_GR_BENCH_FORMS", "default,i3_off,default2").split(",") if f]
_ROUNDS = int(os.environ.get("QWEN38_GR_BENCH_ROUNDS", "12"))
# a form knob: one small device operation between each attention GR read and its GDN decode (the prefetch's sequence
# guard must then reject the prefetch)
GAP_ENV = "QWEN38_GR_BENCH_GAP"


@contextlib.contextmanager
def _form_env(form):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_stamps

    knobs = {gr_stamps.ENV: "0", **FORMS[form]}
    saved = {name: os.environ.get(name) for name in knobs}
    os.environ.update(knobs)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _free(keep, *tensors):
    seen = {keep.buffer_address()}
    for t in tensors:
        if t is None or not t.is_allocated() or t.buffer_address() in seen:
            continue
        seen.add(t.buffer_address())
        ttnn.deallocate(t)


def _chains(layer, state, gap):
    def gr_chain(residual):
        start = residual
        for i in range(GR_PAIRS):
            gr = layer.attention_gr if i % 2 == 0 else layer.mlp_gr
            block, gr_state = gr.read(residual)
            new_residual = gr.write(block, gr_state)
            _free(start, block, gr_state.residual, gr_state.injection)
            residual = new_residual
        return residual

    def half_chain(residual):
        start = residual
        for _ in range(HALVES):
            block, gr_state = layer.attention_gr.read(residual, prefetch=layer.attention.decode_prefetch())
            if os.environ.get(GAP_ENV, "") == "1":
                ttnn.deallocate(ttnn.add(gap, gap, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            result = layer.attention.forward_decode(block, state.attention)
            _free(start, block)
            residual = layer.attention_gr.write(result.hidden_sharded, gr_state)
            _free(start, result.hidden_sharded, gr_state.residual, gr_state.injection)
            mlp_block, mlp_state = layer.mlp_gr.read(residual)
            residual = layer.mlp_gr.write(mlp_block, mlp_state)
            _free(start, mlp_block, mlp_state.residual, mlp_state.injection)
        return residual

    return {"gr": (gr_chain, GR_PAIRS), "half": (half_chain, HALVES)}


def _quantiles(values):
    q = statistics.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3
    return f"median {statistics.median(values):.2f} q1 {q[0]:.2f} q3 {q[2]:.2f} min {min(values):.2f} max {max(values):.2f}"


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", _RING_PARAMS, indirect=True, ids=[f"ring{k}" for k in _RINGS])
def test_gr_forms_interleaved(tp_harness, device_params):
    harness = tp_harness
    mesh = harness.mesh_device
    _builder, layer = harness.build_layer(0)
    state = layer.allocate_state()
    gap = ttnn.from_torch(
        torch.zeros((1, 1, 32, 32), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    chains = _chains(layer, state, gap)
    generator = torch.Generator().manual_seed(77)
    host = (torch.randn((1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)

    # eager outputs per form from the same input (the GDN state is reset by a fresh allocation per form)
    eager = {}
    forms = []
    for form in _FORMS:
        try:
            with _form_env(form):
                for kind in ("gr", "half"):
                    layer.release_state(state)
                    state = layer.allocate_state()
                    chains = _chains(layer, state, gap)
                    residual = harness.upload_sharded(host)
                    out = chains[kind][0](residual)
                    eager[(form, kind)] = harness.download_sharded(out)
                    _free(residual, out)
                    ttnn.deallocate(residual)
            forms.append(form)
        except Exception as error:  # a form that does not build is reported and left out
            print(f"RESULT gr_bench_error form={form} {type(error).__name__}: {str(error)[:600]}")
    assert forms and forms[0] == _FORMS[0], "the reference form failed"
    mismatched = []
    for form in forms[1:]:
        for kind in chains:
            ref, got = eager[(forms[0], kind)], eager[(form, kind)]
            same = torch.equal(ref, got)
            print(
                f"RESULT gr_bench_bitwise form={form} chain={kind} equal={same} max_abs_diff={(ref - got).abs().max().item():.3e}"
            )
            if not same:
                mismatched.append(f"{form}/{kind}")

    # one trace per form and chain; all inputs allocated before any capture
    inputs = {(form, kind): harness.upload_sharded(host) for form in forms for kind in chains}
    traces = {}
    for form in forms:
        with _form_env(form):
            for kind, (chain, _count) in chains.items():
                out = chain(inputs[(form, kind)])  # compile and warm the program cache in this form
                _free(inputs[(form, kind)], out)
                ttnn.synchronize_device(mesh)
                trace = ttnn.begin_trace_capture(mesh, cq_id=0)
                chain(inputs[(form, kind)])
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
                traces[(form, kind)] = trace
    for trace in traces.values():
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)

    times = {key: [] for key in traces}
    for r in range(_ROUNDS):
        order = forms[r % len(forms) :] + forms[: r % len(forms)]
        for form in order:
            for kind, (_chain, count) in chains.items():
                ttnn.synchronize_device(mesh)
                start = time.perf_counter()
                ttnn.execute_trace(mesh, traces[(form, kind)], cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                times[(form, kind)].append((time.perf_counter() - start) * 1e6 / count)
    for trace in traces.values():
        ttnn.release_trace(mesh, trace)

    for kind in chains:
        for form in forms:
            ring = (_BH_WORKER_L1 - device_params.get("worker_l1_size", _BH_WORKER_L1)) // 1024
            line = f"RESULT gr_bench ring+{ring}KB chain={kind} form={form} us_per_instance {_quantiles(times[(form, kind)])}"
            if form != forms[0]:
                deltas = [b - a for a, b in zip(times[(forms[0], kind)], times[(form, kind)])]
                line += f" | paired delta vs {forms[0]}: {_quantiles(deltas)}"
            print(line)
    layer.release_state(state)
    ttnn.deallocate(gap)
    assert not mismatched, f"residual differs from form {forms[0]}: {mismatched}"
    assert forms == _FORMS, f"forms that did not build: {sorted(set(_FORMS) - set(forms))}"


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 2, 5])
def test_gr_forms_rows_bitwise(tp_harness, rows):
    """One GR read_rows + write_rows of ``rows`` rows (1 = decode, 2..5 = MTP verify) per form: block, injection and
    new residual equal the first form's bit for bit."""

    harness = tp_harness
    _builder, layer = harness.build_layer(0)
    gr = layer.mlp_gr
    generator = torch.Generator().manual_seed(5 + rows)
    host = (torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
    outputs = {}
    for form in _FORMS:
        try:
            with _form_env(form):
                residual = harness.upload_sharded(host)
                block, state = gr.read_rows(residual, flat_views=True)
                new_residual = gr.write_rows(block, state)
                outputs[form] = (
                    harness.download_sharded(block),
                    torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(state.injection)], dim=0),
                    harness.download_sharded(new_residual),
                )
                _free(residual, block, state.injection, new_residual)
                ttnn.deallocate(residual)
        except Exception as error:
            print(f"RESULT gr_bench_error rows={rows} form={form} {type(error).__name__}: {str(error)[:600]}")
    assert _FORMS[0] in outputs, "the reference form failed"
    for form in [f for f in _FORMS[1:] if f in outputs]:
        for name, ref, got in zip(("block", "injection", "residual"), outputs[_FORMS[0]], outputs[form]):
            same = torch.equal(ref, got)
            print(f"RESULT gr_bench_rows rows={rows} form={form} {name} equal={same}")
            assert same, f"rows={rows}, form {form}: {name} differs from form {_FORMS[0]}"
