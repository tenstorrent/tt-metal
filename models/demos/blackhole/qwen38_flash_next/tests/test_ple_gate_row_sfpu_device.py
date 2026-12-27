# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The PLE gate's products fold, scalar chain and gated products on the branch rows or whole tiles
(QWEN38_PLE_GATE_ROW_SFPU): the row form's output equals the whole-tile form's bit for bit on all four chips (the
one-core forms and the 2 / 4 / 5 lane forms), and the gate's traced cost per call in context, the forms interleaved.

Prints RESULT lines."""

import os
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

CALLS = 12
# the model's kernel-config ring (gdn_core.worker_l1_size(): + RING_GROWTH)
PARAMS = {**DEVICE_PARAMS, "trace_region_size": 20_000_000, "worker_l1_size": 1_460_288 - 48 * 1024}


def _traced_us(mesh, op, prev_in) -> float:
    def step():
        prev = ttnn.add(prev_in, prev_in)
        out = op()
        nxt = ttnn.add(out, out)
        for t in (prev, out, nxt):
            ttnn.deallocate(t)

    step()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(CALLS):
        step()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    start = time.perf_counter()
    for _ in range(5):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    us = (time.perf_counter() - start) / (5 * CALLS) * 1e6
    ttnn.release_trace(mesh, trace)
    return us


def _bits(tensor, rows: int) -> list[torch.Tensor]:
    return [t[..., :rows, :].to(torch.bfloat16).view(torch.int16) for t in download_shards(tensor)]


def _assert_same(got, want, label: str):
    for device, (g, w) in enumerate(zip(got, want, strict=True)):
        assert torch.equal(g, w), f"{label}, device {device}: differs from the whole-tile form"


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
def test_ple_gate_row_sfpu(mesh_device, monkeypatch):
    hidden, local = fused_ple.HIDDEN, fused_ple.LOCAL_HIDDEN
    branches = fused_ple.BRANCHES
    owned = []
    try:
        forms = {}
        for seed in (921, 922):
            rng = torch.Generator().manual_seed(seed)
            key = upload(mesh_device, torch.randn(1, 1, branches, hidden, generator=rng), ttnn.bfloat16)
            query = upload(mesh_device, torch.randn(1, 1, branches, hidden, generator=rng), ttnn.bfloat16)
            products = upload(mesh_device, torch.randn(1, 1, branches, hidden, generator=rng), ttnn.float32)
            value = upload(mesh_device, torch.randn(1, 1, 1, local, generator=rng), ttnn.bfloat16)
            owned += [key, query, products, value]
            forms[f"one-core seed {seed}"] = lambda k=key, q=query, v=value: fused_ple.gate(k, q, v)
            forms[f"products seed {seed}"] = lambda p=products, v=value: fused_ple.gate(p, p, v, products_in=True)
            for lanes in (2, 4, 5):
                lane_key = upload(mesh_device, torch.randn(1, lanes, branches, hidden, generator=rng), ttnn.bfloat16)
                lane_query = upload(mesh_device, torch.randn(1, lanes, branches, hidden, generator=rng), ttnn.bfloat16)
                lane_value = upload(mesh_device, torch.randn(1, lanes, 1, local, generator=rng), ttnn.bfloat16)
                owned += [lane_key, lane_query, lane_value]
                forms[f"{lanes} lanes seed {seed}"] = lambda k=lane_key, q=lane_query, v=lane_value, n=lanes: (
                    fused_ple.gate_lanes(k, q, v, n)
                )
        for label, form in forms.items():
            outs = {}
            for knob in ("0", "1", "0", "1"):
                monkeypatch.setenv(fused_ple.GATE_ROW_SFPU_ENV, knob)
                out = form()
                outs.setdefault(knob, []).append(_bits(out, branches))
                ttnn.deallocate(out)
            for got in outs["1"] + outs["0"][1:]:
                _assert_same(got, outs["0"][0], f"PLE gate {label}")
            print(f"RESULT ple gate row SFPU: {label} bitwise equal to whole tiles on 4 chips")
        products, value = owned[2], owned[3]
        times = {"1": [], "0": []}
        for knob in ("1", "0") * 3:
            monkeypatch.setenv(fused_ple.GATE_ROW_SFPU_ENV, knob)
            times[knob].append(
                _traced_us(mesh_device, lambda: fused_ple.gate(products, products, value, products_in=True), value)
            )
        for knob, label in (("1", "branch rows"), ("0", "whole tiles")):
            print(
                f"RESULT ple gate (products in) {label}: " + " ".join(f"{t:.2f}" for t in times[knob]) + " us per call"
            )
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
