# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The GDN layer half in its real program order, traced, with layer 0's checkpoint weights: attention GR read -> GDN
decode -> attention GR write -> the MLP GR read and write (the routed MoE between them is left out). Replays of a trace
of ITERATIONS chained halves give the cost per half in context; gdn_core's per-core stage stamps of the last instance
are printed (median / max µs after the chip's first mark, in-proj workers per bank).

Env:  QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT (the BF4 expert cache, as test_layer_tp); the GDN knobs
(QWEN38_GDN_CORE_*) select the form under test.
"""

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
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ITERATIONS = 8
REPLAYS = 7
# the model's kernel-config ring (gdn_core.worker_l1_size(): + RING_GROWTH)
_PARAMS = {**DEVICE_PARAMS, "trace_region_size": 64_000_000, "worker_l1_size": 1_460_288 - 48 * 1024}


def _free(*tensors):
    seen = set()
    for t in tensors:
        if t is None or not t.is_allocated():
            continue
        key = t.buffer_address()
        if key in seen:
            continue
        seen.add(key)
        ttnn.deallocate(t)


# gdn_core knob sets compared in one run (QWEN38_GDN_HALF_FORMS: comma-separated names; default all)
FORMS = {
    "default": {},
    "assign_noc1": {"QWEN38_GDN_CORE_ASSIGN_NOC": "1"},
    "reader_noc1": {"QWEN38_GDN_CORE_IN_READER_NOC": "1"},
    "assign_noc1_reader_noc1": {"QWEN38_GDN_CORE_ASSIGN_NOC": "1", "QWEN38_GDN_CORE_IN_READER_NOC": "1"},
    "depth1": {"QWEN38_GDN_CORE_IN_READ_DEPTH": "1"},
    "depth2": {"QWEN38_GDN_CORE_IN_READ_DEPTH": "2"},
    "depth3": {"QWEN38_GDN_CORE_IN_READ_DEPTH": "3"},
    "depth4": {"QWEN38_GDN_CORE_IN_READ_DEPTH": "4"},
    "depth4_out4": {"QWEN38_GDN_CORE_IN_READ_DEPTH": "4", "QWEN38_GDN_CORE_OUT_READ_DEPTH": "4"},
    "out_extra0": {"QWEN38_GDN_CORE_OUT_EXTRA": "0"},
    "out_extra3": {"QWEN38_GDN_CORE_OUT_EXTRA": "3"},
    "prefetch": {"QWEN38_GDN_CORE_PREFETCH": "1"},
    "prefetch_ct": {"QWEN38_GDN_CORE_PREFETCH": "1", "QWEN38_GDN_CORE_IN_CT": "1"},
    "avoid_gr": {"QWEN38_GDN_CORE_AVOID_GR": "1", "QWEN38_GDN_CORE_PREFETCH": "0"},
    "prefetch_off": {"QWEN38_GDN_CORE_PREFETCH": "0"},
    "gated_direct_off": {"QWEN38_GDN_CORE_GATED_DIRECT": "0"},
    "row_sfpu_off": {"QWEN38_GDN_STEP_ROW_SFPU": "0"},
    # a device operation between the prefetching read and gdn_core: the sequence guard must reject the prefetch
    "prefetch_gap": {"QWEN38_GDN_CORE_PREFETCH": "1"},
    "prefetch_nodelay": {"QWEN38_GDN_CORE_PREFETCH_DELAY_US": "0"},
    **{
        f"pf_b{n}_d{d}_q{q}": {
            "QWEN38_GDN_CORE_PREFETCH": "1",
            "QWEN38_GDN_CORE_PREFETCH_BLOCKS": str(n),
            "QWEN38_GDN_CORE_PREFETCH_DELAY_US": str(d),
            "QWEN38_GDN_CORE_PREFETCH_DEPTH": str(q),
        }
        for n in (8, 10, 12, 14, 16)
        for d in (0, 3, 6, 10, 13, 16, 20)
        for q in (2, 4)
    },
    **{
        f"prefetch_b{n}": {"QWEN38_GDN_CORE_PREFETCH": "1", "QWEN38_GDN_CORE_PREFETCH_BLOCKS": str(n)}
        for n in (6, 8, 10, 12, 14)
    },
}
# the residual after the first (eager) pass of ITERATIONS halves, per form: every form must give the first form's bits
_FIRST_PASS: dict[str, torch.Tensor] = {}
_SELECTED = [f for f in os.environ.get("QWEN38_GDN_HALF_FORMS", ",".join(FORMS)).split(",") if f]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("form", _SELECTED)
def test_gdn_half_in_context(tp_harness, monkeypatch, form):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_core, gdn_in

    monkeypatch.setenv(gdn_in.STAMPS_ENV, "1")
    for name, value in FORMS[form].items():
        monkeypatch.setenv(name, value)
    gdn_core._RESOURCES.clear()
    harness = tp_harness
    _builder, layer = harness.build_layer(0)
    gdn = layer.attention
    state = layer.allocate_state()
    generator = torch.Generator().manual_seed(77)
    host = (torch.randn((1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
    residual_box = [harness.upload_sharded(host)]
    mesh = harness.mesh_device
    gap = None
    if form == "prefetch_gap":
        gap = ttnn.from_torch(
            torch.zeros((1, 1, 32, 32), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def half(residual):
        block, gr_state = layer.attention_gr.read(residual, prefetch=gdn.decode_prefetch())
        if gap is not None:
            ttnn.deallocate(ttnn.add(gap, gap, memory_config=ttnn.DRAM_MEMORY_CONFIG))
        result = gdn.forward_decode(block, state.attention)
        _free(block)
        residual = layer.attention_gr.write(result.hidden_sharded, gr_state)
        _free(result.hidden_sharded, gr_state.residual, gr_state.injection)
        mlp_block, mlp_state = layer.mlp_gr.read(residual)
        residual = layer.mlp_gr.write(mlp_block, mlp_state)  # stands in for the MoE: block in, block out
        _free(mlp_block, mlp_state.residual, mlp_state.injection)
        return residual

    def chained():
        residual = residual_box[0]
        for _ in range(ITERATIONS):
            residual = half(residual)
        residual_box[0] = residual

    chained()  # compile and warm caches
    ttnn.synchronize_device(mesh)
    first = harness.download_sharded(residual_box[0])
    if _FIRST_PASS:
        reference_form, reference = next(iter(_FIRST_PASS.items()))
        assert torch.equal(first, reference), f"form {form}: residual differs from form {reference_form}"
        print(
            f"RESULT gdn_half_context form={form}: residual after {ITERATIONS} halves bitwise equal to {reference_form}"
        )
    _FIRST_PASS.setdefault(form, first)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    chained()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    times = []
    for _ in range(REPLAYS):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times.append((time.perf_counter() - start) * 1e6)
    ttnn.release_trace(mesh, trace)
    per_half = statistics.median(times) / ITERATIONS
    spread = (max(times) - min(times)) / ITERATIONS
    knobs = " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("QWEN38_GDN"))
    print(
        f"RESULT gdn_half_context form={form} core={bool(gdn._gdn_core())} per_half_us={per_half:.2f} spread_us={spread:.2f} {knobs}"
    )
    if gdn._gdn_core():
        res = gdn_core.resources(mesh)
        if res.stamps_on:
            units = res.units[: gdn_core.UNITS]
            groups = {"xchg": [res.xchg], "rs": [res.rs], "out": [c for c, _, _ in res.out_workers], "units": units}
            for bank in sorted({b for _, b, _ in res.in_workers}):
                groups[f"in_b{bank}"] = [c for c, b, _ in res.in_workers if b == bank]
            for d, report in enumerate(res.stamps.read(groups)):
                print(
                    f"RESULT gdn_core stamps form={form} dev{d} "
                    + " | ".join(
                        f"{name} " + ",".join(f"{m[0]:.1f}/{m[1]:.1f}" for m in marks) for name, marks in report.items()
                    )
                )
            # per unit (dev 0): writer marks start, peers started, own q/k sent, q/k assembled, o ready, o partials in,
            # gated ready, gated written; reader marks start, inputs issued, projection ready, projection landed,
            # gates pushed (gdn_step kernels/unit_stamps.h), µs after the chip's earliest first mark
            rows = (
                ttnn.to_torch(ttnn.get_device_tensors(res.stamps.tensor)[0]).reshape(-1, 16).to(torch.int64)
            ) & 0xFFFFFFFF
            t0 = min(int(r[0]) for r in rows if int(r[15]) > 0)
            cells = []
            for c in units:
                r = rows[res.placement.page(c)]
                cells.append(f"{c[0]},{c[1]}:" + ",".join(f"{(int(r[i]) - t0) / 1350:.1f}" for i in range(int(r[15]))))
            print(f"RESULT gdn_core unit stamps form={form} dev0 " + " ".join(cells))
    out = harness.download_sharded(residual_box[0])
    assert torch.isfinite(out).all(), f"non-finite residual after {ITERATIONS} halves"
    _free(gap)
    layer.release_state(state)
