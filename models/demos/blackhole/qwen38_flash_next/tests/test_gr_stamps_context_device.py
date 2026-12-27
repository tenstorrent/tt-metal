# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Where the GR's time goes, in context: the GDN layer half of test_gdn_half_in_context (attention GR read -> GDN
decode -> attention GR write -> MLP GR read and write) traced with layer 0's weights, with and without the GR stage
stamps (ttnn/fused/gr_stamps.py), for each GR knob form. For the last instance of each GR program it prints, per
device (all devices for the base form, device 0 for the others), role and RISC, the median / max µs of every mark after
the device's earliest mark, and checks row 0 of the final residual of every form bit for bit against the base form.

Env:  QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT (as test_layer_tp).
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
_PARAMS = {**DEVICE_PARAMS, "trace_region_size": 64_000_000}


# GR knob sets compared in one run (QWEN38_GR_STAMP_FORMS: comma-separated names; default all); "off" runs without stamps
FORMS = {
    "off": {"QWEN38_GR_READ_BATCH": "0", "QWEN38_GR_ROW0": "0", "QWEN38_GR_SPLIT": "0"},
    "base": {"QWEN38_GR_READ_BATCH": "0", "QWEN38_GR_ROW0": "0", "QWEN38_GR_SPLIT": "0"},
    "w80": {"QWEN38_GR_READ_BATCH": "0", "QWEN38_GR_ROW0": "0", "QWEN38_GR_SPLIT": "0", "QWEN38_GR_W_BATCH": "80"},
    "row0": {"QWEN38_GR_READ_BATCH": "0", "QWEN38_GR_ROW0": "1", "QWEN38_GR_ROW0_FRONT": "1", "QWEN38_GR_SPLIT": "0"},
    "row0_w80": {
        "QWEN38_GR_READ_BATCH": "0",
        "QWEN38_GR_ROW0": "1",
        "QWEN38_GR_ROW0_FRONT": "1",
        "QWEN38_GR_SPLIT": "0",
        "QWEN38_GR_W_BATCH": "80",
    },
    "row0_upieces": {
        "QWEN38_GR_READ_BATCH": "0",
        "QWEN38_GR_ROW0": "1",
        "QWEN38_GR_ROW0_FRONT": "1",
        "QWEN38_GR_SPLIT": "0",
        "QWEN38_GR_U_ROW0": "1",
    },
    "split": {"QWEN38_GR_READ_BATCH": "0", "QWEN38_GR_ROW0": "0", "QWEN38_GR_SPLIT": "1"},
    "split_row0": {
        "QWEN38_GR_READ_BATCH": "0",
        "QWEN38_GR_SPLIT": "1",
        "QWEN38_GR_ROW0": "1",
        "QWEN38_GR_ROW0_FRONT": "1",
    },
    "row0_back": {
        "QWEN38_GR_READ_BATCH": "0",
        "QWEN38_GR_ROW0": "1",
        "QWEN38_GR_ROW0_FRONT": "0",
        "QWEN38_GR_SPLIT": "0",
    },
    "default": {},
    "default2": {},  # A/A control for the interleaved bench
    "default_nobatch": {"QWEN38_GR_READ_BATCH": "0"},
    "norms_east": {"QWEN38_GR_NORMS": "east"},
    "norms_south": {"QWEN38_GR_NORMS": "south"},
    "pack_off": {"QWEN38_GR_PACK_PARTIALS": "0"},
    "u_half": {"QWEN38_GR_U_HALF": "1"},
    "recip_rows4": {"QWEN38_GR_RECIP_ROWS": "4"},
    "u_half_off": {"QWEN38_GR_U_HALF": "0"},
    "recip_off": {"QWEN38_GR_RECIP_ROWS": "32"},
    "up_batch_off": {"QWEN38_GR_UP_BATCH": "0"},
    "merge": {"QWEN38_GR_MERGE_AB": "1"},
    "merge_off": {"QWEN38_GR_MERGE_AB": "0"},
    "unicast_off": {"QWEN38_GR_HANDOFF_UNICAST": "0"},
    "stats_unicast": {"QWEN38_GR_STATS_UNICAST": "1"},
    "l1_partials": {"QWEN38_GR_L1_PARTIALS": "1"},
    "l1_stats_unicast": {"QWEN38_GR_L1_PARTIALS": "1", "QWEN38_GR_STATS_UNICAST": "1"},
    "prefetch": {"QWEN38_GDN_CORE_PREFETCH": "1"},
    "prefetch2": {"QWEN38_GDN_CORE_PREFETCH": "1"},
    "prefetch_ct": {"QWEN38_GDN_CORE_PREFETCH": "1", "QWEN38_GDN_CORE_IN_CT": "1"},
    "in_ct": {"QWEN38_GDN_CORE_IN_CT": "1"},
    "prefetch_trust": {"QWEN38_GDN_CORE_PREFETCH": "1", "QWEN38_GDN_CORE_PREFETCH_TRUST": "1"},
    "avoid_gr": {"QWEN38_GDN_CORE_AVOID_GR": "1", "QWEN38_GDN_CORE_PREFETCH": "0"},
    "prefetch_off": {"QWEN38_GDN_CORE_PREFETCH": "0"},
    "inject_face01": {"QWEN38_GR_WRITE_INJECT_FACE0": "0"},
    "prefetch_gap": {"QWEN38_GDN_CORE_PREFETCH": "1", "QWEN38_GR_BENCH_GAP": "1"},
    "prefetch_off_gap": {"QWEN38_GDN_CORE_PREFETCH": "0", "QWEN38_GR_BENCH_GAP": "1"},
    "prefetch_nodelay": {"QWEN38_GDN_CORE_PREFETCH_DELAY_US": "0"},
    "prefetch_full": {"QWEN38_GDN_CORE_PREFETCH": "1", "QWEN38_GDN_CORE_PREFETCH_BLOCKS": "20"},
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
        for n in (4, 6, 8, 10, 12, 14)
    },
    "merge_unicast_off": {"QWEN38_GR_MERGE_AB": "0", "QWEN38_GR_HANDOFF_UNICAST": "0"},
    "i3b_off": {"QWEN38_GR_U_HALF": "0", "QWEN38_GR_RECIP_ROWS": "32", "QWEN38_GR_UP_BATCH": "0"},
    "u_half_recip4": {"QWEN38_GR_U_HALF": "1", "QWEN38_GR_RECIP_ROWS": "4"},
    "sfpu_off": {"QWEN38_GR_SFPU_ROWS": "16"},
    "i3_off": {
        "QWEN38_GR_NORMS": "south",
        "QWEN38_GR_PACK_PARTIALS": "0",
        "QWEN38_GR_SFPU_ROWS": "16",
        "QWEN38_GR_U_HALF": "0",
        "QWEN38_GR_RECIP_ROWS": "32",
        "QWEN38_GR_UP_BATCH": "0",
        "QWEN38_GR_MERGE_AB": "0",
        "QWEN38_GR_HANDOFF_UNICAST": "0",
    },
    "row0_upack": {
        "QWEN38_GR_READ_BATCH": "0",
        "QWEN38_GR_ROW0": "1",
        "QWEN38_GR_ROW0_FRONT": "1",
        "QWEN38_GR_SPLIT": "0",
        "QWEN38_GR_U_ROW0": "1",
    },
    "split_row0_upack": {
        "QWEN38_GR_READ_BATCH": "0",
        "QWEN38_GR_ROW0": "1",
        "QWEN38_GR_ROW0_FRONT": "1",
        "QWEN38_GR_SPLIT": "1",
        "QWEN38_GR_U_ROW0": "1",
    },
}
_SELECTED = [f for f in os.environ.get("QWEN38_GR_STAMP_FORMS", ",".join(FORMS)).split(",") if f]
_ROW0: dict[str, torch.Tensor] = {}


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


def _role(program: str, x: int, y: int) -> str:
    if program == "read_a" and os.environ.get("QWEN38_GR_SPLIT") == "1":
        if x < 6:
            return f"branch{y // 2}" if y < 8 else "combine"
        return f"norm{y - 1}" if x == 6 and y > 0 else f"xport{x}"
    if program == "read_a" and os.environ.get("QWEN38_GR_MERGE_AB", "1") == "1" and 2 <= y <= 6 and x < 5:
        return "gate" if y < 6 else f"lowrank{x}"
    if program == "read_a" and os.environ.get("QWEN38_GR_NORMS", "east") == "east":
        if x < 6 and y < 2:
            return "down"
        return f"norm{x - 6}" if y == 1 else f"xport{x}"
    if program == "read_a":
        if x < 6 and y < 2:
            return "down"
        if y == 2 and x < 4:
            return f"norm{x}"
        return f"xport{x}"
    if program == "read_b":
        if x < 5 and y < 4:
            return "gate"
        return f"lowrank{x}"
    return "write"


def _report(device: int, key, cores: dict) -> list[str]:
    groups: dict[tuple[str, int], list[list[float]]] = {}
    for (x, y, risc), marks in cores.items():
        groups.setdefault((_role(key[1], x, y), risc), []).append(marks)
    first = min(m[0] for m in cores.values())
    last = max(m[-1] for m in cores.values())
    lines = [f"RESULT gr_stamps dev{device} {key[0]}.{key[1]} window {first:.1f}-{last:.1f} span {last - first:.1f}"]
    for (role, risc), rows in sorted(groups.items()):
        count = min(len(r) for r in rows)
        marks = ",".join(
            f"{statistics.median(r[i] for r in rows):.1f}/{max(r[i] for r in rows):.1f}" for i in range(count)
        )
        lines.append(
            f"RESULT gr_stamps dev{device} {key[0]}.{key[1]} {role}.{'br' if risc else 'nc'} n{len(rows)} {marks}"
        )
    return lines


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("form", _SELECTED)
def test_gr_stamps_in_context(tp_harness, monkeypatch, form):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_stamps

    stamps = "off" if form == "off" else "on"
    monkeypatch.setenv(gr_stamps.ENV, "1" if stamps == "on" else "0")
    for name, value in FORMS[form].items():
        monkeypatch.setenv(name, value)
    harness = tp_harness
    _builder, layer = harness.build_layer(0)
    gdn = layer.attention
    state = layer.allocate_state()
    generator = torch.Generator().manual_seed(77)
    host = (torch.randn((1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
    residual_box = [harness.upload_sharded(host)]

    def half(residual):
        block, gr_state = layer.attention_gr.read(residual)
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

    mesh = harness.mesh_device
    chained()  # compile and warm caches
    ttnn.synchronize_device(mesh)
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
    print(f"RESULT gr_stamps_context form={form} per_half_us={per_half:.2f} spread_us={spread:.2f}")
    if stamps == "on":
        for d, report in enumerate(gr_stamps.read(mesh)):
            if d > 0 and form != "base" and os.environ.get("QWEN38_GR_STAMP_DEVICES") != "all":
                break
            for key in sorted(report):
                for line in _report(d, key, report[key]):
                    print(line.replace("RESULT gr_stamps ", f"RESULT gr_stamps {form} "))
    out = harness.download_sharded(residual_box[0])
    assert torch.isfinite(out).all(), f"non-finite residual after {ITERATIONS} halves"
    row0 = out.clone()  # the logical [1, 4, 1, 2560] residual: row 0 of every tile
    _ROW0[form] = row0
    reference = _ROW0.get("off", _ROW0.get("base"))
    if reference is not None and reference is not row0:
        same = torch.equal(row0, reference)
        diff = (row0 - reference).abs().max().item()
        print(f"RESULT gr_stamps_bitwise form={form} row0_equal={same} max_abs_diff={diff:.3e}")
        assert same, f"form {form}: row 0 of the residual differs from the reference form (max |diff| {diff})"
    layer.release_state(state)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 2, 5])
def test_gr_row0_knob_rows_bitwise(tp_harness, monkeypatch, rows):
    """QWEN38_GR_ROW0 + QWEN38_GR_SPLIT on vs off for one GR read_rows + write_rows of `rows` rows (1 = decode, 2..5 = MTP verify): the
    block, injection and new residual agree bit for bit."""

    harness = tp_harness
    _builder, layer = harness.build_layer(0)
    gr = layer.mlp_gr
    generator = torch.Generator().manual_seed(5 + rows)
    host = (torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator) * 0.02).to(torch.bfloat16)
    outputs = {}
    for knob in ("0", "1"):
        monkeypatch.setenv("QWEN38_GR_ROW0", knob)
        monkeypatch.setenv("QWEN38_GR_SPLIT", knob)
        monkeypatch.setenv("QWEN38_GR_U_ROW0", knob)
        monkeypatch.setenv("QWEN38_GR_ROW0_FRONT", knob)
        monkeypatch.setenv("QWEN38_GR_READ_BATCH", knob)
        residual = harness.upload_sharded(host)
        block, state = gr.read_rows(residual, flat_views=True)
        new_residual = gr.write_rows(block, state)
        outputs[knob] = (
            harness.download_sharded(block),
            torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(state.injection)], dim=0),
            harness.download_sharded(new_residual),
        )
        _free(block, state.injection, new_residual, residual)
    for name, off, on in zip(("block", "injection", "residual"), outputs["0"], outputs["1"]):
        same = torch.equal(off, on)
        print(f"RESULT gr_row0_rows rows={rows} {name} shape={tuple(on.shape)} equal={same}")
        assert same, f"rows={rows}: {name} differs with QWEN38_GR_ROW0=1 QWEN38_GR_SPLIT=1"
