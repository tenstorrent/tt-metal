# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_in_rows (the verify rows' gather, projection and qkv landing as one program) against the chain it replaces, on
checkpoint GDN layer 0: bitwise on the projection tile, the rows state's qkv tile and the whole forward_rows result
(output tile, prefix states), on the GR read's own output; the commit's pick with the FIR history advance
(QWEN38_GDN_PICK_HISTORY) against the pick + window select at every accept count; the out-projection inside the scan
program (QWEN38_GDN_SCAN_OUT) against the scan + DRAM-sharded linear; the row reduce-scatter (output_rows_only) on the
valid rows in both out-projection forms; then the traced costs.

Env: QWEN38_FUSED_DEVICE_TEST=1, QWEN38_CACHE_ROOT (as test_layer_tp); QWEN38_GIR_ROWS (default 2,3,4);
QWEN38_GIR_TIMING (default 1; 0 skips the traced timing, e.g. under the watcher).
"""

import os
import statistics
import time
import traceback

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_in, gdn_rows_scan, row_ccl

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ITERATIONS = 8
REPLAYS = 7
GDN_LAYER = 0
_PARAMS = {**DEVICE_PARAMS, "trace_region_size": 200_000_000, "worker_l1_size": 1_460_288 - 48 * 1024}
ROWS = [int(r) for r in os.environ.get("QWEN38_GIR_ROWS", "2,3,4").split(",") if r]
TIMING = os.environ.get("QWEN38_GIR_TIMING", "1") != "0"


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


def _host(tensor):
    return [ttnn.to_torch(shard).clone() for shard in ttnn.get_device_tensors(tensor)]


def _compare(label, got, expected):
    """Bitwise per device; prints the first differing device's max |diff| and differing element count."""

    equal = True
    for device, (a, b) in enumerate(zip(got, expected)):
        if a.shape != b.shape:
            print(f"RESULT gir {label} device {device} SHAPE {tuple(a.shape)} vs {tuple(b.shape)}")
            return False
        if not torch.equal(a, b):
            diff = (a.float() - b.float()).abs()
            finite = torch.isfinite(diff)
            print(
                f"RESULT gir {label} device {device} DIFF max={diff[finite].max().item() if finite.any() else 'nan'} "
                f"count={int((a != b).sum())} of {a.numel()}"
            )
            equal = False
    print(f"RESULT gir {label} bitwise={equal}")
    return equal


def _timed(mesh, label, step):
    """``step`` ITERATIONS times eagerly (compile, warm), then traced; prints and returns µs per call."""

    try:
        for _ in range(ITERATIONS):
            step()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(ITERATIONS):
            step()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(REPLAYS):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append((time.perf_counter() - start) * 1e6)
        ttnn.release_trace(mesh, trace)
    except Exception as error:
        print(f"RESULT gir {label} FAILED {type(error).__name__}: {str(error)[:300]}")
        traceback.print_exc()
        return None
    per_call = statistics.median(times) / ITERATIONS
    spread = (max(times) - min(times)) / ITERATIONS
    print(f"RESULT gir {label} us={per_call:.1f} spread={spread:.1f}")
    return per_call


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_gdn_in_rows_against_chain(tp_harness):
    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)  # the MTP session's GDN state form (no slice order)
    row_ccl.prepare(mesh)
    builder = harness.build_builder()
    layer = builder.build_backbone_layer(GDN_LAYER)
    gdn = layer.attention
    generic = layer.allocate_generic_state()
    state = generic.attention
    generator = torch.Generator().manual_seed(1103)
    failures = []

    def residual():
        host = (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
        return harness.upload_sharded(host)

    for rows in ROWS:
        constants = gdn.allocate_rows_constants(rows)
        rows_state = gdn.allocate_rows_state(constants)
        buffers = gdn_rows_scan.buffers_of(rows_state)
        source = residual()
        block, gr_state = layer.attention_gr.read_rows(source, flat_views=True, valid_rows=rows)
        admitted = gdn_in.admits_rows(gdn, block, rows_state)
        print(
            f"RESULT gir R={rows} block={tuple(block.shape)} sharded={block.is_sharded()} "
            f"buffer={block.memory_config().buffer_type} scan={buffers is not None} admitted={admitted}"
        )
        if not admitted or buffers is None:
            failures.append(f"R={rows} not admitted")
            continue

        # a non-zero committed state: one chain pass, every row committed
        gdn._rows_in_on = False
        seed = gdn.forward_rows(block, state, rows_state, full_tile=True)
        _free(seed.final_state, seed.hidden_rows)
        gdn_rows_scan.commit_all_rows(buffers, state)

        # the projection and the qkv tile: the chain on this block, then the program three times (both landing slots)
        other, other_state = layer.attention_gr.read_rows(residual(), flat_views=True, valid_rows=rows)
        projected, reference, release = gdn_in.gdn_in_rows_composed(gdn, block, rows_state)
        expected_projection, expected_qkv = _host(projected), _host(rows_state.qkv)
        _free(projected, reference if release else None)
        for attempt in range(3):
            # the qkv tile holds another block's rows before each attempt
            stale, stale_reference, stale_release = gdn_in.gdn_in_rows_composed(gdn, other, rows_state)
            _free(stale, stale_reference if stale_release else None)
            projected, _, _ = gdn_in.gdn_in_rows(gdn, block, rows_state)
            ok = _compare(f"R={rows} attempt {attempt} projection", _host(projected), expected_projection)
            ok &= _compare(f"R={rows} attempt {attempt} qkv", _host(rows_state.qkv), expected_qkv)
            _free(projected)
            if not ok:
                failures.append(f"R={rows} attempt {attempt} projection/qkv")

        # the whole rows body: output tile, prefix states and qkv, chain vs program
        # (gdn_in_rows, scan out-projection): the chain, gdn_in_rows alone, both
        arms = ((False, "0"), (True, "0"), (True, "1"))
        results = {}
        for arm in arms:
            gdn._rows_in_on, os.environ[gdn_rows_scan.OUT_ENV] = arm
            result = gdn.forward_rows(block, state, rows_state, full_tile=True)
            results[arm] = (_host(result.hidden_rows), _host(buffers.prefix), _host(rows_state.qkv))
            _free(result.final_state, result.hidden_rows)
        # the row reduce-scatter (the verify's output_rows_only): the valid rows only, both out-projection forms
        rows_state.output_rows_only = True
        for out in ("0", "1"):
            os.environ[gdn_rows_scan.OUT_ENV] = out
            result = gdn.forward_rows(block, state, rows_state, full_tile=True)
            got = [shard[..., :rows, :] for shard in _host(result.hidden_rows)]
            expected = [shard[..., :rows, :] for shard in results[arms[0]][0]]
            _free(result.final_state, result.hidden_rows)
            if not _compare(f"R={rows} forward_rows row RS out={out} rows", got, expected):
                failures.append(f"R={rows} forward_rows row RS out={out}")
        rows_state.output_rows_only = False
        os.environ[gdn_rows_scan.OUT_ENV] = "1"
        for arm in arms[1:]:
            for name, index in (("output tile", 0), ("prefix states", 1), ("qkv", 2)):
                if not _compare(f"R={rows} forward_rows {arm} {name}", results[arm][index], results[arms[0]][index]):
                    failures.append(f"R={rows} forward_rows {arm} {name}")

        # the scan program's partial against the DRAM-sharded linear on the same gated tile
        projected, _, _ = gdn_in.gdn_in_rows(gdn, block, rows_state)
        mesh_ = gdn.mesh_device
        gated = gdn_rows_scan.fp.allocate(
            (1, 1, 32, gdn_rows_scan.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_, ttnn.L1_MEMORY_CONFIG
        )
        partial = gdn_rows_scan.fp.allocate(
            (1, 1, 32, 2560), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_, ttnn.L1_MEMORY_CONFIG
        )
        scan_args = (projected, rows_state.history, gdn.weights.conv_taps, buffers.constants, gdn.weights.norm)
        gdn_rows_scan.run(
            *scan_args, state.recurrent, buffers.prefix, gated, out_weight=gdn.weights.out, partial=partial
        )
        gated_ws = ttnn.to_memory_config(gated, gdn.out_proj_act_memory_config)
        linear = ttnn.linear(
            gated_ws,
            gdn.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=gdn.out_proj_program_config,
            compute_kernel_config=gdn.projection_compute_config,
        )
        if not _compare(f"R={rows} scan out-projection partial", _host(partial), _host(linear)):
            failures.append(f"R={rows} scan out-projection partial")
        _free(projected, gated, gated_ws, partial, linear)
        _free(other, other_state.injection)

        # the commit at every accept count: pick + window select vs the pick with the history advance
        saved_state = ttnn.clone(state.recurrent)
        saved_history = ttnn.clone(rows_state.history)
        selectors_by_accept = []
        for accept in range(rows):
            scalar = mtp_v2._upload_replicated(
                mesh,
                gdn.mesh_contract,
                torch.full((1, 1, 1, 1), float(accept)),
                ttnn.float32,
                ttnn.TILE_LAYOUT,
                label="gir accept scalar",
            )
            selectors = gdn_module.build_rows_selectors(scalar, constants)
            selectors_by_accept.append(selectors)
            committed = {}
            for flag in ("0", "1"):
                os.environ["QWEN38_GDN_PICK_HISTORY"] = flag
                gdn_module._copy_inplace(saved_state, state.recurrent, label="gir state restore")
                gdn_module._copy_inplace(saved_history, rows_state.history, label="gir history restore")
                gdn.commit_rows(state, rows_state, selectors)
                committed[flag] = (_host(state.recurrent), _host(rows_state.history))
            for name, index in (("state", 0), ("history", 1)):
                if not _compare(f"R={rows} commit a={accept} {name}", committed["1"][index], committed["0"][index]):
                    failures.append(f"R={rows} commit a={accept} {name}")
        os.environ["QWEN38_GDN_PICK_HISTORY"] = "1"
        gdn_module._copy_inplace(saved_state, state.recurrent, label="gir state restore")
        gdn_module._copy_inplace(saved_history, rows_state.history, label="gir history restore")
        _free(saved_state, saved_history)

        if TIMING:
            box = [source]
            _free(block, gr_state.injection)

            def half(on, out="1", rows_only=False):
                def step():
                    gdn._rows_in_on = on
                    os.environ[gdn_rows_scan.OUT_ENV] = out
                    rows_state.output_rows_only = rows_only
                    tile, grs = layer.attention_gr.read_rows(box[0], flat_views=True, valid_rows=rows)
                    result = gdn.forward_rows(tile, state, rows_state, full_tile=True)
                    _free(result.final_state, tile)
                    written = layer.attention_gr.write_rows(result.hidden_rows, grs, valid_rows=rows)
                    _free(result.hidden_rows, box[0], grs.injection)
                    box[0] = written

                return step

            def front(on):
                def step():
                    tile, grs = layer.attention_gr.read_rows(box[0], flat_views=True, valid_rows=rows)
                    if on:
                        projected, _, _ = gdn_in.gdn_in_rows(gdn, tile, rows_state)
                        _free(projected)
                    else:
                        projected, reference, _ = gdn_in.gdn_in_rows_composed(gdn, tile, rows_state)
                        _free(projected, reference)
                    _free(tile, grs.injection)

                return step

            def gr_only():
                tile, grs = layer.attention_gr.read_rows(box[0], flat_views=True, valid_rows=rows)
                _free(tile, grs.injection)

            _timed(mesh, f"R={rows} gr_read only", gr_only)
            _timed(mesh, f"R={rows} gr_read + chain front", front(False))
            _timed(mesh, f"R={rows} gr_read + gdn_in_rows", front(True))
            _timed(mesh, f"R={rows} gdn_half chain", half(False, "0"))
            _timed(mesh, f"R={rows} gdn_half gdn_in_rows", half(True, "0"))
            _timed(mesh, f"R={rows} gdn_half gdn_in_rows + scan out", half(True, "1"))
            _timed(mesh, f"R={rows} gdn_half scan out only", half(False, "1"))
            _timed(mesh, f"R={rows} gdn_half gdn_in_rows + scan out + row RS", half(True, "1", True))
            _timed(mesh, f"R={rows} gdn_half chain + row RS", half(False, "0", True))
            rows_state.output_rows_only = False
            os.environ[gdn_rows_scan.OUT_ENV] = "1"

            def commit(flag):
                def step():
                    os.environ["QWEN38_GDN_PICK_HISTORY"] = flag
                    gdn.commit_rows(state, rows_state, selectors_by_accept[-1])

                return step

            _timed(mesh, f"R={rows} commit pick + select", commit("0"))
            _timed(mesh, f"R={rows} commit pick_history", commit("1"))
            os.environ["QWEN38_GDN_PICK_HISTORY"] = "1"
            _free(box[0])
        else:
            _free(block, gr_state.injection, source)
        rows_state.deallocate()

    print(f"RESULT gir failures={failures}")
    assert not failures, failures
