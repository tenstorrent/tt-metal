# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_in_rows on the strips QWEN38_GDN_IN_ROWS_STRIPS names (core: gdn_core's in-proj strips, the default; wide:
strips of its own; ring: the nearest-bank workers) with and without its in-proj prefetched by the GR read in front
(QWEN38_GDN_IN_ROWS_PREFETCH=1, set per arm here), on checkpoint GDN layer 0: bitwise against the chain on the
projection tile, the rows state's qkv tile and the whole forward_rows result (output tile, prefix states), eagerly and
in a trace replay, with the prefetch taken (the consumer's sequence is non-zero); then the traced costs of the GR read
alone, the GR read + gdn_in_rows front and the served verify half (GR read -> forward_rows -> GR write). On the ring
the prefetch arms are skipped.

Env: QWEN38_FUSED_DEVICE_TEST=1; QWEN38_GIP_ROWS (default 4,2); QWEN38_GIP_TIMING (default 1; 0 skips the traced
timing, e.g. under the watcher); QWEN38_GDN_IN_STAMPS=1 adds one eager stamps pass per arm (per-core stage times).
"""

import os
import statistics
import time
import traceback

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE, RESIDUAL_BRANCHES
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS, _compare, _free, _host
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
ROWS = [int(r) for r in os.environ.get("QWEN38_GIP_ROWS", "4,2").split(",") if r]
TIMING = os.environ.get("QWEN38_GIP_TIMING", "1") != "0"
# the workers' marks (mm_writer.cpp, then the reader's three merged); the exchange core's print by index
STAMP_LABELS = {"workers": ("start", "row", "in0", "end", "w_start", "w_first", "w_last")}


def _captured(mesh, step):
    """``step`` once in a trace capture, replayed once; the capture is ended before the trace is released on failure."""

    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    captured = False
    try:
        out = step()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        captured = True
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        return trace, out
    except Exception:
        if not captured:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.release_trace(mesh, trace)
        raise


def _timed(mesh, label, step):
    """``step`` ITERATIONS times eagerly (compile, warm), then traced; prints and returns µs per call."""

    trace, captured = None, False
    try:
        for _ in range(ITERATIONS):
            step()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(ITERATIONS):
            step()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        captured = True
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(REPLAYS):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append((time.perf_counter() - start) * 1e6)
    except Exception as error:
        print(f"RESULT gip {label} FAILED {type(error).__name__}: {str(error)[:300]}")
        traceback.print_exc()
        if trace is not None and not captured:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        return None
    finally:
        if trace is not None:
            ttnn.release_trace(mesh, trace)
    per_call = statistics.median(times) / ITERATIONS
    spread = (max(times) - min(times)) / ITERATIONS
    print(f"RESULT gip {label} us={per_call:.1f} spread={spread:.1f}")
    return per_call


def _prefetch(gdn, rows_state, on):
    """The GR read's in-proj prefetch for this arm (QWEN38_GDN_IN_ROWS_PREFETCH set to match), or None."""

    os.environ[gdn_in.ROWS_PREFETCH_ENV] = "1" if on else ""
    return gdn.verify_prefetch(rows_state)


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_gdn_in_rows_prefetch(tp_harness):
    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)  # the MTP session's GDN state form (no slice order)
    row_ccl.prepare(mesh)
    layer = harness.build_builder().build_backbone_layer(GDN_LAYER)
    gdn = layer.attention
    state = layer.allocate_generic_state().attention
    generator = torch.Generator().manual_seed(1116)
    mode = os.environ.get(gdn_in.ROWS_STRIPS_ENV, "") or gdn_in.ROWS_STRIPS
    knob = mode in ("core", "wide")
    failures = []

    def residual():
        host = (torch.randn((1, RESIDUAL_BRANCHES, 32, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
        return harness.upload_sharded(host)

    for rows in ROWS:
        constants = gdn.allocate_rows_constants(rows)
        rows_state = gdn.allocate_rows_state(constants)
        buffers = gdn_rows_scan.buffers_of(rows_state)
        res = gdn_in._RESOURCES.get((id(mesh), rows))
        on_strips = res is not None and res.core is not None
        print(
            f"RESULT gip R={rows} knob={mode or 0} resources={res is not None} on_strips={on_strips} "
            f"workers={len(res.placement.workers) if res else 0} w_pages={res.w_pages if res else 0} "
            f"read_depth={res.read_depth if res else 0} scan={buffers is not None}"
        )
        if knob and not on_strips:
            failures.append(f"R={rows} the knob is on but gdn_in_rows is not on the prefetch strips")
            continue
        source = residual()

        # a non-zero committed state: one chain pass, every row committed
        block, gr_state = layer.attention_gr.read_rows(source, flat_views=True, valid_rows=rows)
        gdn._rows_in_on = False
        seed = gdn.forward_rows(block, state, rows_state, full_tile=True)
        _free(seed.final_state, seed.hidden_rows)
        gdn_rows_scan.commit_all_rows(buffers, state)
        expected_block = _host(block)

        # the chain: projection, qkv and the whole rows body on this block
        projected, reference, release = gdn_in.gdn_in_rows_composed(gdn, block, rows_state)
        expected_projection, expected_qkv = _host(projected), _host(rows_state.qkv)
        _free(projected, reference if release else None)
        chain = gdn.forward_rows(block, state, rows_state, full_tile=True)
        expected_rows = (_host(chain.hidden_rows), _host(buffers.prefix), _host(rows_state.qkv))
        _free(chain.final_state, chain.hidden_rows, block, gr_state.injection)
        gdn._rows_in_on = True

        def read(prefetch_on):
            prefetch = _prefetch(gdn, rows_state, prefetch_on)
            if knob and prefetch_on and prefetch is None:
                raise RuntimeError("verify_prefetch returned None with the knob on")
            return layer.attention_gr.read_rows(source, flat_views=True, valid_rows=rows, prefetch=prefetch)

        # eager: the GR read carrying the prefetch, then gdn_in_rows (three times, the qkv tile stale before each)
        other, other_state = layer.attention_gr.read_rows(residual(), flat_views=True, valid_rows=rows)
        for attempt in range(3):
            stale, stale_reference, stale_release = gdn_in.gdn_in_rows_composed(gdn, other, rows_state)
            _free(stale, stale_reference if stale_release else None)
            block, gr_state = read(knob)
            projected, _, _ = gdn_in.gdn_in_rows(gdn, block, rows_state)
            taken = res.last_sequence != 0
            print(f"RESULT gip R={rows} attempt {attempt} prefetch sequence taken={taken}")
            if knob and not taken:
                failures.append(f"R={rows} attempt {attempt} prefetch not taken")
            ok = _compare(f"R={rows} attempt {attempt} GR block", _host(block), expected_block)
            ok &= _compare(f"R={rows} attempt {attempt} projection", _host(projected), expected_projection)
            ok &= _compare(f"R={rows} attempt {attempt} qkv", _host(rows_state.qkv), expected_qkv)
            _free(projected, block, gr_state.injection)
            if not ok:
                failures.append(f"R={rows} attempt {attempt} block/projection/qkv")
        _free(other, other_state.injection)

        # eager and traced: the GR read carrying the prefetch, then the whole rows body
        def body():
            block, gr_state = read(knob)
            result = gdn.forward_rows(block, state, rows_state, full_tile=True)
            _free(result.final_state, block, gr_state.injection)
            return result.hidden_rows

        hidden = body()
        got = (_host(hidden), _host(buffers.prefix), _host(rows_state.qkv))
        _free(hidden)
        for name, index in (("output tile", 0), ("prefix states", 1), ("qkv", 2)):
            if not _compare(f"R={rows} eager forward_rows {name}", got[index], expected_rows[index]):
                failures.append(f"R={rows} eager forward_rows {name}")
        ttnn.synchronize_device(mesh)
        try:
            trace, hidden = _captured(mesh, body)
        except Exception as error:
            print(f"RESULT gip R={rows} traced FAILED {type(error).__name__}: {str(error)[:300]}")
            traceback.print_exc()
            failures.append(f"R={rows} traced capture")
        else:
            try:
                taken = res.last_sequence != 0
                print(f"RESULT gip R={rows} traced prefetch sequence taken={taken}")
                if knob and not taken:
                    failures.append(f"R={rows} traced prefetch not taken")
                for replay in range(2):
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    got = (_host(hidden), _host(buffers.prefix), _host(rows_state.qkv))
                    for name, index in (("output tile", 0), ("prefix states", 1), ("qkv", 2)):
                        if not _compare(f"R={rows} replay {replay} {name}", got[index], expected_rows[index]):
                            failures.append(f"R={rows} replay {replay} forward_rows {name}")
            finally:
                _free(hidden)
                ttnn.release_trace(mesh, trace)

        if res.stamps_on:
            # one eager GR read + gdn_in_rows per arm: µs from the chip's first mark, median / max over the cores
            for prefetch_on in (False, True) if knob else (False,):
                for _ in range(3):
                    block, gr_state = read(prefetch_on)
                    projected, _, _ = gdn_in.gdn_in_rows(gdn, block, rows_state)
                    _free(projected, block, gr_state.injection)
                ttnn.synchronize_device(mesh)
                for name, marks in res.read_stamps()[0].items():
                    labels = STAMP_LABELS.get(name, ())
                    text = " ".join(
                        f"{labels[i] if i < len(labels) else i}={median:.1f}/{peak:.1f}"
                        for i, (median, peak) in enumerate(marks)
                    )
                    print(f"RESULT gip R={rows} stamps prefetch={int(prefetch_on)} {name} {text}")

        if TIMING:
            rows_state.output_rows_only = (
                mtp_v2.verify_gr_rows()
                and mtp_v2.verify_row_ccl()
                and rows <= row_ccl.ROWS_MAX
                and row_ccl.resolve("row_reduce_scatter", mesh) is not None
            )
            box = [residual()]

            def read_box(prefetch_on):
                prefetch = _prefetch(gdn, rows_state, prefetch_on)
                return layer.attention_gr.read_rows(box[0], flat_views=True, valid_rows=rows, prefetch=prefetch)

            def gr_only(prefetch_on):
                def step():
                    block, grs = read_box(prefetch_on)
                    out = layer.attention_gr.write_rows(block, grs, valid_rows=rows)
                    _free(block, box[0], grs.injection)
                    box[0] = out

                return step

            def front(prefetch_on):
                def step():
                    block, grs = read_box(prefetch_on)
                    projected, _, _ = gdn_in.gdn_in_rows(gdn, block, rows_state)
                    _free(projected, block, grs.injection)

                return step

            def half(prefetch_on):
                def step():
                    block, grs = read_box(prefetch_on)
                    result = gdn.forward_rows(block, state, rows_state, full_tile=True)
                    _free(result.final_state, block)
                    out = layer.attention_gr.write_rows(result.hidden_rows, grs, valid_rows=rows)
                    _free(result.hidden_rows, box[0], grs.injection)
                    box[0] = out

                return step

            layout = {"core": "core_strips", "wide": "wide"}.get(mode, "ring") if on_strips else "ring"
            arms = (False, True) if knob else (False,)
            for prefetch_on in arms:
                tag = f"R={rows} {layout} prefetch={int(prefetch_on)}"
                _timed(mesh, f"{tag} gr_only", gr_only(prefetch_on))
                _timed(mesh, f"{tag} front", front(prefetch_on))
                _timed(mesh, f"{tag} half", half(prefetch_on))
            _free(box[0])
            rows_state.output_rows_only = False
        _free(source)
        rows_state.deallocate()
    print(f"RESULT gip failures={failures}")
    assert not failures, failures
