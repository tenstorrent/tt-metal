# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh: test_decfuse_round_ab.py (set it with DECFUSE_SETS, e.g. the Engram gate alone, and FD_LAYERS, e.g. 0,1) with the persistent
Engram gate outputs watched: every ``_out_buf`` call that creates or re-creates a buffer, and every ``ttnn.deallocate`` of a live gate output,
is logged (DECFUSE_EGBUF / DECFUSE_EGFREE, with whether a trace capture is open and the caller's stack)."""

import traceback

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_decfuse_round_ab as AB
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP
from models.demos.blackhole.deepseek_v41_flash.tt import fused_engram_gate as FEG


def _log(m):
    print(m, flush=True)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(5400)
@torch.no_grad()
def test_decfuse_eg_trace(mesh_device):
    cap, addrs = {"on": False}, set()
    ob, oe, od, obuf = ttnn.begin_trace_capture, ttnn.end_trace_capture, ttnn.deallocate, FEG._out_buf

    def begin(*a, **k):
        cap["on"] = True
        return ob(*a, **k)

    def end(*a, **k):
        r = oe(*a, **k)
        cap["on"] = False
        return r

    def out_buf(eng, T):
        t = eng.__dict__.get("_eg_out", {}).get(T)
        state = "new" if t is None else ("freed" if not t.is_allocated() else "kept")
        r = obuf(eng, T)
        addrs.add(r.buffer_address())
        if state != "kept":
            _log(f"DECFUSE_EGBUF eng {id(eng):x} T {T} {state} capturing={cap['on']} addr {r.buffer_address():#x}")
        return r

    def dealloc(t, *a, **k):
        try:
            hit = t.is_allocated() and t.buffer_address() in addrs
        except Exception:  # noqa: BLE001 (not a device tensor)
            hit = False
        if hit:
            _log(
                f"DECFUSE_EGFREE addr {t.buffer_address():#x} capturing={cap['on']}\n"
                + "".join(traceback.format_stack(limit=8))
            )
        return od(t, *a, **k)

    ttnn.begin_trace_capture, ttnn.end_trace_capture, ttnn.deallocate, FEG._out_buf = begin, end, dealloc, out_buf
    try:
        AB.test_decfuse_round_ab(mesh_device)
    finally:
        ttnn.begin_trace_capture, ttnn.end_trace_capture, ttnn.deallocate, FEG._out_buf = ob, oe, od, obuf
