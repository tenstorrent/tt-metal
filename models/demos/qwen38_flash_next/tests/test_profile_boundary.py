# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device profile of one decode block boundary (Task 113, tt/fused/boundary.py) on Galaxy (8, 4), decode shapes (one
user per chip, 4 per mesh row, real Flash-Next dims, random weights): how its time splits between the TP reduce, the
GDN typecast, the hyper-connection write and the read's programs A and B (perf/analyze_profile_boundary.py). It is the
measurement behind the replicated vs fractured residual decision (phase84 README, open question 1).

Case ids (one word each part, joined by '-'): moe / gdn / attn (the partial: bf16 MoE reduce, fp32 GDN reduce,
attention gather), staged / fusedwrite (DecodeBoundary mode), eager / traced (the profiled calls run eagerly, or as
replays of one captured trace: the serving decode's form), partial / reduced (the boundary takes this chip's partial and
runs the TP reduce itself, or takes y reduced once before the profiled calls, as the decoder layer passes it today: the
write and the read alone, so staged vs fusedwrite on the same y is the benefit of fusing them, apart from the TP
reduce), two / v2 (the read hyper-connection's read as programs A and B, or as the merged read: HyperConnection.read_v2,
QWEN38_HC_READ_V2, Task 137). 2 warm-up calls, then PROFILED_CALLS calls between the PROFILE_START / PROFILE_END
signposts. One case per process (Tracy post-processing fails on mixed runs):

    python -m tracy -r -p --no-op-info-cache -m pytest \\
        models/demos/qwen38_flash_next/tests/test_profile_boundary.py -k moe-staged-traced-reduced-two
    python models/demos/qwen38_flash_next/perf/analyze_profile_boundary.py --calls 3 --mode staged \\
        generated/profiler/reports/<run>
"""

import pytest
import torch
from tracy import signpost

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tests.test_galaxy_boundary import KINDS, _hc, _host_inputs, _per_chip
from models.demos.qwen38_flash_next.tt.fused import boundary as bd

TP_AXIS = 1
WARMUP_CALLS = 2
PROFILED_CALLS = 3  # analyze_profile_boundary.py --calls
TRACE_REGION_BYTES = 32 << 20
CASE_KINDS = dict(zip(("moe", "gdn", "attn"), KINDS))  # test_galaxy_boundary's kinds, in its order


def _release(outputs):
    for t in outputs:
        if t is not None:
            ttnn.deallocate(t)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_BYTES)
@pytest.mark.parametrize("read", ["two", "v2"])
@pytest.mark.parametrize("block_output", ["partial", "reduced"])
@pytest.mark.parametrize("traced", [False, True], ids=["eager", "traced"])
@pytest.mark.parametrize("mode", [bd.STAGED, bd.FUSED_WRITE], ids=["staged", "fusedwrite"])
@pytest.mark.parametrize("case", list(CASE_KINDS))
def test_profile_boundary(mesh_device, case, mode, traced, block_output, read):
    kind, partial_dtype = CASE_KINDS[case]
    cfg = ref.text_config()
    write_hc, _ = _hc(mesh_device, cfg, seed=1)
    read_hc, _ = _hc(mesh_device, cfg, seed=2)
    read_hc.read_v2 = read == "v2"
    h, partials = _host_inputs(mesh_device, cfg, kind, seed=3)
    h_tt = to_rows(mesh_device, h[:, None])
    assert read_hc.runs_read_v2(h_tt) == read_hc.read_v2, "the merged read does not take the decode operands"
    partial_tt = _per_chip(mesh_device, partials, partial_dtype)
    _, gains_tt = write_hc.forward_pre(h_tt)
    boundary = bd.DecodeBoundary(mesh_device, kind, tp_axis=TP_AXIS, mode=mode)
    # reduced: the same y for every call and both modes, outside the profiled window (the decoder layer's form).
    block = {"partial": partial_tt} if block_output == "partial" else {"y": boundary.block_output(partial_tt)}

    def call():
        return boundary(h_tt, gains_tt, write_hc, read_hc, **block)

    for _ in range(WARMUP_CALLS):
        _release(call())
    ttnn.synchronize_device(mesh_device)
    if not traced:
        signpost("PROFILE_START")
        for _ in range(PROFILED_CALLS):
            _release(call())
        ttnn.synchronize_device(mesh_device)
        signpost("PROFILE_END")
        return
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outputs = call()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)  # one replay outside the profiled window
        signpost("PROFILE_START")
        for _ in range(PROFILED_CALLS):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        signpost("PROFILE_END")
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        _release(outputs)
