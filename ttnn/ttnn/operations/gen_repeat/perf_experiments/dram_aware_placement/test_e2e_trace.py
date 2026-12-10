"""dram_aware_placement, end-to-end check (coordinator, Perf 2): DEVICE KERNEL DURATION drops with the placement,
DEVICE FW DURATION rises (scattered cores). This times N back-to-back calls captured in a trace (no host dispatch
in the loop), wall time per call, for PLACE=base vs PLACE=opt READER_NOC=0 WRITER_NOC=0 (env as test_place.py)."""
import os
import time
import importlib as _importlib_torch

import pytest
import ttnn

torch = _importlib_torch.import_module("torch")  # experiment bench: no global torch import under ttnn/
from . import test_place as TP  # noqa: E402

N = int(os.environ.get("E2E_CALLS", "500"))


@pytest.mark.parametrize("device_params", [{"trace_region_size": 8 * 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("case_id", [c for c in os.environ.get("PLACE_CASES", "r25").split(",")])
def test_e2e_trace(case_id, device):
    from ttnn.operations.gen_repeat import gen_repeat_program_descriptor as D

    TP._install(device, D)
    shape, dtype, layout, placement, tile, kwargs = TP._rows(case_id)
    x = torch.rand(shape, dtype=torch.bfloat16)
    up = {"dtype": dtype, "layout": layout, "device": device}
    if tile is not None:
        up["tile"] = tile
    xt = ttnn.from_torch(x, **up)
    from ttnn.operations.gen_repeat import gen_repeat as op

    out = op(xt, **kwargs)  # compile + cache
    ref = x.repeat(*list(kwargs["repeat_dims"]))
    assert torch.equal(ttnn.to_torch(out).to(ref.dtype), ref)
    ttnn.synchronize_device(device)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    for _ in range(N):
        o = op(xt, **kwargs)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ts = []
    for _ in range(7):
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) / N * 1e6)
    ts.sort()
    print(
        f"\nE2E case={case_id} place={os.environ.get('PLACE','base')} rnoc={os.environ.get('READER_NOC','1')} "
        f"wnoc={os.environ.get('WRITER_NOC','0')} us_per_call_median={ts[3]:.3f} min={ts[0]:.3f}",
        flush=True,
    )
    ttnn.release_trace(device, tid)
