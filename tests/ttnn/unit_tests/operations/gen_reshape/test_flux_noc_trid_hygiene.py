"""Refinement 4 (FLUX.2-dev hang on the 2x2 mesh): every g6 call form FLUX.2-dev dispatches, replayed on one chip,
must leave the NoC per-transaction-id counters of every core at 0.

Those NIU counters (NIU_MST_REQS_OUTSTANDING_ID(trid)) are shared by reads and non-posted writes and persist across
programs. The native RingJointSDPA writer waits on trids 1..3 with noc_async_write_barrier_with_trid, i.e. for the
counter to read 0; a counter some earlier kernel left non-zero hangs it forever. See
ttnn/ttnn/operations/gen_reshape/flux_hang_findings.md.

flux_gen_call_forms.json: the distinct g6 call forms (per-device shapes) of the FLUX.2-dev run flux_hang2
(results/flux_hang2_trace.log), refused calls dropped."""
import importlib
import json
from pathlib import Path

import pytest
import torch
import ttnn

from .noc_trid_probe import dirty_trid_counters


def gen_available(op):
    """True iff ttnn.operations.gen_<op> exists in this tree and exports gen_<op>. The FLUX form list spans every g6 op
    of the model; this tree carries only some of them (a sibling op's directory may hold only its logs, i.e. an empty
    namespace package). A form whose op is absent cannot be exercised here -- it is that op's own suite's job."""
    try:
        return hasattr(importlib.import_module("ttnn.operations.gen_" + op), "gen_" + op)
    except ImportError:
        return False


FORMS = [
    e for e in json.loads((Path(__file__).parent / "flux_gen_call_forms.json").read_text()) if gen_available(e["op"])
]

_DTYPES = {
    "DataType.BFLOAT16": (ttnn.bfloat16, torch.bfloat16),
    "DataType.FLOAT32": (ttnn.float32, torch.float32),
    "DataType.UINT32": (ttnn.uint32, torch.int32),
    "DataType.BFLOAT8_B": (ttnn.bfloat8_b, torch.bfloat16),
}
_LAYOUTS = {"Layout.TILE": ttnn.TILE_LAYOUT, "Layout.ROW_MAJOR": ttnn.ROW_MAJOR_LAYOUT}


def _build(x, device, index_bound):
    if isinstance(x, (list, tuple)):
        if len(x) == 5 and x[0] == "T" and isinstance(x[1], (list, tuple)):
            _, shape, dt, layout, _mem = x
            tdt, torch_dt = _DTYPES[dt]
            if torch_dt == torch.int32:
                t = torch.randint(0, index_bound, tuple(shape), dtype=torch.int32)
            else:
                t = torch.randn(tuple(shape), dtype=torch_dt)
            return ttnn.from_torch(
                t, dtype=tdt, layout=_LAYOUTS[layout], device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        return (
            type(x)(_build(i, device, index_bound) for i in x)
            if isinstance(x, tuple)
            else [_build(i, device, index_bound) for i in x]
        )
    if isinstance(x, str):
        if x.startswith("DataType."):
            return getattr(ttnn.DataType, x.split(".", 1)[1])
        if x in _LAYOUTS:
            return _LAYOUTS[x]
        if x.startswith("MemoryConfig("):
            return ttnn.DRAM_MEMORY_CONFIG
    return x


def _call(entry, device):
    op = entry["op"]
    _, args, kwargs = entry["form"]
    index_bound = 1
    if op == "embedding":  # indices must address rows of the weight (arg 1)
        index_bound = args[1][1][0]
    args = [_build(a, device, index_bound) for a in args]
    kwargs = {k: _build(v, device, index_bound) for k, v in kwargs}
    if op == "fill" and "output_tensor" in kwargs:  # FLUX fills in place: output_tensor is the input
        kwargs["output_tensor"] = args[0]
    fn = getattr(importlib.import_module("ttnn.operations.gen_" + op), "gen_" + op)
    return fn(*args, **kwargs)


def _id(entry):
    return "%s-%d" % (entry["op"], entry["first_seq"])


@pytest.mark.parametrize("entry", FORMS, ids=[_id(e) for e in FORMS])
def test_flux_form_leaves_trid_counters_clean(device, entry):
    assert dirty_trid_counters(device) == {}, "counters dirty before the call (an earlier test leaked)"
    _call(entry, device)
    ttnn.synchronize_device(device)
    dirty = dirty_trid_counters(device)
    sample = dict(list(dirty.items())[:3])
    assert not dirty, f"{_id(entry)} left NoC trid counters non-zero on {len(dirty)} cores, e.g. {sample}"
