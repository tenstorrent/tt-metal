"""Perf 2: run every production case of the golden suite with the output buffer poisoned (random bytes) before
each launch. DRAM is not cleared between processes, so a lost write (e.g. a wrong DRAM endpoint) would otherwise
read back an earlier run's correct result and fake-pass the exact gate."""
import importlib

import pytest
import importlib as _importlib_t

torch = _importlib_t.import_module("torch")  # experiment bench, not ttnn package code
import ttnn

from eval.golden_tests.gen_typecast import feature_spec as fs
from eval.golden_tests.gen_typecast import helpers as h

op_mod = importlib.import_module("ttnn.operations.gen_typecast.gen_typecast")
_orig = op_mod.create_program_descriptor


def _poison(out):
    shape = tuple(out.shape)
    if out.dtype in (ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32):
        val = torch.randint(0, 256, shape, dtype=torch.int32)
    else:
        val = torch.randn(shape) * 1000
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(val, dtype=out.dtype, layout=out.layout), out)


def _patched(i, o):
    _poison(o)
    return _orig(i, o)


CASES = [e for e in fs.INPUTS]


@pytest.fixture(scope="module")
def device():
    d = ttnn.open_device(device_id=0)
    yield d
    ttnn.close_device(d)


@pytest.mark.parametrize("entry", CASES, ids=[e[0]["case"] for e in CASES])
def test_poisoned(entry, device, monkeypatch):
    monkeypatch.setattr(op_mod, "create_program_descriptor", _patched)
    ttnn.device.ClearProgramCache(device) if hasattr(ttnn.device, "ClearProgramCache") else device.clear_program_cache()
    s = entry[0]
    h.run_gen_typecast(
        entry, dtype=s["dtype"], output_dtype=s["output_dtype"], layout=s["layout"], buffer=s["buffer"], device=device
    )
