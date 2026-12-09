"""Refinement 4: every g6 call form of FLUX.2-dev, called twice with the DRAM allocations shifted in between (so the
second call is a descriptor-cache hit on new buffer addresses, as after FLUX's dynamic weight reload), must equal the
native ttnn op bit for bit both times."""
import importlib

import pytest
import torch
import ttnn

from .test_flux_noc_trid_hygiene import FORMS, _build, _id


def _run(entry, device, which, seed):
    torch.manual_seed(seed)
    op = entry["op"]
    _, args, kwargs = entry["form"]
    index_bound = args[1][1][0] if op == "embedding" else 1
    args = [_build(a, device, index_bound) for a in args]
    kwargs = {k: _build(v, device, index_bound) for k, v in kwargs}
    if op == "fill" and "output_tensor" in kwargs:
        kwargs["output_tensor"] = args[0]
    fn = (
        getattr(importlib.import_module("ttnn.operations.gen_" + op), "gen_" + op) if which == "g6" else getattr(ttnn, op)
    )
    out = fn(*args, **kwargs)
    t = ttnn.to_torch(out)
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


@pytest.mark.parametrize("entry", FORMS, ids=[_id(e) for e in FORMS])
def test_flux_form_cache_hit_matches_native(device, entry):
    for i, shift_tiles in enumerate((0, 37)):
        ballast = ttnn.from_torch(
            torch.zeros(1, 1, 32, 32 * shift_tiles + 32),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ref = _run(entry, device, "native", seed=i)
        got = _run(entry, device, "g6", seed=i)
        assert got.shape == ref.shape and torch.equal(got, ref), f"{_id(entry)} call {i} differs from native"
        ballast.deallocate()
