# Refinement 3 probe: gen_reshard knob settings vs stock ttnn.reshard on the test_core.py
# reshard_conv placement (bfloat16, 224x384, 1x3 -> 1x4 BLOCK). Run under --profile, one
# test id per setting; the "empty*" settings swap the kernel source, which is not in the
# program cache key, so run them in a session of their own.
import pytest
import torch
import ttnn
import ttnn.operations.gen_reshard.gen_reshard_program_descriptor as pd
from ttnn.operations.gen_reshard import gen_reshard

from pathlib import Path

SETTINGS = {
    "empty": {"ISSUER_KERNEL": Path(__file__).parent / "kernels" / "reader_empty.cpp"},
    "empty1": {"ISSUER_KERNEL": Path(__file__).parent / "kernels" / "reader_empty.cpp", "ISSUERS_PER_CORE": 1},
    "default": {},
    "wrapfree2": {"NOC_POLICY": "wrap_free"},
    "wrapfree1": {"NOC_POLICY": "wrap_free", "ISSUERS_PER_CORE": 1},
    "balanced2": {"NOC_POLICY": "balanced"},
    "one_issuer": {"ISSUERS_PER_CORE": 1},
    "fixed2": {"NOC_POLICY": "fixed"},
    "plain": {"STATEFUL_READS": False, "EARLY_FIRST_RUN": "off"},
    "early_on": {"EARLY_FIRST_RUN": "on"},
    "one_issuer_fixed": {"ISSUERS_PER_CORE": 1, "NOC_POLICY": "fixed"},
}


def _cfg(shape, g):
    return ttnn.create_sharded_memory_config(
        shape=shape, core_grid=g, strategy=ttnn.ShardStrategy.BLOCK, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )


@pytest.mark.parametrize("h", [224, 64])
@pytest.mark.parametrize("setting", list(SETTINGS) + ["stock"])
def test_conv_knobs(device, monkeypatch, setting, h):
    shape = [1, 1, h, 384]
    x = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_cfg(shape, ttnn.CoreGrid(y=1, x=3)),
    )
    out_cfg = _cfg(shape, ttnn.CoreGrid(y=1, x=4))
    if setting == "stock":
        out = ttnn.reshard(x, out_cfg)
    else:
        for k, v in SETTINGS[setting].items():
            monkeypatch.setattr(pd, k, v)
        out = gen_reshard(x, out_cfg)
        if setting.startswith("empty"):
            return
    assert torch.equal(ttnn.to_torch(out), ttnn.to_torch(x))
