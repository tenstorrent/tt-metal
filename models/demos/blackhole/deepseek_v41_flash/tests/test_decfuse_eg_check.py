# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, eager: the fused Engram gate (DSV41_FUSE_ENGRAM_GATE=1) against the stock ``_gate_matmul`` on the model's own inputs.

Built like tests/test_fusedec_round_prof.py (FD_* variables; FD_LAYERS should include an Engram layer, e.g. 0,1). Every fused call of the
runner's compile pass is checked on the spot: fused(x, kv), stock(x, kv), and fused on copies of x / kv whose tile padding is re-made zero
(to_layout round trip), each compared per device with the stock result. Lines DECFUSE_EGCHECK; FD_OUT/decfuse_eg_check.json.
"""

import json
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP
from models.demos.blackhole.deepseek_v41_flash.tt import fused_engram_gate as FEG


def _log(m):
    print(m, flush=True)


def _host(t):
    return [ttnn.to_torch(d).double() for d in ttnn.get_device_tensors(t)]


def _cmp(a, b):
    """per-device lists -> (max abs diff, PCC over all devices, devices that differ)."""
    fa, fb = torch.cat([x.reshape(-1) for x in a]), torch.cat([x.reshape(-1) for x in b])
    da, db = fa - fa.mean(), fb - fb.mean()
    pcc = float((da * db).sum() / (da.norm() * db.norm() + 1e-30))
    bad = [i for i, (x, y) in enumerate(zip(a, b)) if not torch.allclose(x, y, rtol=0, atol=2e-3)]
    return float((fa - fb).abs().max()), round(pcc, 7), bad


def _zero_pad(t):
    return ttnn.to_layout(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_decfuse_eg_check(mesh_device):
    md = mesh_device
    os.makedirs(RP.OUT, exist_ok=True)
    os.environ["DSV41_FUSE_ENGRAM_GATE"] = "1"
    orig, rows = FEG.gate, []

    def check(eng, x, kv):
        out = orig(eng, x, kv)
        if out is None:
            return None
        ttnn.synchronize_device(md)
        fused = _host(out)
        stock = _host(eng._gate_matmul(x, kv))
        x0, kv0 = _zero_pad(x), _zero_pad(kv)
        clean = _host(orig(eng, x0, kv0))
        row = dict(
            T=int(x.shape[0]),
            x_mem=str(x.memory_config()),
            kv_mem=str(kv.memory_config()),
            kv_shape=[int(s) for s in kv.shape],
            kv_padded=[int(s) for s in kv.padded_shape],
            x_padded=[int(s) for s in x.padded_shape],
            fused_vs_stock=_cmp(fused, stock),
            zero_padded_vs_stock=_cmp(clean, stock),
            inputs_equal=(_cmp(_host(x0), _host(x))[0], _cmp(_host(kv0), _host(kv))[0]),
        )
        rows.append(row)
        _log("DECFUSE_EGCHECK " + json.dumps(row))
        return orig(eng, x, kv)  # the forward goes on with the fused result on the real inputs

    FEG.gate = check
    try:
        gen, runner, X, base = RP._setup(md, None)
        Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
        runners = dict(gen.spec.runners) if hasattr(gen.spec, "runners") else {runner.k: runner}
        for k in sorted(runners):
            runners[k].prepare(Xw[:, : runners[k].n], base)
            ttnn.synchronize_device(md)
    finally:
        FEG.gate = orig
    json.dump(rows, open(os.path.join(RP.OUT, "decfuse_eg_check.json"), "w"), indent=1)
    assert rows, "no fused Engram gate call (FD_LAYERS without an Engram layer, or not covered)"
    assert all(r["fused_vs_stock"][1] >= 0.9999 for r in rows)
