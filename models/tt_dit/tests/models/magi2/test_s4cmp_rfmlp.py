"""Stage 4's code on the PR branch's test_refiner_mlp[single]: refiner layer 2's MLP (fused swiglu path)."""

import pytest
import torch

import ttnn
from models.tt_dit.tests.models.magi2.test_transformer_magi2 import (
    BF16_PCC,
    BF16_RMSE,
    GALAXY,
    RefinerTokens,
    _layout,
    check,
    shim,
    tr,
)


@GALAXY
@pytest.mark.timeout(1200)
def test_s4cmp_rfmlp(mesh_device):
    _, R = shim.load()
    gen = torch.Generator().manual_seed(72)
    torch_mlp = R.TransformerLayer(shim.refiner_config(), 2).mlp.eval()
    shim.randomize_(torch_mlp, gen)
    layout = _layout(mesh_device)
    tok = RefinerTokens(layout)
    x = torch.randn(tok.n, tr.HIDDEN, generator=gen)
    expected = tok.call_ref(torch_mlp, x)
    mlp = tr.RefinerMLP(layout, num_modality=1)
    mlp.load_torch_state_dict(torch_mlp.state_dict())
    out = tok.to_host(mlp(tok.to_device(x, ttnn.float32), tok.masks))
    check("s4cmp_refiner_mlp[single]", out, expected, pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False, tokens=tok.n)
