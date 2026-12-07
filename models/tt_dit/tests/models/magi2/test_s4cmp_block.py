"""Stage 4's code on the PR branch's test_preview_block: layers [1, 2] vs the reference fed the device routing."""

import pytest
import torch

from models.tt_dit.tests.models.magi2.test_transformer_magi2 import (
    ATTN_PCC,
    ATTN_RMSE,
    GALAXY,
    PreviewTokens,
    _device_topk,
    _layout,
    _run_with_routing,
    _structured_hidden,
    _tie_k_to_q,
    check,
    shim,
    tm,
)


@GALAXY
@pytest.mark.timeout(2400)
def test_s4cmp_block(mesh_device):
    P, _ = shim.load()
    gen = torch.Generator().manual_seed(72)
    layout = _layout(mesh_device)
    tok = PreviewTokens(layout)
    block = tm.PreviewBlock(layout, [1, 2])
    refs = []
    for i in (1, 2):
        layer = P.TransformerLayer(shim.preview_config(), i).eval()
        shim.randomize_(layer, gen)
        _tie_k_to_q(layer.attention.linear_qkv, 3 if i in tm.MM_LAYERS else 1, tm.HEADS, tm.HEADS, tm.HEAD_DIM, gen)
        refs.append(layer)
    for layer, ref in zip(block.layers, refs):
        layer.load_torch_state_dict(ref.state_dict())
    s = _structured_hidden(tok.n, tm.HIDDEN * tm.MHC_STREAMS, gen).bfloat16()
    out = tok.to_host(block(tok.to_device(s), tok.rope, tok.masks, tok.n))
    dev_idx = _device_topk(list(block.layers)[1].mlp.moe_mlp, tok.n)
    call = lambda ref, h: tok.call_ref(  # noqa: E731
        lambda x: ref(x, tok.rope_ref, tok.varlen, tok.dispatcher, torch.tensor([tok.n])), h
    )
    with torch.no_grad():
        s1 = call(refs[0], s).bfloat16()
    expected, _ = _run_with_routing(refs[1].mlp.moe_mlp, lambda: call(refs[1], s1), dev_idx[:, tok.perm])
    check("s4cmp_block[1, 2]", out, expected, pcc=ATTN_PCC, rmse=ATTN_RMSE, asserted=False, tokens=tok.n)
