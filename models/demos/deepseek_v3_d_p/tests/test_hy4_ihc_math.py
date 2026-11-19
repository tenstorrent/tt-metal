# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the prefill iHC host layout (``tt/hy4/ihc.py``, #65891): a chip-by-chip emulation of the device
op sequence, built from the tensors the module uploads (``fn_host_layout`` / ``consts_host``), against the HF
``hy_v4`` formulas (``reference/hy4/model.hyper_connection``). No device."""

import types

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.hy4.model import hyper_connection
from models.demos.deepseek_v3_d_p.tt.hy4 import ihc

CFG = types.SimpleNamespace(hc_mult=4, hc_eps=1e-6, hc_magnitude=2.0, rms_norm_eps=1e-5, hidden_size=64)


def _pack(x4: torch.Tensor, tp: int) -> list[torch.Tensor]:
    """``[T, n, H]`` streams -> per TP chip ``[T, n * H/tp]``: its hidden slice of every stream, stream-major."""
    t, n, h = x4.shape
    return [x4.reshape(t, n, tp, h // tp)[:, :, c].reshape(t, n * (h // tp)) for c in range(tp)]


def _emulate(x4, fn, base, scale, out, tp):
    """What ``TtHy4Ihc`` computes, one TP group: returns (h [T, H], new streams [T, n, H])."""
    n, hidden = CFG.hc_mult, CFG.hidden_size
    hc = hidden // tp
    fn_t = ihc.fn_host_layout(fn, n, hidden, tp)[0, 0].reshape(tp, n * hc, 2 * n)  # dim-2 shards over TP
    consts = ihc.consts_host(base, scale, n, CFG.hc_magnitude)[0, 0, :, : 2 * n]
    scale_row, base_row, gain_row = consts[0], consts[1], consts[2]
    chips = _pack(x4, tp)
    # per chip [T, 2n + 1] = partial mixes | partial sum of squares; summed over the TP group
    total = sum(torch.cat([x @ fn_t[c], x.square().sum(-1, keepdim=True)], dim=-1) for c, x in enumerate(chips))
    inv_rms = torch.rsqrt(total[:, 2 * n :] / (n * hidden) + CFG.rms_norm_eps)
    g = torch.sigmoid(total[:, : 2 * n] * inv_rms * scale_row + base_row) * gain_row + CFG.hc_eps
    hs, news = [], []
    for c, x in enumerate(chips):
        streams = x.reshape(-1, n, hc)
        hs.append(sum(g[:, i : i + 1] * streams[:, i] for i in range(n)))
        o = out.reshape(-1, tp, hc)[:, c]
        news.append(torch.cat([g[:, n + j : n + j + 1] * o for j in range(n)], dim=-1) + x)
    h = torch.cat(hs, dim=-1)
    new = torch.stack([nw.reshape(-1, n, hc) for nw in news], dim=2).reshape(-1, n, hidden)
    return h, new


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_ihc_chip_emulation_matches_hf(tp):
    g = torch.Generator().manual_seed(tp)
    n, hidden, t = CFG.hc_mult, CFG.hidden_size, 37
    x4 = torch.randn(t, n, hidden, generator=g, dtype=torch.float64)
    fn = torch.randn(2 * n, n * hidden, generator=g, dtype=torch.float64) * 0.3
    base = torch.randn(2 * n, generator=g, dtype=torch.float64)
    scale = torch.tensor([0.7, -1.3], dtype=torch.float64)
    out = torch.randn(t, hidden, generator=g, dtype=torch.float64)
    post, h_ref = hyper_connection(x4, fn, base, scale, CFG)
    new_ref = post.unsqueeze(-1) * out.unsqueeze(1) + x4
    h, new = _emulate(x4.float(), fn, base, scale, out.float(), tp)
    assert torch.allclose(h.double(), h_ref, atol=2e-5, rtol=2e-5)
    assert torch.allclose(new.double(), new_ref, atol=2e-5, rtol=2e-5)


def test_fn_layout_gives_each_chip_its_hidden_slice_of_every_stream():
    n, hidden, tp = 4, 8, 2
    fn = torch.arange(2 * n * n * hidden, dtype=torch.float32).reshape(2 * n, n * hidden)
    t = ihc.fn_host_layout(fn, n, hidden, tp)[0, 0].reshape(tp, n, hidden // tp, 2 * n)
    for c in range(tp):
        for s in range(n):
            cols = fn[:, s * hidden + c * (hidden // tp) : s * hidden + (c + 1) * (hidden // tp)]
            assert torch.equal(t[c, s], cols.t())


def test_consts_rows():
    c = ihc.consts_host(torch.arange(8.0), torch.tensor([0.5, 0.25]), 4, 2.0)[0, 0]
    assert c[0, :8].tolist() == [0.5] * 4 + [0.25] * 4 and c[1, :8].tolist() == list(range(8))
    assert c[2, :8].tolist() == [1.0] * 4 + [2.0] * 4 and torch.count_nonzero(c[:, 8:]) == 0


def test_cache_names_carry_the_tp_layout():
    assert ihc.fn_cache_name(3, "attn", 4, 1) == "layer_3.ihc_attn.fn_T_tp4ax1"
    assert ihc.fn_cache_name(3, "mlp", 8, 0) != ihc.fn_cache_name(3, "mlp", 4, 1)
    assert ihc.consts_cache_name(0, "mlp") == "layer_0.ihc_mlp.consts"


def test_cache_complete_needs_both_files(tmp_path):
    ihc._ihc_cache_files.cache_clear()
    assert not ihc.cache_complete(tmp_path, 2, "attn", 4, 1)
    (tmp_path / (ihc.fn_cache_name(2, "attn", 4, 1) + "_dtype_FLOAT32_layout_TILE.tensorbin")).touch()
    ihc._ihc_cache_files.cache_clear()
    assert not ihc.cache_complete(tmp_path, 2, "attn", 4, 1)
    (tmp_path / (ihc.consts_cache_name(2, "attn") + "_dtype_FLOAT32_layout_TILE.tensorbin")).touch()
    ihc._ihc_cache_files.cache_clear()
    assert ihc.cache_complete(tmp_path, 2, "attn", 4, 1) and not ihc.cache_complete(tmp_path, 2, "mlp", 4, 1)
    assert not ihc.cache_complete(tmp_path, 2, "attn", 8, 0)  # another TP layout never loads these shards
