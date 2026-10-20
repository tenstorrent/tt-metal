# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next hyper-connections on Galaxy (8, 4) vs the official HF Qwen4ExpTextGatedResidual
(random weights, real Flash-Next dims: 4 streams x 2560, rank 320).

Each mesh row gets its own tokens (residual streams h and block output y); every chip must match its row's
reference: the block input, the per-stream gains and the updated residual. The streams get different scales so
a norm over the wrong group cannot pass.
"""
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, per_device, to_rows
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection, expand_streams

PCC = 0.999
# Tokens per row: decode batches of 17 and 32 users, prefills of 100 and 128 tokens (17 and 100 leave tile padding),
# then both sides of each stream-norm path switch (NORM_SHARD_GRIDS): 64 | 65 is the 16- | 40-core grid, 256 | 257 the
# 40-core grid | interleaved norm, and 512 stays interleaved.
TOKENS = [17, 32, 100, 128, 64, 65, 256, 257, 512]
TOKEN_IDS = ["decode17", "decode32", "prefill100", "prefill128"]
TOKEN_IDS += ["prefill64", "prefill65", "prefill256", "prefill257", "prefill512"]
STREAM_SCALES = (0.5, 1.0, 2.0, 4.0)


def _hc(mesh_device, cfg, hf_module, combine=True, cache_dir=None, sd=None):
    return HyperConnection(
        mesh_device,
        cfg.hidden_size,
        cfg.hc_count,
        cfg.hc_lowrank,
        ref.state_dict(hf_module) if sd is None else sd,
        eps=cfg.rms_norm_eps,
        combine=combine,
        cache_dir=cache_dir,
    )


def _inputs(rows, tokens, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    scales = torch.tensor(STREAM_SCALES).repeat_interleave(cfg.hidden_size)
    h = (torch.randn(rows, tokens, cfg.hc_count * cfg.hidden_size, generator=g) * scales).to(torch.bfloat16)
    y = torch.randn(rows, tokens, cfg.hidden_size, generator=g).to(torch.bfloat16)
    return h, y


def _reference(hf_module, h, y=None):
    outs = [ref.run_hyper_connection(hf_module, h[r], None if y is None else y[r]) for r in range(h.shape[0])]
    return [None if o[0] is None else torch.stack(o) for o in zip(*outs)]


def _check_hyper_connection(mesh_device, tokens, y_dtype):
    cfg = ref.text_config()
    hf_hc = ref.hyper_connection(cfg)
    hc = _hc(mesh_device, cfg, hf_hc)
    h, y = _inputs(mesh_device.shape[0], tokens, cfg, seed=1)
    x_ref, inj_ref, post_ref = _reference(hf_hc, h, y)

    h_tt = to_rows(mesh_device, h[:, None])
    x_tt, gains_tt = hc.forward_pre(h_tt)
    assert_rows_match(per_device(mesh_device, x_tt), x_ref, PCC, f"block input N={tokens}")
    gains = 2 * per_device(mesh_device, gains_tt)[..., : cfg.hc_count]  # device keeps sigmoid(.), HF 2 sigmoid(.)
    for c in range(mesh_device.shape[1]):
        torch.testing.assert_close(gains[:, c], inj_ref, atol=2e-2, rtol=0)

    post = per_device(mesh_device, hc.forward_post(h_tt, to_rows(mesh_device, y[:, None], dtype=y_dtype), gains_tt))
    assert_rows_match(post, post_ref, PCC, f"residual update N={tokens}")
    # The update alone (post - h): bf16 rounding of h dominates its error, so a looser bound.
    assert_rows_match(post - h.float()[:, None], post_ref - h.float(), 0.99, f"injection N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", TOKENS, ids=TOKEN_IDS)
def test_hyper_connection_matches_hf(mesh_device, tokens):
    _check_hyper_connection(mesh_device, tokens, ttnn.bfloat16)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", [32, 128], ids=["decode32", "prefill128"])
def test_hyper_connection_takes_fp32_block_output(mesh_device, tokens):
    """The GDN prefill block returns its all-reduced output in fp32; forward_post must accept it."""
    _check_hyper_connection(mesh_device, tokens, ttnn.float32)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", TOKENS, ids=TOKEN_IDS)
def test_final_mixer_matches_hf(mesh_device, tokens):
    cfg = ref.text_config()
    hf_mixer = ref.hyper_connection(cfg, seed=2, combine=False)
    mixer = _hc(mesh_device, cfg, hf_mixer, combine=False)
    h, _ = _inputs(mesh_device.shape[0], tokens, cfg, seed=3)
    x_ref, _, _ = _reference(hf_mixer, h)
    out = per_device(mesh_device, mixer.mix(to_rows(mesh_device, h[:, None])))
    assert_rows_match(out, x_ref, PCC, f"final mixer N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
def test_expand_streams_copies_embedding(mesh_device):
    cfg = ref.text_config()
    e = torch.randn(mesh_device.shape[0], 32, cfg.hidden_size).to(torch.bfloat16)
    out = per_device(mesh_device, expand_streams(to_rows(mesh_device, e[:, None]), cfg.hc_count))
    expected = e.float().repeat(1, 1, cfg.hc_count)[:, None].expand(-1, mesh_device.shape[1], -1, -1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


class _NoReads(dict):
    """A state dict that fails on any tensor lookup: proves the weights came from the device cache."""

    def __getitem__(self, key):
        raise AssertionError(f"checkpoint tensor {key!r} read although its device cache exists")


@torch.no_grad()
@parametrize_galaxy()
def test_hyper_connection_loads_weights_from_device_cache(mesh_device, tmp_path):
    cfg = ref.text_config()
    hf_hc = ref.hyper_connection(cfg)
    first = _hc(mesh_device, cfg, hf_hc, cache_dir=tmp_path)
    cached = _hc(mesh_device, cfg, hf_hc, cache_dir=str(tmp_path), sd=_NoReads())  # a str path works too
    h, y = _inputs(mesh_device.shape[0], 32, cfg, seed=4)
    h_tt, y_tt = to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None])
    outs = []
    for hc in (first, cached):
        x, gains = hc.forward_pre(h_tt)
        outs.append((per_device(mesh_device, x), per_device(mesh_device, hc.forward_post(h_tt, y_tt, gains))))
    for a, b in zip(*outs):
        torch.testing.assert_close(b, a, rtol=0, atol=0)
