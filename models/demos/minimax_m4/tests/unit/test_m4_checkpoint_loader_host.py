# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: RealM4Weights (the HF_MODEL checkpoint loader) on a tiny checkpoint written by decode's shared writer.

Every accessor the tt/ modules use must return the m4ref synthetic draw passed through the checkpoint format
(keymap_dequant quantize -> dequantize), in m4ref's logical orientation: the key map, the orientation (HF [out, in]
vs logical) and the gains are what can go wrong here, not the dequant itself (that is decode's module).
Skips when the shared writer (/data/handrews/minimax-m4/shared/m4ref) is not on this machine, e.g. in CI.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import pytest
import torch

from models.demos.minimax_m4.reference.m4ref import M4Config, SyntheticM4Weights
from models.demos.minimax_m4.reference.m4ref import keymap_dequant as K
from models.demos.minimax_m4.reference.weights_source import RealM4Weights

SHARED = Path(os.environ.get("M4_SHARED_M4REF", "/data/handrews/minimax-m4/shared/m4ref"))
LAYERS = (3, 4)  # last dense layer, first MoE layer


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    if not (SHARED / "write_checkpoint.py").is_file():
        pytest.skip(f"shared checkpoint writer not present ({SHARED})")
    sys.path.insert(0, str(SHARED.parent))
    try:
        wc = importlib.import_module("m4ref.write_checkpoint")
    finally:
        sys.path.pop(0)
    from safetensors.torch import save_file

    cfg = M4Config.load(hidden=256, dense_inter=256, moe_inter=256, n_experts=8, vocab=512)
    syn = SyntheticM4Weights(cfg, seed=51)
    out = tmp_path_factory.mktemp("ckpt")
    shared_w = wc.SyntheticM4Weights(
        wc.M4Config.load(hidden=256, dense_inter=256, moe_inter=256, n_experts=8, vocab=512), 51
    )
    weight_map = {}
    for task in [("edges",)] + [t for t in wc.plan(shared_w.cfg, 4) if t[0] != "edges" and t[1] in LAYERS]:
        tensors = wc.build(shared_w, task, 4)
        name = wc.shard_name(task)
        save_file(tensors, str(out / name), metadata={"format": "pt"})
        weight_map.update({k: name for k in tensors})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (out / "config.json").write_text(json.dumps(wc.hf_config(wc.DEFAULT_CONFIG, 51)))
    return cfg, syn, RealM4Weights(cfg, out)


def _fp8(w):
    return K.dequant_fp8_block(*K.quant_fp8_block(w))


def _fp4(w):
    return K.dequant_mxfp4(*K.quant_mxfp4(w))


def _eq(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, f"{what}: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    assert torch.equal(a, b), f"{what}: values differ (max |d| {(a.float() - b.float()).abs().max():.3g})"


@pytest.mark.parametrize("layer", LAYERS)
def test_attention_and_indexer(tiny, layer):
    cfg, syn, real = tiny
    s, r = syn.attention(layer), real.attention(layer)
    for n in ("q", "kv", "o"):
        _eq(r[n], _fp8(s[n]), f"L{layer} attention.{n}")
    for n in ("input_gain", "q_gain", "kv_gain"):
        _eq(r[n], s[n], f"L{layer} attention.{n}")
    si, ri = syn.indexer(layer), real.indexer(layer)
    for n in ("query", "key"):
        _eq(ri[n], _fp8(si[n]), f"L{layer} indexer.{n}")
    for n in ("pool_query", "q_norm", "k_norm"):
        _eq(ri[n], si[n], f"L{layer} indexer.{n}")
    _eq(real.ffn_gamma(layer), syn.ffn_gamma(layer), f"L{layer} ffn_gamma")


def test_dense_ffn(tiny):
    cfg, syn, real = tiny
    for a, b, n in zip(real.ffn_expert(3, ""), syn.ffn_expert(3, ""), ("gate", "up", "down")):
        _eq(a, _fp8(b.T).T, f"L3 dense.{n}")


def test_moe_ffn_router(tiny):
    cfg, syn, real = tiny
    for a, b, n in zip(real.ffn_expert(4, "shared_"), syn.ffn_expert(4, "shared_"), ("gate", "up", "down")):
        _eq(a, _fp8(b.T).T, f"L4 shared.{n}")
    for e in (0, 7):
        for a, b, n in zip(real.ffn_expert(4, "routed_", e), syn.ffn_expert(4, "routed_", e), ("gate", "up", "down")):
            _eq(a, _fp4(b.T).T, f"L4 routed[{e}].{n}")
    (rr, rb), (sr, sb) = real.router(4), syn.router(4)
    _eq(rr, sr, "L4 router [H, E]")
    _eq(rb.float(), sb.float(), "L4 router_bias")


def test_edges(tiny):
    cfg, syn, real = tiny
    for n in ("embedding", "final_norm", "lm_head"):
        _eq(getattr(real, n)(), getattr(syn, n)().to(torch.bfloat16), n)


# ------------------------------------------------------------------ device-weight contract with decode (m4ref.fold)
@pytest.mark.parametrize("layer", LAYERS)
def test_device_inputs_match_decode_fold(tiny, layer):
    """Bit-exact: prefill's bf16 [K, N] conversion inputs == decode's (shared m4ref.fold), so equal bfp4/bfp8."""
    from models.demos.minimax_m4.reference.m4ref import fold as F

    cfg, _, real = tiny
    r = real.reader
    from models.demos.minimax_m4.tt.weights import device_inputs

    got = device_inputs(cfg, real, layer)
    q, kv = F.qkv(r, layer, head_dim=cfg.head_dim, rotary_dim=cfg.rotary_dim)
    want = {"qkv.q": q, "qkv.kv": kv, "o": F.o_proj(r, layer)}
    want["index_q"] = F.index_q(r, layer, heads=cfg.idx_heads, dim=cfg.idx_dim, rotary_dim=cfg.idx_rotary_dim)
    want["index_k"] = F.index_k(r, layer, dim=cfg.idx_dim, rotary_dim=cfg.idx_rotary_dim)
    if cfg.is_moe(layer):
        want["router"] = F.router(r, layer)
        want.update(zip(("shared_gate", "shared_up"), F.ffn_gate_up(r, layer, "shared_")))
        want["shared_down"] = F.ffn_down(r, layer, "shared_")
        for e in range(cfg.n_experts):
            want.update(zip((f"routed{e}_gate", f"routed{e}_up"), F.ffn_gate_up(r, layer, "routed_", e)))
            want[f"routed{e}_down"] = F.ffn_down(r, layer, "routed_", e)
    else:
        want.update(zip(("dense_gate", "dense_up"), F.ffn_gate_up(r, layer, "")))
        want["dense_down"] = F.ffn_down(r, layer, "")
    assert set(got) == set(want)
    for k in want:
        _eq(got[k].contiguous(), want[k].contiguous(), f"L{layer} {k}")


def test_partial_checkpoint_gate(tiny, monkeypatch, expect_error):
    cfg, _, w = tiny
    (w.path / "_INCOMPLETE").touch()
    try:
        monkeypatch.delenv("M4_CKPT_ALLOW_PARTIAL", raising=False)
        with expect_error(ValueError, "_INCOMPLETE"):
            RealM4Weights(cfg, w.path)
        monkeypatch.setenv("M4_CKPT_ALLOW_PARTIAL", "1")
        part = RealM4Weights(cfg, w.path)
        _eq(part.attention(LAYERS[0])["q"], w.attention(LAYERS[0])["q"], "partial read")
    finally:
        (w.path / "_INCOMPLETE").unlink()


def test_m3_precision_switches_on_checkpoint(tiny, monkeypatch):
    """With HF_MODEL at an M4 checkpoint, the reused M3 modules' precision switches resolve (to the synthetic default)
    instead of raising on an unrecognized M3 variant."""
    from models.demos.minimax_m3.tt import compute_configs

    _, _, w = tiny
    for var in ("PREFILL_HF_MODEL", "M3_PRECISE_MATMULS", "M3_PRECISE_NORMS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("HF_MODEL", raising=False)
    compute_configs._variant_default.cache_clear()
    synthetic = (compute_configs.precise_matmuls(), compute_configs.precise_norms())
    monkeypatch.setenv("HF_MODEL", str(w.path))
    compute_configs._variant_default.cache_clear()
    assert (compute_configs.precise_matmuls(), compute_configs.precise_norms()) == synthetic
