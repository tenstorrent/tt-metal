# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the golden-KV producer for the full-model / P/D checks (tt/runners/kv_validation.py). No device.

generate() goes through the reference and weights seams and writes per-layer goldens in DEVICE channel order
(latent_perm / index_perm) — the format the producer's table reads and the galaxy harness compare against; the
golden directory name carries seed, expert quantization and the distinct-experts suffix. Shrunk config.
"""

from __future__ import annotations

import json

import torch

from models.demos.minimax_m4.reference import golden
from models.demos.minimax_m4.reference.weights_source import load_weights
from models.demos.minimax_m4.tt.runners import kv_validation as kv
from models.demos.minimax_m4.tt.weights import index_perm, latent_perm

N = 256


def test_golden_dir_names(monkeypatch, tmp_path):
    monkeypatch.delenv("M4_SYNTHETIC_DISTINCT_EXPERTS", raising=False)
    assert kv.golden_dir(tmp_path, 51, "bf4").name == "m4_golden_s51_bf4"
    monkeypatch.setenv("M4_SYNTHETIC_DISTINCT_EXPERTS", "8")
    assert kv.golden_dir(tmp_path, 51, "bf4").name == "m4_golden_s51_bf4_d8"


def test_generate_device_order(monkeypatch, tmp_path, m4_small_cfg):
    monkeypatch.setenv("M4_SYNTHETIC_DISTINCT_EXPERTS", "8")
    monkeypatch.delenv("M4_WEIGHTS", raising=False)
    monkeypatch.delenv("HF_MODEL", raising=False)
    cfg = m4_small_cfg
    tokens = torch.randint(0, cfg.vocab, (N,), generator=torch.Generator().manual_seed(5))
    (tmp_path / "metadata.json").write_text(json.dumps({"token_ids": tokens.tolist()}))
    out = kv.generate(str(tmp_path), 5, N, 51, "bf4", cfg=cfg, bank_root=tmp_path / "bank")
    assert out.name == "m4_golden_s51_bf4_d8"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["num_layers"] == 5 and meta["tokens"] == N and meta["order"].startswith("device")
    w = load_weights(cfg, layers=range(5), expert_quant="bf4", root=tmp_path / "bank")
    _, outs = golden.forward_layers(cfg, w, golden.embed(cfg, w, tokens), range(5))
    lp, ip = latent_perm(cfg.head_dim, cfg.rotary_dim), index_perm(cfg.idx_dim, cfg.idx_rotary_dim)
    for l in range(5):
        g = torch.load(out / f"L{l}.pt")
        assert g["latent"].shape == (N, cfg.head_dim) and g["index_k"].shape == (N // 4, cfg.idx_dim)
        assert torch.equal(g["latent"], outs[l].kv_rows[:, lp].bfloat16())
        assert torch.equal(g["index_k"], outs[l].index_keys[:, ip].bfloat16())


def test_load_device_map_formats(tmp_path):
    t = tmp_path / "map.txt"
    t.write_text("0 0 111\n0 1 222\n\n")
    assert kv.load_device_map(str(t)) == {(0, 0): 111, (0, 1): 222}
    j = tmp_path / "map.json"
    j.write_text(json.dumps({"0:0": 111, "1:7": 9}))
    assert kv.load_device_map(str(j)) == {(0, 0): 111, (1, 7): 9}
