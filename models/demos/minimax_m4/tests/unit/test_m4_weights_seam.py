# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the weights seam (reference/weights_source.py). No device.

Mode selection (M4_WEIGHTS / HF_MODEL), real mode skipping cleanly without a checkpoint and failing loudly with a
checkpoint but no loader yet, the synthetic contract pinned by fingerprints (seed 51 = decode's generator), the
distinct-experts rule (expert e reuses e % N) and the quantized-expert wrapper.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from models.demos.minimax_m4.reference import weights_source as ws
from models.demos.minimax_m4.reference.m4ref import M4Config, SyntheticM4Weights
from models.demos.minimax_m4.reference.m4ref.config import DEFAULT_CONFIG

# fingerprint() = (sum, sum of squares, first element), fp64, of seed-51 draws at the full config. Recorded
# 2026-12-14 from the vendored m4ref and checked equal to shared/m4ref (decode's contract). A change here means
# prefill and decode no longer draw the same synthetic weights: P/D byte-exactness breaks.
FINGERPRINTS = {
    "L0.attention_norm": (1.5829064324498177, 0.708907372601447, 0.00885009765625),
    "L4.router_bias": (0.16003179550170898, 0.03606947191224208, -0.0084228515625),
    "L0.indexer.pool_query": (-0.12451696395874023, 0.009066709384796923, 0.014404296875),
    "final_norm": (0.30184830725193024, 0.6951838757494901, -0.0018157958984375),
    "L4.routed_gate.e383.r0": (19.963260024785995, 630.4082157923145, -0.004852294921875),
}


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("M4_WEIGHTS", "HF_MODEL", "M4_SEED", "M4_SYNTHETIC_DISTINCT_EXPERTS"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_mode_selection(clean_env, tmp_path, expect_error):
    assert ws.weights_mode() == ws.SYNTHETIC
    clean_env.setenv("HF_MODEL", str(tmp_path))
    assert ws.weights_mode() == ws.REAL
    clean_env.setenv("M4_WEIGHTS", "synthetic")  # explicit wins over HF_MODEL
    assert ws.weights_mode() == ws.SYNTHETIC
    clean_env.setenv("M4_WEIGHTS", "bogus")
    with expect_error(ValueError, ""):
        ws.weights_mode()


def test_seed_default_and_override(clean_env):
    assert ws.synthetic_seed() == 51
    clean_env.setenv("M4_SEED", "7")
    assert ws.synthetic_seed() == 7


def test_real_mode_skips_without_checkpoint(clean_env, tmp_path, expect_error):
    clean_env.setenv("M4_WEIGHTS", "real")
    assert ws.real_weights_available() == (False, "HF_MODEL is not set")
    with expect_error(pytest.skip.Exception, ""):
        ws.require_weights()
    clean_env.setenv("HF_MODEL", str(tmp_path / "missing"))
    with expect_error(pytest.skip.Exception, ""):
        ws.require_weights()
    clean_env.setenv("HF_MODEL", str(tmp_path))  # exists but holds no checkpoint
    ok, why = ws.real_weights_available()
    assert not ok and "safetensors" in why
    with expect_error(FileNotFoundError, ""):
        ws.load_weights(M4Config.load())


def test_real_mode_loader_fails_loudly(clean_env, tmp_path, expect_error):
    """A checkpoint is present but the loader is a release-day stub: every accessor raises (no silent synthetic)."""
    (tmp_path / "config.json").write_text(Path(DEFAULT_CONFIG).read_text())
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"")
    clean_env.setenv("HF_MODEL", str(tmp_path))
    assert ws.require_weights() == ws.REAL
    cfg = ws.load_config()  # read from the checkpoint dir
    assert cfg.n_layers == 68
    w = ws.load_weights(cfg)
    assert isinstance(w, ws.RealM4Weights)
    for call in (
        lambda: w.attention(0),
        lambda: w.indexer(0),
        lambda: w.ffn_expert(4, "routed_", 1),
        lambda: w.router(4),
        lambda: w.embedding(),
        lambda: w.lm_head(),
        lambda: w.ffn_gamma(0),
        lambda: w.final_norm(),
    ):
        with expect_error(NotImplementedError, "release_day"):
            call()


def test_synthetic_fingerprints(clean_env):
    cfg = M4Config.load()
    w = ws.load_weights(cfg, banked=False)
    assert isinstance(w, SyntheticM4Weights) and w.seed == 51
    d0, d4 = w.layer_descs(0), w.layer_descs(4)
    got = {
        "L0.attention_norm": d0["attention_norm"].materialize(),
        "L4.router_bias": d4["router_bias"].materialize(),
        "L0.indexer.pool_query": w.indexer_descs(0)["pool_query"].materialize(),
        "final_norm": w.final_norm(),
        "L4.routed_gate.e383.r0": w._draw(d4["routed_gate"], (cfg.hidden, cfg.moe_inter // 8), cfg.hidden, 0, 383),
    }
    for k, t in got.items():
        assert ws.fingerprint(t) == FINGERPRINTS[k], f"{k}: synthetic draw changed (decode contract)"


def test_distinct_experts_rule(clean_env, m4_small_cfg):
    clean_env.setenv("M4_SYNTHETIC_DISTINCT_EXPERTS", "8")
    w = ws.load_weights(m4_small_cfg, banked=False)
    base = SyntheticM4Weights(m4_small_cfg, 51)
    for e in (0, 8, 13, 383):
        assert all(
            torch.equal(a, b) for a, b in zip(w.ffn_expert(4, "routed_", e), base.ffn_expert(4, "routed_", e % 8))
        )
    # shared / dense experts are not remapped
    assert all(torch.equal(a, b) for a, b in zip(w.ffn_expert(4, "shared_"), base.ffn_expert(4, "shared_")))


def test_quantized_experts_wrap_only_routed(clean_env, m4_small_cfg):
    base = ws.load_weights(m4_small_cfg, banked=False)
    q = ws.load_weights(m4_small_cfg, banked=False, expert_quant="bf8")
    rq, rb = q.ffn_expert(4, "routed_", 3), base.ffn_expert(4, "routed_", 3)
    assert not torch.equal(rq[0], rb[0]), "routed experts should carry the bf8 round trip"
    assert all(
        torch.corrcoef(torch.stack((a.float().flatten(), b.float().flatten())))[0, 1] > 0.999 for a, b in zip(rq, rb)
    )
    assert all(torch.equal(a, b) for a, b in zip(q.ffn_expert(4, "shared_"), base.ffn_expert(4, "shared_")))
    assert torch.equal(q.ffn_gamma(4), base.ffn_gamma(4))
