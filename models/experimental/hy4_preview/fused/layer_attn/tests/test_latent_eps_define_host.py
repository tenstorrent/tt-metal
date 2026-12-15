# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The latent norms' eps reaches the fused query units on tencent/Hy4 (host, no device).

AttnLayer emits HY4P_NORM_EPS only when the layer's latent eps differs from ``AttentionConfig().norm_eps``, the
preview's 1e-6, which is also the projection kernel's own default (kernels/proj_sfpu.hpp). If that constant ever
followed the run's checkpoint (an environment- or checkpoint-dependent default), a Hy4 layer at 1e-5 would compare
equal to it, no define would be emitted, and the query units would run at the kernel's 1e-6 with nothing failing.
These tests fail in that case: the constant stays 1e-6 whatever checkpoint the process names, it equals the kernel's
default, and a Hy4 latent eps always gives the define with its own value.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # fused/
KERNEL = ROOT / "projections" / "kernels" / "proj_sfpu.hpp"
PREVIEW_EPS, HY4_EPS = 1e-6, 1e-5


def _program():
    ttnn = pytest.importorskip("ttnn")
    if getattr(ttnn, "__file__", None) is None:
        pytest.skip("ttnn here is the tree's bare directory, not a built package")
    from models.experimental.hy4_preview.fused.layer_attn import program as P

    return P


def _kernel_default() -> float:
    m = re.search(r"#ifndef HY4P_NORM_EPS\s*\n\s*#define HY4P_NORM_EPS\s+([0-9.eE+-]+)f", KERNEL.read_text())
    assert m, f"{KERNEL}: no default for HY4P_NORM_EPS"
    return float(m.group(1))


def _define(defines) -> float | None:
    found = [v for k, v in defines if k == "HY4P_NORM_EPS"]
    assert len(found) <= 1, defines
    return float(found[0].rstrip("f")) if found else None


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"HY4_HF_MODEL": "/nonexistent/tencent-Hy4"},
        {"PREFILL_HF_MODEL": "/nonexistent/tencent-Hy4"},
        {"HY4_LOW_RANK_NORM_EPS": "1e-5", "HY4_FAMILY": "hy4"},
    ],
    ids=["none", "hy4_hf_model", "prefill_hf_model", "eps_override"],
)
def test_the_no_define_constant_is_the_previews(monkeypatch, env):
    """The value AttnLayer compares with is the preview's 1e-6 and the kernel's default, under any checkpoint env."""
    for name in ("HY4_HF_MODEL", "PREFILL_HF_MODEL", "HY4_LOW_RANK_NORM_EPS", "HY4_FAMILY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    from models.experimental.hy4_preview.reference.attention import AttentionConfig

    assert AttentionConfig().norm_eps == PREVIEW_EPS
    assert _kernel_default() == PREVIEW_EPS


@pytest.mark.parametrize("eps", [HY4_EPS, 2e-6, 1e-7])
def test_a_latent_eps_other_than_the_previews_gets_its_define(eps):
    P = _program()
    assert _define(P.AttnLayer.eps_defines(None, eps)) == pytest.approx(eps, rel=1e-7)
    assert P.AttnLayer.eps_defines(None, PREVIEW_EPS) == []


def test_hy4_query_units_do_not_run_at_the_previews_eps(monkeypatch):
    """A process on tencent/Hy4 (checkpoint_or_none's latent eps 1e-5): the layer resolves 1e-5 and the define the
    query units are built with carries 1e-5, so the kernel does not fall back to its 1e-6. The drafter's layers
    (1e-5) beside a preview backbone (1e-6) in one process each get their own (eps_defines per group)."""
    P = _program()
    from models.experimental.hy4_preview import checkpoint as C

    class _Hy4:
        latent_eps, index_key_eps = HY4_EPS, 1e-5

    monkeypatch.setattr(C, "checkpoint_or_none", lambda: _Hy4())
    latent, key = P.checkpoint_eps()
    assert (latent, key) == (HY4_EPS, 1e-5)
    effective = _define(P.AttnLayer.eps_defines(None, latent))
    assert effective is not None and effective != _kernel_default(), "Hy4's query units would run at 1e-6"
    assert effective == pytest.approx(HY4_EPS, rel=1e-7)
    # two eps in one process: a 1e-5 drafter group beside a 1e-6 backbone group
    assert _define(P.AttnLayer.eps_defines(None, PREVIEW_EPS)) is None
    assert _define(P.AttnLayer.eps_defines(None, HY4_EPS)) == pytest.approx(HY4_EPS, rel=1e-7)


def test_the_prefill_stack_eps_of_each_checkpoint():
    """The prefill stack's latent eps (ttMLA via hy4_hf_config) and index-key eps from each checkpoint's config.json:
    the preview 1e-6 / 1e-6 as before, tencent/Hy4 1e-5 / 1e-5 (its text config's rms_norm_eps)."""
    from models.demos.deepseek_v3_d_p.reference.hy4_config import hy4_hf_config
    from models.demos.deepseek_v3_d_p.tests.test_hy4_vl_config import _hy4, _preview_text

    preview, hy4 = hy4_hf_config(config_dict=_preview_text()), hy4_hf_config(config_dict=_hy4())
    assert (preview.mla_low_rank_norm_eps, preview.index_k_norm_eps) == (PREVIEW_EPS, PREVIEW_EPS)
    assert (hy4.mla_low_rank_norm_eps, hy4.index_k_norm_eps) == (HY4_EPS, HY4_EPS)
    assert hy4.num_nextn_predict_layers == 0 and preview.num_nextn_predict_layers == 1
