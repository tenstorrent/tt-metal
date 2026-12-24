# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks (no device) that the non-expert matmuls and the RMSNorms run with the compute configs of
tt/compute_configs.py: every ttnn call is replaced by a recorder. Both switches are on unless a test says
otherwise. The device-side numerics are covered by test_norm_vs_ref.py (test_rms_norm_fp32_statistics) and the
*_vs_ref layer tests.
"""

import json
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.minimax_m3.tt import dense_mlp, layer, rms_norm
from models.demos.minimax_m3.tt.attention import msa, operations
from models.demos.minimax_m3.tt.compute_configs import (
    EXPERT_FIDELITY_ENV,
    PRECISE_MATMULS_ENV,
    PRECISE_NORMS_ENV,
    SHARED_EXPERT_FIDELITY_ENV,
    matmul_compute_config,
    precise_matmuls,
    precise_norms,
    rms_norm_compute_config,
    routed_expert_fidelity,
    shared_expert_fidelity,
)
from models.demos.minimax_m3.utils.model_variant import load_config

BH = ttnn.device.Arch.BLACKHOLE
WH = ttnn.device.Arch.WORMHOLE_B0


class _Dev:
    def __init__(self, arch=BH):
        self._arch = arch

    def arch(self):
        return self._arch


class _T:
    def __init__(self, name, shape=(1, 1, 1024, 6144), dtype=ttnn.bfloat16):
        self.name, self.shape, self.padded_shape, self.dtype = name, shape, shape, dtype
        self.freed = False

    def device(self):
        return _Dev()

    def memory_config(self):
        return ttnn.DRAM_MEMORY_CONFIG

    def deallocate(self, *a):
        self.freed = True


def _recorder(monkeypatch, *names):
    calls = []

    def make(name):
        def f(*a, **k):
            calls.append((name, a, k))
            return _T(name)

        return f

    for name in names:
        monkeypatch.setattr(ttnn, name, make(name))
    return calls


@pytest.fixture(autouse=True)
def _precise(monkeypatch):
    monkeypatch.setenv(PRECISE_MATMULS_ENV, "1")
    monkeypatch.setenv(PRECISE_NORMS_ENV, "1")


def test_switches_default_to_the_variant(monkeypatch, expect_error, tmp_path):
    """Unset: on for MiniMax-M3.1, off for MiniMax-M3. Set: that value, for either variant."""
    for var in ("HF_MODEL", "PREFILL_HF_MODEL"):
        monkeypatch.delenv(var, raising=False)
    for variant, default in (("MiniMax-M3", False), ("MiniMax-M3.1", True)):
        monkeypatch.setenv("M3_MODEL_VARIANT", variant)
        for value, expected in (("", default), ("0", False), ("1", True)):
            monkeypatch.setenv(PRECISE_MATMULS_ENV, value)
            monkeypatch.setenv(PRECISE_NORMS_ENV, value)
            assert (precise_matmuls(), precise_norms()) == (expected, expected), (variant, value)
    # Unset, with the checkpoint named the prefill runner's way: the default follows that checkpoint's variant.
    (tmp_path / "config.json").write_text(json.dumps(load_config("MiniMax-M3.1")))
    monkeypatch.delenv("M3_MODEL_VARIANT")
    monkeypatch.setenv("PREFILL_HF_MODEL", str(tmp_path))
    monkeypatch.setenv(PRECISE_MATMULS_ENV, "")
    monkeypatch.setenv(PRECISE_NORMS_ENV, "")
    assert (precise_matmuls(), precise_norms()) == (True, True)
    monkeypatch.setenv(PRECISE_MATMULS_ENV, "1")
    monkeypatch.setenv(PRECISE_NORMS_ENV, "0")
    assert (precise_matmuls(), precise_norms()) == (True, False)
    assert matmul_compute_config(_Dev()) is not None and rms_norm_compute_config(_Dev()) is None
    monkeypatch.setenv(PRECISE_MATMULS_ENV, "on")
    with expect_error(ValueError, "must be 0 or 1"):
        precise_matmuls()


def test_expert_fidelities(monkeypatch, expect_error):
    """Any fidelity by name; unset: the shared expert follows M3_PRECISE_MATMULS, the routed experts the block."""
    for var in (EXPERT_FIDELITY_ENV, SHARED_EXPERT_FIDELITY_ENV):
        monkeypatch.delenv(var, raising=False)
    for precise, shared in (("1", ttnn.MathFidelity.HiFi3), ("0", None)):
        monkeypatch.setenv(PRECISE_MATMULS_ENV, precise)
        assert (routed_expert_fidelity(), shared_expert_fidelity()) == (None, shared)
        for name in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
            monkeypatch.setenv(EXPERT_FIDELITY_ENV, name)
            monkeypatch.setenv(SHARED_EXPERT_FIDELITY_ENV, name.lower())
            assert routed_expert_fidelity() == shared_expert_fidelity() == getattr(ttnn.MathFidelity, name)
        monkeypatch.delenv(EXPERT_FIDELITY_ENV)
        monkeypatch.delenv(SHARED_EXPERT_FIDELITY_ENV)
    monkeypatch.setenv(EXPERT_FIDELITY_ENV, "HiFi5")
    with expect_error(ValueError, "must be LoFi"):
        routed_expert_fidelity()


@pytest.mark.parametrize("arch", [BH, WH], ids=["bh", "wh"])
def test_configs(arch):
    mm, norm = matmul_compute_config(_Dev(arch)), rms_norm_compute_config(_Dev(arch))
    assert (mm.math_fidelity, mm.fp32_dest_acc_en, mm.packer_l1_acc, mm.math_approx_mode) == (
        ttnn.MathFidelity.HiFi3,
        True,
        True,
        False,
    )
    assert (norm.math_fidelity, norm.fp32_dest_acc_en, norm.math_approx_mode) == (ttnn.MathFidelity.HiFi4, True, False)
    assert matmul_compute_config(_Dev(arch)) is mm


def test_hifi3_exact_for_mxfp8_weights():
    """HiFi3 drops only the weight's low-slice x activation's low-slice product; an MXFP8-origin weight has no low
    slice: every e4m3 value times a UE8M0 scale keeps at most 1+4 significant bits in bf16."""
    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    w = codes[torch.isfinite(codes)] * 2.0 ** torch.arange(-20, 4).float().unsqueeze(-1)
    w = w.flatten().to(torch.bfloat16).float()
    hi = (w.view(torch.int32) & ~((1 << (23 - 4)) - 1)).view(torch.float32)
    assert torch.equal(hi, w)


def test_qkv_and_o_proj(monkeypatch):
    calls = _recorder(monkeypatch, "linear", "matmul", "typecast")
    weights = SimpleNamespace(wqkv=_T("wqkv"), o_proj=_T("o_proj", dtype=ttnn.bfloat8_b))
    operations.apply_qkv_projection(_T("x"), weights)
    x = _T("attn")
    operations.apply_output_projection(x, weights, ttnn.bfloat16)
    assert [c[0] for c in calls] == ["linear", "matmul"], "o_proj must take the bf16 activation (no typecast)"
    for _, args, kw in calls:
        assert kw["compute_kernel_config"] is matmul_compute_config(_Dev())
        assert kw["dtype"] == ttnn.bfloat16
    assert calls[1][1][0] is x and not x.freed


def test_o_proj_without_precise_matmuls(monkeypatch):
    """Off: the attention output is cast to bf8 and the matmul runs ttnn's default config."""
    monkeypatch.setenv(PRECISE_MATMULS_ENV, "0")
    calls = _recorder(monkeypatch, "matmul", "typecast")
    operations.apply_output_projection(_T("attn"), SimpleNamespace(o_proj=_T("o_proj")), ttnn.bfloat16)
    assert [c[0] for c in calls] == ["typecast", "matmul"] and calls[0][1][1] == ttnn.bfloat8_b
    assert "compute_kernel_config" not in calls[1][2]


@pytest.mark.parametrize("precise", [True, False], ids=["precise", "off"])
def test_o_proj_fused_rs(monkeypatch, precise):
    monkeypatch.setenv(PRECISE_MATMULS_ENV, "1" if precise else "0")
    calls = _recorder(monkeypatch, "typecast")
    ccl = SimpleNamespace(
        mesh_device=_Dev(),
        num_links=2,
        topology=ttnn.Topology.Ring,
        get_rs_ping_pong_semaphore=lambda: None,
        get_barrier_semaphore=lambda: None,
    )
    monkeypatch.setattr(
        ttnn.experimental,
        "minimal_matmul_strided_reduce_scatter_async",
        lambda *a, **k: (calls.append(("mm_rs", a, k)), (_T("mm"), _T("rs")))[1],
    )
    x = _T("attn", shape=(1, 1, 1024, 2048))
    out = operations.apply_output_projection_fused_rs(
        x, SimpleNamespace(o_proj=_T("o_proj", shape=(1, 1, 2048, 6144))), SimpleNamespace(tp_axis=1), ccl
    )
    assert out.name == "rs"
    _, args, kw = calls[-1]
    if precise:
        assert [c[0] for c in calls] == ["mm_rs"]
        assert args[0] is x and not x.freed
        assert kw["compute_kernel_config"] is matmul_compute_config(_Dev()) and kw["dtype"] == ttnn.bfloat16
    else:
        # The bf8 cast, LoFi with fp32 accumulation, and the output in the input's dtype (bf8).
        assert [c[0] for c in calls] == ["typecast", "mm_rs"] and args[0].name == "typecast" and args[0].freed
        assert kw["compute_kernel_config"].math_fidelity == ttnn.MathFidelity.LoFi and kw["dtype"] is None


def test_qk_norm(monkeypatch):
    calls = _recorder(monkeypatch, "rms_norm")
    operations.apply_qk_norm_per_head(_T("q", shape=(1, 16, 1024, 128)), _T("g"), 1e-6)
    assert calls[0][2]["compute_kernel_config"] is rms_norm_compute_config(_Dev())


def test_index_projections(monkeypatch):
    calls = _recorder(monkeypatch, "linear")
    monkeypatch.setattr(msa, "_split_index_heads", lambda t, d: t)
    monkeypatch.setattr(msa, "apply_rope", lambda t, *a, **k: t)
    norms = []
    monkeypatch.setattr(msa, "apply_qk_norm_per_head", lambda t, w, eps: norms.append(w) or t)
    w = SimpleNamespace(index_q_proj="wq", index_k_proj="wk", index_q_norm="nq", index_k_norm="nk")
    msa.index_branch_forward(_T("x"), w, None, None, index_dim=128, rms_norm_eps=1e-6)
    assert [c[1][1] for c in calls] == ["wq", "wk"] and norms == ["nq", "nk"]
    assert all(c[2]["compute_kernel_config"] is matmul_compute_config(_Dev()) for c in calls)


def _dense_mlp(monkeypatch):
    mlp = object.__new__(dense_mlp.DenseMLP)
    mlp.__dict__.update(
        mesh_device=_Dev(), gate_proj=_T("g"), up_proj=_T("u"), down_proj=_T("d"), swiglu_cfg=None, hidden_size=6144
    )
    monkeypatch.setattr(dense_mlp, "swiglu", lambda g, u, cfg: _T("act"))
    return mlp


def test_dense_mlp_precision(monkeypatch):
    calls = _recorder(monkeypatch, "linear")
    _dense_mlp(monkeypatch).partial(_T("x"))
    assert len(calls) == 3
    for _, _, kw in calls:
        assert kw["compute_kernel_config"] is matmul_compute_config(_Dev()) and kw["dtype"] == ttnn.bfloat16


def _norm(distributed):
    n = object.__new__(rms_norm.RMSNorm)
    n.__dict__.update(
        is_distributed=distributed,
        tt_weight=_T("gain"),
        eps=1e-6,
        compute_config=rms_norm_compute_config(_Dev()),
        mesh_device=_Dev(),
    )
    return n


def test_rms_norm_single_pass(monkeypatch):
    calls = _recorder(monkeypatch, "rms_norm")
    _norm(False).forward(_T("x"))
    assert calls[0][2]["compute_kernel_config"] is rms_norm_compute_config(_Dev())


@pytest.mark.parametrize("precise", [True, False], ids=["precise", "off"])
def test_rms_norm_distributed(monkeypatch, precise):
    monkeypatch.setenv(PRECISE_NORMS_ENV, "1" if precise else "0")
    calls = _recorder(monkeypatch, "rms_norm_pre_all_gather", "rms_norm_post_all_gather", "deallocate")
    n = _norm(True)
    n._gather_stats = lambda t, mc=None: t
    n.forward(_T("x", shape=(1, 1, 1024, 1536)))
    pre, post = (c for c in calls if c[0] != "deallocate")
    # With precise norms the per-column sum(x^2) is gathered fp32.
    assert pre[2]["dtype"] == (ttnn.float32 if precise else ttnn.bfloat16)
    for c in (pre, post):
        assert c[2]["compute_kernel_config"] is rms_norm_compute_config(_Dev())
    assert post[2]["dtype"] == ttnn.bfloat16


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bf8"])
def test_add_residual_stays_bf16(monkeypatch, dtype):
    calls = _recorder(monkeypatch, "add")
    residual, delta = _T("residual"), _T("delta", dtype=dtype)
    layer.add_residual(residual, delta)
    (_, args, kw) = calls[0]
    assert args == (residual, delta)
    if dtype == ttnn.bfloat16:
        assert kw == {"output_tensor": delta} and not delta.freed
    else:
        assert kw == {"dtype": ttnn.bfloat16} and delta.freed
