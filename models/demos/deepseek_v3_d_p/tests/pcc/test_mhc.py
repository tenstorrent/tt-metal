# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""PCC: device mHC (models/demos/deepseek_v3_d_p/tt/mhc/tt_mhc.py) vs the pure-torch ground
truth (models/demos/deepseek_v3_d_p/reference/mhc/mhc_reference.py).

Each piece is checked independently so a failure localises immediately:
    expand | project | hc_pre | hc_post | head | the wrapped sublayer, incl. real F.

Precision note. Everything mHC-specific -- the Sinkhorn parametrization and the stream mixing
-- matches fp32 torch to ~1e-7 PCC. The one lossy step is the projection matmul
mixes = RMSNorm(X) @ P: at the model width n*C = 28672 the TT fp32 matmul tops out at ~0.9989
PCC vs fp32 torch (HiFi4 + fp32 accumulation is already max fidelity -- this is the hardware,
not this code). In the real model that error is squashed by the sigmoid and the small init
a_res~0.01, so end-to-end pieces are checked at C7168 with that init and at C256 with an
aggressive a_res=1.0, isolating the projection-matmul variable from the mHC math. The
Sinkhorn's own robustness to large logits is covered by the op's nightly test.
"""

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from loguru import logger
from safetensors import safe_open

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.deepseek_v3.utils.test_utils import load_state_dict
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.reference.mhc.mhc_reference import (
    MHCConfig,
    MHCHead,
    MHCWrap,
    mhc_expand,
    parametrize,
    sinkhorn_knopp,
)
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.operator_shapes import ProShape
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import TtMHCHead, TtMHCWrap, mhc_collapse
from models.demos.deepseek_v3_d_p.tt.mhc.tt_mhc import mhc_expand as tt_mhc_expand
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

PCC = 0.999
PCC_PROJ = 0.998  # TT fp32-matmul ceiling at reduction depth n*C=28672 (see module docstring)

_E2E = [(256, 1.0), (7168, 0.01)]
_E2E_IDS = ["C256-s1.0", "C7168-s0.01"]


def _check(name, ref, dev, pcc=PCC):
    ref = ref.float().flatten()
    dev = dev.float().flatten()
    md = (ref - dev).abs().max().item()
    passed, val = comp_pcc(ref, dev, pcc)
    logger.info(f"{name}: pcc={val} | max|Δ|={md:.2e}")
    assert passed, f"{name}: pcc={val} | max|Δ|={md:.2e} (threshold {pcc})"


def _params(cfg, scale_val, seed):
    """Shared trainable params for reference and device."""
    g = torch.Generator().manual_seed(seed)
    fn = torch.randn(cfg.mix_hc, cfg.n * cfg.dim, generator=g) * 0.02
    base = torch.randn(cfg.mix_hc, generator=g)  # non-zero to exercise the biases
    scale = torch.full((3,), float(scale_val))
    return fn, base, scale


def _ref_wrap(cfg, fn, base, scale):
    wrap = MHCWrap(cfg, constraint="sinkhorn")
    wrap.fn.data, wrap.base.data, wrap.scale.data = fn, base, scale
    return wrap


def _up(device, t):
    return ttnn.from_torch(t.float().contiguous(), layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.float32)


def _up_x(device, x):
    """Reference stream tensor [1,T,n,C] -> the device packing [1,1,T,n*C].

    Row-major identical, so every output below still compares element for element flattened.
    """
    _, T, n, C = x.shape
    return _up(device, x.reshape(1, 1, T, n * C))


@pytest.mark.parametrize("T", [1, 32], ids=["T1", "T32"])
def test_mhc_expand(device, T):
    torch.manual_seed(0)
    C, n = 256, 4
    h = torch.randn(1, 1, T, C)
    r_out = mhc_expand(h.reshape(1, T, C), n)  # [1,T,n,C]
    d_out = ttnn.to_torch(tt_mhc_expand(_up(device, h), n))  # [1,1,T,n*C], same order flattened
    _check("expand", r_out, d_out)


@pytest.mark.parametrize("T", [1, 32], ids=["T1", "T32"])
@pytest.mark.parametrize("C", [256, 7168], ids=["C256", "C7168"])
def test_project(device, T, C):
    torch.manual_seed(0)
    cfg = MHCConfig(dim=C, n=4)
    fn, base, scale = _params(cfg, 1.0, seed=2)
    x = torch.randn(1, T, cfg.n, C)

    xf = x.reshape(T, cfg.n * C).float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + cfg.norm_eps)
    r_mixes = (F.linear(xf, fn) * rsqrt).reshape(1, 1, T, cfg.mix_hc)

    d_mixes = TtMHCWrap(device, cfg, fn, base, scale).project(_up_x(device, x))
    _check("mixes", r_mixes, ttnn.to_torch(d_mixes), PCC_PROJ)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (4, 2),
            fabric2d_device_params(fabric_payload_size=ProShape.FABRIC_PAYLOAD_SIZE),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 2), topology="mesh-4x2"),
            id="fabric2d-mesh-4x2",
        ),
        pytest.param(
            (8, 4),
            torus_xy_device_params(fabric_payload_size=ProShape.FABRIC_PAYLOAD_SIZE),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("T", [32], ids=["T32"])
@pytest.mark.parametrize("C", [256, 7168], ids=["C256", "C7168"])
def test_project_tp_sharded(mesh_device, device_params, T, C):
    """The same projection with the hidden split across the TP axis: each chip's matmul is a
    partial inner product and its squares a partial sum, and both are all-reduced."""
    torch.manual_seed(0)
    cfg = MHCConfig(dim=C, n=4)
    fn, base, scale = _params(cfg, 1.0, seed=2)
    x = torch.randn(1, T, cfg.n, C)

    xf = x.reshape(T, cfg.n * C).float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + cfg.norm_eps)
    r_mixes = (F.linear(xf, fn) * rsqrt).reshape(1, 1, T, cfg.mix_hc)

    # The TP split cuts the last dim contiguously, so the columns are reordered chip-major-then-
    # stream to give each chip its own hidden slice of every stream.
    tp = mesh_device.shape[1]
    packed = x.reshape(1, T, cfg.n, tp, C // tp).permute(0, 1, 3, 2, 4).reshape(1, 1, T, cfg.n * C)
    x_tt = ttnn.from_torch(
        packed.contiguous(),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.float32,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(None, 3)),
    )

    wrap = TtMHCWrap(
        mesh_device,
        cfg,
        fn,
        base,
        scale,
        tp_axis=1,
        topology=per_axis_topology(device_params["fabric_config"])[1],
    )
    # The all-reduce leaves the result on every chip, so replica 0 is the whole answer.
    d_mixes = ttnn.to_torch(wrap.project(x_tt), mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))[0:1]
    _check(f"mixes-tp C={C}", r_mixes, d_mixes)
    # PCC is scale-invariant, so it cannot see a wrong RMS divisor: a chip-local width would land
    # here at 0.5. The bound is the device rsqrt's bias, which is 0.9990 on one chip too.
    ratio = (d_mixes.float().norm() / r_mixes.float().norm()).item()
    assert abs(ratio - 1.0) < 5e-3, f"scale drift {ratio:.6f}: the RMS divisor must be the global width"


@pytest.mark.parametrize("T", [1, 32], ids=["T1", "T32"])
@pytest.mark.parametrize("C, scale_val", _E2E, ids=_E2E_IDS)
def test_hc_pre(device, T, C, scale_val):
    torch.manual_seed(0)
    cfg = MHCConfig(dim=C, n=4)
    fn, base, scale = _params(cfg, scale_val, seed=3)
    x = torch.randn(1, T, cfg.n, C)

    r_y, r_post, r_comb = _ref_wrap(cfg, fn, base, scale).hc_pre(x)  # [1,T,C], [1,T,n], [1,T,n,n]

    d_y, d_post, d_comb = TtMHCWrap(device, cfg, fn, base, scale).hc_pre(_up_x(device, x))
    _check("y", r_y, ttnn.to_torch(d_y))
    _check("post", r_post, ttnn.to_torch(d_post))
    _check("comb", r_comb, ttnn.to_torch(d_comb))


@pytest.mark.parametrize("T", [1, 32], ids=["T1", "T32"])
@pytest.mark.parametrize("C", [256, 7168], ids=["C256", "C7168"])
def test_hc_post(device, T, C):
    torch.manual_seed(0)
    cfg = MHCConfig(dim=C, n=4)
    fn, base, scale = _params(cfg, 1.0, seed=4)
    x = torch.randn(1, T, cfg.n, C)
    f_out = torch.randn(1, T, C)
    post = 2 * torch.sigmoid(torch.randn(1, T, cfg.n))
    comb = sinkhorn_knopp(torch.randn(1, T, cfg.n, cfg.n), cfg.sinkhorn_iters, cfg.eps)

    r_out = _ref_wrap(cfg, fn, base, scale).hc_post(f_out, x, post, comb)  # [1,T,n,C]

    d_out = TtMHCWrap(device, cfg, fn, base, scale).hc_post(
        _up(device, f_out.reshape(1, 1, T, C)),
        _up_x(device, x),
        _up(device, post.reshape(1, 1, T, cfg.n)),
        _up(device, comb.reshape(1, 1, T, cfg.n * cfg.n)),
    )
    _check("out", r_out, ttnn.to_torch(d_out))


@pytest.mark.parametrize("T", [1, 32], ids=["T1", "T32"])
@pytest.mark.parametrize("C", [256, 7168], ids=["C256", "C7168"])
def test_hc_head(device, T, C):
    torch.manual_seed(0)
    cfg = MHCConfig(dim=C, n=4)
    g = torch.Generator().manual_seed(5)
    fn = torch.randn(cfg.n, cfg.n * C, generator=g) * 0.02
    base = torch.randn(cfg.n, generator=g)
    scale = torch.full((1,), 0.01)
    x = torch.randn(1, T, cfg.n, C)

    head = MHCHead(cfg)
    head.fn.data, head.base.data, head.scale.data = fn, base, scale
    r_y = head(x)  # [1,T,C]

    d_y = TtMHCHead(device, cfg, fn, base, scale)(_up_x(device, x))
    _check("head_y", r_y, ttnn.to_torch(d_y))


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (4, 2),
            fabric2d_device_params(fabric_payload_size=ProShape.FABRIC_PAYLOAD_SIZE),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 2), topology="mesh-4x2"),
            id="fabric2d-mesh-4x2",
        ),
        pytest.param(
            (8, 4),
            torus_xy_device_params(fabric_payload_size=ProShape.FABRIC_PAYLOAD_SIZE),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("T", [32], ids=["T32"])
@pytest.mark.parametrize("C", [4096, 7168], ids=["C4096", "C7168"])
def test_hc_head_tp_sharded(mesh_device, device_params, T, C):
    """The head with the hidden split across the TP axis: the mixes are all-reduced, the weighted
    sum stays per chip, so each chip ends with its own hidden slice of the collapsed stream."""
    torch.manual_seed(0)
    cfg = MHCConfig(dim=C, n=4)
    g = torch.Generator().manual_seed(5)
    fn = torch.randn(cfg.n, cfg.n * C, generator=g) * 0.02
    base = torch.randn(cfg.n, generator=g)
    # A unit scale, so the projection is most of each sigmoid's argument and a wrong reduction shows.
    scale = torch.full((1,), 1.0)
    x = torch.randn(1, T, cfg.n, C)

    head = MHCHead(cfg)
    head.fn.data, head.base.data, head.scale.data = fn, base, scale
    r_y = head(x)  # [1,T,C]

    tp = mesh_device.shape[1]
    ms = tuple(mesh_device.shape)
    packed = x.reshape(1, T, cfg.n, tp, C // tp).permute(0, 1, 3, 2, 4).reshape(1, 1, T, cfg.n * C)
    x_tt = ttnn.from_torch(
        packed.contiguous(),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.float32,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=ms, dims=(None, 3)),
    )
    tt_head = TtMHCHead(
        mesh_device,
        cfg,
        fn,
        base,
        scale,
        tp_axis=1,
        topology=per_axis_topology(device_params["fabric_config"])[1],
    )
    # Replicated over the SP axis, sharded over TP: row 0 of the mesh holds the whole answer.
    d_y = ttnn.to_torch(tt_head(x_tt), mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=ms, dims=(0, 3)))
    _check(f"head_y-tp C={C}", r_y, d_y[0:1].reshape(1, T, C))


@pytest.mark.parametrize("T", [1, 32], ids=["T1", "T32"])
@pytest.mark.parametrize("C, scale_val", _E2E, ids=_E2E_IDS)
@pytest.mark.parametrize("f_kind", ["identity", "linear"])
def test_mhc_wrap(device, T, C, scale_val, f_kind):
    """expand -> hc_pre -> F -> hc_post, device vs reference."""
    torch.manual_seed(0)
    cfg = MHCConfig(dim=C, n=4)
    fn, base, scale = _params(cfg, scale_val, seed=7)
    x = torch.randn(1, T, cfg.n, C)

    if f_kind == "identity":  # isolates the mHC wiring from F's own arithmetic
        ref_f = dev_f = lambda z: z
    else:
        w = torch.randn(C, C, generator=torch.Generator().manual_seed(8)) * 0.02
        ref_f = lambda z: F.linear(z, w)  # z @ w.T
        w_t_tt = _up(device, w.t())
        dev_f = lambda z: ttnn.matmul(z, w_t_tt)

    ref_out = _ref_wrap(cfg, fn, base, scale)(x, ref_f)  # [1,T,n,C]
    d_out = ttnn.to_torch(TtMHCWrap(device, cfg, fn, base, scale)(_up_x(device, x), dev_f))
    _check(f"wrap[{f_kind}] C={C} T={T}", ref_out, d_out)


# ---- real sublayers F (issue #40726 acceptance: "Attention, MLP") ----
# Small C so F's own matmuls stay fp32-precise, isolating the mHC wiring.
def _mlp_fns(device, C, H, seed):
    """SwiGLU FFN: down(silu(gate(z)) * up(z))."""
    g = torch.Generator().manual_seed(seed)
    Wg, Wu, Wd = (
        torch.randn(C, H, generator=g) * 0.03,
        torch.randn(C, H, generator=g) * 0.03,
        torch.randn(H, C, generator=g) * 0.03,
    )
    ref = lambda z: (F.silu(z @ Wg) * (z @ Wu)) @ Wd
    Wg_t, Wu_t, Wd_t = _up(device, Wg), _up(device, Wu), _up(device, Wd)
    dev = lambda z: ttnn.matmul(ttnn.mul(ttnn.silu(ttnn.matmul(z, Wg_t)), ttnn.matmul(z, Wu_t)), Wd_t)
    return ref, dev


def _attn_fns(device, C, seed):
    """Single-head non-causal self-attention over the sequence."""
    g = torch.Generator().manual_seed(seed)
    Wq, Wk, Wv, Wo = (torch.randn(C, C, generator=g) * 0.03 for _ in range(4))
    s = 1.0 / (C**0.5)

    def ref(z):  # [1,T,C]
        q, k, v = z @ Wq, z @ Wk, z @ Wv
        return (torch.softmax((q @ k.transpose(-2, -1)) * s, dim=-1) @ v) @ Wo

    Wq_t, Wk_t, Wv_t, Wo_t = _up(device, Wq), _up(device, Wk), _up(device, Wv), _up(device, Wo)

    def dev(z):  # [1,1,T,C] -- the packed layout hands F the shape it already wants
        q, k, v = ttnn.matmul(z, Wq_t), ttnn.matmul(z, Wk_t), ttnn.matmul(z, Wv_t)
        scores = ttnn.softmax(ttnn.mul(ttnn.matmul(q, ttnn.transpose(k, -2, -1)), s), dim=-1)
        return ttnn.matmul(ttnn.matmul(scores, v), Wo_t)

    return ref, dev


@pytest.mark.parametrize("T", [1, 32], ids=["T1", "T32"])
@pytest.mark.parametrize("f_kind", ["mlp", "attn"])
def test_mhc_wrap_real_sublayer(device, T, f_kind):
    torch.manual_seed(0)
    C = 256
    cfg = MHCConfig(dim=C, n=4)
    fn, base, scale = _params(cfg, 0.5, seed=7)
    x = torch.randn(1, T, cfg.n, C)

    if f_kind == "mlp":
        ref_f, dev_f = _mlp_fns(device, C, 2 * C, seed=8)
    else:
        if T == 1:
            pytest.skip("attention over a length-1 sequence is trivial")
        ref_f, dev_f = _attn_fns(device, C, seed=8)

    ref_out = _ref_wrap(cfg, fn, base, scale)(x, ref_f)
    d_out = ttnn.to_torch(TtMHCWrap(device, cfg, fn, base, scale)(_up_x(device, x), dev_f))
    _check(f"wrap-real[{f_kind}] T={T}", ref_out, d_out)


def _v41_check(name, expected, actual):
    # Blackhole (2026-12-16), one pass of both tests below: 32 synthetic
    # and 160 native s56320_c5120 chunk_10 tokens, 22 checks. Minimum PCC 0.999997,
    # maximum NRMSE 0.002842. Transposing comb gives 0.0275/0.0368 NRMSE on the
    # real attention/FFN streams, so the 0.02 limit catches both orientation errors.
    assert_accurate(
        expected.reshape(1, 1, expected.shape[0], -1),
        ttnn.to_torch(actual),
        name=name,
        pcc_threshold=PCC,
        nrmse_threshold=0.02,
    )


def test_v41_pre_handoff(device, expect_error):
    """Current pre goes to the next sublayer. comb[input, output] mixes the original streams."""
    cfg = MHCConfig(dim=5120, norm_eps=1e-20)
    g = torch.Generator().manual_seed(41)
    # Small inputs distinguish Flash's RMS epsilon from the V4 Pro default.
    x = torch.randn(32, cfg.n, cfg.dim, generator=g) * 1e-4
    pre = torch.rand(32, cfg.n, generator=g)
    streams, carry = _up_x(device, x[None]), _up(device, pre[None, None])
    for step, seed in (("attn", 10), ("ffn", 20)):
        fn, base, scale = _params(cfg, 0.1, seed)
        wrap = TtMHCWrap(device, cfg, fn, base, scale)
        flat = x.flatten(1)
        logits = F.linear(F.rms_norm(flat, (flat.shape[-1],), eps=cfg.norm_eps), fn)
        next_pre, post, comb = parametrize(logits, scale, base, cfg)
        collapsed = torch.einsum("ti,tih->th", pre, x)
        _v41_check(f"{step}.terminal", collapsed, mhc_collapse(streams, carry, cfg.n))
        x = torch.einsum("tij,tih->tjh", comb, x) - post.unsqueeze(-1) * collapsed.unsqueeze(1)
        pre = next_pre
        for name, ref, got in zip(("pre", "post", "comb"), (pre, post, comb), wrap.hc_mixes(streams)):
            _v41_check(f"{step}.{name}", ref, got)
        streams, carry = wrap.forward_with_pre(streams, carry, ttnn.neg)
        _v41_check(f"{step}.streams", x, streams)
        _v41_check(f"{step}.carry", pre, carry)
    with expect_error(ValueError, "one pre coefficient"):
        wrap.forward_with_pre(streams, streams, lambda h: h)

    wrong = _up(device, torch.ones(1, 1, 32, 2))
    with expect_error(ValueError, "one pre coefficient"):
        wrap.forward_with_pre(streams, wrong, ttnn.neg)
    with expect_error(ValueError, "one pre coefficient"):
        mhc_collapse(streams, wrong, cfg.n)


@pytest.mark.parametrize("fused", [False, True], ids=["separate", "fused"])
def test_v41_trace_handoff(device, fused):
    """Rebind every operand on a cache hit, then replay against two different payloads."""
    cfg = MHCConfig(dim=5120, norm_eps=1e-20)
    rng = torch.Generator().manual_seed(41)

    def make(seed):
        wrap = TtMHCWrap(device, cfg, *_params(cfg, 0.1, seed))
        x = _up(device, torch.randn(1, 1, 160, cfg.n * cfg.dim, generator=rng))
        pre = _up(device, torch.rand(1, 1, 160, cfg.n, generator=rng))
        return wrap, x, pre

    first = make(10)
    second = make(20)
    gamma = ttnn.from_torch(torch.ones(1, 1, 1, cfg.dim, dtype=torch.bfloat16), device=device, layout=ttnn.TILE_LAYOUT)

    def step(args):
        wrap, x, pre = args
        if not fused:
            return wrap.forward_with_pre(x, pre, ttnn.neg)
        h = ttnn.typecast(ttnn.neg(mhc_collapse(x, pre, cfg.n)), ttnn.bfloat16)
        updated, normalized, mixes = wrap.post_norm(x, h, wrap.hc_mixes(x), gamma)
        return updated, normalized, *wrap.split_sinkhorn(mixes)

    def host(output):
        return [ttnn.to_torch(t) for t in output]

    a, b = host(step(first)), host(step(second))
    rebound = host(step((first[0], *second[1:])))
    # Hold one side constant in each comparison to catch stale weights and inputs independently.
    for reference in (a, b):
        for x, y in zip(reference, rebound, strict=True):
            assert not torch.equal(x, y)
    # Keep both input sets alive. Warm both copy programs before capture so
    # their persistent cache buffers cannot overlap trace scratch.
    inputs = [ttnn.empty_like(t) for t in first[1:]]

    def load(payload):
        for src, dst in zip(payload[1:], inputs, strict=True):
            ttnn.copy(src, dst)

    load(first)
    with TracedStep(device, lambda: step((first[0], *inputs))) as trace:
        trace.capture()
        for payload in (first, second):
            if payload is second:
                load(second)
            expected = a if payload is first else rebound
            for _ in range(3):
                trace.replay()
                for name, ref, got in zip(
                    (("streams", "normalized", "pre", "post", "comb") if fused else ("streams", "carry")),
                    expected,
                    host(trace.output),
                    strict=True,
                ):
                    assert_equal(ref, got, name=name, bitwise=True)


def test_v41_checkpoint_handoff(device):
    """Replay a native FP32 layer-1 dump from Frozen, substituting only the attention/MLP outputs."""
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK to a native chunk directory and DSV41_HF to the checkpoint")
    hf = Path(os.environ["DSV41_HF"])
    checkpoint = FlashCheckpoint(hf)
    checkpoint.verify_revision()
    text = checkpoint.text
    cfg = MHCConfig(
        dim=text["hidden_size"],
        n=text["hc_mult"],
        sinkhorn_iters=text["hc_sinkhorn_iters"],
        eps=text["hc_eps"],
        norm_eps=text["rms_norm_eps"],
    )
    weights = load_state_dict(hf, "layers.1")
    with safe_open(Path(os.environ["DSV41_GOLDEN_CHUNK"]) / "layer_01.safetensors", framework="pt") as taps:

        def rows(key):
            return taps.get_slice(key)[:160].float()  # Five tiles from one 5120-token chunk.

        x, pre = rows("x").split([cfg.n * cfg.dim, cfg.n], dim=-1)
        streams, carry = _up(device, x[None, None]), _up(device, pre[None, None])

        def wrap(step):
            return TtMHCWrap(device, cfg, *(weights[f"hc_{step}_{k}"] for k in ("fn", "base", "scale")))

        def bf16(t):
            return ttnn.from_torch(t.bfloat16().reshape(1, 1, -1, cfg.dim), device=device, layout=ttnn.TILE_LAYOUT)

        def check(step, coefficients, updated, residual):
            refs = rows(f"{step}_hc").split([cfg.n, cfg.n, cfg.n**2], dim=-1)
            for name, ref, got in zip(("pre", "post", "comb"), refs, coefficients, strict=True):
                _v41_check(f"{step}.{name}", ref, got)
            _v41_check(f"{step}.streams", rows(residual)[:, : cfg.n * cfg.dim], updated)

        _v41_check("attn.collapse", rows("attn_in"), mhc_collapse(streams, carry, cfg.n))
        attn = wrap("attn").hc_mixes(streams)
        ffn = wrap("ffn")
        streams, normalized, mixes = ffn.post_norm(
            streams, bf16(rows("attn_out")), attn, bf16(weights["ffn_norm.weight"])
        )
        check("attn", attn, streams, "h_mid")
        _v41_check("ffn.collapse", rows("ffn_in"), mhc_collapse(streams, attn[0], cfg.n))
        _v41_check("ffn.norm", rows("ffn_norm").bfloat16(), normalized)
        coefficients = ffn.split_sinkhorn(mixes)
        _, post, comb = coefficients
        streams = ttnn.experimental.deepseek_prefill.mhc_post_mix(
            streams, _up(device, rows("mlp_out")[None, None]), post, comb
        )
        check("ffn", coefficients, streams, "out")
