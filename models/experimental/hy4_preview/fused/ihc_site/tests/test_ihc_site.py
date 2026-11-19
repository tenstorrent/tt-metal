# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The fused iHC site (fused/ihc_site/op.py) on one chip against reference/ihc.py and against the ttnn form
(tt/ihc.py, tt/norm.py) on the same inputs.

On the mock Galaxy (HY4_MOCK=1) every case builds its programs, compiles the kernels and checks CB / L1 /
kernel sizes; nothing runs and nothing is compared. On the board, smallest first:

    run_in_ktree.sh mk2_probe   <this file> -k test_probe_lanes
    run_in_ktree.sh mk2_small   <this file> -k "C256 and K1"
    run_in_ktree.sh mk2_site    <this file> -k "test_pre or test_post or test_post_pre or test_layers"
    run_in_ktree.sh mk2_latency <this file> -k test_latency

Log lines start with HY4_IHC_SITE. Thresholds: PCC >= 0.999 on every output (tests/test_ihc.py's), and the bound
tests/test_norm.py puts on an fp32 norm, 1e-5 relative, on the statistic 1 / RMS(y).
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.ihc_site import layout
from models.experimental.hy4_preview.fused.ihc_site.op import (
    IhcSite,
    detect_lanes,
    golden_post,
    golden_pre,
    probe_pages,
)
from models.experimental.hy4_preview.reference.ihc import IHCConfig
from models.experimental.hy4_preview.tests.common import hy4_tensors, pcc
from models.experimental.hy4_preview.tt.common import MeshPlan
from models.experimental.hy4_preview.tt.ihc import TtIHCWrap
from models.experimental.hy4_preview.tt.norm import TtRMSNorm

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
PCC = 0.999
STAT_BOUND = 1e-5
C_HY4 = IHCConfig().dim
TRACE_REGION_BYTES = 8 << 20

# One device for the whole module (every case is one chip; the latency cases need the trace region).
pytestmark = pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_BYTES})

_LANES = {}


def _lanes(device) -> str:
    """The SFPU lane layout measured on this device (once per run): the first program a run executes is the probe."""
    if "lanes" not in _LANES:
        _LANES["lanes"] = detect_lanes(device)
        logger.info(f"HY4_IHC_SITE SFPU lanes on this device: {_LANES['lanes']}")
    return _LANES["lanes"]


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).float()


def _random_params(cfg, scale_val, seed):
    """tests/test_ihc.py's random parameters; fn rounded to BF16, the dtype the site keeps it in (and the
    checkpoint's)."""
    g = torch.Generator().manual_seed(seed)
    fn = _bf16(torch.randn(cfg.mix_hc, cfg.n * cfg.dim, generator=g) * 0.02)
    base = torch.randn(cfg.mix_hc, generator=g)
    scale = torch.tensor([float(scale_val), 0.5 * float(scale_val)])
    return fn, base, scale


def _checkpoint_params(layer, site):
    prefix = f"model.layers.{layer}.{site}.hc_pre."
    return hy4_tensors([prefix + "hc_fn", prefix + "hc_base", prefix + "hc_scale"])


def _params(cfg, weights, seed):
    if weights == "random":
        return _random_params(cfg, 0.01 if cfg.dim == C_HY4 else 1.0, seed)
    layer, site = weights
    return _checkpoint_params(layer, site)


def _report(name, ref, dev, threshold=PCC):
    """PCC and max abs error of one output; returns the line's numbers."""
    score = pcc(ref, dev)
    err = (ref.double() - dev.double()).abs().max().item()
    logger.info(f"HY4_IHC_SITE {name}: pcc={score:.7f} max_abs={err:.3e}")
    assert score >= threshold, f"{name}: pcc={score:.7f} max_abs={err:.3e} (threshold {threshold})"
    return score, err


def _rel(name, ref, dev, bound):
    err = ((dev.double() - ref.double()).abs() / ref.double().abs()).max().item()
    logger.info(f"HY4_IHC_SITE {name}: max_rel={err:.3e} (bound {bound:.0e})")
    assert err <= bound, f"{name}: max relative error {err:.3e} > {bound:.0e}"
    return err


# ---------------------------------------------------------------------------------------------
# What the SFPU delivers in fp32: the mixes replayed on the host with one fp32 rounding per multiply-add
# ---------------------------------------------------------------------------------------------
def _round32(v: torch.Tensor, mode: str) -> torch.Tensor:
    """A float64 value to fp32: to nearest even, or truncated towards zero."""
    f = v.float()
    if mode == "nearest":
        return f
    over = f.double().abs() > v.abs()
    return torch.where(over, torch.nextafter(f, torch.zeros_like(f)), f)


def _mad32(a, b, c, mode):
    """a * b + c with one rounding (the product of two fp32 values is exact in float64)."""
    return _round32(a.double() * b.double() + c.double(), mode)


def _ulps(ref: torch.Tensor, dev: torch.Tensor):
    """(fraction of bit-equal values, largest difference in fp32 ulps of the reference)."""
    ulp = (torch.nextafter(ref.abs(), torch.full_like(ref, float("inf"))) - ref.abs()).double()
    diff = (dev.double() - ref.double()).abs() / ulp
    return (dev == ref).float().mean().item(), diff.max().item()


def _sfpu_model_mix(x, pre, mode):
    """y = ((x0 c0 + x1 c1) + x2 c2) + x3 c3 as the mix sweep issues it: a multiply, then three multiply-adds."""
    c = pre.float().unsqueeze(-1)  # [T, 4, 1]
    y = _round32(x[:, 0].double() * c[:, 0].double(), mode)
    for j in range(1, 4):
        y = _mad32(x[:, j], c[:, j], y, mode)
    return y


def _sfpu_model_post(x, f, post, mode):
    """x_j + post_j * F: one multiply-add per value."""
    return _mad32(f.float().unsqueeze(1), post.float().unsqueeze(-1), x.float(), mode)


def _report_sfpu(tag, dev, model):
    """Which rounding the SFPU multiply-add applies: the device against both host models."""
    found = {mode: _ulps(model(mode), dev) for mode in ("nearest", "truncate")}
    logger.info(
        f"HY4_IHC_SITE {tag} SFPU vs fp32 model: "
        + ", ".join(f"{mode}: {100 * eq:.2f}% bit-equal, max {ulp:.2f} ulp" for mode, (eq, ulp) in found.items())
    )
    return found


# ---------------------------------------------------------------------------------------------
# The ttnn form of the same stages on the same chip (tt/ihc.py with no hidden split, tt/norm.py)
# ---------------------------------------------------------------------------------------------
class TtForm:
    def __init__(self, device, cfg, fn, base, scale):
        self.plan = MeshPlan(device, hidden_axis=None)
        self.cfg = cfg
        self.wrap = TtIHCWrap(self.plan, cfg, fn, base, scale)
        self.norm = TtRMSNorm(self.plan, torch.ones(cfg.dim), cfg.norm_eps)

    def up(self, t):
        return ttnn.from_torch(
            t.float().contiguous(), layout=ttnn.TILE_LAYOUT, device=self.plan.mesh_device, dtype=ttnn.float32
        )

    def up_x(self, x):  # [T, n, C] -> [1, 1, T, n C]
        return self.up(x.reshape(1, 1, x.shape[0], -1))

    def up_rows(self, v):  # [T, C] -> [1, 1, T, C]
        return self.up(v.reshape(1, 1, *v.shape))

    def pre(self, d_x):
        y, post = self.wrap.hc_pre(d_x)
        return y, post, self.norm.inverse_rms(y)

    def post(self, d_f, d_x, d_post):
        return self.wrap.hc_post(d_f, d_x, d_post)


# ---------------------------------------------------------------------------------------------
# Probe: what an SFPU register holds, the lane rotation, DEST slots 6 / 7, DEST kept across sections
# ---------------------------------------------------------------------------------------------
def test_probe_lanes(device):
    cfg = IHCConfig(dim=128)
    site = IhcSite(device, cfg, num_cores=1)
    page, const = probe_pages()
    out, stat = site.probe(page, const)
    if MOCK:
        return
    face_in, face_out = page[:16, :16], out[:16, :16]
    # unit 0 is stored where it was loaded from: its lane set is the columns that came back unchanged
    same = [c for c in range(16) if torch.equal(face_out[0:4, c], face_in[0:4, c])]
    logger.info(f"HY4_IHC_SITE probe lane set 0 columns: {same}")
    lanes = {tuple(range(8)): "half", tuple(range(0, 16, 2)): "evenodd"}.get(tuple(same))
    assert lanes is not None, f"unit 0 came back on columns {same}"
    logger.info(f"HY4_IHC_SITE probe SFPU lanes: {lanes}")
    a = layout.unit_get(page, 0, lanes)
    assert torch.equal(layout.unit_get(out, 0, lanes), a)
    # the register loaded from unit 1 (stored to unit 2) is the other lane set of the same rows
    assert torch.equal(layout.unit_get(out, 2, lanes), layout.unit_get(page, 1, lanes))
    # rotation: lane l of the rotated register holds lane (l + shift) % 8 of the original
    rot = layout.unit_get(out, 1, lanes)
    shift = [s for s in range(8) if torch.equal(rot, torch.roll(a, -s, dims=1))]
    logger.info(f"HY4_IHC_SITE probe rotate: lane l <- lane (l + {shift}) % 8")
    assert len(shift) == 1 and shift[0] in (1, 7), f"rotation is not by one lane: {shift}"
    hs = layout.unit_get(out, 3, lanes)
    ref = a.double().sum(dim=1, keepdim=True).expand(4, 8)
    err = ((hs.double() - ref).abs() / ref).max().item()
    logger.info(f"HY4_IHC_SITE probe hsum8: max_rel={err:.3e} lanes equal={bool((hs == hs[:, :1]).all())}")
    assert err < 1e-6
    mad = layout.unit_get(out, 4, lanes)
    assert torch.equal(mad, 4.0 * a), "x * 3 + x is exact in fp32"
    assert torch.equal(layout.unit_get(out, 5, lanes), layout.unit_get(const, 0, lanes)), "DEST slot 7"
    rs = layout.unit_get(out, 6, lanes)
    err_rs = ((rs.double() - a.double().rsqrt()).abs() * a.double().sqrt()).max().item()
    sg = layout.unit_get(out, 7, lanes)
    err_sg = (sg.double() - torch.sigmoid(a.double())).abs().max().item()
    logger.info(f"HY4_IHC_SITE probe rsqrt max_rel={err_rs:.3e} sigmoid max_abs={err_sg:.3e}")
    assert err_rs < 1e-5 and err_sg < 1e-6
    assert torch.equal(layout.unit_get(stat, 0, lanes), a), "DEST slot 6 kept across sections"
    assert torch.equal(layout.unit_get(stat, 1, lanes), layout.unit_get(const, 1, lanes)), "DEST slot 7 kept"
    assert lanes == layout.SFPU_LANES, f"layout.SFPU_LANES must be {lanes!r}"


# ---------------------------------------------------------------------------------------------
# pre, post, post + pre against the reference and the ttnn form
# ---------------------------------------------------------------------------------------------
SHAPES = [(256, 1), (256, 2), (C_HY4, 2), (C_HY4, 8), (C_HY4, 16)]
SHAPE_IDS = [f"C{c}-K{k}" for c, k in SHAPES]
WEIGHTS = ["random"] + [(layer, site) for layer in range(6) for site in ("hc_attn_layer", "hc_mlp_layer")]
WEIGHT_IDS = ["random"] + [f"L{layer}-{site[3:-6]}" for layer in range(6) for site in ("hc_attn_layer", "hc_mlp_layer")]


def _cases():
    """(C, K, weights): random weights on every shape, the checkpoint's on the Hy4 width with 8 cores."""
    out, ids = [], []
    for (c, k), sid in zip(SHAPES, SHAPE_IDS):
        for w, wid in zip(WEIGHTS, WEIGHT_IDS):
            if w == "random" or (c == C_HY4 and k == 8):
                out.append((c, k, w))
                ids.append(f"{sid}-{wid}")
    return out, ids


CASES, CASE_IDS = _cases()


def _inputs(cfg, T, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, cfg.n, cfg.dim, generator=g)
    f = torch.randn(T, cfg.dim, generator=g)
    return x, f


@pytest.mark.parametrize("T", [1, 8], ids=["T1", "T8"])
@pytest.mark.parametrize("C, K, weights", CASES, ids=CASE_IDS)
def test_pre(device, C, K, weights, T):
    cfg = IHCConfig(dim=C)
    fn, base, scale = _params(cfg, weights, seed=3)
    x, _ = _inputs(cfg, T, seed=0)
    site = IhcSite(device, cfg, num_cores=K, lanes=_lanes(device))
    params = site.site_params(fn, base, scale)
    d_x = site.streams_to_device(x)
    d_y = site.pre(d_x, params)
    if MOCK:
        return
    r_y, r_pre, r_post, r_stat = golden_pre(cfg, fn, base, scale, x)
    y = site.rows_to_torch(d_y, T)
    pre, post = site.coef_to_torch(T)
    stat = site.stat_to_torch(T)
    tag = f"pre C{C} K{K} T{T} {weights}"
    _report(f"{tag} y vs ref", r_y, y)
    _report(f"{tag} pre vs ref", r_pre, pre) if T > 1 else None
    _report(f"{tag} post vs ref", r_post, post) if T > 1 else None
    logger.info(
        f"HY4_IHC_SITE {tag} coefficients vs ref: max_abs pre={(pre - r_pre).abs().max():.3e} "
        f"post={(post - r_post).abs().max():.3e}"
    )
    _rel(f"{tag} 1/rms(y) vs ref", r_stat, stat, 5e-3)
    # the statistic against the sum of squares of the y the site itself produced: the fp32 norm bound
    _rel(f"{tag} 1/rms(y) vs own y", torch.rsqrt(y.double().pow(2).mean(-1) + cfg.norm_eps), stat, STAT_BOUND)
    # the mix itself, given the coefficients the device computed: fp32 multiply-adds
    _report_sfpu(f"{tag} y", y, lambda mode: _sfpu_model_mix(x, pre, mode))
    assert torch.equal(site.streams_to_torch(d_x, T), x), "pre must leave the streams untouched"
    for core in range(1, K):
        c_pre, c_post = site.coef_to_torch(T, core)
        assert torch.equal(c_pre, pre) and torch.equal(c_post, post), f"core {core} holds other coefficients"
    # the ttnn form on the same inputs
    tt = TtForm(device, cfg, fn, base, scale)
    t_y, t_post, t_stat = tt.pre(tt.up_x(x))
    t_y = ttnn.to_torch(t_y).float()[0, 0]
    t_post = ttnn.to_torch(t_post).float()[0, 0]
    t_stat = ttnn.to_torch(t_stat).float()[0, 0, :, 0]
    _report(f"{tag} y vs ttnn", t_y, y)
    logger.info(
        f"HY4_IHC_SITE {tag} ttnn form vs ref: y pcc={pcc(r_y, t_y):.7f} max_abs={(r_y - t_y).abs().max():.3e} "
        f"post max_abs={(r_post - t_post).abs().max():.3e} "
        f"1/rms max_rel={((t_stat - r_stat).abs() / r_stat).max():.3e}"
    )


@pytest.mark.parametrize("f_dtype", [ttnn.float32, ttnn.bfloat16], ids=["F-fp32", "F-bf16"])
@pytest.mark.parametrize("T", [1, 8], ids=["T1", "T8"])
@pytest.mark.parametrize("C, K", SHAPES, ids=SHAPE_IDS)
def test_post(device, C, K, T, f_dtype):
    cfg = IHCConfig(dim=C)
    x, f = _inputs(cfg, T, seed=4)
    if f_dtype == ttnn.bfloat16:
        f = _bf16(f)
    g = torch.Generator().manual_seed(5)
    pre = torch.sigmoid(torch.randn(T, cfg.n, generator=g)) + cfg.eps
    post = cfg.magnitude * torch.sigmoid(torch.randn(T, cfg.n, generator=g)) + cfg.eps
    site = IhcSite(device, cfg, num_cores=K, f_dtype=f_dtype, lanes=_lanes(device))
    site.coef_to_device(pre, post)
    d_x = site.streams_to_device(x)
    site.post(d_x, site.rows_to_device(f))
    if MOCK:
        return
    out = site.streams_to_torch(d_x, T)
    ref = golden_post(cfg, x, f, post)
    tag = f"post C{C} K{K} T{T}"
    _report(f"{tag} streams vs ref", ref, out)
    _report_sfpu(f"{tag} streams", out, lambda mode: _sfpu_model_post(x, f, post, mode))
    tt = TtForm(device, cfg, *_random_params(cfg, 1.0, seed=3))
    t_out = tt.post(tt.up_rows(f), tt.up_x(x), tt.up(post.reshape(1, 1, T, cfg.n)))
    t_out = ttnn.to_torch(t_out).float()[0, 0].reshape(T, cfg.n, C)
    _report(f"{tag} streams vs ttnn", t_out, out)
    logger.info(f"HY4_IHC_SITE {tag} ttnn form vs ref: max_abs={(ref - t_out).abs().max():.3e}")


@pytest.mark.parametrize("y_dtype", [ttnn.float32, ttnn.bfloat16], ids=["y-fp32", "y-bf16"])
@pytest.mark.parametrize("T", [1, 8], ids=["T1", "T8"])
@pytest.mark.parametrize("C, K, weights", CASES, ids=CASE_IDS)
def test_post_pre(device, C, K, weights, T, y_dtype):
    """post of site a with the coefficients its pre left, then pre of site b, as one program."""
    cfg = IHCConfig(dim=C)
    fn_a, base_a, scale_a = _random_params(cfg, 0.01 if C == C_HY4 else 1.0, seed=11)
    fn_b, base_b, scale_b = _params(cfg, weights, seed=12)
    x, f = _inputs(cfg, T, seed=6)
    site = IhcSite(device, cfg, num_cores=K, y_dtype=y_dtype, lanes=_lanes(device))
    params_a = site.site_params(fn_a, base_a, scale_a)
    params_b = site.site_params(fn_b, base_b, scale_b)
    d_x = site.streams_to_device(x)
    site.pre(d_x, params_a)
    d_y = site.post_pre(d_x, site.rows_to_device(f), params_b)
    if MOCK:
        return
    _, _, r_post_a, _ = golden_pre(cfg, fn_a, base_a, scale_a, x)
    r_x = golden_post(cfg, x, f, r_post_a)
    r_y, r_pre, r_post, r_stat = golden_pre(cfg, fn_b, base_b, scale_b, r_x)
    out = site.streams_to_torch(d_x, T)
    y = site.rows_to_torch(d_y, T)
    pre, post = site.coef_to_torch(T)
    stat = site.stat_to_torch(T)
    tag = f"post_pre C{C} K{K} T{T} {weights} {'bf16' if y_dtype == ttnn.bfloat16 else 'fp32'}"
    _report(f"{tag} streams vs ref", r_x, out)
    _report(f"{tag} y vs ref", r_y, y)
    logger.info(
        f"HY4_IHC_SITE {tag} coefficients vs ref: max_abs pre={(pre - r_pre).abs().max():.3e} "
        f"post={(post - r_post).abs().max():.3e}"
    )
    _rel(f"{tag} 1/rms(y) vs ref", r_stat, stat, 5e-3)
    if y_dtype == ttnn.float32:
        _rel(f"{tag} 1/rms(y) vs own y", torch.rsqrt(y.double().pow(2).mean(-1) + cfg.norm_eps), stat, STAT_BOUND)
    else:
        step = (y - _bf16(r_y)).abs().max().item()
        logger.info(f"HY4_IHC_SITE {tag} y vs BF16(ref y): max_abs={step:.3e}")


# ---------------------------------------------------------------------------------------------
# The one FPU step: the fn projection (19-bit operands, HiFi4, fp32 accumulation)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("width, K", [(256, 1), (C_HY4, 8)], ids=["proj256", f"proj{C_HY4}"])
def test_precision_projection(device, width, K):
    """The normalised mixes, recovered from the device's coefficients with scale 1 and base 0 (pre = sigmoid(m) +
    eps, so m = logit(pre - eps)), against reference/ihc.py; tests/test_ihc.py's bound for the ttnn projection is
    PCC 0.998. The ttnn form's own projection of the same input is logged next to it."""
    cfg = IHCConfig(dim=width)
    T = 8
    g = torch.Generator().manual_seed(31)
    fn = _bf16(torch.randn(cfg.mix_hc, cfg.n * cfg.dim, generator=g) * 0.02)
    base, scale = torch.zeros(cfg.mix_hc), torch.ones(2)
    x = torch.randn(T, cfg.n, cfg.dim, generator=g)
    site = IhcSite(device, cfg, num_cores=K, lanes=_lanes(device))
    site.pre(site.streams_to_device(x), site.site_params(fn, base, scale))
    if MOCK:
        return
    pre, post = site.coef_to_torch(T)
    flat = x.reshape(T, -1).double()
    r_mixes = (flat @ fn.double().t()) * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + cfg.norm_eps)
    mixes = torch.cat([torch.logit(pre.double() - cfg.eps), torch.logit((post.double() - cfg.eps) / cfg.magnitude)], -1)
    score, err = _report(f"projection C{width} K{K} mixes vs ref", r_mixes, mixes, 0.998)
    rel = ((mixes - r_mixes).norm() / r_mixes.norm()).item()
    ratio = (mixes.norm() / r_mixes.norm()).item()
    logger.info(f"HY4_IHC_SITE projection C{width} K{K}: relative error {rel:.3e}, norm ratio {ratio:.6f}")
    tt = TtForm(device, cfg, fn, base, scale)
    t_mixes = ttnn.to_torch(tt.wrap.project(tt.up_x(x))).double()[0, 0]
    logger.info(
        f"HY4_IHC_SITE projection C{width} ttnn form: pcc={pcc(r_mixes, t_mixes):.7f} "
        f"max_abs={(r_mixes - t_mixes).abs().max():.3e} "
        f"relative error {((t_mixes - r_mixes).norm() / r_mixes.norm()).item():.3e} "
        f"norm ratio {(t_mixes.norm() / r_mixes.norm()).item():.6f}"
    )


# ---------------------------------------------------------------------------------------------
# Layers 0-5 of the checkpoint chained through the two fused programs
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [8], ids=["T8"])
def test_layers(device, T):
    """expand -> 6 x (attention site, MLP site) with the checkpoint's iHC parameters; every sublayer is the same
    norm-preserving map applied on the host to the y the device produced, so what accumulates is the site's own
    arithmetic: pre(L0 attn), then post(attn) + pre(MLP) and post(MLP) + pre(next attn) alternating."""
    cfg = IHCConfig()
    K = 8
    site = IhcSite(device, cfg, num_cores=K, lanes=_lanes(device))
    sites = [(layer, s) for layer in range(6) for s in ("hc_attn_layer", "hc_mlp_layer")]
    weights = [_checkpoint_params(layer, s) for layer, s in sites]
    params = [site.site_params(*w) for w in weights]
    g = torch.Generator().manual_seed(21)
    emb = torch.randn(T, cfg.dim, generator=g)
    perm = torch.randperm(cfg.dim, generator=g)
    sub = lambda h: 0.7 * torch.tanh(h[:, perm])  # a fixed sublayer stand-in, applied to the device's own y
    r_x = emb.unsqueeze(1).expand(-1, cfg.n, -1).contiguous()
    d_x = site.streams_to_device(r_x)
    d_y = site.pre(d_x, params[0])
    if MOCK:
        site.post_pre(d_x, site.rows_to_device(emb), params[1])
        return
    for i, (layer, s) in enumerate(sites):
        r_y, _, r_post, r_stat = golden_pre(cfg, *weights[i], r_x)
        y = site.rows_to_torch(d_y, T)
        stat = site.stat_to_torch(T)
        f = sub(y)
        r_x = golden_post(cfg, r_x, sub(r_y), r_post)
        if i + 1 < len(sites):
            d_y = site.post_pre(d_x, site.rows_to_device(f), params[i + 1])
        else:
            site.post(d_x, site.rows_to_device(f))
        out = site.streams_to_torch(d_x, T)
        tag = f"layers L{layer} {s[3:-6]}"
        _report(f"{tag} y vs ref", r_y, y)
        _report(f"{tag} streams vs ref", r_x, out)
        _rel(f"{tag} 1/rms(y) vs ref", r_stat, stat, 5e-3)


# ---------------------------------------------------------------------------------------------
# Traced latency next to the ttnn form of the same stages
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("K", [2, 4, 8, 16], ids=lambda k: f"K{k}")
def test_latency(device, K):
    cfg = IHCConfig()
    T = 8
    fn, base, scale = _random_params(cfg, 0.01, seed=3)
    x, f = _inputs(cfg, T, seed=0)
    site = IhcSite(device, cfg, num_cores=K, lanes=_lanes(device))
    params = site.site_params(fn, base, scale)
    d_x = site.streams_to_device(x)
    d_f = site.rows_to_device(f * 1e-3)  # small, so 20+ replayed post-mixes keep the streams finite
    d_y = site.empty_rows()
    programs = {
        "pre": lambda: site.pre(d_x, params, d_y),
        "post": lambda: site.post(d_x, d_f),
        "post_pre": lambda: site.post_pre(d_x, d_f, params, d_y),
        "pre stop after ss": lambda: site.pre(d_x, params, d_y, stop_after=1),
        "pre stop after project": lambda: site.pre(d_x, params, d_y, stop_after=2),
        "pre stop after param": lambda: site.pre(d_x, params, d_y, stop_after=3),
        "pre stop after mix": lambda: site.pre(d_x, params, d_y, stop_after=4),
    }
    if MOCK:
        for fn_ in programs.values():
            fn_()
        return
    idle = tracing.idle_sync_ms(device)
    logger.info(f"HY4_IHC_SITE latency K{K}: idle synchronize {1e3 * idle:.1f} us")
    for name, run in programs.items():
        t = tracing.traced_ms(device, run)
        logger.info(
            f"HY4_IHC_SITE latency K{K} {name}: {1e3 * t['replay_ms']:.1f} us per replay "
            f"(rounds {[round(1e3 * v, 1) for v in t['rounds_ms']]})"
        )


def test_latency_ttnn_form(device):
    """The ttnn form of the same stages on this one chip (no hidden split, so no collective), 8 rows, traced."""
    cfg = IHCConfig()
    T = 8
    fn, base, scale = _random_params(cfg, 0.01, seed=3)
    x, f = _inputs(cfg, T, seed=0)
    if MOCK:
        return
    tt = TtForm(device, cfg, fn, base, scale)
    d_x, d_f = tt.up_x(x), tt.up_rows(f)
    d_post = tt.up(torch.ones(1, 1, T, cfg.n))
    stages = {
        "pre-mix": lambda: tt.wrap.hc_pre(d_x),
        "post-mix": lambda: tt.wrap.hc_post(d_f, d_x, d_post),
        "norm statistic": lambda: tt.norm.inverse_rms(d_f),
        "norm": lambda: tt.norm(d_f),
    }
    for name, run in stages.items():
        t = tracing.traced_ms(device, run)
        logger.info(f"HY4_IHC_SITE latency ttnn form {name}: {1e3 * t['replay_ms']:.1f} us per replay")
