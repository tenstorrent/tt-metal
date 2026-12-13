# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ttnn.aten_conv2d_nhwc (aten_conv2d's NHWC core as a native C++ operation) against conv2d_nhwc, the Python op it
ports (ttnn/ttnn/operations/aten_conv2d/conv2d_nhwc.py, a generic_op built per call).

Both run the same kernels on the same plan, so at one math fidelity the outputs must be bit-identical:
- the shapes torch-tt on ttnn sends (its 1-D convolutions, _ops_layout._conv1d_nhwc: x [N, 1, L, C] channels-last,
  the weight from aten_conv2d_prepare_weight, the bias from prepare_conv2d_bias): Qwen3.8-27B's GDN short conv
  (depthwise, kernel 4; decode L = 5 without padding, prefill with padding 3) and Whisper's two conv1d (kernel 3,
  padding 1, the second with stride 2), bfloat16 and float32, with and without a bias;
- further cases chosen to take every branch of the NHWC entry's plan (test_cases_cover_the_plan_branches checks that
  on the Python op's descriptor): the tile-direct regime, rowstream, whole-K blocks, the weight multicast with the
  first-fill split, the n-grouped multicast with the shared fill and the progressive window, the injector's weight
  reads, the resident-weight broadcast, several bands, unaligned channels, asymmetric padding, dilation, batch > 1,
  the fused ReLU;
- a repeated call with new tensors is a program-cache hit (only the buffer addresses are patched) and still exact;
- math_fidelity reaches the compute kernel (LoFi differs from HiFi4); the default is HiFi2 for bfloat16 (aten_conv2d's
  native default) and HiFi4 for float32;
- calls outside the native contract are refusals (UnsupportedAxisValue), malformed ones ValueError.
Each output is also checked against torch's conv2d at the pipeline-default tolerances (eval/metrics.py
DEFAULT_TOLERANCES: bfloat16 PCC 0.995 / relative RMS 0.04, float32 0.999 / 0.01).
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
import ttnn

from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.aten_conv2d import conv2d_nhwc_program_descriptor as pd
from ttnn.operations.aten_conv2d.conv2d_nhwc import conv2d_nhwc, default_compute_kernel_config, prepare_conv2d_bias

TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
TOLERANCES = {ttnn.bfloat16: (0.995, 0.04), ttnn.float32: (0.999, 0.01)}
# torch-tt's bfloat16 fidelity (TT_TTNN_FIDELITY), the one the backend passes; float32 runs at the op's HiFi4.
BACKEND_FIDELITY = {ttnn.bfloat16: ttnn.MathFidelity.HiFi3, ttnn.float32: ttnn.MathFidelity.HiFi4}


@dataclass(frozen=True)
class Case:
    name: str
    x: tuple  # (N, H, W, C_in)
    o: int
    k: tuple  # (kh, kw)
    s: tuple = (1, 1)
    p: tuple = (0, 0)  # (h, w) or (top, bottom, left, right)
    d: tuple = (1, 1)
    g: int = 1
    bias: bool = False
    relu: bool = False

    def pad4(self):
        return (self.p[0], self.p[0], self.p[1], self.p[1]) if len(self.p) == 2 else tuple(self.p)

    def __str__(self):
        return self.name


# torch-tt's calls (nm/val/nhwc/capture: every _conv2d_nhwc_core call of Qwen3.8-27B and Whisper large-v3, eager).
BACKEND = [
    Case("gdn_decode", (1, 1, 5, 10240), 10240, (1, 4), g=10240),
    Case("gdn_prefill", (1, 1, 128, 10240), 10240, (1, 4), p=(0, 3), g=10240),
    Case("whisper_conv1", (1, 1, 3000, 128), 1280, (1, 3), p=(0, 1), bias=True),
    Case("whisper_conv2", (1, 1, 3000, 1280), 1280, (1, 3), s=(1, 2), p=(0, 1), bias=True),
]
BACKEND_VARIANTS = [  # the same geometry with the bias flipped
    Case("gdn_decode_bias", (1, 1, 5, 10240), 10240, (1, 4), g=10240, bias=True),
    Case("whisper_conv1_nobias", (1, 1, 3000, 128), 1280, (1, 3), p=(0, 1)),
]
# The plan's other branches (see test_cases_cover_the_plan_branches).
BRANCHES = [
    Case("pointwise_tiles_1d", (1, 1, 256, 256), 512, (1, 1)),
    Case("pointwise_tiles_2d", (2, 16, 64, 128), 96, (1, 1)),
    Case("pointwise_bias_window", (1, 1, 256, 256), 512, (1, 1), bias=True),
    Case("conv3x3_unet", (1, 32, 32, 320), 320, (3, 3), p=(1, 1), bias=True),
    Case("conv3x3_s2_batch", (2, 28, 28, 64), 64, (3, 3), s=(2, 2), p=(1, 1), bias=True),
    Case("conv3x3_wide_ngroup", (1, 16, 16, 1280), 1280, (3, 3), p=(1, 1)),
    Case("conv3x3_small_m_mcast", (1, 8, 8, 512), 512, (3, 3), p=(1, 1)),
    Case("conv3x3_tiny_injector_reads", (1, 4, 4, 128), 256, (3, 3), p=(1, 1)),
    Case("conv1d_dilated", (1, 1, 512, 64), 64, (1, 3), p=(0, 2), d=(1, 2)),
    Case("conv1d_causal_asym", (1, 1, 100, 96), 96, (1, 7), p=(0, 0, 6, 0), bias=True),
    Case("conv1d_grouped", (1, 1, 200, 128), 128, (1, 3), p=(0, 1), g=4),
    Case("conv1d_unaligned", (1, 1, 77, 40), 24, (1, 5), p=(0, 2), bias=True),
    Case("conv1d_cin3", (2, 1, 300, 3), 64, (1, 7), s=(1, 2), p=(0, 3), bias=True),
    Case("conv1d_relu", (1, 1, 300, 256), 256, (1, 3), p=(0, 1), bias=True, relu=True),
    Case("conv2d_asym_kernel", (1, 20, 40, 64), 32, (3, 5), s=(2, 1), p=(1, 2)),
    # a dilated window of a wide input that fits L1 only as a Refinement 7 fallback plan (sparse rows / chunked
    # channels; Panoptic-DeepLab's ASPP: 2048 -> 256 at 32x64, d 6 / 12 / 18)
    Case("conv3x3_dilated_wide_fallback", (1, 16, 32, 2048), 64, (3, 3), p=(6, 6), d=(6, 6), bias=True, relu=True),
    # the fill's edge tile-columns read by face rows (only the window's pixels; the rest untilizes into spill slots):
    # Panoptic-DeepLab's decoder (interior units with both edges, the weight multicast's first-fill split), a width
    # off the tile grid (the right padding re-zeroed after a partial last tile-column), tall resident-weight units
    Case("conv3x3_edges_decoder", (1, 64, 128, 256), 256, (3, 3), p=(1, 1), bias=True, relu=True),
    Case("conv3x3_edges_unaligned_w", (1, 24, 100, 96), 64, (3, 3), p=(1, 1), bias=True),
    Case("conv3x3_edges_tall_units", (1, 128, 256, 64), 64, (3, 3), p=(1, 1), bias=True, relu=True),
]
CASES = BACKEND + BACKEND_VARIANTS + BRANCHES


def _host(t):
    return ttnn.to_torch(t).to(torch.float32)


class Call:
    """One case's tensors, made as torch-tt makes them: x [N, H, W, C] TILE / DRAM interleaved with NaN in its tile
    padding (never data), the weight through aten_conv2d_prepare_weight (its 2-D form [O, I/G * kh * kw]), the bias
    through prepare_conv2d_bias; and torch's float32 reference."""

    def __init__(self, device, case, dtype, seed=0, x_seed=None):
        self.case, self.dtype, self.device = case, dtype, device
        tdt = TORCH_DTYPE[dtype]
        n, h, w, c = case.x
        kh, kw = case.k
        gen = torch.Generator().manual_seed(seed)
        self.w = (torch.randn(case.o, c // case.g, kh, kw, generator=gen) * (c // case.g * kh * kw) ** -0.5).to(tdt)
        self.b = torch.randn(case.o, generator=gen).to(tdt) if case.bias else None
        w2 = ttnn.from_torch(self.w.reshape(case.o, -1), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        self.prep = ttnn.aten_conv2d_prepare_weight(w2, groups=case.g, kernel_size=case.k)
        self.geo = dict(kernel_size=case.k, stride=case.s, padding=case.p, dilation=case.d, groups=case.g)
        self.set_x(seed if x_seed is None else x_seed)
        self.bt = None
        if case.bias:
            self.bt = prepare_conv2d_bias(
                self.b.float(),
                input_shape=case.x,
                input_dtype=dtype,
                input_layout=self.xs.layout,
                input_memory_config=self.xs.memory_config(),
                weight_dtype=self.prep.tensor.dtype,
                device=device,
                **self.geo,
            )

    def set_x(self, seed):
        gen = torch.Generator().manual_seed(1000 + seed)
        self.x = torch.randn(self.case.x, generator=gen).to(TORCH_DTYPE[self.dtype])
        self.xs = ttnn.from_torch(
            self.x, dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device, pad_value=float("nan")
        )

    def reference(self):
        t, b, l, r = self.case.pad4()
        xp = torch.nn.functional.pad(self.x.permute(0, 3, 1, 2).double(), (l, r, t, b))
        out = torch.nn.functional.conv2d(
            xp, self.w.double(), None if self.b is None else self.b.double(), stride=self.case.s,
            dilation=self.case.d, groups=self.case.g,
        )
        if self.case.relu:
            out = out.clamp(min=0)
        return out.permute(0, 2, 3, 1).float()

    def kwargs(self):
        kw = dict(out_channels=self.case.o, bias=self.bt, **self.geo)
        if self.case.relu:
            kw["activation"] = "relu"
        return kw

    def python(self, fidelity):
        cfg = default_compute_kernel_config()
        cfg.math_fidelity = fidelity
        return conv2d_nhwc(self.xs, self.prep.tensor, compute_kernel_config=cfg, **self.kwargs())

    def native(self, fidelity=None):
        extra = {} if fidelity is None else {"math_fidelity": fidelity}
        return ttnn.aten_conv2d_nhwc(self.xs, self.prep.tensor, **self.kwargs(), **extra)


def check_against_torch(out, call, what=""):
    expected = call.reference()
    assert tuple(out.shape) == tuple(expected.shape), f"{what}: shape {tuple(out.shape)} != {tuple(expected.shape)}"
    assert torch.isfinite(out).all(), f"{what}: non-finite values"
    pcc_min, rms_max = TOLERANCES[call.dtype]
    a, e = out.double().flatten(), expected.double().flatten()
    pcc = torch.corrcoef(torch.stack([a, e]))[0, 1].item() if e.numel() > 1 and e.std() > 0 else 1.0
    rel_rms = ((a - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt().clamp(min=1e-30)).item()
    assert pcc >= pcc_min and rel_rms <= rms_max, f"{what}: PCC {pcc:.6f} (>= {pcc_min}), rel RMS {rel_rms:.4g}"


# Plans whose circular buffers overflow L1 in the Python op (its NHWC window regime budgets the layout before the
# tilize_from_window reshaping, whose untilize_into_window margins can grow the window past the budget): the native op
# solves the same plan and fails the same way, at program creation (RuntimeError, which torch-tt counts as a refusal).
# None of torch-tt's 1-D convolutions (one window row) comes near it.
L1_OVERFLOW = {("conv3x3_wide_ngroup", ttnn.float32)}


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("case", CASES, ids=str)
def test_matches_python_op(device, case, dtype):
    """At the backend's fidelity the native op returns the Python op's output bit for bit; a second call with a new
    input is a program-cache hit (no new program) and again bit-identical."""
    c = Call(device, case, dtype)
    fid = BACKEND_FIDELITY[dtype]
    if (case.name, dtype) in L1_OVERFLOW:
        for op in (c.python, c.native):
            with pytest.raises(RuntimeError, match="circular buffers"):
                op(fid)
        return
    ref = _host(c.python(fid))
    out = _host(c.native(fid))
    assert torch.equal(out, ref), f"{case} {dtype}: max |diff| {(out - ref).abs().max().item()}"
    check_against_torch(out, c, f"{case} {dtype}")
    entries = device.num_program_cache_entries()
    c.set_x(7)
    again = _host(c.native(fid))
    assert device.num_program_cache_entries() == entries, "a repeated call built a new program"
    assert torch.equal(again, _host(c.python(fid))), f"{case} {dtype}: cache hit differs from the Python op"


def test_math_fidelity_reaches_the_kernel(device):
    """bfloat16: the default is HiFi2 bit for bit (aten_conv2d's); LoFi differs from HiFi4 and misses the reference by
    more; every fidelity matches the Python op at that fidelity."""
    c = Call(device, BACKEND[2], ttnn.bfloat16)
    out = {
        name: _host(c.native(None if name == "default" else getattr(ttnn.MathFidelity, name)))
        for name in ("default", "LoFi", "HiFi2", "HiFi3", "HiFi4")
    }
    assert torch.equal(out["default"], out["HiFi2"])
    assert not torch.equal(out["LoFi"], out["HiFi4"])
    exp = c.reference()
    assert (out["HiFi4"] - exp).abs().max() <= (out["LoFi"] - exp).abs().max()
    for name in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
        assert torch.equal(out[name], _host(c.python(getattr(ttnn.MathFidelity, name)))), name


def test_f32_default_is_hifi4(device):
    c = Call(device, BACKEND[0], ttnn.float32)
    assert torch.equal(_host(c.native()), _host(c.native(ttnn.MathFidelity.HiFi4)))


def _python_named_args(c):
    """The named compile-time args of the Python op's main-path descriptor for this call."""
    seen = {}
    build = pd.create_program_descriptor

    def capture(*args, **kwargs):
        desc = build(*args, **kwargs)
        seen.update(dict(desc.kernels[0].named_compile_time_args))
        return desc

    pd.create_program_descriptor = capture
    try:
        c.python(ttnn.MathFidelity.HiFi4)
    finally:
        pd.create_program_descriptor = build
    return seen


BRANCH_FLAGS = (
    "tile_direct", "rowstream", "tilize_from_window", "untilize_into_window", "uiw_progressive", "weight_mcast",
    "fill_split", "fill_share", "weight_wl", "weight_bcast", "weight_resident", "has_bias", "fuse_relu",
    "zero_im2col_ring",
)


def test_cases_cover_the_plan_branches(device):
    """The cases above take every branch of the NHWC entry's plan at least once (read from the Python op's
    descriptor), plus several bands, several n-blocks, a whole-K block and a double-buffered window."""
    hit = {flag: [] for flag in BRANCH_FLAGS + ("num_bands>1", "num_n_blocks>1", "num_k_blocks==1", "window_depth2")}
    for case in CASES:
        a = _python_named_args(Call(device, case, ttnn.bfloat16))
        for flag in BRANCH_FLAGS:
            if a.get(flag):
                hit[flag].append(case.name)
        for flag, on in (
            ("num_bands>1", a["num_bands"] > 1),
            ("num_n_blocks>1", a["num_n_blocks"] > 1),
            ("num_k_blocks==1", a["num_k_blocks"] == 1),
            ("window_depth2", a["tfw_window_depth"] == 2),
        ):
            if on:
                hit[flag].append(case.name)
    missing = [flag for flag, cases in hit.items() if not cases]
    assert not missing, f"no case takes {missing}; hits: {hit}"


def test_refusals(device):
    """Outside the native contract: UnsupportedAxisValue (a NotImplementedError: torch-tt then keeps its own path);
    malformed calls: ValueError."""
    c = Call(device, BACKEND[2], ttnn.bfloat16)
    kw = c.kwargs()
    rm = ttnn.from_torch(c.x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with pytest.raises(UnsupportedAxisValue):
        ttnn.aten_conv2d_nhwc(rm, c.prep.tensor, **kw)
    with pytest.raises(UnsupportedAxisValue):
        ttnn.aten_conv2d_nhwc(c.xs, c.prep.tensor, padding_mode="reflect", **kw)
    with pytest.raises(UnsupportedAxisValue):
        ttnn.aten_conv2d_nhwc(c.xs, c.prep.tensor, output_dtype=ttnn.float32, **kw)
    with pytest.raises(UnsupportedAxisValue):
        ttnn.aten_conv2d_nhwc(c.xs, c.prep.tensor, activation="gelu", **kw)
    bad = dict(kw, out_channels=640)  # the weight was prepared for 1280 output channels
    with pytest.raises(ValueError):
        ttnn.aten_conv2d_nhwc(c.xs, c.prep.tensor, **bad)
    with pytest.raises(ValueError):
        ttnn.aten_conv2d_nhwc(c.xs, c.prep.tensor, **dict(kw, padding=(1, 2, 3)))
    with pytest.raises(ValueError):
        ttnn.aten_conv2d_nhwc(c.xs, c.prep.tensor, **dict(kw, groups=3))
