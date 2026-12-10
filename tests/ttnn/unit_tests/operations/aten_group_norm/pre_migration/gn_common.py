# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared inputs, torch reference and checks of the aten_group_norm pre-migration suite.

Loaded by path (``load()`` below; pytest runs with ``--import-mode=importlib``, so test files are not importable by
name). Nothing here touches the operation's planner or program descriptors: every check is against an independent
float64 torch reference.

Reference: the golden suite's own (op_requirements.md, ``helpers.pytorch_aten_group_norm``): torch's
``native_group_norm`` in float64, every output rounded once to x's dtype.
Tolerances: the tt-ops-gen pipeline defaults (eval/metrics.py ``DEFAULT_TOLERANCES`` at ``fp32_dest_acc_en=True``, the
op's only compute config): out bfloat16 PCC >= 0.995 / relative RMS <= 0.04, out float32 PCC >= 0.999 / relative RMS
<= 0.01; mean / rstd at the float32 row (RMS of their per-(sample, group) relative error <= 0.01). Structural checks:
shapes, dtypes, layout, memory config, zeros in every output's tile padding, NaN input padding never in an output,
NaN where torch gives NaN (var + eps < 0).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import pathlib
import sys

import torch
import ttnn

TILE = 32

TTNN_DTYPE = {"bf16": ttnn.bfloat16, "f32": ttnn.float32}
TORCH_DTYPE = {"bf16": torch.bfloat16, "f32": torch.float32}

# eval/metrics.py DEFAULT_TOLERANCES[(dtype, fp32_dest_acc_en=True)]: (PCC >=, relative RMS <=).
OUT_TOLERANCE = {"bf16": (0.995, 0.04), "f32": (0.999, 0.01)}
# mean / rstd: the float32 row's relative RMS, over the (N, group) statistics.
STATS_RMS = 0.01

_MODULE_NAME = "aten_group_norm_pre_migration_gn_common"

# The suite's devices are opened with a trace region (trace capture + replay is part of the contract).
TRACE_REGION_SIZE = 8 * 1024 * 1024


def load():
    """This module, loaded once by path (the suite's files call it at import time)."""
    module = sys.modules.get(_MODULE_NAME)
    if module is None:
        spec = importlib.util.spec_from_file_location(_MODULE_NAME, pathlib.Path(__file__).resolve())
        module = importlib.util.module_from_spec(spec)
        sys.modules[_MODULE_NAME] = module
        spec.loader.exec_module(module)
    return module


def ceil_tile(v):
    return -(-int(v) // TILE) * TILE


def tile_padded(shape):
    """The padded shape of a TILE tensor of this logical shape (a rank-1 (C,) tensor is one tile row: (32, C'))."""
    shape = [int(d) for d in shape]
    if len(shape) == 1:
        return [TILE, ceil_tile(shape[0])]
    return shape[:-2] + [ceil_tile(shape[-2]), ceil_tile(shape[-1])]


# --------------------------------------------------------------------------- cases


@dataclasses.dataclass(frozen=True)
class Case:
    """One call. ``shape`` is torch's logical (N, C, *spatial); for channels_last it is (N, C, H, W) and the op's x is
    the NHWC buffer (N, 1, H*W, C)."""

    shape: tuple
    group: int
    eps: float = 1e-5
    dtype: str = "bf16"
    affine: str = "weight_bias"  # weight_bias | weight | bias | none
    return_stats: bool = True
    memory_format: str = "contiguous"
    x_memory: str = "dram"  # dram | l1
    out_memory: str | None = None  # None: memory_config not passed (DRAM default) | dram | l1
    data: str = "randn"  # randn | large_mean | constant_groups | negative_eps

    @property
    def N(self):
        return int(self.shape[0])

    @property
    def C(self):
        return int(self.shape[1])

    @property
    def HxW(self):
        return int(math.prod(self.shape[2:]))

    @property
    def x_shape(self):
        if self.memory_format == "channels_last":
            return (self.N, 1, self.HxW, self.C)
        return tuple(int(d) for d in self.shape)

    @property
    def ttnn_dtype(self):
        return TTNN_DTYPE[self.dtype]

    @property
    def torch_dtype(self):
        return TORCH_DTYPE[self.dtype]

    def out_memory_config(self):
        return ttnn.L1_MEMORY_CONFIG if self.out_memory == "l1" else ttnn.DRAM_MEMORY_CONFIG

    def x_memory_config(self):
        return ttnn.L1_MEMORY_CONFIG if self.x_memory == "l1" else ttnn.DRAM_MEMORY_CONFIG

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


def case_id(case):
    fmt = (
        "cl" if case.memory_format == "channels_last" else "nchw" if len(case.shape) >= 4 else f"rank{len(case.shape)}"
    )
    parts = [fmt, "x".join(str(d) for d in case.shape), f"g{case.group}", case.dtype, case.affine]
    parts.append("stats" if case.return_stats else "out_only")
    if case.eps != 1e-5:
        parts.append(f"eps{case.eps:g}")
    if case.x_memory != "dram" or case.out_memory is not None:
        parts.append(f"x_{case.x_memory}-out_{case.out_memory or 'default'}")
    if case.data != "randn":
        parts.append(case.data)
    return "-".join(parts)


# --------------------------------------------------------------------------- torch data


def _generator(seed):
    return torch.Generator().manual_seed(int(seed))


def make_x_nchw(case, seed):
    """x as torch's (N, C, *spatial) tensor in the case's dtype. Every channel has its own offset and scale, so a
    statistic taken over the wrong elements (another group, another sample, padding) visibly misses."""
    gen = _generator(seed)
    N, C, G = case.N, case.C, case.group
    spatial = tuple(case.shape[2:])
    view = (1, C) + (1,) * len(spatial)
    base = torch.randn((N, C) + spatial, generator=gen, dtype=torch.float32)
    offset = (torch.rand(C, generator=gen) * 4 - 2).reshape(view)
    scale = (torch.rand(C, generator=gen) * 1.5 + 0.5).reshape(view)
    if case.data == "randn":
        x = base * scale + offset
    elif case.data == "large_mean":
        # 20 sigma (bfloat16: spacing 0.125 there) / 1000 sigma (float32) above zero: a one-pass E[x^2] - E[x]^2 loses
        # the variance, a centred form keeps it.
        x = base * scale * 0.5 + offset * 0.1 + (20.0 if case.dtype == "bf16" else 1000.0)
    elif case.data == "constant_groups":
        # Every (sample, group) is one value, exact in bfloat16: var = 0, so out = bias (weight * 0 + bias).
        values = (torch.arange(N * G, dtype=torch.float32).reshape(N, G) % 7 - 3) * 0.75 + 0.25
        x = values.repeat_interleave(C // G, dim=1).reshape((N, C) + (1,) * len(spatial)).expand((N, C) + spatial)
        x = x.clone()
    elif case.data == "negative_eps":
        # Even groups have var << |eps| (torch gives rstd = NaN, out = NaN there), odd groups var >> |eps|.
        group_of_channel = torch.arange(C) // (C // G)
        group_scale = torch.where(group_of_channel % 2 == 0, torch.tensor(0.05), torch.tensor(2.0)).reshape(view)
        x = base * group_scale
    else:
        raise AssertionError(f"unknown data pattern {case.data!r}")
    return x.to(case.torch_dtype)


def make_affine(case, seed):
    gen = _generator(seed + 7919)
    w = (torch.randn(case.C, generator=gen) * 0.5 + 1.0).to(case.torch_dtype)
    b = torch.randn(case.C, generator=gen).to(case.torch_dtype)
    return (
        w if case.affine in ("weight_bias", "weight") else None,
        b if case.affine in ("weight_bias", "bias") else None,
    )


def nchw_to_op_layout(case, t):
    """torch's (N, C, *spatial) tensor in the form the op takes for this case's memory_format."""
    if case.memory_format == "channels_last":
        return t.reshape(case.N, case.C, case.HxW).permute(0, 2, 1).reshape(case.N, 1, case.HxW, case.C).contiguous()
    return t


def op_layout_to_nchw(case, t):
    """The inverse of nchw_to_op_layout: torch's (N, C, *spatial) form of a tensor in the op's form."""
    if case.memory_format == "channels_last":
        return t.reshape(case.N, case.HxW, case.C).permute(0, 2, 1).reshape(case.shape).contiguous()
    return t


# --------------------------------------------------------------------------- device tensors


def host_tile(t, ttnn_dtype):
    """A host TILE tensor of ``t``'s logical shape whose tile padding holds NaN (the golden suite's convention: the
    padding is garbage and must never reach an output)."""
    shape = [int(d) for d in t.shape]
    padded = tile_padded(shape)
    if padded == shape:
        return ttnn.from_torch(t, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT)
    data = torch.full(padded, float("nan"), dtype=t.dtype)
    if len(shape) == 1:
        data[0, : shape[0]] = t
    else:
        data[..., : shape[-2], : shape[-1]] = t
    host = ttnn.from_torch(data, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT)
    return ttnn.reshape(host, ttnn.Shape(shape), ttnn.Shape(padded))


def to_device(t, ttnn_dtype, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    shape = [int(d) for d in t.shape]
    if tile_padded(shape) == shape:
        return ttnn.from_torch(t, dtype=ttnn_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    return ttnn.to_device(host_tile(t, ttnn_dtype), device, memory_config=memory_config)


def read(t):
    return ttnn.to_torch(t)


def read_padded(t):
    """The device tensor's whole padded buffer content, row-major (tile padding included)."""
    return ttnn.from_device(t).to_torch_with_padded_shape()


def bits(t):
    """Bit pattern of a bfloat16 / float32 torch tensor (an exact comparison that also holds for NaN)."""
    t = t.contiguous()
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


@dataclasses.dataclass
class Inputs:
    case: Case
    x_nchw: torch.Tensor  # torch's (N, C, *spatial), the reference's input
    x: torch.Tensor  # the op's form of x (channels_last: (N, 1, HxW, C))
    w: torch.Tensor | None
    b: torch.Tensor | None
    x_t: object
    w_t: object
    b_t: object

    @property
    def args(self):
        c = self.case
        return (self.x_t, self.w_t, self.b_t, c.N, c.C, c.HxW, c.group, c.eps)

    @property
    def kwargs(self):
        c = self.case
        kw = {"return_stats": c.return_stats, "memory_format": c.memory_format}
        if c.out_memory is not None:
            kw["memory_config"] = c.out_memory_config()
        return kw

    def tensors(self):
        return [t for t in (self.x_t, self.w_t, self.b_t) if t is not None]


def build(case, device, seed=0, *, shared_affine=False):
    """Fresh device inputs for ``case`` (new buffers, data from ``seed``). ``shared_affine``: one (C,) tensor passed as
    both weight and bias."""
    x_nchw = make_x_nchw(case, seed)
    x = nchw_to_op_layout(case, x_nchw)
    w, b = make_affine(case, seed)
    if shared_affine:
        assert case.affine == "weight_bias"
        b = w
    x_t = to_device(x, case.ttnn_dtype, device, case.x_memory_config())
    w_t = to_device(w, case.ttnn_dtype, device) if w is not None else None
    b_t = w_t if shared_affine else (to_device(b, case.ttnn_dtype, device) if b is not None else None)
    return Inputs(case, x_nchw, x, w, b, x_t, w_t, b_t)


def refill(inp, seed):
    """New data written into ``inp``'s existing device buffers (same addresses): the Inputs of that data."""
    case = inp.case
    x_nchw = make_x_nchw(case, seed)
    x = nchw_to_op_layout(case, x_nchw)
    w, b = make_affine(case, seed)
    ttnn.copy_host_to_device_tensor(host_tile(x, case.ttnn_dtype), inp.x_t)
    if inp.w_t is not None:
        ttnn.copy_host_to_device_tensor(host_tile(w, case.ttnn_dtype), inp.w_t)
    if inp.b_t is not None and inp.b_t is not inp.w_t:
        ttnn.copy_host_to_device_tensor(host_tile(b, case.ttnn_dtype), inp.b_t)
    if inp.b_t is inp.w_t:
        b = w
    return Inputs(
        case,
        x_nchw,
        x,
        w if inp.w_t is not None else None,
        b if inp.b_t is not None else None,
        inp.x_t,
        inp.w_t,
        inp.b_t,
    )


# --------------------------------------------------------------------------- reference


@dataclasses.dataclass
class Reference:
    out: torch.Tensor  # float64, the op's form of x
    mean: torch.Tensor  # float64 (N, group)
    rstd: torch.Tensor  # float64 (N, group)
    group_std: torch.Tensor  # float64 (N, group): sqrt of the biased variance (the mean's error scale)


def reference(case, x_nchw, w, b):
    """torch's native_group_norm in float64 (the golden suite's reference before its rounding to x's dtype)."""
    N, C, HxW, G = case.N, case.C, case.HxW, case.group
    x64 = x_nchw.reshape(N, C, HxW).to(torch.float64)
    out, mean, rstd = torch.native_group_norm(
        x64,
        None if w is None else w.to(torch.float64),
        None if b is None else b.to(torch.float64),
        N,
        C,
        HxW,
        G,
        float(case.eps),
    )
    group_std = x64.reshape(N, G, -1).var(dim=-1, unbiased=False).sqrt()
    del x64
    out = nchw_to_op_layout(case, out.reshape(x_nchw.shape))
    return Reference(out, mean.reshape(N, G), rstd.reshape(N, G), group_std)


# --------------------------------------------------------------------------- checks


def metrics(got, ref):
    """PCC and relative RMS as eval/metrics.py compute_metrics_torch computes them (float32 working set, float64
    accumulation; relative RMS = RMS(got - ref) / std(ref), the absolute RMS for a constant reference)."""
    a = got.to(torch.float32).flatten()
    e = ref.to(torch.float32).flatten()
    n = a.numel()
    a_c = a - (a.sum(dtype=torch.float64) / n).to(torch.float32)
    e_c = e - (e.sum(dtype=torch.float64) / n).to(torch.float32)
    cov = (a_c * e_c).sum(dtype=torch.float64)
    denom = torch.sqrt(a_c.pow(2).sum(dtype=torch.float64) * e_c.pow(2).sum(dtype=torch.float64))
    del a_c, e_c
    pcc = (cov / denom).item()
    if math.isnan(pcc):
        pcc = 1.0
    diff = a - e
    abs_rms = math.sqrt((diff.pow(2).sum(dtype=torch.float64) / n).item())
    scale = e.std().item() if n > 1 else 0.0
    rms = abs_rms / scale if scale > 1e-12 else abs_rms
    return pcc, rms


def check_meta(t, shape, ttnn_dtype, memory_config, what):
    assert isinstance(t, ttnn.Tensor), f"{what}: expected a ttnn.Tensor, got {type(t)}"
    assert t.storage_type() == ttnn.StorageType.DEVICE, f"{what}: not on the device"
    assert list(t.shape) == list(shape), f"{what}: shape {list(t.shape)} != {list(shape)}"
    assert t.dtype == ttnn_dtype, f"{what}: dtype {t.dtype} != {ttnn_dtype}"
    assert t.layout == ttnn.TILE_LAYOUT, f"{what}: layout {t.layout} != TILE"
    assert t.memory_config() == memory_config, f"{what}: memory config {t.memory_config()} != {memory_config}"
    assert list(t.padded_shape) == tile_padded(shape), f"{what}: padded shape {list(t.padded_shape)}"


def _logical_and_padding(t, shape):
    """(logical content, the padding's values) of a device TILE tensor of logical ``shape``; padding None if it has
    none. One readback."""
    shape = [int(d) for d in shape]
    if tile_padded(shape) == shape:
        return read(t), None
    full = read_padded(t)
    logical = full[..., : shape[-2], : shape[-1]]
    mask = torch.ones(full.shape, dtype=torch.bool)
    mask[..., : shape[-2], : shape[-1]] = False
    return logical, full[mask]


def check_out(t, ref_out, case, what="out"):
    """out against the reference rounded once to x's dtype: NaN placement, padding zeros, PCC / relative RMS."""
    got, padding = _logical_and_padding(t, case.x_shape)
    if padding is not None:
        assert torch.all(padding == 0), (
            f"{what}: tile padding must be zeros ({int((padding != 0).sum())} non-zero, "
            f"{int(torch.isnan(padding).sum())} NaN of {padding.numel()})"
        )
    expected = ref_out.to(case.torch_dtype).to(torch.float32)
    got = got.to(torch.float32)
    assert list(got.shape) == list(expected.shape)
    ref_nan = torch.isnan(expected)
    if bool(ref_nan.any()):
        # torch's NaN (var + eps < 0): the device must not give a finite value there (a bfloat16 NaN may leave the
        # packer as another non-finite value: a hardware limit, not a miss).
        bad = ref_nan & torch.isfinite(got)
        assert not bool(bad.any()), f"{what}: {int(bad.sum())} finite values where torch gives NaN"
        keep = ~ref_nan
        got, expected = got[keep], expected[keep]
    finite = torch.isfinite(got)
    assert bool(finite.all()), f"{what}: {int((~finite).sum())} non-finite values where torch's result is finite"
    if got.numel() == 0:
        return {}
    pcc_min, rms_max = OUT_TOLERANCE[case.dtype]
    pcc, rms = metrics(got, expected)
    assert pcc >= pcc_min and rms <= rms_max, (
        f"{what}: PCC {pcc:.6f} (>= {pcc_min}), relative RMS {rms:.3e} (<= {rms_max}) "
        f"against the float64 reference rounded to {case.dtype}"
    )
    return {"pcc": pcc, "rms": rms}


def check_stats(mean_t, rstd_t, ref, case):
    shape = (case.N, case.group)
    values = {}
    for name, t in (("mean", mean_t), ("rstd", rstd_t)):
        got, padding = _logical_and_padding(t, shape)
        if padding is not None:
            assert torch.all(padding == 0), f"{name}: tile padding must be zeros"
        values[name] = got.to(torch.float64)
    mean, rstd = values["mean"], values["rstd"]
    ref_mean, ref_rstd = ref.mean, ref.rstd
    ref_nan = torch.isnan(ref_rstd)
    assert not bool((ref_nan & torch.isfinite(rstd)).any()), "rstd: finite where torch gives NaN (var + eps < 0)"
    assert bool(torch.isfinite(mean).all()), "mean: non-finite values (torch's mean is finite)"
    keep = ~ref_nan
    assert bool(torch.isfinite(rstd[keep]).all()), "rstd: non-finite where torch's rstd is finite"
    rel_rstd = ((rstd[keep] - ref_rstd[keep]) / ref_rstd[keep]).abs()
    rms_rstd = math.sqrt(rel_rstd.pow(2).mean().item()) if rel_rstd.numel() else 0.0
    # The mean's error relative to its own size or its group's spread, whichever is larger (a group mean near 0
    # has no meaningful relative error of its own).
    scale = torch.maximum(ref_mean.abs() + ref.group_std, torch.full_like(ref_mean, 1e-30))
    rel_mean = (mean - ref_mean).abs() / scale
    rms_mean = math.sqrt(rel_mean.pow(2).mean().item())
    assert rms_rstd <= STATS_RMS, f"rstd: relative RMS {rms_rstd:.3e} > {STATS_RMS}"
    assert rms_mean <= STATS_RMS, f"mean: relative RMS {rms_mean:.3e} > {STATS_RMS}"
    return {"rstd_rms": rms_rstd, "mean_rms": rms_mean}


def verify(case, inp, result, ref=None):
    """Every check of one call's result: the (out, mean, rstd) tuple, metadata, padding and values."""
    assert isinstance(result, tuple) and len(result) == 3, f"expected the tuple (out, mean, rstd), got {type(result)}"
    out, mean, rstd = result
    if ref is None:
        ref = reference(case, inp.x_nchw, inp.w, inp.b)
    out_mc = case.out_memory_config()
    check_meta(out, case.x_shape, case.ttnn_dtype, out_mc, "out")
    found = check_out(out, ref.out, case)
    if case.return_stats:
        check_meta(mean, (case.N, case.group), case.ttnn_dtype, out_mc, "mean")
        check_meta(rstd, (case.N, case.group), case.ttnn_dtype, out_mc, "rstd")
        found.update(check_stats(mean, rstd, ref, case))
    else:
        assert mean is None and rstd is None, "return_stats=False returns (out, None, None)"
    return found


def check_one_dispatch(op):
    """The source dispatches exactly one ttnn.generic_op per call (its contract); 0 on the native route."""
    if op.mode == "source":
        assert op.last_dispatches == 1, f"the source made {op.last_dispatches} ttnn.generic_op calls, expected 1"


class CacheCounter:
    """Program-cache entries added by the selected operation only: measured around the call, after the inputs are
    built and before any readback."""

    def __init__(self, device):
        self.device = device

    def reset(self):
        ttnn.synchronize_device(self.device)
        self.device.clear_program_cache()
        assert self.device.num_program_cache_entries() == 0, "the program cache did not clear"

    def call(self, op, inp, **overrides):
        kwargs = {**inp.kwargs, **overrides}
        before = self.device.num_program_cache_entries()
        result = op(*inp.args, **kwargs)
        added = self.device.num_program_cache_entries() - before
        return result, added
