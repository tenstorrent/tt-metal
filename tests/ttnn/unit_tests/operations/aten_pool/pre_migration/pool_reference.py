# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Independent CPU reference and checks for the aten_pool pre-migration suite.

Pure torch (CPU) for the expected results; ttnn only to build inputs and read outputs back. Nothing here imports
or reads the operation's planner or program descriptor.

Comparison rules (the op's agreed convention, the same as its golden suite's ``helpers.check_pool``):
- max / adaptive_max values exactly: float32 bit for bit, bfloat16 as values (-0.0 == +0.0), int32 exactly;
  indices (int32, flat into each input plane / volume, torch's first maximum in row-major window order) exactly.
- avg / adaptive_avg: float32 within 2 * sqrt(n) * 2^-23 * M of the float64 average (n the input elements summed,
  M = max(|ref|, ||window||_2 / |divisor|)); bfloat16 within half a bfloat16 ULP of such a value (float32 math,
  rounded once); PCC >= 0.9999 over the outputs.
- every output: shape, dtype, TILE layout, memory config, tile padding all zeros (values and indices).
x's tile padding holds a value that would win any max and swamp any sum (+inf for float x, 2^31 - 128 for int32),
so a kernel that reads it into a window fails the comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import ttnn

TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}
POISON = {ttnn.bfloat16: float("inf"), ttnn.float32: float("inf"), ttnn.int32: 2147483520.0}  # 2^31 - 128
MAX_MODES = ("max", "adaptive_max")
AVG_MODES = ("avg", "adaptive_avg")
PCC_BAR = 0.9999
SUM_K = 2.0


@dataclass(frozen=True)
class Case:
    """One call of the operation: x's shape / dtype / values and the keyword arguments."""

    id: str
    shape: tuple
    dtype: object
    kwargs: dict
    values: str = "randn"
    x_memory_config: object = field(default=None)
    seed: int = 0

    @property
    def mode(self):
        return self.kwargs["mode"]

    @property
    def return_indices(self):
        return bool(self.kwargs.get("return_indices", False))


# --- inputs --------------------------------------------------------------------------------------------------------


def make_x(shape, dtype, values="randn", seed=0):
    """Seeded x of `shape` in dtype's torch twin.

    randn       3 * N(0, 1) (int32: integers in [-1000, 1000])
    small_int   integers in [0, 3]: tied maxima in nearly every window (torch keeps the first, row-major)
    distinct    a permutation of 0 .. numel - 1 (float32 / int32): every maximum is unique, so an index error is
                never hidden by a tie
    labels      int32 ids in [0, 20] mixed with +-(2^24 + [0, 3]) and +-2^30 + [0, 3] (a max through float32 merges
                2^24 + 1 into 2^24)
    ones        all 1 (average divisors)
    """
    g = torch.Generator().manual_seed(seed)
    td = TORCH_DTYPE[dtype]
    shape = tuple(shape)
    if values == "small_int":
        return torch.randint(0, 4, shape, generator=g).to(td)
    if values == "ones":
        return torch.ones(shape, dtype=td)
    if values == "distinct":
        n = math.prod(shape)
        return torch.randperm(n, generator=g).to(torch.float64).reshape(shape).to(td)
    if values == "labels":
        v = torch.randint(0, 21, shape, generator=g, dtype=torch.int64)
        kind = torch.randint(0, 10, shape, generator=g)
        small = torch.randint(0, 4, shape, generator=g, dtype=torch.int64)
        v = torch.where(kind == 7, 2**24 + small, v)
        v = torch.where(kind == 8, -(2**24) - small, v)
        v = torch.where(kind == 9, torch.where(small % 2 == 0, 2**30, -(2**30)) + small, v)
        return v.to(torch.int32)
    if values == "randn":
        if td == torch.int32:
            return torch.randint(-1000, 1001, shape, generator=g).to(torch.int32)
        return (3 * torch.randn(shape, generator=g, dtype=torch.float64)).to(td)
    raise ValueError(f"values={values!r}")


def to_device(x, device, dtype, memory_config=None):
    """x on the device in TILE layout, its tile padding filled with POISON."""
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        pad_value=POISON[dtype],
    )


# --- reference -----------------------------------------------------------------------------------------------------


def _nd(kwargs):
    return len(kwargs["output_size"] if kwargs["mode"].startswith("adaptive") else kwargs["kernel_size"])


def _geometry(kwargs):
    """(kernel, stride, padding, dilation, ceil_mode) with torch's defaults resolved (stride None / [] = kernel)."""
    k = list(kwargs["kernel_size"])
    nd = len(k)
    s = kwargs.get("stride")
    s = k if s is None or len(s) == 0 else list(s)
    p = list(kwargs["padding"]) if kwargs.get("padding") is not None else [0] * nd
    d = list(kwargs["dilation"]) if kwargs.get("dilation") is not None else [1] * nd
    return k, s, p, d, bool(kwargs.get("ceil_mode", False))


def _avg(x64, kwargs, *, count_include_pad=None, divisor_override="keep"):
    nd = _nd(kwargs)
    k, s, p, _, c = _geometry(kwargs)
    cip = kwargs.get("count_include_pad", True) if count_include_pad is None else count_include_pad
    dov = kwargs.get("divisor_override") if divisor_override == "keep" else divisor_override
    fn = F.avg_pool2d if nd == 2 else F.avg_pool3d
    return fn(x64, k, s, p, c, cip, dov)


def _adaptive_counts(spatial, out, rank):
    nd = len(spatial)
    n = torch.ones([1] * (rank - nd) + list(out), dtype=torch.float64)
    for i, (size, o) in enumerate(zip(spatial, out)):
        sizes = [-((-(j + 1) * size) // o) - (j * size) // o for j in range(o)]
        shape = [1] * rank
        shape[rank - nd + i] = o
        n = n * torch.tensor(sizes, dtype=torch.float64).reshape(shape)
    return n


def reference(x, kwargs):
    """torch's result on the CPU.

    max modes: (values in x's dtype, int32 indices or None); avg modes: (float64 average, None)."""
    mode = kwargs["mode"]
    nd = _nd(kwargs)
    if mode == "max":
        k, s, p, d, c = _geometry(kwargs)
        fn = F.max_pool2d if nd == 2 else F.max_pool3d
        v, i = fn(x, k, s, p, d, c, True)
        return v, i.to(torch.int32)
    if mode == "adaptive_max":
        fn = F.adaptive_max_pool2d if nd == 2 else F.adaptive_max_pool3d
        v, i = fn(x, list(kwargs["output_size"]), True)
        return v, i.to(torch.int32)
    x64 = x.double()
    if mode == "avg":
        return _avg(x64, kwargs), None
    fn = F.adaptive_avg_pool2d if nd == 2 else F.adaptive_avg_pool3d
    return fn(x64, list(kwargs["output_size"])), None


def avg_bound(x, kwargs):
    """Per output float32 bound SUM_K * sqrt(n) * 2^-23 * M of an average (module docstring)."""
    mode = kwargs["mode"]
    nd = _nd(kwargs)
    x64 = x.double()
    ones = torch.ones_like(x64)
    if mode == "avg":
        ref = _avg(x64, kwargs)
        n = _avg(ones, kwargs, count_include_pad=True, divisor_override=1)
        sumsq = _avg(x64 * x64, kwargs, count_include_pad=True, divisor_override=1)
        divisor = n / _avg(ones, kwargs)
    else:
        out = list(kwargs["output_size"])
        fn = F.adaptive_avg_pool2d if nd == 2 else F.adaptive_avg_pool3d
        ref = fn(x64, out)
        n = _adaptive_counts(tuple(x.shape[-nd:]), out, x.dim()).expand_as(ref)
        sumsq = fn(x64 * x64, out) * n
        divisor = n
    m = torch.maximum(ref.abs(), sumsq.sqrt() / divisor.abs())
    return SUM_K * torch.sqrt(n) * 2.0**-23 * m


def torch_shape(case):
    """The output's logical shape, from torch itself."""
    x = torch.zeros(case.shape, dtype=torch.float32)
    v, _ = reference(x, case.kwargs)
    return tuple(v.shape)


# --- checks --------------------------------------------------------------------------------------------------------


def _pcc(a, b):
    a = a.double().flatten()
    b = b.double().flatten()
    if a.numel() < 2 or torch.equal(a, b):
        return 1.0
    a = a - a.mean()
    b = b - b.mean()
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if den > 0 else (1.0 if torch.allclose(a, b) else 0.0)


def _half_ulp_bf16(m):
    m = m.clamp_min(2.0**-126)
    return torch.exp2(torch.floor(torch.log2(m)) - 8)


def padding_values(t, shape):
    """Every element of t's tile-padded readback outside its logical shape."""
    padded = t.cpu().to_torch_with_padded_shape()
    inside = torch.zeros(padded.shape, dtype=torch.bool)
    inside[tuple(slice(0, d) for d in shape)] = True
    return padded[~inside]


def outputs_of(result, return_indices):
    """(values, indices or None) of a call's result; asserts the result's container."""
    if return_indices:
        assert isinstance(result, (tuple, list)) and len(result) == 2, f"expected (values, indices), got {result!r}"
        values, indices = result
        assert isinstance(values, ttnn.Tensor) and isinstance(indices, ttnn.Tensor)
        return values, indices
    assert isinstance(result, ttnn.Tensor), f"expected one ttnn.Tensor, got {type(result).__name__}"
    return result, None


def check_tensor_meta(t, shape, dtype, memory_config, what):
    assert list(t.shape) == list(shape), f"{what} shape {list(t.shape)} != torch's {list(shape)}"
    assert t.dtype == dtype, f"{what} dtype {t.dtype} != {dtype}"
    assert t.layout == ttnn.TILE_LAYOUT, f"{what} layout {t.layout} != TILE"
    assert t.memory_config() == memory_config, f"{what} memory config {t.memory_config()} != {memory_config}"
    padded = list(t.padded_shape)
    want = list(shape[:-2]) + [-(-shape[-2] // 32) * 32, -(-shape[-1] // 32) * 32]
    assert padded == want, f"{what} padded shape {padded} != {want}"


def check_result(result, x, case, *, memory_config=None, x_device=None):
    """Every output of a call of `case` on x (torch) against torch's: container, metadata, values, indices and tile
    padding. `memory_config` is the one the call passed (None: DRAM interleaved)."""
    kwargs = case.kwargs
    mode = kwargs["mode"]
    values, indices = outputs_of(result, case.return_indices)
    ref_v, ref_i = reference(x, kwargs)
    shape = tuple(ref_v.shape)
    want_mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    check_tensor_meta(values, shape, case.dtype, want_mem, "values")
    if indices is not None:
        check_tensor_meta(indices, shape, ttnn.int32, want_mem, "indices")
        assert indices.buffer_address() != values.buffer_address(), "values and indices share a buffer"
    if x_device is not None and x_device.memory_config().buffer_type == want_mem.buffer_type:
        for t in (values, indices):
            if t is not None:
                assert t.buffer_address() != x_device.buffer_address(), "an output shares x's buffer"

    a = ttnn.to_torch(values).reshape(shape)
    assert a.dtype == TORCH_DTYPE[case.dtype], f"values read back as {a.dtype}"
    if mode in MAX_MODES:
        e = ref_v
        if a.dtype == torch.float32:
            ok = a.view(torch.int32) == e.view(torch.int32)
        else:
            ok = a == e
        if not bool(ok.all()):
            bad = (~ok).flatten().nonzero().flatten()[:6].tolist()
            shown = "; ".join(f"[{i}] got {a.flatten()[i].item()!r} torch {e.flatten()[i].item()!r}" for i in bad)
            raise AssertionError(f"{case.id}: {int((~ok).sum())} of {ok.numel()} {mode} values differ: {shown}")
    else:
        ref = ref_v
        bound = avg_bound(x, kwargs)
        ad = a.double()
        assert bool(torch.isfinite(ad).all()), f"{case.id}: non-finite average (x's tile padding read into a window?)"
        if a.dtype == torch.float32:
            allowed = bound
        else:
            allowed = bound + _half_ulp_bf16(ref.abs() + bound)
        dist = (ad - ref).abs()
        over = dist > allowed
        if bool(over.any()):
            j = int(torch.argmax(dist / allowed.clamp_min(1e-300)))
            raise AssertionError(
                f"{case.id}: {int(over.sum())} of {over.numel()} averages out of bound; worst at flat {j}: got "
                f"{a.flatten()[j].item()!r} torch {ref.flatten()[j].item()!r} (allowed {allowed.flatten()[j].item():.3g})"
            )
        pcc = _pcc(ad, ref)
        assert pcc >= PCC_BAR, f"{case.id}: pcc {pcc:.6f} < {PCC_BAR}"

    if indices is not None:
        ai = ttnn.to_torch(indices).reshape(shape)
        assert ai.dtype == torch.int32, f"indices read back as {ai.dtype}"
        ok = ai == ref_i
        if not bool(ok.all()):
            bad = (~ok).flatten().nonzero().flatten()[:6].tolist()
            shown = "; ".join(f"[{i}] got {int(ai.flatten()[i])} torch {int(ref_i.flatten()[i])}" for i in bad)
            raise AssertionError(f"{case.id}: {int((~ok).sum())} of {ok.numel()} indices differ: {shown}")

    for t, what in ((values, "values"), (indices, "indices")):
        if t is None:
            continue
        pad = padding_values(t, shape)
        nonzero = pad != 0
        assert not bool(nonzero.any()), (
            f"{case.id}: {int(nonzero.sum())} of {pad.numel()} {what} tile-padding elements are not zero, "
            f"e.g. {pad[nonzero][:4].tolist()}"
        )
    return values, indices


def check_untouched(x_device, x):
    """x on the device still holds x (the op only reads its input)."""
    back = ttnn.to_torch(x_device).reshape(x.shape)
    if back.dtype == torch.float32:
        assert torch.equal(back.view(torch.int32), x.view(torch.int32)), "the call changed its input x"
    else:
        assert torch.equal(back, x), "the call changed its input x"
