# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""One test per eltwise op: run it N times on the same inputs and require that every run is
bit-identical to the first, and that the first matches the golden.

Two properties, because either alone passes for the wrong reason. An op that returns garbage
returns the *same* garbage every time, so determinism alone says nothing about correctness; and
an op checked once cannot see a result that changes between dispatches. Run 1 populates the
program cache and runs 2..N hit it, so a cache-path divergence shows up as a determinism failure
rather than as an intermittent CI flake somewhere downstream.

The comparison across runs is on the raw bytes rather than on values, so a NaN payload change or
a signed-zero flip counts as a difference -- `==` would call those equal, or in NaN's case never
equal. Correctness is PCC against torch, matching how the rest of the eltwise suite grades.

Ops live in one table rather than one function each: the interesting part of a case is its
operand ranges and its golden, and a table keeps those visible side by side instead of spread
over hundreds of near-identical bodies.
"""

import collections
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

# The configuration is read from the environment so one file serves both the nightly run
# ("ttnn nightly eltwise determinism tests" in tests/pipeline_reorg/ops_unit_tests.yaml) and a local
# run that wants to sweep an axis, without a second copy of the op table. The defaults cover both
# float dtypes on a single DRAM tile, which is what runs nightly.


def _runs_from_env():
    """How many times each op runs.

    3 is the default: one uncached and two cached, so a cache-path difference and a difference
    between two cached runs are both reachable. 2 is the floor -- it still crosses the uncached to
    cached boundary, which is the transition most likely to diverge. Anything below that is
    rejected rather than allowed to pass vacuously: at 1 there is no pair to compare and every op
    would be reported as deterministic without a single comparison having been made.
    """
    raw = os.environ.get("ELTWISE_DETERMINISM_RUNS", "3")
    try:
        runs = int(raw)
    except ValueError:
        raise ValueError(f"ELTWISE_DETERMINISM_RUNS must be an integer; got {raw!r}")
    if runs < 2:
        raise ValueError(
            f"ELTWISE_DETERMINISM_RUNS must be at least 2 to compare anything; got {runs}. "
            "3 is the default and also covers a difference between two cached runs."
        )
    return runs


RUNS = _runs_from_env()

_DTYPES = {"bfloat16": ttnn.bfloat16, "float32": ttnn.float32}
_MEMORY = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}


def _dtypes_from_env():
    names = [
        n.strip().lower()
        for n in os.environ.get("ELTWISE_DETERMINISM_DTYPES", "bfloat16,float32").split(",")
        if n.strip()
    ]
    unknown = [n for n in names if n not in _DTYPES]
    if unknown:
        raise ValueError(f"ELTWISE_DETERMINISM_DTYPES: unknown {unknown}; known are {sorted(_DTYPES)}")
    if not names:
        raise ValueError("ELTWISE_DETERMINISM_DTYPES must select at least one dtype")
    return [(_DTYPES[n], n) for n in names]


def _shape_from_env():
    raw = os.environ.get("ELTWISE_DETERMINISM_SHAPE", "1,1,32,32")
    try:
        shape = tuple(int(p) for p in raw.replace("x", ",").split(",") if p.strip())
    except ValueError:
        raise ValueError(f"ELTWISE_DETERMINISM_SHAPE must be integers separated by ',' or 'x'; got {raw!r}")
    if len(shape) < 2 or any(d < 1 for d in shape):
        raise ValueError(f"ELTWISE_DETERMINISM_SHAPE needs >=2 positive dims; got {raw!r}")
    return shape


def _memory_from_env():
    name = os.environ.get("ELTWISE_DETERMINISM_MEMORY", "dram").strip().lower()
    if name not in _MEMORY:
        raise ValueError(f"ELTWISE_DETERMINISM_MEMORY: unknown {name!r}; known are {sorted(_MEMORY)}")
    return _MEMORY[name]


DTYPES = _dtypes_from_env()
DEFAULT_SHAPE = _shape_from_env()
MEMORY_CONFIG = _memory_from_env()
# GLU-family ops split the last dim in half and each half has to be a full tile, so they pin their
# own shape and ignore the one above.
GLU_SHAPE = (1, 1, 32, 64)


def _make_torch(shape, torch_dtype, values, seed):
    """Operand generator. `values` picks a range that keeps the op in its domain."""
    gen = torch.Generator().manual_seed(seed)
    if torch_dtype == torch.int32:
        lo, hi = {"positive": (1, 100), "small": (-10, 10), "unit": (0, 2)}.get(values, (-1000, 1000))
        out = torch.randint(lo, hi, shape, dtype=torch_dtype, generator=gen)
        return _with_zero_lanes(out, seed) if values == "with_zeros" else out
    raw = torch.rand(shape, dtype=torch.float32, generator=gen)
    if values == "positive":  # (0.1, 100]  -- log, sqrt, reciprocal, divisors
        out = raw * 99.9 + 0.1
    elif values == "unit":  # (-1, 1)       -- asin, acos, atanh, erfinv
        out = raw * 1.98 - 0.99
    elif values == "small":  # (-1, 1) scaled -- exp-family, avoids overflow
        out = raw * 2.0 - 1.0
    elif values == "gamma":  # [1, 100]     -- digamma, lgamma
        out = raw * 99.0 + 1.0
    elif values == "above_one":  # (1, 100]  -- acosh
        out = raw * 99.0 + 1.0001
    elif values == "well_above_one":  # [2, 100] -- acosh_bw, whose derivative blows up at x == 1, and multigammaln
        out = raw * 98.0 + 2.0
    elif values == "mid":  # [3, 10]  -- multigammaln_bw
        out = raw * 7.0 + 3.0
    elif values == "special":  # (-100, 100) with NaN, +inf and -inf spread through it -- the classifiers
        out = raw * 200.0 - 100.0
        flat = out.view(-1)
        for offset, value in enumerate((float("nan"), float("inf"), -float("inf"))):
            flat[offset::7] = value
    elif values == "with_zeros":  # (-100, 100) with zero lanes -- the predicates and where's condition
        out = _with_zero_lanes(raw * 200.0 - 100.0, seed)
    else:  # "range": (-100, 100)
        out = raw * 200.0 - 100.0
    return out.to(torch_dtype)


def _with_zero_lanes(t, seed):
    """Zeroes alternate runs of 2**k elements, k = seed - 1000 (the operand index), so the first operand is zero on
    even elements and the second on elements 0, 1 mod 4: together they cover every pair of truth values."""
    t = t.clone()
    flat = t.view(-1)
    run = 1 << max(seed - 1000, 0)
    flat[(torch.arange(flat.numel()) // run) % 2 == 0] = 0
    return t


@dataclass(frozen=True)
class OpSpec:
    name: str
    ttnn_fn: Callable
    # None means "ask ttnn for the registered golden", which is what the backward ops need.
    golden: Optional[Callable] = None
    arity: int = 1
    values: Any = "range"  # str, or a per-operand tuple
    dtype: Any = None  # defaults to the dtype under test
    shape: Optional[Sequence[int]] = None
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    # Backward ops return a tuple of gradients; compare this many of them.
    outputs: int = 1
    pcc: float = 0.99
    # Backward ops take (grad, *inputs). Their registered goldens run a real autograd backward
    # pass, so every operand after the gradient has to be a leaf with requires_grad set.
    backward: bool = False

    def operand_values(self, i):
        return self.values[i] if isinstance(self.values, (tuple, list)) else self.values


def _build_operands(spec, dtype, device):
    torch_dtype = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}[
        spec.dtype or dtype
    ]
    shape = tuple(spec.shape or DEFAULT_SHAPE)
    torch_operands, ttnn_operands = [], []
    for i in range(spec.arity):
        t = _make_torch(shape, torch_dtype, spec.operand_values(i), seed=1000 + i)
        if i == 1 and spec.name in {"eq", "ne", "isclose"}:
            # Alternate lanes equal the first operand, so both outcomes occur.
            t.view(-1)[::2] = torch_operands[0].detach().view(-1)[::2]
        # The ttnn tensor is built before requires_grad is set: from_torch wants a plain leaf.
        ttnn_operands.append(
            ttnn.from_torch(
                t, dtype=spec.dtype or dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=MEMORY_CONFIG
            )
        )
        if spec.backward and i > 0 and t.is_floating_point():
            t.requires_grad_(True)
        torch_operands.append(t)
    return torch_operands, ttnn_operands


def _as_bytes(tensor):
    """Raw bytes of a ttnn output, so NaN payloads and signed zeros participate in the compare."""
    t = ttnn.to_torch(tensor).contiguous()
    return t.view(torch.uint8).clone() if t.dtype != torch.bool else t.to(torch.uint8).clone()


def _outputs_of(result, count):
    outputs = list(result) if isinstance(result, (list, tuple)) else [result]
    assert len(outputs) >= count, f"expected {count} outputs, got {len(outputs)}"
    return outputs[:count]


def _relu6(x):
    return torch.nn.functional.relu6(x)


UNARY_OPS = [
    OpSpec("abs", ttnn.abs, torch.abs),
    OpSpec("acos", ttnn.acos, torch.acos, values="unit"),
    OpSpec("acosh", ttnn.acosh, torch.acosh, values="above_one"),
    OpSpec("asin", ttnn.asin, torch.asin, values="unit"),
    OpSpec("asinh", ttnn.asinh, torch.asinh),
    OpSpec("atan", ttnn.atan, torch.atan),
    OpSpec("atanh", ttnn.atanh, torch.atanh, values="unit"),
    OpSpec("cbrt", ttnn.cbrt, lambda x: torch.sign(x) * torch.abs(x).pow(1 / 3)),
    OpSpec("ceil", ttnn.ceil, torch.ceil),
    OpSpec("celu", ttnn.celu, torch.nn.functional.celu),
    OpSpec("cos", ttnn.cos, torch.cos),
    OpSpec("cosh", ttnn.cosh, torch.cosh, values="small"),
    OpSpec("deg2rad", ttnn.deg2rad, torch.deg2rad),
    OpSpec("digamma", ttnn.digamma, torch.digamma, values="gamma"),
    OpSpec("elu", ttnn.elu, lambda x: torch.nn.functional.elu(x, alpha=1.0), kwargs={"alpha": 1.0}),
    OpSpec("eqz", ttnn.eqz, lambda x: x == 0, values="with_zeros"),
    OpSpec("erf", ttnn.erf, torch.erf),
    OpSpec("erfc", ttnn.erfc, torch.erfc),
    OpSpec("erfinv", ttnn.erfinv, torch.erfinv, values="unit"),
    OpSpec("exp", ttnn.exp, torch.exp, values="small"),
    OpSpec("exp2", ttnn.exp2, torch.exp2, values="small"),
    OpSpec("expm1", ttnn.expm1, torch.expm1, values="small"),
    OpSpec("floor", ttnn.floor, torch.floor),
    OpSpec("frac", ttnn.frac, torch.frac),
    OpSpec("gelu", ttnn.gelu, torch.nn.functional.gelu),
    OpSpec("gez", ttnn.gez, lambda x: x >= 0),
    OpSpec("gtz", ttnn.gtz, lambda x: x > 0),
    OpSpec("hardsigmoid", ttnn.hardsigmoid, torch.nn.functional.hardsigmoid),
    OpSpec("hardswish", ttnn.hardswish, torch.nn.functional.hardswish),
    OpSpec("hardtanh", ttnn.hardtanh, torch.nn.functional.hardtanh),
    OpSpec("i0", ttnn.i0, torch.i0, values="small"),
    OpSpec("identity", ttnn.identity, lambda x: x),
    OpSpec("isfinite", ttnn.isfinite, torch.isfinite, values="special"),
    OpSpec("isinf", ttnn.isinf, torch.isinf, values="special"),
    OpSpec("isnan", ttnn.isnan, torch.isnan, values="special"),
    OpSpec("isneginf", ttnn.isneginf, torch.isneginf, values="special"),
    OpSpec("isposinf", ttnn.isposinf, torch.isposinf, values="special"),
    OpSpec("lez", ttnn.lez, lambda x: x <= 0),
    OpSpec("lgamma", ttnn.lgamma, torch.lgamma, values="positive"),
    OpSpec("log", ttnn.log, torch.log, values="positive"),
    OpSpec("log10", ttnn.log10, torch.log10, values="positive"),
    OpSpec("log1p", ttnn.log1p, torch.log1p, values="small"),
    OpSpec("log2", ttnn.log2, torch.log2, values="positive"),
    OpSpec("log_sigmoid", ttnn.log_sigmoid, torch.nn.functional.logsigmoid, values="small"),
    OpSpec("logical_not", ttnn.logical_not, torch.logical_not, values="with_zeros"),
    OpSpec("ltz", ttnn.ltz, lambda x: x < 0),
    OpSpec("mish", ttnn.mish, lambda x: x * torch.tanh(torch.nn.functional.softplus(x))),
    # ttnn.multigammaln is the p=4 multivariate log-gamma, defined for x > 1.5.
    OpSpec("multigammaln", ttnn.multigammaln, lambda x: torch.mvlgamma(x, 4), values="well_above_one"),
    OpSpec("neg", ttnn.neg, torch.neg),
    OpSpec("nez", ttnn.nez, lambda x: x != 0, values="with_zeros"),
    OpSpec("rad2deg", ttnn.rad2deg, torch.rad2deg),
    OpSpec("reciprocal", ttnn.reciprocal, torch.reciprocal, values="positive"),
    OpSpec("relu", ttnn.relu, torch.relu),
    OpSpec("relu6", ttnn.relu6, _relu6),
    OpSpec("round", ttnn.round, torch.round),
    OpSpec("rsqrt", ttnn.rsqrt, torch.rsqrt, values="positive"),
    OpSpec("selu", ttnn.selu, torch.nn.functional.selu),
    OpSpec("sigmoid", ttnn.sigmoid, torch.sigmoid),
    OpSpec("sign", ttnn.sign, torch.sign),
    OpSpec("signbit", ttnn.signbit, torch.signbit),
    OpSpec("silu", ttnn.silu, torch.nn.functional.silu),
    OpSpec("sin", ttnn.sin, torch.sin),
    OpSpec("sinh", ttnn.sinh, torch.sinh, values="small"),
    OpSpec("softplus", ttnn.softplus, torch.nn.functional.softplus),
    OpSpec("softsign", ttnn.softsign, torch.nn.functional.softsign),
    OpSpec("sqrt", ttnn.sqrt, torch.sqrt, values="positive"),
    OpSpec("square", ttnn.square, torch.square),
    OpSpec("tan", ttnn.tan, torch.tan, values="small"),
    OpSpec("tanh", ttnn.tanh, torch.tanh),
    OpSpec("tanhshrink", ttnn.tanhshrink, torch.nn.functional.tanhshrink),
    OpSpec("tril", ttnn.tril, torch.tril),
    OpSpec("triu", ttnn.triu, torch.triu),
    OpSpec("trunc", ttnn.trunc, torch.trunc),
    # parameterised unary
    OpSpec("clamp", ttnn.clamp, lambda x: torch.clamp(x, -1.0, 1.0), args=(-1.0, 1.0)),
    OpSpec("hardshrink", ttnn.hardshrink, lambda x: torch.nn.functional.hardshrink(x, 0.5), kwargs={"lambd": 0.5}),
    OpSpec("heaviside", ttnn.heaviside, lambda x: torch.heaviside(x, torch.zeros_like(x)), args=(0.0,)),
    OpSpec("leaky_relu", ttnn.leaky_relu, lambda x: torch.nn.functional.leaky_relu(x, 0.01), args=(0.01,)),
    OpSpec("relu_max", ttnn.relu_max, lambda x: torch.clamp(torch.relu(x), max=6.0), args=(6.0,)),
    OpSpec("relu_min", ttnn.relu_min, lambda x: torch.clamp(x, min=0.1), args=(0.1,)),
    OpSpec("softshrink", ttnn.softshrink, lambda x: torch.nn.functional.softshrink(x, 0.5), kwargs={"lambd": 0.5}),
    OpSpec("threshold", ttnn.threshold, lambda x: torch.threshold(x, 0.1, 0.0), args=(0.1, 0.0)),
    # GLU family: last dim is split in half, so each half must still be a full tile
    OpSpec("glu", ttnn.glu, lambda x: torch.nn.functional.glu(x, -1), args=(-1,), shape=GLU_SHAPE),
    OpSpec(
        "geglu",
        ttnn.geglu,
        lambda x: x.chunk(2, -1)[0] * torch.nn.functional.gelu(x.chunk(2, -1)[1]),
        shape=GLU_SHAPE,
    ),
    OpSpec("reglu", ttnn.reglu, lambda x: x.chunk(2, -1)[0] * torch.relu(x.chunk(2, -1)[1]), shape=GLU_SHAPE),
    OpSpec(
        "swiglu",
        ttnn.swiglu,
        lambda x: x.chunk(2, -1)[0] * torch.nn.functional.silu(x.chunk(2, -1)[1]),
        shape=GLU_SHAPE,
    ),
    # integer unary
    OpSpec("bitwise_not", ttnn.bitwise_not, torch.bitwise_not, dtype=ttnn.int32),
]

BINARY_OPS = [
    OpSpec("add", ttnn.add, torch.add, arity=2),
    OpSpec("atan2", ttnn.atan2, torch.atan2, arity=2),
    OpSpec("bias_gelu", ttnn.bias_gelu, lambda a, b: torch.nn.functional.gelu(a + b), arity=2),
    OpSpec("divide", ttnn.divide, torch.divide, arity=2, values=("range", "positive")),
    OpSpec("eq", ttnn.eq, torch.eq, arity=2),
    OpSpec("fmod", ttnn.fmod, torch.fmod, arity=2, values=("range", "positive")),
    OpSpec("ge", ttnn.ge, torch.ge, arity=2),
    OpSpec("gt", ttnn.gt, torch.gt, arity=2),
    OpSpec("hypot", ttnn.hypot, torch.hypot, arity=2),
    OpSpec("ldexp", ttnn.ldexp, torch.ldexp, arity=2, values="small"),
    OpSpec("le", ttnn.le, torch.le, arity=2),
    OpSpec("logaddexp", ttnn.logaddexp, torch.logaddexp, arity=2, values="small"),
    OpSpec("logaddexp2", ttnn.logaddexp2, torch.logaddexp2, arity=2, values="small"),
    OpSpec("logical_and", ttnn.logical_and, torch.logical_and, arity=2, values="with_zeros"),
    OpSpec("logical_or", ttnn.logical_or, torch.logical_or, arity=2, values="with_zeros"),
    OpSpec("logical_xor", ttnn.logical_xor, torch.logical_xor, arity=2, values="with_zeros"),
    OpSpec("lt", ttnn.lt, torch.lt, arity=2),
    OpSpec("maximum", ttnn.maximum, torch.maximum, arity=2),
    OpSpec("minimum", ttnn.minimum, torch.minimum, arity=2),
    OpSpec("multiply", ttnn.multiply, torch.multiply, arity=2),
    OpSpec("ne", ttnn.ne, torch.ne, arity=2),
    OpSpec("nextafter", ttnn.nextafter, torch.nextafter, arity=2),
    OpSpec("pow", ttnn.pow, torch.pow, arity=2, values=("positive", "small")),
    OpSpec("remainder", ttnn.remainder, torch.remainder, arity=2, values=("range", "positive")),
    OpSpec("squared_difference", ttnn.squared_difference, lambda a, b: (a - b) ** 2, arity=2),
    OpSpec("subtract", ttnn.subtract, torch.subtract, arity=2),
    OpSpec("xlogy", ttnn.xlogy, torch.xlogy, arity=2, values=("range", "positive")),
    OpSpec("addalpha", ttnn.addalpha, lambda a, b: a + 2.0 * b, arity=2, args=(2.0,)),
    OpSpec("subalpha", ttnn.subalpha, lambda a, b: a - 2.0 * b, arity=2, args=(2.0,)),
    OpSpec(
        "isclose",
        ttnn.isclose,
        lambda a, b: torch.isclose(a, b, rtol=1e-5, atol=1e-8),
        arity=2,
        kwargs={"rtol": 1e-5, "atol": 1e-8},
    ),
    # integer binary
    OpSpec("bitwise_and", ttnn.bitwise_and, torch.bitwise_and, arity=2, dtype=ttnn.int32),
    OpSpec("bitwise_or", ttnn.bitwise_or, torch.bitwise_or, arity=2, dtype=ttnn.int32),
    OpSpec("bitwise_xor", ttnn.bitwise_xor, torch.bitwise_xor, arity=2, dtype=ttnn.int32),
]

TERNARY_OPS = [
    OpSpec("addcmul", ttnn.addcmul, lambda a, b, c: torch.addcmul(a, b, c, value=1.0), arity=3, kwargs={"value": 1.0}),
    OpSpec(
        "addcdiv",
        ttnn.addcdiv,
        lambda a, b, c: torch.addcdiv(a, b, c, value=1.0),
        arity=3,
        values=("range", "range", "positive"),
        kwargs={"value": 1.0},
    ),
    OpSpec("lerp", ttnn.lerp, torch.lerp, arity=3, values=("range", "range", "small")),
    OpSpec("mac", ttnn.mac, lambda a, b, c: a * b + c, arity=3),
    OpSpec(
        "where", ttnn.where, lambda c, a, b: torch.where(c != 0, a, b), arity=3, values=("with_zeros", "range", "range")
    ),
]

# Backward ops take (grad, *inputs) and return a tuple of gradients. Their goldens are the ones
# registered with ttnn, so a golden that disagrees with the op is caught here rather than hidden.
UNARY_BW = [
    ("abs_bw", "range"),
    ("acos_bw", "unit"),
    ("acosh_bw", "well_above_one"),
    ("asin_bw", "unit"),
    ("asinh_bw", "range"),
    ("atan_bw", "range"),
    ("atanh_bw", "unit"),
    ("ceil_bw", "range"),
    ("cos_bw", "range"),
    ("cosh_bw", "small"),
    ("deg2rad_bw", "range"),
    ("digamma_bw", "positive"),
    ("erf_bw", "range"),
    ("erfc_bw", "range"),
    ("erfinv_bw", "unit"),
    ("exp_bw", "small"),
    ("exp2_bw", "small"),
    ("expm1_bw", "small"),
    ("floor_bw", "range"),
    ("frac_bw", "range"),
    ("gelu_bw", "range"),
    ("hardsigmoid_bw", "range"),
    ("hardswish_bw", "range"),
    ("lgamma_bw", "gamma"),
    ("log_bw", "positive"),
    ("log_sigmoid_bw", "range"),
    ("log1p_bw", "positive"),
    ("log10_bw", "positive"),
    ("log2_bw", "positive"),
    ("multigammaln_bw", "mid"),
    ("neg_bw", "range"),
    ("rad2deg_bw", "range"),
    ("reciprocal_bw", "positive"),
    ("relu_bw", "range"),
    ("relu6_bw", "range"),
    ("round_bw", "range"),
    ("rsqrt_bw", "positive"),
    ("selu_bw", "range"),
    ("sigmoid_bw", "range"),
    ("sign_bw", "range"),
    ("silu_bw", "range"),
    ("sin_bw", "range"),
    ("sinh_bw", "small"),
    ("softsign_bw", "range"),
    ("sqrt_bw", "positive"),
    ("square_bw", "range"),
    ("tan_bw", "small"),
    ("tanh_bw", "unit"),
    ("tanhshrink_bw", "range"),
    ("trunc_bw", "range"),
    ("fill_bw", "range"),
    ("fill_zero_bw", "range"),
]

BINARY_BW = [
    ("add_bw", "range"),
    ("atan2_bw", "range"),
    ("bias_gelu_bw", "range"),
    ("fmod_bw", "range"),
    ("hypot_bw", "range"),
    ("ldexp_bw", "small"),
    ("logaddexp_bw", "small"),
    ("logaddexp2_bw", "small"),
    ("max_bw", "range"),
    ("min_bw", "range"),
    ("mul_bw", "range"),
    ("remainder_bw", "range"),
    ("rsub_bw", "range"),
    ("squared_difference_bw", "range"),
    ("sub_bw", "range"),
    ("xlogy_bw", ("range", "range", "positive")),  # log of the last operand; a NaN golden would pass PCC as 0
]

BACKWARD_OPS = [
    OpSpec(name, getattr(ttnn, name), None, arity=2, values=values, outputs=1, backward=True)
    for name, values in UNARY_BW
    if hasattr(ttnn, name)
] + [
    OpSpec(name, getattr(ttnn, name), None, arity=3, values=values, outputs=2, backward=True)
    for name, values in BINARY_BW
    if hasattr(ttnn, name)
]

ALL_OPS = UNARY_OPS + BINARY_OPS + TERNARY_OPS + BACKWARD_OPS


def _golden_for(spec, torch_operands, device):
    """Either the torch expression in the table, or the golden ttnn registers for the op.

    A table golden already closes over the op's constants -- `lambda x: torch.clamp(x, -1, 1)`
    against `args=(-1, 1)` -- so it takes the operands only. The registered golden is the
    op's own signature and does take them.
    """
    if spec.golden is not None:
        return [spec.golden(*torch_operands)]
    golden_fn = ttnn.get_golden_function(spec.ttnn_fn)
    try:
        result = golden_fn(*torch_operands, *spec.args, **spec.kwargs)
    except TypeError:
        # A few goldens build an intermediate tensor and need somewhere to put it.
        result = golden_fn(*torch_operands, *spec.args, **spec.kwargs, device=device)
    return list(result)[: spec.outputs] if isinstance(result, (list, tuple)) else [result]


@dataclass
class _Stats:
    """One case's tally, for the job summary."""

    op: str
    dtype: str
    bit_compares: int = 0  # output tensors compared across runs: (RUNS - 1) * outputs
    bit_matches: int = 0
    golden_compares: int = 0  # output tensors compared against torch: outputs
    golden_matches: int = 0
    # Pessimistic by default and only cleared once the case completes, so a case that raises
    # somewhere else -- building operands, the op call, the golden -- is not tallied as a pass.
    failed: Optional[str] = "error"


_COLLECTED: list = []


def _dtype_name(dtype):
    return str(dtype).rsplit(".", 1)[-1]


def _pct(part, whole):
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def _render_summary():
    """The job summary markdown for everything collected so far."""
    ops = len({s.op for s in _COLLECTED})
    dtypes = sorted({s.dtype for s in _COLLECTED})
    bit_compares = sum(s.bit_compares for s in _COLLECTED)
    bit_matches = sum(s.bit_matches for s in _COLLECTED)
    golden_compares = sum(s.golden_compares for s in _COLLECTED)
    golden_matches = sum(s.golden_matches for s in _COLLECTED)
    failures = [s for s in _COLLECTED if s.failed]

    lines = [
        "## Eltwise determinism and correctness",
        "",
        f"`{','.join(dtypes)}` &middot; `{'x'.join(str(d) for d in DEFAULT_SHAPE)}` "
        f"&middot; `{os.environ.get('ELTWISE_DETERMINISM_MEMORY', 'dram')}` &middot; **{RUNS} runs** per configuration",
        "",
        "| | Count | Match |",
        "|---|---:|---:|",
        f"| Ops | {ops} | |",
        f"| Configurations (op x dtype) | {len(_COLLECTED)} | {_pct(len(_COLLECTED) - len(failures), len(_COLLECTED))} |",
        f"| Outputs compared across runs | {bit_compares} | {_pct(bit_matches, bit_compares)} bit-identical |",
        f"| Outputs compared to golden | {golden_compares} | {_pct(golden_matches, golden_compares)} within PCC |",
        "",
    ]

    if not failures:
        lines.append("All outputs bit-identical across runs and matching the golden.")
    else:
        counts = collections.Counter(s.failed for s in failures)
        reasons = {
            "determinism": "not reproducible across runs",
            "golden": "disagreeing with the golden",
            "error": "raised before completing the check",
        }
        lines += [
            f"### {len(failures)} failing configuration(s)",
            "",
            ", ".join(f"{counts[k]} {reasons[k]}" for k in reasons if counts[k]) + ".",
            "",
            "| Op | Dtype | Failed |",
            "|---|---|---|",
        ]
        lines += [f"| `{s.op}` | {s.dtype} | {s.failed} |" for s in failures]

    return "\n".join(lines) + "\n"


@pytest.fixture(scope="session", autouse=True)
def _job_summary(request):
    """Report the run's totals: to the GitHub job summary on CI, and to the terminal always."""
    yield
    if not _COLLECTED:
        return
    summary = _render_summary()

    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(summary)

    # Also to the terminal, so a local run gets the totals and a CI log shows what was published.
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    if reporter:
        reporter.write_line(summary)


# The function-scoped `device` fixture is deliberate here, not an oversight. The program cache
# lives on the device and is empty on a fresh one, so a per-test device is what makes run 1 a real
# cache miss and runs 2..N real hits -- the transition this whole check is built to watch. A
# module-scoped device would carry the cache across cases, so an op whose program was already
# compiled by an earlier case would never see the uncached path, weakening the check silently.
#
# It is also not the cost it looks like: the cluster is opened once per process, not once per test
# (measured: one open and one close across three cases), so a case costs ~90ms end to end and the
# full 380-case run takes about five minutes. Nothing to buy back here.
@pytest.mark.parametrize("dtype", [d for d, _ in DTYPES], ids=[n for _, n in DTYPES])
@pytest.mark.parametrize("spec", ALL_OPS, ids=lambda s: s.name)
def test_eltwise_deterministic_and_correct(device, spec, dtype):
    """Every run bit-identical to the first, and the first correct against the golden."""
    # An op that pins its own dtype ignores the parameter, so without this it would run once per
    # dtype doing byte-for-byte the same work and report two identical rows. The bitwise ops are
    # the only ones, and they are int32.
    if spec.dtype is not None and dtype is not DTYPES[0][0]:
        pytest.skip(f"{spec.name} pins {_dtype_name(spec.dtype)}; the dtype parameter would repeat the same case")

    # spec.dtype wins when the op pins one, so a failure row names the dtype that actually ran
    # rather than the parameter it was reached through.
    stats = _Stats(op=spec.name, dtype=_dtype_name(spec.dtype or dtype))
    _COLLECTED.append(stats)

    torch_operands, ttnn_operands = _build_operands(spec, dtype, device)

    runs = []
    for _ in range(RUNS):
        result = spec.ttnn_fn(*ttnn_operands, *spec.args, **spec.kwargs)
        runs.append([_as_bytes(t) for t in _outputs_of(result, spec.outputs)])
        last = result

    # Determinism. Compared as bytes, so a NaN payload or signed-zero change is a difference.
    # Every pair is compared before failing, so the summary reports how much of the output
    # diverged rather than stopping at the first byte.
    divergences = []
    for run_index in range(1, RUNS):
        for out_index, (first, later) in enumerate(zip(runs[0], runs[run_index])):
            stats.bit_compares += 1
            if torch.equal(first, later):
                stats.bit_matches += 1
            else:
                differing = int((first != later).sum())
                divergences.append(
                    f"run {run_index + 1} of {RUNS} differs from run 1 in output {out_index} at {differing} bytes"
                )
    if divergences:
        stats.failed = "determinism"
        pytest.fail(f"{spec.name} ({dtype}) is not deterministic on identical inputs: " + "; ".join(divergences))

    # Correctness. Determinism alone would also hold for an op that is consistently wrong.
    expected = _golden_for(spec, torch_operands, device)
    assert len(expected) == spec.outputs, f"expected {spec.outputs} golden outputs, got {len(expected)}"
    actual = _outputs_of(last, spec.outputs)
    mismatches = []
    for out_index, (want, got) in enumerate(zip(expected, actual)):
        got_torch = ttnn.to_torch(got)
        stats.golden_compares += 1
        try:
            # PCC would pass an integer op that is consistently off (-x for ~x), a rounding op or a nextafter that
            # returns its input, so those compare exactly: nextafter where the source and the result are finite
            # and normal.
            if (
                want.dtype == torch.int32
                or spec.name in ("ceil", "floor", "trunc")
                or (spec.name == "round" and want.dtype == torch.float32)
            ):
                assert torch.equal(got_torch, want), "differs from the golden"
            elif spec.name == "nextafter":
                source = torch_operands[0]
                smallest_normal = torch.finfo(torch.float32).tiny
                in_scope = (
                    torch.isfinite(source)
                    & torch.isfinite(want)
                    & (source.abs().float() >= smallest_normal)
                    & (want.abs().float() >= smallest_normal)
                )
                assert torch.equal(got_torch[in_scope], want[in_scope]), "differs from the golden"
            elif want.dtype == torch.bool or got_torch.dtype == torch.bool:
                assert torch.equal(got_torch.to(torch.float32), want.to(torch.float32)), "differs from the golden"
            else:
                # comp_pcc zeroes NaN and inf before correlating, so their positions are compared first.
                want_f, got_f = want.float(), got_torch.float()
                assert torch.equal(torch.isnan(want_f), torch.isnan(got_f)), "NaN positions differ from the golden"
                assert torch.equal(torch.isposinf(want_f), torch.isposinf(got_f)), "+inf positions differ"
                assert torch.equal(torch.isneginf(want_f), torch.isneginf(got_f)), "-inf positions differ"
                assert_with_pcc(want, got_torch, spec.pcc)
            stats.golden_matches += 1
        except AssertionError as exc:
            mismatches.append(f"output {out_index}: {exc}")
    if mismatches:
        stats.failed = "golden"
        pytest.fail(f"{spec.name} ({dtype}) does not match the golden: " + "; ".join(mismatches))

    stats.failed = None
