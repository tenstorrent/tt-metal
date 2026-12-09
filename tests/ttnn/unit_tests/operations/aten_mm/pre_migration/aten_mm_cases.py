# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Case model, operand builders and the independent reference of the aten_mm pre-migration suite.

Nothing here imports the operation: tests call it through the ``aten_mm_op`` fixture of ``test_acceptance.py``.

Shapes in a ``Case`` are LOGICAL, as torch sees them: A (..., M, K), B (K, N) or (..., K, N). With ``ta`` the
operation receives A stored as (..., K, M); with ``tb`` it receives B stored as (..., N, K).

Reference: ``torch.matmul`` of the logical operands in float64 (+ the bias row), the golden suite's reference
(``eval/golden_tests/aten_mm/helpers.py::pytorch_aten_mm``). Tolerances: the golden suite's ``tolerance_for``
(bfloat16: PCC 0.9999, allclose rtol 2^-7 / atol 1e-2 * std; float32: PCC 0.999999, rtol 1e-5 / atol 1e-5 * std)
at the op's default HiFi4; below HiFi4 the pipeline's ``LOWER_FIDELITY_PCC`` with the bfloat16 relative-RMS default
(``eval/metrics.py``).
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import pytest
import torch
import ttnn

from eval.metrics import DEFAULT_TOLERANCES, LOWER_FIDELITY_PCC, Tolerance, check_output

TILE = 32
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
NAN = float("nan")


def round_up(x):
    return -(-x // TILE) * TILE


def padded_shape(shape):
    """The TILE layout's padded shape of a logical shape of rank >= 2: the last two dims rounded up to 32."""
    shape = list(shape)
    return shape[:-2] + [round_up(shape[-2]), round_up(shape[-1])]


@dataclass(frozen=True)
class Case:
    """One call of the operation. ``bias``: None, "n" (a (N,) bias) or "1n" (a (1, N) bias). ``dirty``: None, or
    the value the tile padding of A, B (and of a "1n" bias) holds instead of zeros. ``branch``: the planner branch
    the inputs are chosen to reach (documentation; the suite cannot observe the plan)."""

    id: str
    a: tuple
    b: tuple
    dtype: object = ttnn.bfloat16
    ta: bool = False
    tb: bool = False
    bias: str | None = None
    fidelity: str = "HiFi4"
    full_sync: bool = False
    dirty: float | None = None
    branch: str = ""

    @property
    def n(self):
        return self.b[-1]

    def param(self, *marks):
        return pytest.param(self, id=self.id, marks=marks)


def compute_config(fidelity="HiFi4", full_sync=False, fp32_dest_acc_en=True):
    """A compute config as the op's contract types it (``ttnn.ComputeConfigDescriptor``); the op's default is HiFi4,
    no approximation, float32 DEST accumulation, half-sync DEST."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ttnn.MathFidelity, fidelity),
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        dst_full_sync_en=full_sync,
    )


def case_seed(case, seed):
    return (zlib.crc32(case.id.encode()) + 7919 * seed) % (2**31)


@dataclass
class Operands:
    A: torch.Tensor  # logical, already rounded to the case dtype
    B: torch.Tensor
    bias: torch.Tensor | None
    _expected: torch.Tensor | None = None  # the float64 reference, computed once

    def expected(self):
        if self._expected is None:
            out = torch.matmul(self.A.double(), self.B.double())
            if self.bias is not None:
                out = out + self.bias.double().reshape(-1)
            self._expected = out
        return self._expected


def make_operands(case, seed=0):
    """Seeded logical operands. B is scaled by 1/sqrt(K) so that the product and the bias have comparable spreads (a
    dropped or doubled bias is a visible miss, not noise)."""
    g = torch.Generator().manual_seed(case_seed(case, seed))
    td = TORCH_DTYPE[case.dtype]
    A = torch.randn(case.a, generator=g).to(td)
    B = (torch.randn(case.b, generator=g) / math.sqrt(case.a[-1])).to(td)
    bias = None
    if case.bias is not None:
        shape = (case.n,) if case.bias == "n" else (1, case.n)
        bias = torch.randn(shape, generator=g).to(td)
    return Operands(A, B, bias)


def stored(t, transpose):
    return t.transpose(-2, -1).contiguous() if transpose else t


def to_device(t, dtype, device, *, dirty=None, memory_config=None, layout=ttnn.TILE_LAYOUT):
    """``t`` (already in stored form) on the device, DRAM interleaved unless ``memory_config`` says otherwise. With
    ``dirty`` the tile padding holds that value instead of zeros: the tile-padded tensor is uploaded and viewed at the
    logical shape (a reshape that keeps the buffer, so the padding keeps the garbage)."""
    memory_config = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if dirty is None:
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    assert t.dim() >= 2 and layout == ttnn.TILE_LAYOUT
    full_shape = padded_shape(t.shape)
    full = torch.full(full_shape, dirty, dtype=t.dtype)
    full[..., : t.shape[-2], : t.shape[-1]] = t
    whole = ttnn.from_torch(full, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    view = ttnn.reshape(whole, ttnn.Shape(list(t.shape)), ttnn.Shape(full_shape))
    assert list(view.shape) == list(t.shape) and list(view.padded_shape) == full_shape
    assert view.buffer_address() == whole.buffer_address(), "the dirty-padding view must keep the uploaded buffer"
    return view


@dataclass
class Call:
    """The device tensors and arguments of one call, and its reference."""

    case: Case
    ops: Operands
    a: object
    b: object
    bias: object
    kwargs: dict

    @property
    def args(self):
        return (self.a, self.b)

    def expected(self):
        return self.ops.expected()

    def device_tensors(self):
        return [t for t in (self.a, self.b, self.bias) if t is not None]


def make_call(case, device, seed=0, *, explicit_defaults=False):
    """Build the case's operands (seeded) on the device."""
    return upload(case, make_operands(case, seed), device, explicit_defaults=explicit_defaults)


def upload(case, ops, device, *, explicit_defaults=False):
    """Fresh device tensors of ``ops`` and the call's keywords. Only non-default keywords are passed (the defaults are
    part of what is tested), unless ``explicit_defaults``."""
    a = to_device(stored(ops.A, case.ta), case.dtype, device, dirty=case.dirty)
    b = to_device(stored(ops.B, case.tb), case.dtype, device, dirty=case.dirty)
    bias = None
    if ops.bias is not None:
        bias_dirty = case.dirty if case.bias == "1n" else None
        bias = to_device(ops.bias, case.dtype, device, dirty=bias_dirty)
    kwargs = {}
    if case.ta or explicit_defaults:
        kwargs["transpose_a"] = case.ta
    if case.tb or explicit_defaults:
        kwargs["transpose_b"] = case.tb
    if bias is not None or explicit_defaults:
        kwargs["bias"] = bias
    if case.fidelity != "HiFi4" or case.full_sync:
        kwargs["compute_kernel_config"] = compute_config(case.fidelity, case.full_sync)
    elif explicit_defaults:
        kwargs["compute_kernel_config"] = compute_config()
    return Call(case, ops, a, b, bias, kwargs)


def tolerance(case, expected):
    """The golden suite's per-dtype tolerance at the op's default HiFi4; LOWER_FIDELITY_PCC (+ the bfloat16 relative
    RMS default, so a scale error cannot hide behind PCC) below it."""
    if case.fidelity != "HiFi4":
        return Tolerance(pcc=LOWER_FIDELITY_PCC, rms=DEFAULT_TOLERANCES[(ttnn.bfloat16, True)][1])
    e = expected.double()
    scale = float(e.std()) if e.numel() > 1 else float(e.abs().max())
    if not math.isfinite(scale) or scale == 0.0:
        scale = 1.0
    if case.dtype == ttnn.bfloat16:
        return Tolerance(pcc=0.9999, allclose_rtol=2.0**-7, allclose_atol=1e-2 * scale)
    return Tolerance(pcc=0.999999, allclose_rtol=1e-5, allclose_atol=1e-5 * scale)


def check_result(out, case, expected):
    """Structure (logical + padded shape, dtype, TILE, DRAM interleaved, on device), then values."""
    assert isinstance(out, ttnn.Tensor), f"aten_mm must return one ttnn.Tensor, got {type(out)}"
    assert list(out.shape) == list(expected.shape), f"shape {list(out.shape)} != {list(expected.shape)}"
    assert list(out.padded_shape) == padded_shape(expected.shape), f"padded shape {list(out.padded_shape)}"
    assert out.dtype == case.dtype, f"dtype {out.dtype} != {case.dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"layout {out.layout}"
    assert ttnn.is_tensor_storage_on_device(out), "the output must be on device"
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM, f"output buffer type {mc.buffer_type}"
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"output memory layout {mc.memory_layout}"
    return check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=case.dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(case, expected),
    )


def fresh_program_cache(device):
    """A known, enabled, empty program cache."""
    if hasattr(device, "enable_program_cache"):
        device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0, "clear_program_cache left entries"
