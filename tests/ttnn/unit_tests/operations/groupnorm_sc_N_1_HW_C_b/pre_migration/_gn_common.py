# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Inputs, an independent reference and the output-contract checks of the groupnorm_sc_N_1_HW_C_b pre-migration suite.

Nothing here calls the operation: every test calls it through the ``groupnorm_sc_N_1_HW_C_b_op`` fixture of
``test_acceptance.py`` (the route selection). The reference is torch GroupNorm on the exact values the device holds
(bfloat8_b is quantized on the host first), in float64 (float32 for very large tensors), so it shares nothing with the
operation. Tolerances are the golden suite's ``helpers.TOLERANCES`` per dtype; ``eval.metrics.check_output`` checks
shape, dtype, layout, NaN / Inf, PCC and relative RMS.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import ttnn

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import TOLERANCES, shard_memory_config
from eval.metrics import check_output
from eval.sharding import shard_config

BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
INTERLEAVED = ttnn.TensorMemoryLayout.INTERLEAVED
BLOCK = ttnn.TensorMemoryLayout.BLOCK_SHARDED
HEIGHT = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
WIDTH = ttnn.TensorMemoryLayout.WIDTH_SHARDED
COL_MAJOR = ttnn.ShardOrientation.COL_MAJOR
ROW_MAJOR = ttnn.ShardOrientation.ROW_MAJOR

_TORCH_DTYPE = {BF16: torch.bfloat16, F32: torch.float32, B8: torch.bfloat16}


# --------------------------------------------------------------------------- values and reference


def host_values(t: torch.Tensor, dtype) -> torch.Tensor:
    """The values a device tensor of ``dtype`` holds for ``t``. bfloat8_b (shared exponent per 16-lane face row) is
    quantized by a host-only round trip, so the reference sees the operand the device sees."""
    if dtype == B8:
        return ttnn.to_torch(ttnn.from_torch(t.float(), dtype=B8, layout=TILE)).to(torch.bfloat16)
    return t.to(_TORCH_DTYPE[dtype])


def reference(x, num_groups, gamma=None, beta=None, eps=1e-5):
    """GroupNorm over the channels-last (N, 1, HW, C) tensor ``x``; float32 result."""
    compute = torch.float64 if x.numel() <= (1 << 25) else torch.float32
    N, _, HW, C = x.shape
    weight = None if gamma is None else gamma.to(compute).reshape(C)
    bias = None if beta is None else beta.to(compute).reshape(C)
    y = torch.nn.functional.group_norm(
        x.to(compute).reshape(N, HW, C).permute(0, 2, 1), num_groups, weight=weight, bias=bias, eps=eps
    )
    return y.permute(0, 2, 1).reshape(N, 1, HW, C).float()


def rel_rms(a, b):
    """RMS(a - b) / std(b), as eval.metrics computes relative RMS."""
    d = a.double() - b.double()
    return (d.pow(2).mean().sqrt() / b.double().std()).item()


# --------------------------------------------------------------------------- one call of the operation


@dataclass(frozen=True)
class Case:
    """One call: the input, its placement and the op's arguments.

    placement: None (DRAM interleaved), "L1" (L1 interleaved), ``(gx, gy)`` / ``(gx, gy, "HS")`` /
    ``(gx, gy, "COL")`` (the golden INPUTS shard grids, built by ``helpers.shard_memory_config``), or a ready
    ``ttnn.MemoryConfig``. out_l1: pass ``memory_config=ttnn.L1_MEMORY_CONFIG``. affine: "gamma_beta" |
    "gamma_only" | "no_affine" | "beta_only" (refused)."""

    shape: tuple
    num_groups: int
    dtype: object = BF16
    layout: object = TILE
    placement: object = None
    in_place: bool = False
    affine: str = "gamma_beta"
    affine_dtype: object = BF16
    affine_layout: object = RM
    eps: float = 1e-5
    out_l1: bool = False
    mean: float = 0.0
    std: float = 1.0
    seed: int = 0
    tolerance: tuple | None = None

    def but(self, **changes):
        return replace(self, **changes)


def input_memory_config(case: Case, device):
    p = case.placement
    if p is None:
        return DRAM
    if isinstance(p, str):
        assert p == "L1", p
        return L1
    if isinstance(p, ttnn.MemoryConfig):
        return p
    inputs = (tuple(case.shape), case.num_groups, (p[0], p[1]), *p[2:])
    return shard_memory_config(inputs, layout=case.layout, dtype=case.dtype, device=device)


def explicit_shard(shard_shape, grid, memory_layout, *, layout, dtype=BF16, orientation=ROW_MAJOR, device=None):
    return shard_config(
        shard_shape, grid, memory_layout, layout=layout, dtype=dtype, orientation=orientation, device=device
    )


@dataclass
class Prepared:
    case: Case
    x: torch.Tensor
    gamma: torch.Tensor | None
    beta: torch.Tensor | None
    expected: torch.Tensor
    mem: object
    tt_x: object
    tt_gamma: object
    tt_beta: object

    def args(self):
        return (self.tt_x, self.case.num_groups)

    def kwargs(self, **extra):
        kw = {}
        if self.tt_gamma is not None:
            kw["gamma"] = self.tt_gamma
        if self.tt_beta is not None:
            kw["beta"] = self.tt_beta
        if self.case.eps != 1e-5:
            kw["eps"] = self.case.eps
        if self.case.in_place:
            kw["in_place"] = True
        if self.case.out_l1:
            kw["memory_config"] = L1
        kw.update(extra)
        return kw


def torch_inputs(case: Case):
    g = torch.Generator().manual_seed(case.seed)
    x = host_values(torch.randn(case.shape, generator=g) * case.std + case.mean, case.dtype)
    C = case.shape[-1]
    gamma = beta = None
    if case.affine in ("gamma_beta", "gamma_only"):
        gamma = host_values(torch.randn((1, 1, 1, C), generator=g), case.affine_dtype)
    if case.affine in ("gamma_beta", "beta_only"):
        beta = host_values(torch.randn((1, 1, 1, C), generator=g), case.affine_dtype)
    return x, gamma, beta


def affine_to_device(t, case: Case, device):
    if t is None:
        return None
    return ttnn.from_torch(t, dtype=case.affine_dtype, layout=case.affine_layout, device=device, memory_config=DRAM)


def prepare(case: Case, device) -> Prepared:
    x, gamma, beta = torch_inputs(case)
    expected = reference(x, case.num_groups, gamma, beta, case.eps)
    mem = input_memory_config(case, device)
    tt_x = ttnn.from_torch(x, dtype=case.dtype, layout=case.layout, device=device, memory_config=mem)
    return Prepared(
        case,
        x,
        gamma,
        beta,
        expected,
        mem,
        tt_x,
        affine_to_device(gamma, case, device),
        affine_to_device(beta, case, device),
    )


# --------------------------------------------------------------------------- the output contract


def check_contract(out, *, case: Case, mem, expected, input_address=None, tolerance=None):
    """The output contract: a device tensor of the input's shape and dtype. Interleaved input -> TILE, interleaved, DRAM
    (L1 with memory_config=L1). Sharded input -> the input's layout and memory config (memory layout, L1, shard shape,
    grid, orientation). in_place -> the input's own buffer. Values against ``expected``."""
    assert isinstance(out, ttnn.Tensor), f"the op returns one ttnn.Tensor, got {type(out)}"
    assert ttnn.is_tensor_storage_on_device(out), "the output must live on the device"
    cfg = out.memory_config()
    if mem.is_sharded():
        assert (
            cfg.memory_layout == mem.memory_layout
        ), f"sharded output layout {cfg.memory_layout} != {mem.memory_layout}"
        assert cfg.buffer_type == ttnn.BufferType.L1, f"sharded output must be in L1, got {cfg.buffer_type}"
        assert list(cfg.shard_spec.shape) == list(
            mem.shard_spec.shape
        ), f"shard shape {cfg.shard_spec} != {mem.shard_spec}"
        assert cfg.shard_spec.grid == mem.shard_spec.grid, f"shard grid {cfg.shard_spec.grid} != {mem.shard_spec.grid}"
        assert (
            cfg.shard_spec.orientation == mem.shard_spec.orientation
        ), "the output keeps the input's shard orientation"
        expected_layout = case.layout
    else:
        assert (
            cfg.memory_layout == INTERLEAVED
        ), f"interleaved input must give an interleaved output, got {cfg.memory_layout}"
        want = ttnn.BufferType.L1 if case.out_l1 else ttnn.BufferType.DRAM
        assert cfg.buffer_type == want, f"interleaved output must be in {want}, got {cfg.buffer_type}"
        expected_layout = TILE
    if input_address is not None:
        if case.in_place:
            assert out.buffer_address() == input_address, "in_place=True must return the input's own buffer"
        else:
            assert out.buffer_address() != input_address, "an out-of-place output must not overwrite the input"
    tol = tolerance or case.tolerance or TOLERANCES[case.dtype]
    return check_output(
        out, expected, shape=list(case.shape), dtype=case.dtype, expected_layout=expected_layout, tolerance=tol
    )


def assert_holds(tensor, host, what):
    """``tensor`` on the device still holds exactly ``host``."""
    got = ttnn.to_torch(tensor)
    assert torch.equal(got.to(host.dtype), host), f"{what} changed"
