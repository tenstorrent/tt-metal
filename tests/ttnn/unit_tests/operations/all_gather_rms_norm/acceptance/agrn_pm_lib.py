# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared builders and checks of the all_gather_rms_norm pre-migration suite.

Inputs are built and checked with the golden suite's own helpers (eval/golden_tests/all_gather_rms_norm/helpers.py):
the pure-torch oracle `pytorch_all_gather_rms_norm` (each group's slices concatenated in group-position order, then
torch rms_norm / layer_norm over the full W in fp32), the stacked-tensor builders and `check_output` (PCC and
relative RMS against helpers.TOLERANCES[(dtype, fp32_dest_acc_en)], every device and every group-position slice on
its own). Nothing here imports the operation's package.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch
import ttnn

from tests.ttnn.unit_tests.operations.all_gather_rms_norm.agrn_ref.metrics import LOWER_FIDELITY_PCC, default_tolerance
from tests.ttnn.unit_tests.operations.all_gather_rms_norm.agrn_ref.helpers import (
    build_memory_config,
    check_output,
    create_ttnn_gamma,
    create_ttnn_input_tensor,
    gathered_shape,
    pytorch_all_gather_rms_norm,
    quantize_like_device,
    replicate,
)

BF16, F32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TL, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
IL = ttnn.TensorMemoryLayout.INTERLEAVED
HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
WS = ttnn.TensorMemoryLayout.WIDTH_SHARDED
RING, LINEAR = ttnn.Topology.Ring, ttnn.Topology.Linear

TORCH_DTYPE = {F32: torch.float32, BF16: torch.bfloat16, BF8: torch.bfloat16}


@dataclass(frozen=True)
class Case:
    """One call of the op. `gamma` is the weight layout (None = no gamma); beta shares gamma's dtype and layout.
    `out`: "default" (no memory_config: DRAM interleaved), "dram" (DRAM_MEMORY_CONFIG passed), "l1"
    (L1_MEMORY_CONFIG), "sharded" (an L1 shard spec of the gathered shape with the input's strategy).
    `minimal`: call with only cluster_axis (+ gamma/beta/norm_type/memory_config when set): every other argument
    takes its default (epsilon 1e-6, Linear, num_links None = all usable links, HiFi4 + fp32 DEST)."""

    shape: tuple
    dtype: object = BF16
    norm: str = "rms_norm"
    gamma: Optional[object] = RM
    gamma_dtype: object = BF16
    beta: bool = False
    mem: object = IL
    out: str = "default"
    cluster_axis: int = 1
    topology: object = RING
    num_links: Optional[int] = 2
    fp32_dest: bool = True
    fidelity: object = ttnn.MathFidelity.HiFi4
    epsilon: float = 1e-6
    minimal: bool = False

    def with_(self, **kw):
        return replace(self, **kw)


def compute_config(fp32_dest=True, fidelity=ttnn.MathFidelity.HiFi4):
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = fidelity
    cfg.fp32_dest_acc_en = fp32_dest
    cfg.math_approx_mode = False
    return cfg


def stacked_input(mesh, shape, dtype, *, seed, layer_norm=False, scale=1.0, offset=0.0):
    """Distinct randn data per device, (R, C, *shape), as the device will hold it (bf8b block rounding applied).
    LayerNorm inputs get an independent per-row mean offset N(0, 2^2) (golden convention): a mean taken per slice or
    no mean subtraction cannot pass."""
    g = torch.Generator().manual_seed(seed)
    rows, cols = tuple(mesh.shape)
    x = torch.randn((rows, cols, *shape), generator=g, dtype=torch.float32) * scale + offset
    if layer_norm:
        x = x + torch.randn((rows, cols, *shape[:-1], 1), generator=g, dtype=torch.float32) * 2.0
    return quantize_like_device(x.to(TORCH_DTYPE[dtype]), dtype)


def weight(W, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((W,), generator=g, dtype=torch.float32).to(TORCH_DTYPE[dtype])


def input_memory_config(mesh, case):
    return build_memory_config(case.mem, TL, list(case.shape), mesh, dtype=case.dtype)


def output_memory_config(mesh, case, out_shape):
    if case.out == "default":
        return None
    if case.out == "dram":
        return ttnn.DRAM_MEMORY_CONFIG
    if case.out == "l1":
        return ttnn.L1_MEMORY_CONFIG
    assert case.out == "sharded" and case.mem != IL
    return build_memory_config(case.mem, TL, list(out_shape), mesh, dtype=case.dtype)


@dataclass
class Built:
    case: Case
    G: int
    out_shape: tuple
    x: torch.Tensor
    tx: object
    gamma: Optional[torch.Tensor]
    beta: Optional[torch.Tensor]
    kwargs: dict
    expected: torch.Tensor
    out_mc: Optional[object]


def build(mesh, case, *, seed=0, x=None, gamma=None, beta=None):
    """Device tensors, call kwargs and the independent torch reference for `case` on `mesh`."""
    G = tuple(mesh.shape)[case.cluster_axis]
    out_shape = gathered_shape(tuple(case.shape), G)
    W = out_shape[-1]
    ln = case.norm == "layer_norm"
    if x is None:
        x = stacked_input(mesh, case.shape, case.dtype, seed=seed, layer_norm=ln)
    kwargs = {"cluster_axis": case.cluster_axis}
    if case.gamma is not None:
        gamma = weight(W, case.gamma_dtype, seed + 101) if gamma is None else gamma
        kwargs["gamma"] = create_ttnn_gamma(gamma, mesh, dtype=case.gamma_dtype, layout=case.gamma)
        if case.beta:
            beta = weight(W, case.gamma_dtype, seed + 202) if beta is None else beta
            kwargs["beta"] = create_ttnn_gamma(beta, mesh, dtype=case.gamma_dtype, layout=case.gamma)
    else:
        gamma = beta = None
    if not case.beta:
        beta = None
    if ln or not case.minimal:
        kwargs["norm_type"] = case.norm
    if not case.minimal:
        kwargs.update(
            epsilon=case.epsilon,
            topology=case.topology,
            num_links=case.num_links,
            compute_kernel_config=compute_config(case.fp32_dest, case.fidelity),
        )
    out_mc = output_memory_config(mesh, case, out_shape)
    if out_mc is not None:
        kwargs["memory_config"] = out_mc
    tx = create_ttnn_input_tensor(x, mesh, dtype=case.dtype, layout=TL, memory_config=input_memory_config(mesh, case))
    expected = pytorch_all_gather_rms_norm(x, gamma, case.cluster_axis, case.epsilon, norm_type=case.norm, beta=beta)
    return Built(case, G, out_shape, x, tx, gamma, beta, kwargs, expected, out_mc)


def addresses(t):
    return [d.buffer_address() for d in ttnn.get_device_tensors(t)]


def check(out, b, *, mesh, expected=None, values=True):
    """Values (golden check_output) and metadata: shape, dtype, TILE layout, placement on every mesh device, and the
    requested output memory config (DRAM interleaved by default; an L1 shard spec exactly as requested)."""
    c = b.case
    assert isinstance(out, ttnn.Tensor), f"expected one ttnn.Tensor, got {type(out)}"
    assert len(ttnn.get_device_tensors(out)) == mesh.get_num_devices()
    mc = out.memory_config()
    if b.out_mc is None or b.out_mc.memory_layout == IL:
        want_bt = ttnn.BufferType.L1 if c.out == "l1" else ttnn.BufferType.DRAM
        assert mc.memory_layout == IL and mc.buffer_type == want_bt, f"output memory config {mc}"
    else:
        assert mc.memory_layout == b.out_mc.memory_layout and mc.buffer_type == ttnn.BufferType.L1, f"{mc}"
        assert mc.shard_spec is not None, f"{mc}"
        assert list(mc.shard_spec.shape) == list(b.out_mc.shard_spec.shape), f"{mc}"
        assert mc.shard_spec.grid == b.out_mc.shard_spec.grid, f"{mc}"
    assert list(out.padded_shape)[-1] % 32 == 0 and list(out.padded_shape)[-2] % 32 == 0
    assert list(out.shape) == list(b.out_shape) and out.dtype == c.dtype and out.layout == TL
    if not values:
        return
    targets = {}
    if c.fidelity != ttnn.MathFidelity.HiFi4:
        # helpers.TOLERANCES is measured at HiFi4; a lower fidelity takes the shared lower-fidelity limits
        # (eval/metrics.py: LOWER_FIDELITY_PCC and the DEFAULT_TOLERANCES RMS of (dtype, fp32_dest_acc_en)).
        targets = {"pcc_target": LOWER_FIDELITY_PCC, "rms_target": default_tolerance(c.dtype, c.fp32_dest)[1]}
    check_output(
        out,
        b.expected if expected is None else expected,
        shape=b.out_shape,
        dtype=c.dtype,
        fp32_dest_acc_en=c.fp32_dest,
        expected_layout=TL,
        group=b.G,
        **targets,
    )


def check_input_untouched(b):
    """The input is read-only: every device still holds exactly its slice (sharded inputs are consumed in place)."""
    cols = b.x.shape[1]
    for idx, t in enumerate(ttnn.get_device_tensors(b.tx)):
        r, c = divmod(idx, cols)
        got = ttnn.to_torch(t).to(torch.float32)
        assert torch.equal(got, b.x[r, c].to(torch.float32)), f"input of device ({r},{c}) was modified"


def garbage_output(mesh, b, memory_config, fill=7.0):
    """A preallocated output of the gathered shape, prefilled with `fill` so stale data cannot pass for a result."""
    full = torch.full(b.out_shape, fill, dtype=TORCH_DTYPE[b.case.dtype])
    return create_ttnn_input_tensor(
        replicate(full, mesh), mesh, dtype=b.case.dtype, layout=TL, memory_config=memory_config
    )


def call(op, mesh, b, **extra):
    """One op call; returns (output, program-cache entries added by that call only)."""
    before = mesh.num_program_cache_entries()
    out = op(b.tx, **{**b.kwargs, **extra})
    return out, mesh.num_program_cache_entries() - before


def case_id(c):
    g = "nog" if c.gamma is None else ("gRM" if c.gamma == RM else "gTL")
    if c.gamma is not None and c.gamma_dtype == F32:
        g += "f32"
    parts = [
        "x".join(map(str, c.shape)),
        c.dtype.name.lower(),
        "ln" if c.norm == "layer_norm" else "rms",
        g + ("b" if c.beta else ""),
        c.mem.name.split("_")[0].lower()[:6],
        c.out,
        f"ax{c.cluster_axis}",
        c.topology.name.lower(),
        f"L{c.num_links}",
    ]
    if not c.fp32_dest:
        parts.append("dest16")
    if c.fidelity != ttnn.MathFidelity.HiFi4:
        parts.append(c.fidelity.name)
    if c.minimal:
        parts.append("defaults")
    return "-".join(parts)
