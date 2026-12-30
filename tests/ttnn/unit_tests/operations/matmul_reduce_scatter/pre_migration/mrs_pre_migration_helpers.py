# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Inputs, an independent torch reference and output checks for the matmul_reduce_scatter pre-migration suite.

Data convention (as the golden suite's): a "stacked" host tensor has shape (R, C, *shape), where (R, C) is the mesh
shape and stacked[r, c] is what device (r, c) holds. The reference is pure torch: each device's partial A @ W in
fp32, summed over the group along ``cluster_axis`` (mesh columns for axis 1), and device p of the group keeps block p
of the scattered dim. Tolerances are the golden suite's (eval/golden_tests/matmul_reduce_scatter/helpers.py:
TOLERANCES, keyed by the weight dtype); every device is scored on its own and the worst one decides.
"""

from __future__ import annotations

import torch
import ttnn

CLUSTER_AXIS = 1
NUM_LINKS = 2

# eval/golden_tests/matmul_reduce_scatter/helpers.py TOLERANCES: (PCC >=, relative RMS <=), keyed by weight dtype.
TOLERANCES = {
    ttnn.bfloat16: (0.999, 0.02),
    ttnn.bfloat8_b: (0.998, 0.03),
}


def group_size(mesh, cluster_axis=CLUSTER_AXIS):
    return tuple(mesh.shape)[cluster_axis]


def device_scales(rows, cols):
    """Distinct per-device magnitudes, so a dropped, doubled or foreign partial changes every block visibly."""
    idx = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    return 1.0 + 0.25 * idx


def random_stacked(mesh, shape, *, seed, scale=1.0):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh.shape)
    x = torch.randn((rows, cols, *shape), dtype=torch.float32) * scale
    x = x * device_scales(rows, cols).view(rows, cols, *([1] * len(shape)))
    return x.to(torch.bfloat16)


def quantize_like_device(stacked, dtype):
    """The stacked tensor as the device holds it (block-float rounding is host-side, no device op)."""
    if dtype == ttnn.bfloat8_b:
        t = ttnn.from_torch(stacked.reshape(-1, stacked.shape[-1]).float(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
        return ttnn.to_torch(t).reshape(stacked.shape).to(torch.bfloat16)
    return stacked


def to_mesh(stacked, mesh, *, dtype, layout=ttnn.TILE_LAYOUT, memory_config=None):
    """Stacked (R, C, *shape) -> a mesh tensor whose device (r, c) holds stacked[r, c]."""
    rows, cols = stacked.shape[0], stacked.shape[1]
    assert (rows, cols) == tuple(mesh.shape), f"stacked {rows}x{cols} vs mesh {tuple(mesh.shape)}"
    whole = torch.cat([torch.cat(list(stacked[r]), dim=1) for r in range(rows)], dim=0)
    return ttnn.from_torch(
        whole,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(0, 1), mesh_shape=tuple(mesh.shape)),
    )


def reference(a_stacked, w_stacked, scatter_dim, cluster_axis=CLUSTER_AXIS):
    """Pure torch. Returns a stacked fp32 tensor (R, C, *out_shape)."""
    lead = a_stacked.dim() - 2 - 2  # A's leading (rank - 2) dims
    w = w_stacked.to(torch.float32).reshape(*w_stacked.shape[:2], *([1] * lead), *w_stacked.shape[2:])
    partial = torch.matmul(a_stacked.to(torch.float32), w)
    total = partial.sum(dim=cluster_axis, keepdim=True).expand_as(partial)
    rows, cols = a_stacked.shape[0], a_stacked.shape[1]
    g = (rows, cols)[cluster_axis]
    sd = scatter_dim if scatter_dim < 0 else scatter_dim - (a_stacked.dim() - 2)
    out = []
    for r in range(rows):
        out.append(torch.stack([torch.chunk(total[r, c], g, dim=sd)[(r, c)[cluster_axis]] for c in range(cols)]))
    return torch.stack(out)


def output_shape(a_shape, w_shape, scatter_dim, g):
    out = [*a_shape[:-1], w_shape[-1]]
    sd = scatter_dim if scatter_dim < 0 else scatter_dim - len(a_shape)
    out[sd] //= g
    return out


def per_device(out):
    return [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(out)]


def check_meta(out, *, shape, buffer_type, num_devices):
    assert isinstance(out, ttnn.Tensor), f"expected a ttnn.Tensor, got {type(out).__name__}"
    assert list(out.shape) == list(shape), f"shape {list(out.shape)} != {list(shape)}"
    assert out.dtype == ttnn.bfloat16, f"the output is bfloat16 whatever the activation dtype, got {out.dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"layout {out.layout}"
    mc = out.memory_config()
    assert mc.buffer_type == buffer_type, f"buffer type {mc.buffer_type} != {buffer_type}"
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"memory layout {mc.memory_layout}"
    assert len(ttnn.get_device_tensors(out)) == num_devices


def pcc_rel_rms(actual, expected):
    a, e = actual.flatten().double(), expected.flatten().double()
    ac, ec = a - a.mean(), e - e.mean()
    den = ac.norm() * ec.norm()
    pcc = (ac * ec).sum().item() / den.item() if den > 1e-30 else 0.0
    rms = ((a - e) ** 2).mean().sqrt().item() / max((e**2).mean().sqrt().item(), 1e-30)
    return pcc, rms


def check_values(out, expected, *, weight_dtype=ttnn.bfloat8_b):
    """Every device against its block of the reference; the worst device decides."""
    pcc_min, rms_max = TOLERANCES[weight_dtype]
    rows, cols = expected.shape[0], expected.shape[1]
    got = per_device(out)
    assert len(got) == rows * cols
    for idx, actual in enumerate(got):
        r, c = divmod(idx, cols)
        want = expected[r, c]
        assert list(actual.shape) == list(want.shape), f"device ({r},{c}): {list(actual.shape)} vs {list(want.shape)}"
        assert torch.isfinite(actual).all(), f"device ({r},{c}): non-finite output"
        pcc, rms = pcc_rel_rms(actual, want)
        assert (
            pcc >= pcc_min and rms <= rms_max
        ), f"device ({r},{c}): pcc {pcc:.6f} (>= {pcc_min}), rel rms {rms:.6f} (<= {rms_max})"


def check_exact(out, expected):
    rows, cols = expected.shape[0], expected.shape[1]
    for idx, actual in enumerate(per_device(out)):
        r, c = divmod(idx, cols)
        bad = (actual != expected[r, c]).sum().item()
        assert bad == 0, f"device ({r},{c}): {bad}/{actual.numel()} elements differ from the exact group sum"


class Case:
    """Host data, device tensors and the reference of one call."""

    def __init__(self, mesh, a_shape, w_shape, *, dtype=ttnn.bfloat16, scatter_dim=-2, seed=0):
        self.mesh, self.a_shape, self.w_shape, self.dtype, self.scatter_dim = mesh, a_shape, w_shape, dtype, scatter_dim
        a = random_stacked(mesh, a_shape, seed=seed)
        w = random_stacked(mesh, w_shape, seed=seed + 1, scale=w_shape[0] ** -0.5)
        self.a = quantize_like_device(a, dtype)
        self.w = quantize_like_device(w, ttnn.bfloat8_b)
        self.expected = reference(self.a, self.w, scatter_dim)

    def device_inputs(self, a_memory_config=None, w_memory_config=None):
        ta = to_mesh(self.a, self.mesh, dtype=self.dtype, memory_config=a_memory_config)
        tw = to_mesh(self.w, self.mesh, dtype=ttnn.bfloat8_b, memory_config=w_memory_config)
        return ta, tw

    def out_shape(self):
        return output_shape(self.a_shape, self.w_shape, self.scatter_dim, group_size(self.mesh))

    def check(self, out, *, buffer_type=ttnn.BufferType.DRAM, split_width=None, split_buffer_type=None):
        n = self.mesh.get_num_devices()
        shape = self.out_shape()
        if split_width is None:
            check_meta(out, shape=shape, buffer_type=buffer_type, num_devices=n)
            check_values(out, self.expected)
            return
        assert isinstance(out, (list, tuple)) and len(out) == 2, f"a split returns (lo, hi), got {type(out).__name__}"
        lo, hi = out
        check_meta(lo, shape=shape[:-1] + [split_width], buffer_type=buffer_type, num_devices=n)
        hi_type = buffer_type if split_buffer_type is None else split_buffer_type
        check_meta(hi, shape=shape[:-1] + [shape[-1] - split_width], buffer_type=hi_type, num_devices=n)
        check_values(lo, self.expected[..., :split_width])
        check_values(hi, self.expected[..., split_width:])


def buffer_type_of(memory_config):
    return ttnn.BufferType.DRAM if memory_config is None else memory_config.buffer_type
