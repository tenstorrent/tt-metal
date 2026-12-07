# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 operations built from ttnn ops. CPU references: `reference_magi2.py`.

- `MHCSinkhorn`: MAGI's mHC Sinkhorn-Knopp (exp(h - max), column then row normalisation, eps 1e-12), 4x4 per token
  kept flat as [T, 16] (padded to one tile wide); each normalisation is a matmul with a 0/1 matrix that sums a column
  (or row) and broadcasts it back. DeepSeek's `mhc_split_sinkhorn` starts from a row softmax and normalises
  row-then-column with eps 1e-6, so it is not used. The preview layer runs the same steps in its pre-mix op
  (mhc_mix.mhc_mix_sk) with this object's constants.
- `ring_attention_with_sink`: non-causal ring attention with per-head attention sinks.
"""

from __future__ import annotations

import torch

import ttnn

TILE = 32


def _hifi4(device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )


def _replicated(x: torch.Tensor, device, dtype, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )


# ---------------------------------------------------------------- mHC Sinkhorn


class MHCSinkhorn:
    """h_res = Sinkhorn(alpha * matmul_scale * x + bias) for x [..., T, n*n] fp32 (the res slice of the mHC
    projection, flattened row-major), output [..., T, n*n] fp32."""

    def __init__(self, device, alpha: float, bias: torch.Tensor, matmul_scale: float, n: int = 4, num_iters: int = 20,
                 eps: float = 1e-12):  # fmt: skip
        assert n * n <= TILE
        self.device, self.n, self.num_iters, self.eps = device, n, num_iters, eps
        self.scale = float(alpha) * matmul_scale
        nn_ = n * n
        self.bias_host = bias.float().reshape(-1)[:nn_].clone()
        bias_row = torch.zeros(1, 1, 1, TILE)
        bias_row[..., :nn_] = self.bias_host
        self.bias = _replicated(bias_row, device, ttnn.float32)
        idx = torch.arange(nn_)
        # Pad entries map to themselves, so their (meaningless) values stay finite through the divisions.
        col, row = torch.eye(TILE), torch.eye(TILE)
        col[:nn_, :nn_] = (idx[:, None] % n == idx[None, :] % n).float()  # sum over rows i of column j
        row[:nn_, :nn_] = (idx[:, None] // n == idx[None, :] // n).float()  # sum over columns j of row i
        self.col_sum = _replicated(col.view(1, 1, TILE, TILE), device, ttnn.float32)
        self.row_sum = _replicated(row.view(1, 1, TILE, TILE), device, ttnn.float32)
        self.compute = _hifi4(device)

    def _normalize(self, m: ttnn.Tensor, sums: ttnn.Tensor) -> ttnn.Tensor:
        s = ttnn.matmul(m, sums, dtype=ttnn.float32, compute_kernel_config=self.compute)
        return ttnn.divide(m, ttnn.add(s, self.eps))

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        nn_ = self.n * self.n
        shape = list(x.shape)
        if shape[-1] != TILE:
            x = ttnn.pad(x, [(0, 0)] * (len(shape) - 1) + [(0, TILE - shape[-1])], 0.0)
        h = ttnn.add(ttnn.multiply(x, self.scale), self.bias)
        m = ttnn.exp(ttnn.subtract(h, ttnn.max(h, dim=-1, keepdim=True)))
        for _ in range(self.num_iters):
            m = self._normalize(m, self.col_sum)
            m = self._normalize(m, self.row_sum)
        return ttnn.slice(m, [0] * len(shape), shape[:-1] + [nn_])


# ---------------------------------------------------------------- attention sink


def sink_tensor(sink: torch.Tensor, scale: float, mesh_device, tp_axis: int | None) -> ttnn.Tensor:
    """Per-head sink logits [H] -> the op's sink [1, H, 1, 1] bf16, heads sharded on `tp_axis`. The kernel multiplies
    the sink by the softmax scale with the QK logits, so it takes sink / scale (as gpt-oss)."""
    dims = [None, None]
    if tp_axis is not None:
        dims[tp_axis] = 1
    return ttnn.from_torch(
        (sink.float() / scale).view(1, -1, 1, 1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
    )


def ring_attention_with_sink(
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    sink: ttnn.Tensor | None,
    *,
    ccl_manager,
    sp_axis: int,
    logical_n: int,
    scale: float,
    program_config: ttnn.SDPAProgramConfig,
    compute_kernel_config: ttnn.DeviceComputeKernelConfig,
    ccl_core_grid_offset: tuple[int, int],
) -> ttnn.Tensor:
    """Non-causal ring attention over the sequence-parallel axis, no joint tokens, with a per-head sink from
    `sink_tensor` (None: no sink). q [B, H, N/sp, D] bf16, k / v bf16 or bf8. Needs fp32_dest_acc_en=False
    (streaming compute)."""
    mesh_device = q.device()
    out, _, _ = ttnn.transformer.ring_joint_scaled_dot_product_attention(
        q,
        k,
        v,
        None,
        None,
        None,
        persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(k.shape, 2, sp_axis, dtype=k.dtype),
        persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(v.shape, 2, sp_axis, dtype=v.dtype),
        joint_strategy="rear",
        logical_n=logical_n,
        program_config=program_config,
        compute_kernel_config=compute_kernel_config,
        dim=2,
        multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(sp_axis),
        num_links=ccl_manager.num_links,
        cluster_axis=sp_axis,
        mesh_device=mesh_device,
        topology=ccl_manager.topology,
        subdevice_id=ccl_manager.ccl_sub_device_id,
        ccl_core_grid_offset=ccl_core_grid_offset,
        scale=scale,
        attention_sink=sink,
    )
    return out
