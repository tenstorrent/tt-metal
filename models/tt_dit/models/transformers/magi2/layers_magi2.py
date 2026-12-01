# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Building blocks shared by the MAGI-2 preview and refiner DiTs (stage 1c: correct first, not fast).

Layout on the mesh: one sequence (CFG cond and uncond run as separate forwards) is padded at its end and split into
equal row shards over the sequence-parallel axis; the hidden state is replicated over the tensor-parallel axis.
Column-parallel linears take the full hidden and give each device its heads (or its slice of the MLP intermediate);
row-parallel linears give partial sums that `all_reduce` adds over the tensor-parallel axis.

Per-modality weights (MAGI's `num_modality=3` norms and linears) are applied with per-row 0/1 masks (video, audio,
text; padding rows belong to none): a linear computes all three outputs from one concatenated weight and keeps each
row's own. That costs 3x the FLOPs of those linears; slicing per-modality row ranges is a stage 4 item.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn

from ....layers.module import Module, Parameter
from ....utils import tensor

TILE = 32


def hifi4(device) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


@dataclass
class MeshLayout:
    """Mesh axes and collectives for one DiT. `sp` / `tp` are the extents of `sp_axis` / `tp_axis`."""

    mesh_device: ttnn.MeshDevice
    ccl_manager: object
    sp_axis: int
    tp_axis: int

    @property
    def sp(self) -> int:
        return tuple(self.mesh_device.shape)[self.sp_axis]

    @property
    def tp(self) -> int:
        return tuple(self.mesh_device.shape)[self.tp_axis]

    def all_reduce(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """Sum of `x` [1, 1, R, C] over the tensor-parallel axis, on every device (bf16 collectives)."""
        if self.tp == 1:
            return x
        x = ttnn.typecast(x, ttnn.bfloat16) if x.dtype != ttnn.bfloat16 else x
        x = self.ccl_manager.reduce_scatter(x, dim=3, mesh_axis=self.tp_axis)
        return self.ccl_manager.all_gather(x, dim=3, mesh_axis=self.tp_axis, use_hyperparams=False)

    def replicated(self, x: torch.Tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
        return tensor.from_torch(x, device=self.mesh_device, dtype=dtype, layout=layout)

    def rows(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        """Host [1, B, S_padded, C] -> device rows sharded over the sequence-parallel axis (dim 2)."""
        return tensor.from_torch(x, device=self.mesh_device, dtype=dtype, mesh_axes=[None, None, self.sp_axis, None])

    def rows_to_torch(self, x: ttnn.Tensor) -> torch.Tensor:
        return tensor.to_torch(x, mesh_axes=[None, None, self.sp_axis, None])


def modality_masks(modality_of_row: torch.Tensor, layout: MeshLayout, num_modality: int = 3) -> list[ttnn.Tensor]:
    """Per-row 0/1 masks [1, 1, R, 1] fp32 (sharded over SP) from a host vector of modality ids per padded row
    (-1 for padding)."""
    return [
        layout.rows((modality_of_row == m).float().view(1, 1, -1, 1), dtype=ttnn.float32)
        for m in range(num_modality)
    ]


def to_f32(x: ttnn.Tensor) -> ttnn.Tensor:
    return x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)


def to_bf16(x: ttnn.Tensor) -> ttnn.Tensor:
    return x if x.dtype == ttnn.bfloat16 else ttnn.typecast(x, ttnn.bfloat16)


def select_rows(parts: list[ttnn.Tensor], masks: list[ttnn.Tensor]) -> ttnn.Tensor:
    """sum_m masks[m] * parts[m]: each row keeps its own modality's value (fp32)."""
    out = None
    for part, mask in zip(parts, masks):
        term = ttnn.multiply(to_f32(part), mask)
        out = term if out is None else ttnn.add(out, term)
    return out


def rms(x: ttnn.Tensor, eps: float) -> ttnn.Tensor:
    """x * rsqrt(mean(x^2) + eps) over the last dim, in fp32."""
    x = to_f32(x)
    ms = ttnn.multiply(ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True), 1.0 / x.shape[-1])
    return ttnn.multiply(x, ttnn.rsqrt(ttnn.add(ms, eps)))


class MultiModalityRMSNorm(Module):
    """MAGI's MultiModalityRMSNorm: rms(x) * (1 + w_m) in fp32, w stored zero-centred [num_modality * dim]. With
    `num_modality` 3 each row takes its modality's weight (`masks`). Output fp32; callers round as the model does."""

    def __init__(self, dim: int, *, num_modality: int = 1, eps: float = 1e-6, mesh_device=None):
        super().__init__()
        self.dim, self.num_modality, self.eps = dim, num_modality, eps
        self.weight = Parameter(total_shape=[num_modality, 1, 1, dim], device=mesh_device, dtype=ttnn.float32)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].float().view(self.num_modality, 1, 1, self.dim) + 1.0

    def scale(self, masks: list[ttnn.Tensor] | None) -> ttnn.Tensor:
        w = self.weight.data
        rows = [ttnn.slice(w, [m, 0, 0, 0], [m + 1, 1, 1, self.dim]) for m in range(self.num_modality)]
        if self.num_modality == 1:
            return rows[0]
        return select_rows(rows, masks)

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor] | None = None) -> ttnn.Tensor:
        return ttnn.multiply(rms(x, self.eps), self.scale(masks))


class MagiLinear(Module):
    """MAGI's (multi-modality) bias-free linear, weight [num_modality * out, in] in torch.

    mode "col": out features split over the tensor-parallel axis; `segments` (sizes summing to `out`) are split
    separately, so device t gets [seg0 part t, seg1 part t, ...] (e.g. q, k, v heads), each part zero-padded to whole
    tiles. `out_perm` reorders the out features first (e.g. de-interleaving swiglu's gate / linear columns).
    mode "row": in features split over the tensor-parallel axis, each device's part zero-padded to whole tiles (so it
    takes a "col" linear's padded output); the output is a partial sum (see `MeshLayout.all_reduce`).
    mode "replicated": the whole weight on every device."""

    def __init__(self, in_features: int, out_features: int, *, layout: MeshLayout, mode: str = "replicated",
                 num_modality: int = 1, segments: list[int] | None = None, out_perm: torch.Tensor | None = None,
                 dtype=ttnn.bfloat16, bias: bool = False):  # fmt: skip
        super().__init__()
        assert mode in ("col", "row", "replicated")
        assert not bias or mode == "replicated", "biases only on replicated linears (the adapters)"
        self.layout, self.mode, self.num_modality = layout, mode, num_modality
        self.in_features, self.out_features = in_features, out_features
        self.segments = segments or [out_features]
        self.out_perm = out_perm
        tp = layout.tp if mode != "replicated" else 1
        self.parts = tp
        pad = lambda n: TILE * math.ceil(n / TILE)  # noqa: E731
        if mode == "col":
            assert all(s % tp == 0 for s in self.segments), (self.segments, tp)
            self.local_out = sum(pad(s // tp) for s in self.segments)
            shape, axes = [in_features, tp * num_modality * self.local_out], [None, layout.tp_axis]
        elif mode == "row":
            assert in_features % tp == 0
            self.local_in = pad(in_features // tp)
            self.local_out = out_features
            shape, axes = [tp * self.local_in, num_modality * out_features], [layout.tp_axis, None]
        else:
            self.local_out = out_features
            shape, axes = [in_features, num_modality * out_features], [None, None]
        self.weight = Parameter(total_shape=shape, mesh_axes=axes, device=layout.mesh_device, dtype=dtype)
        self.bias = (
            Parameter(total_shape=[1, num_modality * out_features], device=layout.mesh_device, dtype=dtype)
            if bias
            else None
        )
        self.compute = hifi4(layout.mesh_device)

    def _arrange_out(self, w: torch.Tensor) -> torch.Tensor:
        """[M * out, ...] -> per-device blocks [tp, M, local_out, ...] flattened to [tp * M * local_out, ...]."""
        m = self.num_modality
        w = w.reshape(m, self.out_features, *w.shape[1:])
        if self.out_perm is not None:
            w = w[:, self.out_perm]
        tp = self.parts if self.mode == "col" else 1
        segs = []
        for seg in torch.split(w, self.segments, dim=1):
            seg = seg.reshape(m, tp, -1, *seg.shape[2:])
            extra = (-seg.shape[2]) % TILE if self.mode == "col" else 0
            if extra:
                seg = torch.cat([seg, seg.new_zeros(m, tp, extra, *seg.shape[3:])], dim=2)
            segs.append(seg)
        w = torch.cat(segs, dim=2)  # [m, tp, local_out, ...]
        return w.transpose(0, 1).reshape(-1, *w.shape[3:])

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            w = self._arrange_out(state["weight"].float())  # [tp * M * local_out, in] or [M * out, in]
            if self.mode == "row":
                w = w.reshape(w.shape[0], self.parts, -1)
                w = torch.cat([w, w.new_zeros(w.shape[0], self.parts, self.local_in - w.shape[2])], dim=2)
                w = w.reshape(w.shape[0], -1)
            state["weight"] = w.T.contiguous()
        if "bias" in state:
            state["bias"] = self._arrange_out(state["bias"].float().view(-1, 1)).view(1, -1)

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor] | None = None, *, dtype=ttnn.bfloat16) -> ttnn.Tensor:
        """x [1, 1, R, in(_local)] -> [1, 1, R, local_out]. With several modalities each row keeps its own (fp32)."""
        y = ttnn.linear(x, self.weight.data, bias=self.bias.data if self.bias is not None else None,
                        compute_kernel_config=self.compute, dtype=dtype if self.num_modality == 1 else ttnn.float32)  # fmt: skip
        if self.num_modality == 1:
            return y
        n = self.local_out
        parts = [ttnn.slice(y, [0, 0, 0, m * n], [y.shape[0], y.shape[1], y.shape[2], (m + 1) * n])
                 for m in range(self.num_modality)]  # fmt: skip
        out = select_rows(parts, masks)
        return out if dtype == ttnn.float32 else ttnn.typecast(out, dtype)


def swiglu7(gate: ttnn.Tensor, up: ttnn.Tensor, alpha: float = 1.702, limit: float = 7.0) -> ttnn.Tensor:
    """MAGI's swiglu7 on de-interleaved halves, fp32: clamp(g, max=7) * sigmoid(1.702 g) * (clamp(u, +-7) + 1)."""
    g = ttnn.clamp(to_f32(gate), min=-3.0e38, max=limit)
    u = ttnn.clamp(to_f32(up), min=-limit, max=limit)
    return ttnn.multiply(ttnn.multiply(g, ttnn.sigmoid(ttnn.multiply(g, alpha))), ttnn.add(u, 1.0))


def swiglu7_scaled(gate: ttnn.Tensor, up: ttnn.Tensor, scale: ttnn.Tensor, alpha: float = 1.702,
                   limit: float = 7.0) -> ttnn.Tensor:  # fmt: skip
    """swiglu7(gate, up) * scale -> bf16, the clamps, sigmoid and +1 fused into three fp32 multiplies as input
    activations (gate / up fp32, scale fp32 broadcast over the last dim)."""
    op, act = ttnn.UnaryOpType, ttnn.UnaryWithParam
    g_max = act(op.MINIMUM, limit)
    swish = ttnn.multiply(gate, gate, input_tensor_a_activations=[g_max],
                          input_tensor_b_activations=[g_max, act(op.MUL_UNARY_SFPU, alpha), act(op.SIGMOID)])  # fmt: skip
    swish = ttnn.multiply(swish, scale)
    return ttnn.multiply(swish, up, dtype=ttnn.bfloat16, input_tensor_b_activations=[
        act(op.MAXIMUM, -limit), act(op.MINIMUM, limit), act(op.ADD_UNARY_SFPU, 1.0)])  # fmt: skip


def deinterleave_perm(n: int) -> torch.Tensor:
    """Out-feature order that turns MAGI's interleaved [g0, l0, g1, l1, ...] into [g0, g1, ... | l0, l1, ...]."""
    return torch.cat([torch.arange(0, n, 2), torch.arange(1, n, 2)])


def split_heads(x: ttnn.Tensor, heads: int, head_dim: int) -> ttnn.Tensor:
    """[1, 1, R, heads * head_dim] -> [1, heads, R, head_dim]."""
    r = x.shape[2]
    return ttnn.permute(ttnn.reshape(x, [1, r, heads, head_dim]), (0, 2, 1, 3))


def merge_heads(x: ttnn.Tensor) -> ttnn.Tensor:
    """[1, heads, R, head_dim] -> [1, 1, R, heads * head_dim]."""
    _, h, r, d = x.shape
    return ttnn.reshape(ttnn.permute(x, (0, 2, 1, 3)), [1, 1, r, h * d])


# ---------------------------------------------------------------- RoPE


def fourier_rope_table(coords: torch.Tensor, head_dim: int, bands: torch.Tensor | None = None) -> torch.Tensor:
    """MAGI's ElementWiseFourierEmbed (inverse-frequency bands, `in_pixels=False`), host: coords [L, 9] = (t, h, w,
    T, H, W, ref_T, ref_H, ref_W) -> [L, 6 * head_dim // 8] = (sin over (t, h, w) bands | cos ...). `bands`: the
    checkpoint's `rope.bands` buffer if given, else the default inverse-frequency bands."""
    if bands is None:
        bands = 1.0 / (10000.0 ** (torch.arange(0, head_dim // 8, 1, dtype=torch.int64).float() / (head_dim // 8)))
    bands = bands.float()
    xyz, sizes, refs = coords[:, :3].float(), coords[:, 3:6].float(), coords[:, 6:9].float()
    scales = (refs - 1) / (sizes - 1)
    scales[(refs == 1) & (sizes == 1)] = 1
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    proj = (xyz - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands
    return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


class PartialRope:
    """Non-interleaved RoPE on the first `rot` dims of each head (MAGI: 96 of 128), the rest passed through:
    out = x * cos + rotate_half(x) * sin, with rotate_half a +-1 permutation matmul. Tables [1, 1, R, head_dim] per
    row (sharded over SP), from `fourier_rope_table` rows (sin | cos halves)."""

    def __init__(self, table_rows: torch.Tensor, head_dim: int, layout: MeshLayout):
        """table_rows [S_padded, rot] host, in device row order (zeros for padding rows)."""
        half = table_rows.shape[-1] // 2
        sin, cos = table_rows[:, :half], table_rows[:, half:]
        pad = head_dim - 2 * half
        cos_full = torch.cat([cos, cos, torch.ones(cos.shape[0], pad)], dim=-1)
        sin_full = torch.cat([sin, sin, torch.zeros(sin.shape[0], pad)], dim=-1)
        self.cos = layout.rows(cos_full.view(1, 1, -1, head_dim))
        self.sin = layout.rows(sin_full.view(1, 1, -1, head_dim))
        p = torch.zeros(head_dim, head_dim)
        j = torch.arange(half)
        p[j + half, j] = -1.0
        p[j, j + half] = 1.0
        self.rot = layout.replicated(p.view(1, 1, head_dim, head_dim))
        self.compute = hifi4(layout.mesh_device)

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, H, R, D] fp32 -> fp32."""
        rotated = ttnn.matmul(x, self.rot, dtype=ttnn.float32, compute_kernel_config=self.compute)
        return ttnn.add(ttnn.multiply(x, self.cos), ttnn.multiply(rotated, self.sin))


def head_gate_expand(heads: int, head_dim: int, layout: MeshLayout) -> ttnn.Tensor:
    """0/1 [heads, heads * head_dim]: broadcasts a per-head gate over its head_dim columns."""
    e = torch.zeros(heads, heads * head_dim)
    for h in range(heads):
        e[h, h * head_dim : (h + 1) * head_dim] = 1.0
    return layout.replicated(e.view(1, 1, heads, heads * head_dim), dtype=ttnn.bfloat16)


def sdpa_setup(mesh_device, *, q_chunk: int, k_chunk: int, reserve: str, worker=None):
    """SDPA program config with one row ("row") or column ("column") of cores left for the ring's collectives, as the
    stage 1b op tests ran them (HiFi2, fp32_dest_acc off: streaming compute)."""
    grid = mesh_device.compute_with_storage_grid_size()
    if reserve == "row":
        worker, offset = worker or (grid.x, grid.y - 1), (0, grid.y - 1)
    else:
        worker, offset = worker or (grid.x - 1, grid.y), (grid.x - 1, 0)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*worker),
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False
    )
    return program_config, compute, offset


def padded_len(n: int, sp: int) -> int:
    return math.ceil(n / (TILE * sp)) * TILE * sp
