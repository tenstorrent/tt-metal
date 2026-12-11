# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN linear-attention branch on device: everything the softmax window cannot see, summarised per video token.

Reference: OpenVDN/vdn-minimax-h3 @e262cb57, `BidirectionalLinearBranch`, in the released checkpoints'
configuration: short conv on K and V, `vdn_solve`, `bridge="alpha"`, text state, anchor frames read out as zero.

    features   K, V: depthwise 5x5 spatial conv per frame, then 5-tap temporal conv; Q, K, V: SiLU; Q, K: L2 norm
    statistics A = K^T diag(beta) K, B = V^T diag(beta) K per frame and head      (`linear_ops_openvdn`)
    decay      alpha = exp(-exp(A_log) * softplus(up(down(frame mean)) + dt_bias)), fp32
    text state half the prompt written into a zero state as one chunk, the start of both scans
    solve      transition = Diag(alpha) (I + A)^-1, injection = B (I + A)^-1                (`delta_solve` kernel)
    scans      forward and reverse over frames (`frame_scan` kernel), then the boundary gather
    readout    q . state, RMSNorm over head_dim (`readout` kernel); the caller applies the low-rank sigmoid gate

Tensor parallel by head (`tp_mesh_axis`): every per-channel and per-head parameter is sharded on that axis. Within a
TP group the heads are split again over the SP devices (`head_split`), each of which runs the branch for its share
of the heads on every row of the sequence.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import torch

import ttnn

from ....layers.linear import ColParallelLinear, Linear
from ....layers.module import Module, Parameter
from . import kernels_openvdn as kernels
from . import linear_ops_openvdn as ops

Range = tuple[int, int]


@dataclasses.dataclass
class RowInputs:
    """The branch's per-row inputs, computed by the caller on its own rows: `beta` `[1, 1, F * slot, H]` =
    `sigmoid(beta_proj(x))` on the video's frame slots, `frame_mean` `[1, 1, F, hidden]` fp32 = the per-frame mean
    of x, `text_beta` `[1, 1, T, H]` the same as `beta` for the prompt rows (or None)."""

    beta: ttnn.Tensor
    frame_mean: ttnn.Tensor
    text_beta: ttnn.Tensor | None = None


def heads_column(x: ttnn.Tensor, num_frames: int, frame_rows: int | None = None) -> ttnn.Tensor:
    """Per-token, per-head scalars `[1, 1, F*S, H]` -> `[F, H, S, 1]` (beta as `frame_statistics` takes it). With
    `frame_rows`, each frame's slot of S rows holds `frame_rows` real ones first, and the result keeps those:
    `[F, H, frame_rows, 1]`."""
    rows, num_heads = x.shape[-2], x.shape[-1]
    per_frame = rows // num_frames
    x = ttnn.transpose(x, -2, -1)  # [1, 1, H, F*S]
    x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    x = ttnn.reshape(x, [num_heads, num_frames, 1, per_frame])
    x = ttnn.permute(x, (1, 0, 2, 3))
    x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
    x = ttnn.transpose(x, -2, -1)
    if frame_rows is not None and frame_rows != per_frame:
        x = ttnn.slice(x, [0, 0, 0, 0], [num_frames, num_heads, frame_rows, 1])
    return x


def _pad_dim(x: ttnn.Tensor, dim: int, size: int) -> ttnn.Tensor:
    """Zero-pad dim `dim` of a tensor to `size` (tile-aligned for the inner dims), by concatenating zeros."""
    if x.shape[dim] == size:
        return x
    shape = list(x.shape)
    shape[dim] = size - shape[dim]
    return ttnn.concat([x, ops.zeros(x.device(), shape, x.dtype, x.layout)], dim=dim)


def rows_slice(x: ttnn.Tensor, start: int, end: int) -> ttnn.Tensor:
    """Rows `[start, end)` of a `[1, 1, N, C]` tensor."""
    return ttnn.slice(x, [0, 0, start, 0], [1, 1, end, x.shape[-1]])


def softplus(x: ttnn.Tensor) -> ttnn.Tensor:
    """`F.softplus` (beta 1), written stably: `relu(x) + log1p(exp(-|x|))`."""
    return ttnn.add(ttnn.relu(x), ttnn.log1p(ttnn.exp(ttnn.neg(ttnn.abs(x)))))


class OpenVDNLinearBranch(Module):
    TEXT_STATE_SCALE = 0.5
    KERNEL = 5

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        mesh_device: ttnn.MeshDevice,
        head_split: tuple[int, int],
        tp_mesh_axis: int | None = None,
    ) -> None:
        """`num_heads` is the global head count; with `tp_mesh_axis` each device holds `num_heads / TP` of them
        (`num_local_heads`). `head_split = (mesh axis, factor)`: those heads are split again over the devices on
        that axis (padded to a multiple of the factor), `split_heads` each."""
        super().__init__()
        tp_factor = 1 if tp_mesh_axis is None else tuple(mesh_device.shape)[tp_mesh_axis]
        assert num_heads % tp_factor == 0, f"{num_heads} heads must divide across TP={tp_factor}"
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_local_heads = num_heads // tp_factor
        self.head_dim = head_dim
        self.mesh_device = mesh_device
        self.split_axis, self.split_factor = head_split
        self.split_heads = -(-self.num_local_heads // self.split_factor)
        assert kernels.conv_fits(mesh_device, self.split_heads * head_dim), "the head split does not fit the grid"
        self.config = ops.compute_config(mesh_device)
        channels = num_heads * head_dim
        tp = tp_mesh_axis

        def fp32(shape, mesh_axes=None):
            return Parameter(total_shape=shape, device=mesh_device, dtype=ttnn.float32, mesh_axes=mesh_axes)

        # K and V conv taps as tiles whose 32 rows all hold the channel weights (the feature kernels' operand).
        for proj in ("k", "v"):
            taps = self.KERNEL * self.KERNEL
            setattr(self, f"{proj}_sp_rows", fp32([taps, 1, ttnn.TILE_SIZE, channels], [None, None, None, tp]))
            setattr(self, f"{proj}_tm_rows", fp32([self.KERNEL, 1, ttnn.TILE_SIZE, channels], [None, None, None, tp]))

        linear = dict(mesh_device=mesh_device, compute_kernel_config=self.config)
        col = dict(mesh_device=mesh_device, compute_kernel_config=self.config, mesh_axis=tp)
        self.beta_proj = ColParallelLinear(hidden_size, num_heads, bias=False, **col)
        # alpha's two projections run fp32-grade (split operands), on bf16 weights.
        self.alpha_down = Parameter(total_shape=[hidden_size, head_dim], device=mesh_device)
        self.alpha_up = Parameter(total_shape=[head_dim, channels], device=mesh_device, mesh_axes=[None, tp])
        self.alpha_dt_bias = fp32([1, 1, 1, channels], [None, None, None, tp])
        # exp(A_log), repeated over each head's channels
        self.alpha_scale = fp32([1, 1, 1, channels], [None, None, None, tp])
        self.gate_down = Linear(hidden_size, head_dim, bias=False, **linear)
        self.gate_up = ColParallelLinear(head_dim, channels, bias=True, **col)
        self.norm_weight = fp32([1, 1, 1, head_dim])

        self._local: dict[str, ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]] = {}

    # ------------------------------------------------------------------ weights

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rows = ttnn.TILE_SIZE
        for proj in ("k", "v"):
            for kind, taps in (("sp", self.KERNEL * self.KERNEL), ("tm", self.KERNEL)):
                weight = state.pop(f"short_conv.{proj}_{kind}.weight", None)  # [C, 1, k, k] or [C, 1, k]
                if weight is not None:
                    taps_c = weight.reshape(-1, taps).T.reshape(taps, 1, 1, -1)
                    state[f"{proj}_{kind}_rows"] = taps_c.expand(-1, -1, rows, -1).contiguous()

        for name, key in (("alpha_down", "alpha.down.weight"), ("alpha_up", "alpha.up.weight")):
            if key in state:
                state[name] = state.pop(key).T
        if "alpha.dt_bias" in state:
            state["alpha_dt_bias"] = state.pop("alpha.dt_bias").float().reshape(1, 1, 1, -1)
        if "alpha.A_log" in state:
            scale = torch.exp(state.pop("alpha.A_log").float())
            state["alpha_scale"] = scale.repeat_interleave(self.head_dim).reshape(1, 1, 1, -1)
        for src, dst in (("output_gate.down", "gate_down"), ("output_gate.up", "gate_up")):
            for k in [k for k in state if k.startswith(src + ".")]:
                state[dst + k.removeprefix(src)] = state.pop(k)
        if "norm.weight" in state:
            state["norm_weight"] = state.pop("norm.weight").float().reshape(1, 1, 1, -1)

    # ------------------------------------------------------------------ head split

    def _local_heads(self, t: ttnn.Tensor) -> ttnn.Tensor:
        """This device's heads of the split from a tensor with the TP device's heads on dim 1."""
        padded = self.split_heads * self.split_factor
        return ttnn.mesh_partition(_pad_dim(t, 1, padded), dim=1, cluster_axis=self.split_axis)

    def _local_channels(self, t: ttnn.Tensor) -> ttnn.Tensor:
        """This device's channels of the split from `[..., H*d]` channel rows."""
        padded = self.split_heads * self.split_factor * self.head_dim
        return ttnn.mesh_partition(_pad_dim(t, 3, padded), dim=3, cluster_axis=self.split_axis)

    def _conv_taps(self, proj: str) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """`proj`'s spatial and temporal tap tiles for this device's channels (cached; the weights are loaded)."""
        key = f"{proj}_taps"
        if key not in self._local:
            sp, tm = getattr(self, f"{proj}_sp_rows").data, getattr(self, f"{proj}_tm_rows").data
            self._local[key] = (self._local_channels(sp), self._local_channels(tm))
        return self._local[key]

    def _norm_rows(self) -> ttnn.Tensor:
        """The RMSNorm weight as `[1, 1, 32, d]` fp32 rows (cached; the weight is loaded by then)."""
        if "norm_rows" not in self._local:
            zeros = ops.zeros(self.mesh_device, [1, 1, ttnn.TILE_SIZE, self.head_dim], ttnn.float32)
            self._local["norm_rows"] = ttnn.add(zeros, self.norm_weight.data)
        return self._local["norm_rows"]

    def _readout_rows(self, rows: int, width: int) -> ttnn.Tensor:
        """`[1, 1, rows, width]` fp32 zeros, made once and shared by every layer: the fused readout writes only its
        frame rows, the same ones every call. The next layer's readout writes into the same buffer, so the result
        must be consumed before then (`_heads_to_rows` copies it out at once)."""
        return ops.cached(
            self.mesh_device,
            ("readout_rows", rows, width),
            lambda: ttnn.zeros(
                [1, 1, rows, width], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh_device
            ),
        )

    # ------------------------------------------------------------------ pieces

    def features(
        self,
        tokens: ttnn.Tensor,
        proj: str,
        num_frames: int,
        frame_size: tuple[int, int],
        *,
        use_conv: bool = True,
        row0: int = 0,
        frame_stride: int | None = None,
    ) -> ttnn.Tensor:
        """`prepare_linear_features` for this device's channels: the depthwise spatial conv (a unit 1x1 tap without
        `use_conv`, e.g. the text chunk as one 1 x T frame) straight into the head layout, then the temporal conv,
        SiLU and L2 norm (not for v). `[1, 1, R, C]` bf16 -> `[F, C / d, S, d]` bf16; frame f's rows start at
        `row0 + f * frame_stride` (default: contiguous frames from row 0)."""
        if use_conv:
            sp, tm = self._conv_taps(proj)
            kernel = self.KERNEL
        else:
            channels = tokens.shape[-1]
            sp = ops.constant(
                self.mesh_device,
                ("unit_tap", channels),
                lambda: torch.ones(1, 1, ttnn.TILE_SIZE, channels),
                ttnn.float32,
            )
            tm, kernel = None, 1
        y = kernels.conv_spatial(
            tokens, sp, frames=num_frames, frame_size=frame_size, kernel=kernel, row0=row0, frame_stride=frame_stride
        )
        return kernels.conv_temporal_features(y, tm, l2=proj != "v")

    def alpha(self, frame_mean: ttnn.Tensor) -> ttnn.Tensor:
        """`FrameKDAAlpha` of the per-frame means `[1, 1, F, hidden]` fp32: `[1, 1, F, H*d]` fp32."""
        delta = ops.split_matmul(frame_mean, [self.alpha_down.data], config=self.config)
        delta = ops.split_matmul(delta, [self.alpha_up.data], config=self.config)
        delta = ttnn.add(delta, self.alpha_dt_bias.data)
        return ttnn.exp(ttnn.neg(ttnn.multiply(softplus(delta), self.alpha_scale.data)))

    def output_gate(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """`sigmoid(output_gate(x))` `[1, 1, N, H*d]` for the readout."""
        return ttnn.sigmoid(self.gate_up(self.gate_down(x)))

    def text_state(self, text_k: ttnn.Tensor, text_v: ttnn.Tensor, text_beta: ttnn.Tensor) -> ttnn.Tensor:
        """`_text_state`: `TEXT_STATE_SCALE * (B (I + A)^-1)` over all prompt rows as one chunk, `[1, h, d_v, d_k]`
        fp32 for this device's heads. text_k, text_v: the prompt rows of this device's channels `[1, 1, T, h*d]`;
        text_beta: `[1, 1, T, H]`."""
        length = text_k.shape[-2]
        key, value = (
            self.features(raw, proj, 1, (1, length), use_conv=False) for raw, proj in ((text_k, "k"), (text_v, "v"))
        )
        a, b = ops.frame_statistics(key, value, self._local_heads(heads_column(text_beta, 1)), config=self.config)
        _, injection = kernels.delta_solve(a, b, None, max_eig=1.0 + length)
        return ttnn.multiply(injection, self.TEXT_STATE_SCALE)

    def forward(
        self,
        q_heads: ttnn.Tensor,
        k_heads: ttnn.Tensor,
        v_heads: ttnn.Tensor,
        *,
        video_row: int,
        frame_stride: int,
        num_frames: int,
        frame_size: tuple[int, int],
        bounds: Sequence[Range],
        text: tuple[int, int] | None,
        rows: RowInputs,
    ) -> ttnn.Tensor:
        """`BidirectionalLinearBranch.forward` with the anchor frames (0 and F-1) skipped, for this device's heads.

        q/k/v_heads: `[1, 1, R, h*d]` bf16 raw (pre-norm, pre-RoPE) projections, every row of the frame-aligned
        sequence for this device's `h` heads; frame f's tokens at rows `video_row + f * frame_stride ..`. text: the
        prompt's `(first, end)` rows in the same tensors, or None. rows: `RowInputs` for all F frames. Returns the
        ungated, normed readout `[1, 1, R, h*d]` fp32 in the same rows, zero outside the read-out frames. The features
        read their frames in place, and q . state covers whole frame slots, so the readout lands in the aligned rows
        without a re-layout (the slots' pad rows too: the attention zeroes them)."""
        text_state = None
        if text is not None:
            ts, te = text
            text_state = self.text_state(rows_slice(k_heads, ts, te), rows_slice(v_heads, ts, te), rows.text_beta)

        frames = num_frames - 2
        bounds = [(lo - 1, hi - 1) for lo, hi in bounds[1 : num_frames - 1]]
        per_frame = frame_size[0] * frame_size[1]
        row0 = video_row + frame_stride
        query = kernels.conv_temporal_features(q_heads, None, l2=True, rows=(frames, frame_stride, row0, frame_stride))
        key, value = (
            self.features(t, proj, frames, frame_size, row0=row0, frame_stride=frame_stride)
            for t, proj in ((k_heads, "k"), (v_heads, "v"))
        )

        beta = rows_slice(rows.beta, frame_stride, (1 + frames) * frame_stride)
        beta = self._local_heads(heads_column(beta, frames, per_frame))
        a, b = ops.frame_statistics(key, value, beta, config=self.config)
        alpha_rows = self._local_channels(self.alpha(rows_slice(rows.frame_mean, 1, num_frames - 1)))
        alpha = ops.rows_to_heads(alpha_rows, frames, self.split_heads, self.head_dim)
        transition, injection = kernels.delta_solve(a, b, alpha, max_eig=1.0 + per_frame)
        prefix, suffix = kernels.frame_scan(transition, injection, text_state=text_state)
        state = ops.gather_linear_state(prefix, suffix, alpha_rows, bounds, text_state=text_state, config=self.config)

        # One kernel from q and the state to the token-major rows; the rows outside the frames stay zero in a buffer
        # kept for the purpose (each call overwrites the same frame rows).
        state_t = ops.split_bf16(ttnn.transpose(state, -2, -1), 2)
        out = self._readout_rows(q_heads.shape[-2], query.shape[1] * self.head_dim)
        return kernels.readout(query, state_t, self._norm_rows(), out, row0=row0, frame_stride=frame_stride)
