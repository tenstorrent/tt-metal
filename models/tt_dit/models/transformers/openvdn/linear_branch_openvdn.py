# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN linear-attention branch on device: everything the softmax window cannot see, summarised per video token.

Reference: OpenVDN/vdn-minimax-h3 @e262cb57, `BidirectionalLinearBranch`, in the released checkpoints'
configuration: short conv on K and V, `vdn_solve`, `bridge="alpha"`, text state, anchor frames read out as zero.

    features   K, V: depthwise 5x5 spatial conv per frame, then 5-tap temporal conv; Q, K, V: SiLU; Q, K: L2 norm
    statistics A = K^T diag(beta) K, B = V^T diag(beta) K per frame and head
    decay      alpha = exp(-exp(A_log) * softplus(up(down(frame mean)) + dt_bias)), fp32
    text state half the prompt written into a zero state as one chunk, the start of both scans
    solve      transition = Diag(alpha) (I + A)^-1, injection = B (I + A)^-1
    scans      forward and reverse over frames, then the boundary gather
    readout    q . state, RMSNorm over head_dim, times the low-rank sigmoid gate

All of it runs as the kernels of `kernels_openvdn`, intermediate results handed over in L1 where they can be (the
features to the statistics, the statistics to the solve, the readout's q features and gate to the readout).

Tensor parallel by head (`tp_mesh_axis`): every per-channel and per-head parameter is sharded on that axis. Within a
TP group the heads are split again over the SP devices (`head_split`), each of which runs the branch for its share
of the heads (2 on the 4x8 mesh) on every row of the sequence.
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
    of x, `gate_down` `[1, 1, R, d]` bf16 = `gate_down(x)` for every row of the sequence (the branch applies gate_up
    and the gate on its own heads), `text_beta` `[1, 1, T, H]` the same as `beta` for the prompt rows (or None)."""

    beta: ttnn.Tensor
    frame_mean: ttnn.Tensor
    gate_down: ttnn.Tensor
    text_beta: ttnn.Tensor | None = None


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
        that axis (padded to a multiple of the factor), `split_heads` each; the kernels take 2."""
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
        assert self.split_heads == kernels.ReadoutPrep.HEADS, f"{self.split_heads} heads per device, the kernels take 2"
        assert kernels.conv_fits(mesh_device, self.split_heads * head_dim), "the head split does not fit the grid"
        self.config = ops.compute_config(mesh_device)
        channels = num_heads * head_dim
        tp = tp_mesh_axis

        def fp32(shape, mesh_axes=None):
            return Parameter(total_shape=shape, device=mesh_device, dtype=ttnn.float32, mesh_axes=mesh_axes)

        # K and V conv taps as the conv kernel's weight pages (`kernels.conv_kv_pages`), bf16 like the reference's.
        for proj in ("k", "v"):
            setattr(
                self,
                f"{proj}_conv_pages",
                Parameter(
                    total_shape=[1, 1, ttnn.TILE_SIZE, channels],
                    device=mesh_device,
                    dtype=ttnn.bfloat16,
                    mesh_axes=[None, None, None, tp],
                ),
            )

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

        self._local: dict[str, ttnn.Tensor | tuple[ttnn.Tensor, ...]] = {}

    # ------------------------------------------------------------------ weights

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for proj in ("k", "v"):
            sp = state.pop(f"short_conv.{proj}_sp.weight", None)  # [C, 1, 5, 5]
            tm = state.pop(f"short_conv.{proj}_tm.weight", None)  # [C, 1, 5]
            if sp is not None and tm is not None:
                state[f"{proj}_conv_pages"] = kernels.conv_kv_pages(sp.bfloat16().float(), tm.bfloat16().float())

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

    def _local_channels(self, t: ttnn.Tensor) -> ttnn.Tensor:
        """This device's channels of the split from `[..., H*d]` channel rows."""
        padded = self.split_heads * self.split_factor * self.head_dim
        return ttnn.mesh_partition(_pad_dim(t, 3, padded), dim=3, cluster_axis=self.split_axis)

    def _conv_pages(self) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """The k and v conv weight pages for this device's channels (cached; the weights are loaded by then)."""
        if "conv_pages" not in self._local:
            self._local["conv_pages"] = tuple(
                self._local_channels(getattr(self, f"{proj}_conv_pages").data) for proj in ("k", "v")
            )
        return self._local["conv_pages"]

    def _gate_up_heads(self) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """gate_up's weight `[d, h d]` and bias `[1, h d]` cut to this device's heads (zero pad heads), cached."""
        if "gate_up" not in self._local:
            w, b = self.gate_up.weight.data, self.gate_up.bias.data
            w = self._local_channels(ttnn.reshape(w, [1, 1, w.shape[-2], w.shape[-1]]))
            b = self._local_channels(ttnn.reshape(b, [1, 1, 1, b.shape[-1]]))
            self._local["gate_up"] = (
                ttnn.reshape(w, [w.shape[-2], w.shape[-1]]),
                ttnn.reshape(b, [1, b.shape[-1]]),
            )
        return self._local["gate_up"]

    def _norm_rows(self) -> ttnn.Tensor:
        """The RMSNorm weight as `[1, 1, 32, d]` fp32 rows (cached; the weight is loaded by then)."""
        if "norm_rows" not in self._local:
            zeros = ops.zeros(self.mesh_device, [1, 1, ttnn.TILE_SIZE, self.head_dim], ttnn.float32)
            self._local["norm_rows"] = ttnn.add(zeros, self.norm_weight.data)
        return self._local["norm_rows"]

    def _readout_rows(self, rows: int, width: int, frame_rows: tuple[int, int, int]) -> ttnn.Tensor:
        """`[1, 1, rows, width]` bf16 zeros, made once per placement of the read-out frames (`frame_rows`: first row,
        frame stride, frame count) and shared by every layer: the readout writes only those rows, the same ones every
        call, so every other row stays zero. The next layer's readout writes into the same buffer, so the result must
        be consumed before then (`_heads_to_rows` copies it out at once)."""
        return ops.cached(
            self.mesh_device,
            ("readout_rows", rows, width, *frame_rows),
            lambda: ttnn.zeros(
                [1, 1, rows, width], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh_device
            ),
        )

    # ------------------------------------------------------------------ pieces

    def text_statistics(
        self, text_k: ttnn.Tensor, text_v: ttnn.Tensor, text_beta: ttnn.Tensor
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """`_text_state`'s statistics `A, B` `[1, h, d, d]` fp32 over all prompt rows as one chunk (no conv), for this
        device's heads. text_k, text_v: the prompt rows of this device's channels `[1, 1, T, h*d]`; text_beta:
        `[1, 1, T, H]`."""
        length, channels = text_k.shape[-2], text_k.shape[-1]
        unit = ops.constant(
            self.mesh_device, ("unit_tap", channels), lambda: torch.ones(1, 1, ttnn.TILE_SIZE, channels), ttnn.float32
        )
        key, value = (
            kernels.conv_temporal_features(
                kernels.conv_spatial(raw, unit, frames=1, frame_size=(1, length), kernel=1), None, l2=proj == "k"
            )
            for raw, proj in ((text_k, "k"), (text_v, "v"))
        )
        stride = -(-length // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        head_split = (self.split_axis, self.split_heads)
        return kernels.frame_statistics(key, value, text_beta, row0=0, frame_stride=stride, head_split=head_split)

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
        gated, normed readout `[1, 1, R, h*d]` bf16 in the same rows, zero outside the read-out frames. The kernels
        read their frames in place, and q . state covers whole frame slots, so the readout lands in the aligned rows
        without a re-layout (the slots' pad rows too: the attention zeroes them)."""
        assert kernels.conv_kv_fits(frame_size), f"frame {frame_size} too narrow or too wide for the k/v conv kernel"
        text_ab = None
        if text is not None:
            ts, te = text
            text_ab = self.text_statistics(rows_slice(k_heads, ts, te), rows_slice(v_heads, ts, te), rows.text_beta)

        frames = num_frames - 2
        bounds = [(lo - 1, hi - 1) for lo, hi in bounds[1 : num_frames - 1]]
        per_frame = frame_size[0] * frame_size[1]
        place = dict(row0=video_row + frame_stride, frame_stride=frame_stride)
        head_split = (self.split_axis, self.split_heads)

        features = kernels.conv_kv_features(
            k_heads, v_heads, *self._conv_pages(), frames=frames, frame_size=frame_size, l1=True, **place
        )
        stats = kernels.frame_statistics(
            features, None, rows.beta, row0=frame_stride, frame_stride=frame_stride, head_split=head_split, l1_out=True
        )
        ttnn.deallocate(features.buffer)
        alpha, log_alpha = kernels.frame_alpha(
            rows.frame_mean,
            self.alpha_down.data,
            self.alpha_up.data,
            self.alpha_dt_bias.data,
            self.alpha_scale.data,
            first=1,
            frames=frames,
            heads=self.split_heads,
            axis=self.split_axis,
        )
        # The readout's q features and gate, on the cores the solve leaves free (written into the readout cores' L1).
        prep = kernels.ReadoutPrep(q_heads, (rows.gate_down, *self._gate_up_heads()), frames=frames, **place)
        extra = None if text_ab is None else (*text_ab, 1.0 + (te - ts))
        transition, injection, *text_injection = kernels.delta_solve(
            stats, None, alpha, max_eig=1.0 + per_frame, extra=extra, companion=prep
        )
        ttnn.deallocate(stats.buffer)
        text_state = ttnn.multiply(text_injection[0], self.TEXT_STATE_SCALE) if text_injection else None
        prefix, suffix = kernels.frame_scan(transition, injection, text_state=text_state)
        state = kernels.state_gather(prefix, suffix, log_alpha, bounds, first=1, text_state=text_state)

        out = self._readout_rows(q_heads.shape[-2], q_heads.shape[-1], (place["row0"], frame_stride, frames))
        kernels.readout(prep, state, self._norm_rows(), out)
        prep.release()
        return out
