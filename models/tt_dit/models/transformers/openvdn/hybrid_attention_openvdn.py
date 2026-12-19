# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN hybrid attention on device: the MiniMax-H3 attention with its dense softmax replaced by a frame-window
softmax plus a linear-attention branch for everything outside the window.

Reference: OpenVDN/vdn-minimax-h3 @e262cb57, `HybridAttention`:

    softmax_output = to_out( softmax_gate(x) * window_softmax(q, k, v) )
    linear_readout = output_gate(x) * RMSNorm( linear_attention(q_raw, k_raw, v_raw) )
    output         = softmax_output + to_out_linear(linear_readout)       # video rows only

A subclass of `MiniMaxH3Attention`, so the shared H3 code is reused unchanged: the fused QKV projection, the QK norms
with RoPE, `to_out` and the weight relayout. The checkpoint's `orig.*` keys are the H3 attention's own.

The H3 relayout permutes Q and K channels within each head (`rope_channel_permutation`), so the raw q/k the linear
branch reads come out of `to_qkv` in that order. The branch is equivariant to it as long as every per-key-channel
parameter is permuted the same way: the K conv taps and alpha's `up` rows and `dt_bias` (`_prepare_torch_state`).
q . state and the readout are unchanged, and V is not permuted.

Tensor parallel by head, as H3. Sequence parallel on the frame-aligned packed layout (`HybridLayout.aligned_rows`):
the window runs on each device's own rows (`WindowSoftmax`), and the linear branch's per-head math gets its heads'
channels of the raw q/k/v for all rows through one all-to-all per projection (rows -> heads, 1/SP of a gather's
traffic) and returns its readout the same way (heads -> rows). Everything else runs on each device's own rows; pad
rows come out zero.
"""

from __future__ import annotations

import dataclasses

import torch

import ttnn

from ....layers.linear import ColParallelLinear
from ....utils import tensor
from ..minimax_h3.attention_minimax_h3 import MiniMaxH3Attention, rope_channel_permutation, vsa_k_chunk_size
from . import linear_ops_openvdn as ops
from .linear_branch_openvdn import OpenVDNLinearBranch, RowInputs, rows_slice
from .window_softmax_openvdn import AlignedGeometry, WindowLayout, WindowSoftmax, window_bounds


@dataclasses.dataclass(frozen=True)
class HybridLayout:
    """The packed sequence as the hybrid attention sees it (`SequenceLayout` in the model repo), in logical rows:
    video rows contiguous and frame-major from `video_start`, the prompt rows at `[text_start, text_start +
    text_len)`. The block takes its rows in the frame-aligned order `aligned_rows` gives."""

    seq_len: int
    video_start: int
    num_frames: int
    frame_height: int
    frame_width: int
    text_start: int = 0
    text_len: int = 0

    @property
    def tokens_per_frame(self) -> int:
        return self.frame_height * self.frame_width

    @property
    def video_end(self) -> int:
        return self.video_start + self.num_frames * self.tokens_per_frame

    def window_layout(self) -> WindowLayout:
        return WindowLayout(self.seq_len, self.video_start, self.num_frames, self.tokens_per_frame)

    def geometry(self, sp_factor: int) -> AlignedGeometry:
        return AlignedGeometry(self.window_layout(), sp_factor)

    def aligned_rows(self, sp_factor: int) -> tuple[torch.Tensor, int]:
        """`(row of each logical row in the aligned order, aligned length)`."""
        geo = self.geometry(sp_factor)
        return geo.valid.nonzero().flatten(), geo.total


class OpenVDNHybridAttention(MiniMaxH3Attention):
    """Set `.layout` (a `HybridLayout`) before each forward. Same call signature and output as `MiniMaxH3Attention`,
    with the rows in the layout's frame-aligned order."""

    def __init__(
        self,
        *,
        radius: int = 1,
        chunk: int = 5,
        anchor_frames: str = "both",
        enable_text_state: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.tp_factor = self.parallel_config.tensor_parallel.factor
        self.sp_factor = self.parallel_config.sequence_parallel.factor
        if self.vsa_config is not None or self.sp_factor < 2:
            raise NotImplementedError("OpenVDN hybrid attention: no VSA, and the sequence must be split over SP")
        if self.dynamic_length:
            raise NotImplementedError("OpenVDN hybrid attention: the layout fixes the length, no dynamic length")
        if anchor_frames != "both":
            raise NotImplementedError(f"anchor_frames={anchor_frames!r}; the released checkpoints use 'both'")
        self.radius = radius
        self.chunk = chunk
        self.anchor_frames = anchor_frames
        self.enable_text_state = enable_text_state
        self.layout: HybridLayout | None = None

        mesh_device = self.mesh_device
        config = ops.compute_config(mesh_device)
        tp_axis = self.tp_mesh_axis if self.tp_factor > 1 else None
        self.linear_attention = OpenVDNLinearBranch(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            mesh_device=mesh_device,
            tp_mesh_axis=tp_axis,
            head_split=(self.sp_mesh_axis, self.sp_factor),
        )
        col = dict(mesh_device=mesh_device, mesh_axis=tp_axis, compute_kernel_config=config)
        # Column-parallel like `to_out`: TP-gathered readout in, TP-fractured hidden out.
        self.to_out_linear = ColParallelLinear(self.inner_dim, self.hidden_size, bias=False, **col)
        # Per head, broadcast over head_dim through a 0/1 expansion matmul (exact: one nonzero per output).
        self.softmax_gate = ColParallelLinear(self.hidden_size, self.num_heads, bias=True, **col)
        expand = torch.repeat_interleave(torch.eye(self.n_local_heads), self.head_dim, dim=1)
        self.gate_expand = tensor.from_torch(expand.reshape(1, 1, *expand.shape), device=mesh_device)
        self.gate_config = config
        # The window's video rows run at H3's own SDPA setting (HiFi2; `sparse_ring_sdpa` has no fp32 accumulation),
        # the global rows dense at HiFi4 with fp32 accumulation, which a softmax over the whole sequence needs.
        self.global_rows_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        self._windows: dict[HybridLayout, WindowSoftmax] = {}
        self._cache: dict[tuple, ttnn.Tensor] = {}

    # ------------------------------------------------------------------ weights

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for key in [k for k in state if k.startswith("orig.")]:
            state[key.removeprefix("orig.")] = state.pop(key)
        for key in [k for k in state if k.startswith("softmax_gate.up.")]:
            state["softmax_gate." + key.removeprefix("softmax_gate.up.")] = state.pop(key)

        perm = rope_channel_permutation(self.head_dim, self.rotary_dim)
        key_channel_params = [f"linear_attention.short_conv.k_{p}.weight" for p in ("sp", "tm")] + [
            "linear_attention.alpha.up.weight",
            "linear_attention.alpha.dt_bias",
        ]
        for name in key_channel_params:
            if name in state:
                t = state[name]
                state[name] = t.reshape(self.num_heads, self.head_dim, *t.shape[1:])[:, perm].reshape(t.shape)

        super()._prepare_torch_state(state)

    # ------------------------------------------------------------------ forward

    def bounds(self, layout: HybridLayout) -> list[tuple[int, int]]:
        return window_bounds(layout.num_frames, self.radius, self.chunk)

    def full_cover(self, layout: HybridLayout) -> bool:
        """Every frame's window holds every frame (at most 10 frames with the released chunk 5, radius 1)."""
        return all(lo <= 0 and hi >= layout.num_frames - 1 for lo, hi in self.bounds(layout))

    def release_layout_state(self, keep: HybridLayout) -> None:
        """Drop the windows, cached masks and the device's shared cached tensors unless they are `keep`'s, so one
        layout's state stays resident, not one per served length. Untraced runs only: a captured trace replays into
        these buffers."""
        if keep in self._windows:
            return
        for t in self._cache.values():
            ttnn.deallocate(t)
        self._cache.clear()
        self._windows.clear()
        ops.release(self.mesh_device)

    def _window(self, layout: HybridLayout) -> WindowSoftmax:
        if layout not in self._windows:
            self._windows[layout] = WindowSoftmax(
                self.mesh_device,
                layout.window_layout(),
                self.bounds(layout),
                sp_axis=self.sp_mesh_axis,
                sp_factor=self.sp_factor,
                ring_sdpa=self._ring_sdpa,
                gather=lambda t: self._gather(t, dim=2, mesh_axis=self.sp_mesh_axis, factor=self.sp_factor),
                num_heads=self.n_local_heads,
                scale=self.head_dim**-0.5,
                compute_config=self.global_rows_compute_config,
            )
        return self._windows[layout]

    def forward(
        self,
        spatial_1BND: ttnn.Tensor,
        logical_n: ttnn.Tensor | None = None,
        rope_cos: ttnn.Tensor | None = None,
        rope_sin: ttnn.Tensor | None = None,
        addcmul_residual: ttnn.Tensor | None = None,
        addcmul_gate: ttnn.Tensor | None = None,
        cu_window_seqlens: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """spatial_1BND: `[1, 1, N_aligned / SP, hidden / TP]`, the frame-aligned rows fractured on SP and hidden on
        TP; rope tables fractured the same way on SP. Returns the attention output (or, with the addcmul pair,
        `residual + output * gate`) in the same distribution. `logical_n` and `cu_window_seqlens` are not used:
        `.layout` fixes the mask."""
        assert (addcmul_residual is None) == (addcmul_gate is None), "addcmul residual/gate come as a pair"
        layout = self.layout
        assert layout is not None, "set .layout to the packed sequence"
        geo = layout.geometry(self.sp_factor)
        padded_len = spatial_1BND.shape[2] * self.sp_factor
        assert padded_len == geo.total, f"aligned layout: {geo.total} rows, got {padded_len}"

        x_local = self._gather(spatial_1BND, dim=3, mesh_axis=self.tp_mesh_axis, factor=self.tp_factor)
        q_1BNF, k_1BNF, v_1BNF = self.to_qkv(
            x_local, force_transpose=False, compute_kernel_config=self.mm_compute_kernel_config
        )
        norm_kwargs = dict(
            num_heads_per_device=self.n_local_heads,
            per_head_norm=True,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            trans_mat=self.rope_trans_mat if rope_cos is not None else None,
        )
        q_BHNE = self.norm_q(q_1BNF, **norm_kwargs)
        k_BHNE = self.norm_k(k_1BNF, **norm_kwargs)
        v_BHNE, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            v_1BNF, num_heads=self.n_local_heads, num_kv_heads=0, transpose_k_heads=False
        )
        # When every window covers every frame the softmax is dense and the reference has no linear readout at all.
        linear = not self.full_cover(layout)
        if linear:
            rows = self._row_inputs(x_local, layout, geo)
            q_heads, k_heads, v_heads = (self._rows_to_heads(t) for t in (q_1BNF, k_1BNF, v_1BNF))

        window = self._window(layout)
        q_global = None
        if window.global_rows:
            g = window.global_rows

            def head_rows(t: ttnn.Tensor | None) -> ttnn.Tensor | None:
                return None if t is None else ttnn.slice(t, [0, 0, 0, 0], [1, 1, g, t.shape[-1]])

            q_global = self.norm_q(
                head_rows(q_1BNF), **{**norm_kwargs, "rope_cos": head_rows(rope_cos), "rope_sin": head_rows(rope_sin)}
            )
        softmax_BHNE = window(q_BHNE, k_BHNE, v_BHNE, q_global)
        for t in (q_BHNE, k_BHNE, v_BHNE):
            ttnn.deallocate(t)
        softmax_1BND = ttnn.unsqueeze(ttnn.transformer.concatenate_heads(softmax_BHNE), 0)
        ttnn.deallocate(softmax_BHNE)
        gate = ttnn.sigmoid(self.softmax_gate(x_local))
        gate = ttnn.matmul(gate, self.gate_expand, compute_kernel_config=self.gate_config)
        softmax_1BND = ttnn.multiply(softmax_1BND, gate)
        # Each device holds canonical heads [d * n_local, (d+1) * n_local), so gathering on TP rebuilds the
        # canonical inner order the column-parallel output projections expect.
        softmax_1BND = self._gather(softmax_1BND, dim=3, mesh_axis=self.tp_mesh_axis, factor=self.tp_factor)
        out = self.to_out(softmax_1BND, force_transpose=False, compute_kernel_config=self.mm_compute_kernel_config)

        if linear:
            text = None
            if self.enable_text_state and layout.text_len:
                text = (layout.text_start, layout.text_start + layout.text_len)
            readout = self.linear_attention(
                q_heads,
                k_heads,
                v_heads,
                video_row=geo.head,
                frame_stride=geo.slot,
                num_frames=layout.num_frames,
                frame_size=(layout.frame_height, layout.frame_width),
                bounds=self.bounds(layout),
                text=text,
                rows=rows,
            )
            readout = self._heads_to_rows(readout, self.n_local_heads * self.head_dim)
            readout = self._gather(readout, dim=3, mesh_axis=self.tp_mesh_axis, factor=self.tp_factor)
            out = ttnn.add(out, self.to_out_linear(readout))
        out = ttnn.multiply(out, self._valid_rows(geo))
        if addcmul_residual is not None:
            out = ttnn.addcmul(addcmul_residual, out, addcmul_gate)
        return out

    def _rows_to_heads(self, t: ttnn.Tensor) -> ttnn.Tensor:
        """`[1, 1, N / SP, H*d]` (this device's rows, this TP device's heads) -> `[1, 1, N, h*d]`: every row for the
        `h` heads of the linear branch's head split on this SP device (heads padded to a multiple of SP)."""
        width = self.linear_attention.split_heads * self.sp_factor * self.head_dim
        if t.shape[-1] < width:
            t = ttnn.pad(t, [(0, 0), (0, 0), (0, 0), (0, width - t.shape[-1])], 0.0)
        return self._all_to_all(t, in_dim=2, out_dim=3)

    def _heads_to_rows(self, t: ttnn.Tensor, width: int) -> ttnn.Tensor:
        """Inverse of `_rows_to_heads`: `[1, 1, N, h*d]` -> `[1, 1, N / SP, width]` (the real heads' channels)."""
        t = self._all_to_all(t, in_dim=3, out_dim=2)
        if t.shape[-1] > width:
            t = ttnn.slice(t, [0, 0, 0, 0], [1, 1, t.shape[2], width])
        return t

    def _all_to_all(self, t: ttnn.Tensor, *, in_dim: int, out_dim: int) -> ttnn.Tensor:
        """Over the SP devices: split `out_dim` into SP pieces, piece i to device i, concatenated along `in_dim` in
        device order."""
        return ttnn.experimental.all_to_all_async_generic(
            t,
            in_dim=in_dim,
            out_dim=out_dim,
            num_links=self.ccl_manager.num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.ccl_manager.get_topology(self.sp_mesh_axis),
            cluster_axis=self.sp_mesh_axis,
        )

    def _valid_rows(self, geo: AlignedGeometry) -> ttnn.Tensor:
        """`[1, 1, N / SP, 1]` per device: 1 on the aligned layout's real rows, 0 on its pad rows."""
        key = ("valid", geo.key)
        if key not in self._cache:
            valid = geo.valid.to(torch.float32).reshape(1, 1, geo.total, 1)
            self._cache[key] = tensor.from_torch(
                valid, device=self.mesh_device, dtype=ttnn.bfloat16, mesh_axes=[None, None, self.sp_mesh_axis, None]
            )
        return self._cache[key]

    def _ring_sdpa(
        self,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        block_mask: ttnn.Tensor,
        block_counts: ttnn.Tensor,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """`sparse_ring_sdpa` (kept blocks only) on SP-split `[1, H, N / SP, d]` q, k, v, with H3's ring setup and
        SDPA compute config. Returns the output and the op's K and V gather buffers (every shard but this device's
        own)."""
        rows = q.shape[2]
        buffer_k = self.ccl_manager.get_ag_ping_pong_buffer(
            k.shape, 2, self.sp_mesh_axis, dtype=k.dtype, capacity=self.kv_gather_capacity
        )
        buffer_v = self.ccl_manager.get_ag_ping_pong_buffer(
            v.shape, 2, self.sp_mesh_axis, dtype=v.dtype, capacity=self.kv_gather_capacity
        )
        out = ttnn.transformer.sparse_ring_sdpa(
            q,
            k,
            v,
            block_mask,
            persistent_output_buffer_k=buffer_k,
            persistent_output_buffer_v=buffer_v,
            logical_n=rows * self.sp_factor,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(*self.sdpa_worker_grid),
                q_chunk_size=WindowSoftmax.BLOCK,
                k_chunk_size=vsa_k_chunk_size(rows),
                exp_approx_mode=False,
            ),
            scale=self.head_dim**-0.5,
            compute_kernel_config=self.sdpa_compute_kernel_config,
            dim=2,
            multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(self.sp_mesh_axis),
            num_links=self.ccl_manager.num_links,
            cluster_axis=self.sp_mesh_axis,
            mesh_device=self.mesh_device,
            topology=self.ccl_manager.get_topology(self.sp_mesh_axis),
            subdevice_id=self.ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(self.sdpa_worker_grid[0], 0),
            use_column_major_ccl=True,
            block_counts=block_counts,
        )
        return out, buffer_k, buffer_v

    def _row_inputs(self, x_local: ttnn.Tensor, layout: HybridLayout, geo: AlignedGeometry) -> RowInputs:
        """The linear branch's per-row projections on this device's rows `x_local` `[1, 1, N / SP, hidden]`, as
        `RowInputs`: beta and the output gate's `gate_down(x)` gathered to the whole sequence (a few columns, one head
        wide: the branch applies gate_up and the gate on its own heads, so its readout comes back gated in bf16, not
        ungated in fp32); per-frame means as a 0/1 frame-selector matmul on the local rows (exact bf16 products summed
        in fp32, partial sums added over SP)."""
        branch = self.linear_attention
        beta = self._gather(
            ttnn.sigmoid(branch.beta_proj(x_local)), dim=2, mesh_axis=self.sp_mesh_axis, factor=self.sp_factor
        )
        sums = ttnn.matmul(
            self._frame_selector(layout, geo), x_local, dtype=ttnn.float32, compute_kernel_config=self.gate_config
        )
        sums = self._gather(sums, dim=1, mesh_axis=self.sp_mesh_axis, factor=self.sp_factor)
        sums = ttnn.sum(sums, dim=1, keepdim=True)
        sums = ttnn.slice(sums, [0, 0, 0, 0], [1, 1, layout.num_frames, sums.shape[-1]])
        text_beta = None
        if layout.text_len:
            text_beta = rows_slice(beta, layout.text_start, layout.text_start + layout.text_len)
        gate_down = self._gather(branch.gate_down(x_local), dim=2, mesh_axis=self.sp_mesh_axis, factor=self.sp_factor)
        return RowInputs(
            beta=rows_slice(beta, geo.head, geo.tail_start),
            frame_mean=ttnn.multiply(sums, 1.0 / layout.tokens_per_frame),
            gate_down=gate_down,
            text_beta=text_beta,
        )

    def _frame_selector(self, layout: HybridLayout, geo: AlignedGeometry) -> ttnn.Tensor:
        """`[1, 1, F_pad, N / SP]` bf16 per device: 1 where a local row belongs to video frame f."""
        key = ("frames", geo.key)
        if key not in self._cache:
            frames = layout.num_frames + (-layout.num_frames % ttnn.TILE_SIZE)
            sel = torch.zeros(1, 1, frames, geo.total)
            for f in range(layout.num_frames):
                start = geo.head + f * geo.slot
                sel[0, 0, f, start : start + layout.tokens_per_frame] = 1.0
            self._cache[key] = tensor.from_torch(
                sel, device=self.mesh_device, dtype=ttnn.bfloat16, mesh_axes=[None, None, None, self.sp_mesh_axis]
            )
        return self._cache[key]

    def _gather(self, t: ttnn.Tensor, *, dim: int, mesh_axis: int, factor: int) -> ttnn.Tensor:
        if factor == 1:
            return t
        return self.ccl_manager.all_gather(t, dim=dim, mesh_axis=mesh_axis, use_hyperparams=False)
