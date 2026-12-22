# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 audio VAE encode: a DAC waveform encoder plus a causal-attention projection.

``(B, 1, samples)`` at 32 kHz to a 40 Hz, 32-channel posterior -- a hop of
``prod(encoder_rates) = 800``. Mono; stereo is batch 2.

Structure mirrors the reference one-for-one so the converted checkpoint loads with no
fixups. Everything nests under ``block`` ModuleLists because the reference uses
``nn.Sequential``, which is why the checkpoint keys read
``encoder.block.1.block.0.block.1.weight``.

Reused rather than rewritten, all from ``layers/audio_ops.py``:

* ``Snake`` with ``alpha_logscale=False`` -- the DAC activation stores ``alpha`` linearly,
  unlike the decoder's ``SnakeBeta`` which is log-scale;
* ``DilatedConv1d`` for the residual units' k=7 convs, whose ``eff_k // 2`` same-padding
  already equals the reference's ``((7-1)*d)//2``;
* ``_AlignedOutConv1d`` everywhere else, per its own docstring: a non-32-multiple channel
  count reaching ``conv3d`` produces a buffer whose page size does not divide its length.

The five strided channel-doubling convs pair ``kernel = 2 * stride`` with
``padding = ceil(stride / 2)``, passed through ``Conv1dViaConv3d``'s optional ``padding``
argument: the derived default ``eff_k // 2`` gives ``L/stride + 1`` instead of ``L/stride``.
The default stands, so LTX call sites are unaffected.

The reference's residual-unit shortcut crop is a no-op here -- the dilated conv's padding is
exact-same, so the crop width is zero -- but the lengths are asserted rather than assumed.
"""

from __future__ import annotations

import math

import torch

import ttnn

from ....layers.audio_ops import DEFAULT_MAX_C_IN_BLOCK, Snake, _AlignedOutConv1d, _all_gather_t
from ....layers.module import Module, ModuleList, release_device_cache
from ....layers.normalization import LayerNorm
from ....parallel.config import ParallelFactor
from ....parallel.manager import CCLManager
from ....utils.matmul import get_matmul_core_grid
from ....utils.tensor import local_device_to_torch
from ..vocoder_ltx import DilatedConv1d
from .blockings_minimax_h3_audio import register_h3_audio_blockings


def _zero_tail(
    x_BTC: ttnn.Tensor,
    tail_rows: int,
    *,
    mesh_device: ttnn.MeshDevice,
    parallel_config,
    cache: dict,
) -> ttnn.Tensor:
    """Zero the trailing ``tail_rows`` global rows of a ``(B, T_local, C)`` tensor, T-sharded or not.

    The mask is built on host and uploaded pre-sharded, since downsampled levels are not tile-aligned.
    """
    if tail_rows <= 0:
        return x_BTC
    factor = parallel_config.factor if parallel_config is not None else 1
    global_T = x_BTC.shape[1] * factor
    key = (global_T, tail_rows, x_BTC.get_dtype())
    mask = cache.get(key)
    if mask is None:
        m = torch.ones(1, global_T, 1, dtype=torch.float32)
        m[:, global_T - tail_rows :, :] = 0.0
        mapper = None
        if factor > 1:
            dims = [None, None]
            dims[parallel_config.mesh_axis] = 1
            mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims))
        mask = ttnn.from_torch(
            m, device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=x_BTC.get_dtype(), mesh_mapper=mapper
        )
        cache[key] = mask
    return ttnn.multiply(x_BTC, mask)


def _snake_row_major(snake: Snake, x_BTC: ttnn.Tensor) -> ttnn.Tensor:
    """Apply ``Snake`` and hand back ROW_MAJOR, which is what the next conv requires.

    LTX only ever uses ``Snake``/``SnakeBeta`` inside ``Activation1d``, whose resamplers own
    the layout. H3's DAC encoder applies a **bare** Snake between convolutions, and the
    elementwise chain inside it returns TILE, so ``Conv1dViaConv3d``'s ROW_MAJOR assertion
    fires without this.
    """
    return ttnn.to_layout(snake(x_BTC), ttnn.ROW_MAJOR_LAYOUT)


class MiniMaxH3AudioResidualUnit(Module):
    """``Snake -> dilated Conv1d(k=7) -> Snake -> Conv1d(k=1)``, plus a residual add."""

    def __init__(
        self,
        dim: int,
        dilation: int,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        parallel_config: ParallelFactor | None = None,
        ccl_manager: CCLManager | None = None,
        split_mode: str = "off",
    ) -> None:
        super().__init__()
        shared = dict(mesh_device=mesh_device, dtype=dtype, parallel_config=parallel_config, ccl_manager=ccl_manager)
        # Conv-only levers: Snake takes neither, so they ride a separate dict from `shared`.
        levers = dict(split_mode=split_mode)
        self.block = ModuleList(
            [
                Snake(dim, alpha_logscale=False, **{k: v for k, v in shared.items() if k != "ccl_manager"}),
                DilatedConv1d(dim, dim, kernel_size=7, dilation=dilation, **shared, **levers),
                Snake(dim, alpha_logscale=False, **{k: v for k, v in shared.items() if k != "ccl_manager"}),
                _AlignedOutConv1d(dim, dim, kernel_size=1, **shared, **levers),
            ]
        )

    def forward(self, x_BTC: ttnn.Tensor) -> ttnn.Tensor:
        residual = x_BTC
        for layer in self.block:
            x_BTC = _snake_row_major(layer, x_BTC) if isinstance(layer, Snake) else layer(x_BTC)
        assert x_BTC.shape[1] == residual.shape[1], (
            f"residual unit changed T from {residual.shape[1]} to {x_BTC.shape[1]}; "
            "the reference's centre crop is only a no-op when the dilated conv is exact-same"
        )
        return ttnn.add(residual, x_BTC)


class MiniMaxH3AudioEncoderBlock(Module):
    """Three residual units at dilations 1/3/9, then a strided channel-doubling conv."""

    def __init__(
        self,
        dim: int,
        stride: int,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        parallel_config: ParallelFactor | None = None,
        ccl_manager: CCLManager | None = None,
        split_mode: str = "off",
    ) -> None:
        super().__init__()
        shared = dict(mesh_device=mesh_device, dtype=dtype, parallel_config=parallel_config, ccl_manager=ccl_manager)
        levers = dict(split_mode=split_mode)
        inner = dim // 2
        self.stride = stride
        self.mesh_device = mesh_device
        self.parallel_config = parallel_config
        self._tail_mask_cache: dict = {}
        self.block = ModuleList(
            [
                MiniMaxH3AudioResidualUnit(inner, 1, **shared, **levers),
                MiniMaxH3AudioResidualUnit(inner, 3, **shared, **levers),
                MiniMaxH3AudioResidualUnit(inner, 9, **shared, **levers),
                Snake(inner, alpha_logscale=False, **{k: v for k, v in shared.items() if k != "ccl_manager"}),
                # kernel = 2 * stride with padding = ceil(stride / 2) is what makes the output
                # exactly L / stride; the class's default eff_k // 2 would give one extra frame.
                _AlignedOutConv1d(
                    inner,
                    dim,
                    kernel_size=2 * stride,
                    stride=stride,
                    padding=math.ceil(stride / 2),
                    **shared,
                    **levers,
                ),
            ]
        )

    def forward(self, x_BTC: ttnn.Tensor, *, tail_rows: int = 0) -> ttnn.Tensor:
        """``tail_rows`` > 0 marks trailing pad rows, re-zeroed after each conv."""
        expected_out = x_BTC.shape[1] // self.stride
        for layer in self.block:
            if isinstance(layer, Snake):
                x_BTC = _snake_row_major(layer, x_BTC)
            else:
                x_BTC = layer(x_BTC)
                if tail_rows:
                    if getattr(layer, "stride", (1,))[0] > 1:
                        tail_rows //= self.stride
                    x_BTC = _zero_tail(
                        x_BTC,
                        tail_rows,
                        mesh_device=self.mesh_device,
                        parallel_config=self.parallel_config,
                        cache=self._tail_mask_cache,
                    )
        assert (
            x_BTC.shape[1] == expected_out
        ), f"strided conv produced T={x_BTC.shape[1]}, expected {expected_out} -- check the padding override"
        return x_BTC


class MiniMaxH3AudioDACEncoder(Module):
    """``conv(1 -> encoder_dim, k7) -> 5 encoder blocks -> Snake -> conv(k3)``."""

    def __init__(
        self,
        *,
        encoder_dim: int = 64,
        encoder_rates: tuple[int, ...] = (2, 4, 4, 5, 5),
        latent_dim: int = 2048,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        parallel_config: ParallelFactor | None = None,
        ccl_manager: CCLManager | None = None,
        split_mode: str = "off",
    ) -> None:
        super().__init__()
        shared = dict(mesh_device=mesh_device, dtype=dtype, parallel_config=parallel_config, ccl_manager=ccl_manager)
        no_ccl = {k: v for k, v in shared.items() if k != "ccl_manager"}
        levers = dict(split_mode=split_mode)

        layers: list[Module] = [_AlignedOutConv1d(1, encoder_dim, kernel_size=7, **shared, **levers)]
        dim = encoder_dim
        for stride in encoder_rates:
            dim *= 2
            layers.append(MiniMaxH3AudioEncoderBlock(dim, stride, **shared, **levers))
        layers.append(Snake(dim, alpha_logscale=False, **no_ccl))
        layers.append(_AlignedOutConv1d(dim, latent_dim, kernel_size=3, **shared, **levers))
        self.block = ModuleList(layers)
        self.hop_length = math.prod(encoder_rates)
        self.mesh_device = mesh_device
        self.parallel_config = parallel_config
        self._tail_mask_cache: dict = {}

    def release_tail_masks(self) -> None:
        """Free the tail masks of this trunk and of its blocks."""
        for module in (self, *self.block):
            release_device_cache(getattr(module, "_tail_mask_cache", {}))

    def forward(self, x_BTC: ttnn.Tensor, *, tail_rows: int = 0) -> ttnn.Tensor:
        """``tail_rows`` marks trailing pad; see the block forward's docstring."""
        for layer in self.block:
            if isinstance(layer, Snake):
                x_BTC = _snake_row_major(layer, x_BTC)
            elif isinstance(layer, MiniMaxH3AudioEncoderBlock):
                x_BTC = layer(x_BTC, tail_rows=tail_rows)
                tail_rows //= layer.stride
            else:
                x_BTC = layer(x_BTC)
                if tail_rows:
                    x_BTC = _zero_tail(
                        x_BTC,
                        tail_rows,
                        mesh_device=self.mesh_device,
                        parallel_config=self.parallel_config,
                        cache=self._tail_mask_cache,
                    )
        return x_BTC


class MiniMaxH3AudioCausalAttention(Module):
    """Causal attention that narrows ``in_dim`` to ``out_dim`` by pooling, not concatenating.

    The heads are **mean-pooled away** rather than concatenated, and the surviving head
    dimension is average-pooled from ``in_dim // num_heads`` down to ``out_dim``. Since
    ``256 % 32 == 0``, that pool is exactly a mean over contiguous groups of 8, so it is a
    reshape and a mean rather than anything adaptive.

    The checkpoint stores one fused biasless ``qkv`` plus separate ``q_bias``/``v_bias`` and
    a frozen-zero ``zero_k_bias``; the converter folds all three into ``qkv.bias``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
    ) -> None:
        super().__init__()
        from ....layers.linear import Linear

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = in_dim // num_heads
        assert (
            self.head_dim % out_dim == 0
        ), f"head_dim {self.head_dim} must be a whole multiple of out_dim {out_dim} for the pool to be a plain mean"
        self.pool_group = self.head_dim // out_dim
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.qkv = Linear(in_dim, 3 * in_dim, bias=True, mesh_device=mesh_device, dtype=dtype)
        self.proj = Linear(out_dim, out_dim, bias=True, mesh_device=mesh_device, dtype=dtype)

    def forward(self, x_BSC: ttnn.Tensor) -> ttnn.Tensor:
        batch, seq_len, _ = x_BSC.shape
        # The qkv projection is 2048 -> 6144 over the whole latent sequence, and at a 10 s
        # clip (405 frames, batch 2 for stereo) the default matmul blocking overshoots L1
        # (1979264 B against 1572864 B). A smaller block trades a little throughput for a
        # working shape; the real fix is a tuned config, which is a performance-pass job.
        qkv = self.qkv(x_BSC, default_block_size=(4, 4, 4))
        query, key, value = (
            ttnn.permute(ttnn.reshape(part, (batch, seq_len, self.num_heads, self.head_dim)), (0, 2, 1, 3))
            for part in ttnn.chunk(qkv, 3, dim=-1)
        )
        # SDPA is bf16-only (`sdpa_device_operation.cpp:43`), so this one op is a bf16 island
        # inside the otherwise-fp32 audio path -- the same shape of compromise the visual
        # encoder makes for GroupNorm.
        query, key, value = (
            ttnn.typecast(t, ttnn.bfloat16) if t.get_dtype() != ttnn.bfloat16 else t for t in (query, key, value)
        )
        attended = ttnn.transformer.scaled_dot_product_attention(query, key, value, is_causal=True)
        if attended.get_dtype() != self.dtype:
            attended = ttnn.typecast(attended, self.dtype)

        # (B, heads, S, head_dim) -> mean over heads -> (B, S, head_dim)
        pooled = ttnn.mean(ttnn.permute(attended, (0, 2, 1, 3)), dim=2)
        pooled = ttnn.reshape(pooled, (batch, seq_len, self.out_dim, self.pool_group))
        pooled = ttnn.mean(pooled, dim=3)
        return self.proj(pooled)


class MiniMaxH3AudioGeGluMlp(Module):
    """Pre-norm GeGLU: ``w2(gelu_tanh(w0(norm(x))) * w1(norm(x)))``."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
    ) -> None:
        super().__init__()
        from ....layers.linear import Linear

        self.norm = LayerNorm(in_features, norm_eps=1e-5, bias=True, mesh_device=mesh_device)
        self.w0 = Linear(in_features, hidden_features, bias=True, mesh_device=mesh_device, dtype=dtype)
        self.w1 = Linear(in_features, hidden_features, bias=True, mesh_device=mesh_device, dtype=dtype)
        self.w2 = Linear(hidden_features, in_features, bias=True, mesh_device=mesh_device, dtype=dtype)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        normed = self.norm(x)
        # nn.GELU(approximate="tanh")
        gated = ttnn.gelu(self.w0(normed), variant=ttnn.GeluVariant.Tanh)
        return self.w2(ttnn.mul(gated, self.w1(normed)))


class MiniMaxH3AudioAttnProjection(Module):
    """``pre_block``: ``proj(norm3(x)) + attn(norm1(x))``, then ``+ mlp(norm2(.))``.

    Note the residual is a **projected** bypass, not ``x`` itself -- the block changes width
    from ``latent_dim`` to ``latent_channels`` inside the residual, which is unusual and
    easy to get wrong.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        *,
        mlp_ratio: int = 2,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
    ) -> None:
        super().__init__()
        from ....layers.linear import Linear

        self.norm1 = LayerNorm(in_dim, norm_eps=1e-5, bias=True, mesh_device=mesh_device)
        self.attn = MiniMaxH3AudioCausalAttention(in_dim, out_dim, num_heads, mesh_device=mesh_device, dtype=dtype)
        self.proj = Linear(in_dim, out_dim, bias=True, mesh_device=mesh_device, dtype=dtype)
        # One program for `proj` at every row count. Left to `Linear`, 128 rows or fewer take the 1D program, which
        # rounds a few sums differently: a voice encoded at its own length then differs from the same voice in the
        # fixed shape. These are the blocks the fixed shape gets from the default.
        self.proj_matmul_config = ttnn.MinimalMatmulConfig(
            M_block_size=8,
            K_block_size=8,
            N_block_size=2,
            subblock_h=2,
            subblock_w=2,
            compute_with_storage_grid_size=get_matmul_core_grid(mesh_device),
        )
        self.norm3 = LayerNorm(in_dim, norm_eps=1e-5, bias=True, mesh_device=mesh_device)
        self.norm2 = LayerNorm(out_dim, norm_eps=1e-5, bias=True, mesh_device=mesh_device)
        self.mlp = MiniMaxH3AudioGeGluMlp(out_dim, out_dim * mlp_ratio, mesh_device=mesh_device, dtype=dtype)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        projected = self.proj(self.norm3(x), matmul_config=self.proj_matmul_config)
        hidden = ttnn.add(projected, self.attn(self.norm1(x)))
        return ttnn.add(hidden, self.mlp(self.norm2(hidden)))


class MiniMaxH3AudioEncoder(Module):
    """Waveform to posterior: DAC trunk, ``pre_block``, then ``mean_proj`` / ``logs_proj``.

    Returns ``(mean, logs)`` as torch tensors. Sampling stays on host, matching how the
    visual encoder leaves its posterior draw to the caller.
    """

    def __init__(
        self,
        *,
        encoder_dim: int = 64,
        encoder_rates: tuple[int, ...] = (2, 4, 4, 5, 5),
        latent_dim: int = 2048,
        latent_channels: int = 32,
        num_attention_heads: int = 8,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        parallel_config: ParallelFactor | None = None,
        ccl_manager: CCLManager | None = None,
        split_mode: str = "full",
        max_c_in_block: int = DEFAULT_MAX_C_IN_BLOCK,
        stereo_split_axis: int | None = None,
        pad_samples: int = 0,
    ) -> None:
        super().__init__()
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.latent_channels = latent_channels
        self.hop_length = math.prod(encoder_rates)
        assert pad_samples % self.hop_length == 0, f"pad_samples {pad_samples} is not a whole number of hops"
        # The one device length every shorter waveform is zero-padded to, so each length runs the same programs.
        self.pad_samples = pad_samples
        self.stereo_split_axis = stereo_split_axis
        self.parallel_config = parallel_config
        self.ccl_manager = ccl_manager
        if parallel_config is not None and parallel_config.factor > 1:
            assert ccl_manager is not None, "a T-sharded audio encoder needs a ccl_manager for halos and the gather"
            assert (
                stereo_split_axis is None or stereo_split_axis != parallel_config.mesh_axis
            ), "stereo split and T-shard must use different mesh axes"

        # The precision levers default to accurate, same rationale as the decoder. H3-only: LTX
        # constructs the same conv classes with its own fast defaults. Kept as attributes so the
        # pipeline's device-weight cache key (`weights_variant`) reads the exact values this module
        # was built with.
        self.split_mode = split_mode
        self.max_c_in_block = max_c_in_block

        # Every H3 audio conv shape misses _FP32_BLOCKINGS; seed stubs before any conv is built.
        register_h3_audio_blockings(max_c_in_block=max_c_in_block)

        self.encoder = MiniMaxH3AudioDACEncoder(
            encoder_dim=encoder_dim,
            encoder_rates=encoder_rates,
            latent_dim=latent_dim,
            mesh_device=mesh_device,
            dtype=dtype,
            parallel_config=parallel_config,
            ccl_manager=ccl_manager,
            split_mode=split_mode,
        )
        self.pre_block = MiniMaxH3AudioAttnProjection(
            latent_dim, latent_channels, num_attention_heads, mesh_device=mesh_device, dtype=dtype
        )
        self.mean_proj = _AlignedOutConv1d(
            latent_channels,
            latent_channels,
            kernel_size=1,
            mesh_device=mesh_device,
            dtype=dtype,
            split_mode=split_mode,
        )
        self.logs_proj = _AlignedOutConv1d(
            latent_channels,
            latent_channels,
            kernel_size=1,
            mesh_device=mesh_device,
            dtype=dtype,
            split_mode=split_mode,
        )

    def forward(self, waveform_BCT: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, 1, samples)`` torch in, ``(mean, logs)`` each ``(B, 32, samples/800)`` torch.

        With a ``parallel_config`` the DAC trunk runs T-sharded and is gathered to full T for ``pre_block``.
        The rows are those of the waveform's own length: what pads it on device (to ``pad_samples``, to a T-shard
        multiple) is zeroed again after each conv, as a conv's own zero padding at the waveform's end would read.
        """
        _, channels, num_samples = waveform_BCT.shape
        assert channels == 1, f"the audio VAE is mono; stereo is batch 2. Got {channels} channels"
        assert (
            num_samples % self.hop_length == 0
        ), f"{num_samples} samples is not a whole number of {self.hop_length}-sample hops"
        num_latents = num_samples // self.hop_length

        sharded = self.parallel_config is not None and self.parallel_config.factor > 1
        device_samples = max(num_samples, self.pad_samples)
        if sharded:
            device_samples += (-device_samples) % (self.hop_length * self.parallel_config.factor)
        tail_samples = device_samples - num_samples

        batch = waveform_BCT.shape[0]
        split = self.stereo_split_axis is not None and batch > 1 and not ttnn.using_distributed_env()
        x = waveform_BCT.transpose(1, 2).float().contiguous()  # (B, T, 1)
        if tail_samples:
            x = torch.nn.functional.pad(x, (0, 0, 0, tail_samples))
        dims: list = [None, None]
        if split:
            axis_len = tuple(self.mesh_device.shape)[self.stereo_split_axis]
            assert batch <= axis_len, f"batch {batch} exceeds mesh axis {self.stereo_split_axis} ({axis_len})"
            x = x[[i % batch for i in range(axis_len)]]
            dims[self.stereo_split_axis] = 0
        if sharded:
            dims[self.parallel_config.mesh_axis] = 1
        mapper = None
        if split or sharded:
            mapper = ttnn.ShardTensor2dMesh(
                self.mesh_device, mesh_shape=tuple(self.mesh_device.shape), dims=tuple(dims)
            )
        x_device = ttnn.from_torch(
            x, device=self.mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=self.dtype, mesh_mapper=mapper
        )

        try:
            trunk = self.encoder(x_device, tail_rows=tail_samples)
        finally:
            # The tail masks live for one encode. An encoder a pipeline keeps loaded would hold them through the
            # replay of a trace captured before their upload, which may overwrite them.
            self.encoder.release_tail_masks()
        if sharded:
            trunk = ttnn.to_layout(trunk, ttnn.TILE_LAYOUT)
            trunk = _all_gather_t(self.ccl_manager, trunk, self.parallel_config)
        # pre_block is a transformer block, so it wants TILE; the convs want ROW_MAJOR.
        projected = self.pre_block(ttnn.to_layout(trunk, ttnn.TILE_LAYOUT))
        projected = ttnn.to_layout(projected, ttnn.ROW_MAJOR_LAYOUT)

        # The upload replicates and nothing here is fractured, so every device holds the same
        # result: read back one. A bare ``ttnn.to_torch`` asserts ``buffers.size() == 1`` and so
        # only works on a single-device mesh. Same fix as ``MiniMaxH3AudioDecoder.__call__``.
        def read(tensor: ttnn.Tensor) -> torch.Tensor:
            # See `MiniMaxH3AudioDecoder.__call__`: a storage slice keeps the parent's distribution
            # metadata and the converter rejects it on a multi-host mesh. The helper reads a shard this
            # host owns instead, which for a replicated tensor is the whole answer.
            if not split:
                return local_device_to_torch(tensor).float()
            shards = ttnn.get_device_tensors(tensor)
            num_cols = tuple(self.mesh_device.shape)[1]
            stride = num_cols if self.stereo_split_axis == 0 else 1
            return torch.cat([ttnn.to_torch(shards[r * stride]).float() for r in range(batch)], dim=0)

        mean = read(self.mean_proj(projected))
        logs = read(self.logs_proj(projected))
        mean, logs = mean[:, :num_latents], logs[:, :num_latents]
        return mean.transpose(1, 2).contiguous(), logs.transpose(1, 2).contiguous()
