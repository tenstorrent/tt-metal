# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""LTX-2 audio vocoder (Stage B): BigVGAN-v2 with AMP1 blocks.

fp32 mandatory: bf16 accumulation degrades spectral metrics through the 108-conv
chain, so every Conv1d/Snake/anti-alias filter runs at ``dtype=ttnn.float32`` (HiFi4
+ ``fp32_dest_acc_en`` + ``packer_l1_acc``). Works on ``(B, C, T)`` torch, converted
to ``(B, T, C)`` ROW_MAJOR at the device boundary for ``Conv1dViaConv3d``.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Sequence

import torch

import ttnn

from ...layers.audio_aa_snake import FusedActivation1d
from ...layers.audio_ops import (
    ConvTranspose1dViaConv3d,
    Snake,
    SnakeBeta,
    _AlignedOutConv1d,
    _all_gather_t,
    _partition_t,
    _set_tpad_tail,
    channel_factor,
    partition_channel,
)
from ...layers.audio_pack import PackedActivation1d, PackedConv1d
from ...layers.audio_resample import Activation1d
from ...layers.module import Module, ModuleList, release_device_cache
from ...parallel.config import ParallelFactor
from ...parallel.manager import CCLManager
from ...utils.tensor import local_device_to_torch
from ...utils.tracing import traced_function

TILE_HEIGHT = ttnn.TILE_SIZE  # 32; the per-shard T-height floor for HEIGHT_SHARDED convs
# Decode traces one H3 vocoder keeps live: one per clip length the H3 pipeline's own warm captures
# (MINIMAX_H3_DURATIONS_S), so serving's mixed lengths replay and that warm releases none. One more
# length releases the least recently used.
_AUDIO_TRACES_KEPT = 12


def _reshape_rows(x: ttnn.Tensor, shape) -> ttnn.Tensor:
    """Reshape, freeing x."""
    y = ttnn.reshape(x, shape)
    try:
        distinct = y.buffer_address() != x.buffer_address()
    except Exception:  # noqa: BLE001 -- no address on this tensor kind: keep both alive rather than risk a free
        distinct = False
    if distinct:
        ttnn.deallocate(x)
    return y


def _batch_sharded_to_torch(x_dev: ttnn.Tensor, axis: int, batch: int) -> torch.Tensor:
    """Stack batch items from mesh axis."""
    mesh_device = x_dev.device()
    view = mesh_device.get_view() if ttnn.using_distributed_env() else None
    coords = list(x_dev.tensor_topology().mesh_coords())
    shards = ttnn.get_device_tensors(x_dev)
    parts = []
    for b in range(batch):
        for coord, shard in zip(coords, shards):
            if int(coord[axis]) == b and (view is None or view.is_local(coord)):
                parts.append(ttnn.to_torch(shard))
                break
        else:
            raise RuntimeError(f"no local device holds batch item {b} along mesh axis {axis}")
    return torch.cat(parts, dim=0)


class DilatedConv1d(_AlignedOutConv1d):
    """Symmetric ("same") zeros-pad ``Conv1dViaConv3d`` with ``dilation``. For the AMP
    block's even ``(k-1)*d``, the base's ``eff_k // 2`` halo equals the symmetric pad."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int = 1,
        bias: bool = True,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        parallel_config: ParallelFactor | None = None,
        ccl_manager: CCLManager | None = None,
        split_mode: str = "off",
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            dilation=dilation,
            padding_mode="zeros",
            bias=bias,
            mesh_device=mesh_device,
            dtype=dtype,
            parallel_config=parallel_config,
            ccl_manager=ccl_manager,
            split_mode=split_mode,
        )


class AMPBlock1(Module):
    """Three parallel residual branches with anti-aliased SnakeBeta activations."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 3,
        dilation: Sequence[int] = (1, 3, 5),
        activation: str = "snakebeta",
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        parallel_config: ParallelFactor | None = None,
        ccl_manager: CCLManager | None = None,
        split_mode: str = "off",
        pack: int | None = None,
        act_mode: str = "chain",
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.num_branches = len(dilation)
        self.mesh_device = mesh_device

        act_cls = SnakeBeta if activation == "snakebeta" else Snake
        common = dict(mesh_device=mesh_device, dtype=dtype, parallel_config=parallel_config, ccl_manager=ccl_manager)

        def conv(dil):
            if pack is not None and pack > 1:
                return PackedConv1d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    dilation=dil,
                    pack=pack,
                    bias=True,
                    split_mode=split_mode,
                    **common,
                )
            return DilatedConv1d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=kernel_size,
                dilation=dil,
                bias=True,
                split_mode=split_mode,
                **common,
            )

        # alpha_logscale=True: checkpoint stores log α / log β, collapsed at load time.
        def act():
            if act_mode == "fused":
                assert activation == "snakebeta", "the fused activation implements SnakeBeta only"
                return FusedActivation1d(channels=channels, **common)
            if pack is not None:
                assert activation == "snakebeta", "packed blocks implement SnakeBeta only"
                return PackedActivation1d(
                    channels=channels,
                    pack=pack,
                    split_mode=split_mode,
                    **common,
                )
            return Activation1d(
                channels=channels,
                activation=act_cls(
                    channels, alpha_logscale=True, mesh_device=mesh_device, dtype=dtype, parallel_config=parallel_config
                ),
                **common,
            )

        self.convs1 = ModuleList([conv(dilation[i]) for i in range(self.num_branches)])
        self.convs2 = ModuleList([conv(1) for _ in range(self.num_branches)])
        self.acts1 = ModuleList([act() for _ in range(self.num_branches)])
        self.acts2 = ModuleList([act() for _ in range(self.num_branches)])

    def forward(self, x_BTC: ttnn.Tensor, set_tail=None, x_rep=None) -> ttnn.Tensor:
        # set_tail(xd, mode): materialize the tile-align pad image to an op's boundary when
        # T-sharded (acts replicate, convs zero); identity when unsharded.
        # x_rep: x_BTC pre-replicate-tailed by the caller and shared read-only for acts1[0].
        st = set_tail if set_tail is not None else (lambda xd, mode: xd)

        def _apply(op, x, mode):
            xs = st(x, mode)
            y = op(xs)
            if xs is not x:
                ttnn.deallocate(xs)
            return y

        for i in range(self.num_branches):
            if i == 0 and x_rep is not None:
                xt = self.acts1[0](x_rep)
            else:
                xt = _apply(self.acts1[i], x_BTC, "replicate")
            nxt = _apply(self.convs1[i], xt, "zeros")
            ttnn.deallocate(xt)
            xt = _apply(self.acts2[i], nxt, "replicate")
            ttnn.deallocate(nxt)
            nxt = _apply(self.convs2[i], xt, "zeros")
            ttnn.deallocate(xt)
            x_new = ttnn.add(x_BTC, nxt)
            ttnn.deallocate(nxt)
            if i > 0:
                ttnn.deallocate(x_BTC)
            x_BTC = x_new
        return x_BTC


class Vocoder(Module):
    """BigVGAN-v2 AMP1 vocoder for LTX-2 audio decode (Stage B).

    Maps mel ``(B, 2, T_frames, mel_bins)`` to a waveform
    ``(B, 2, T_frames * prod(upsample_rates))``. fp32 everywhere (see module
    docstring).
    """

    def __init__(
        self,
        *,
        resblock_kernel_sizes: List[int] | None = None,
        upsample_rates: List[int] | None = None,
        upsample_kernel_sizes: List[int] | None = None,
        resblock_dilation_sizes: List[List[int]] | None = None,
        upsample_initial_channel: int = 1536,
        resblock: str = "AMP1",
        activation: str = "snakebeta",
        use_tanh_at_final: bool = False,
        apply_final_activation: bool = True,
        use_bias_at_final: bool = False,
        in_channels: int = 128,
        out_channels: int = 2,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        parallel_config: ParallelFactor | None = None,
        ccl_manager: CCLManager | None = None,
        split_mode: str = "off",
        pack_bands: dict[int, int] | None = None,
        act_mode: str = "chain",
        polyphase_ups: bool = False,
        prepare_audio_ccl: bool = False,
    ) -> None:
        super().__init__()
        # H3-only opt-in: decode inside an audio buffer scope so a capture replays the eager warm's
        # persistent CCL buffers. LTX's vocoder and BWE keep their fresh-output gathers.
        self.prepare_audio_ccl = prepare_audio_ccl
        self.pack_bands = dict(pack_bands or {})
        self.batch_shard = None

        if resblock_kernel_sizes is None:
            resblock_kernel_sizes = [3, 7, 11]
        if upsample_rates is None:
            upsample_rates = [5, 2, 2, 2, 2, 2]
        if upsample_kernel_sizes is None:
            upsample_kernel_sizes = [11, 4, 4, 4, 4, 4]
        if resblock_dilation_sizes is None:
            resblock_dilation_sizes = [[1, 3, 5], [1, 3, 5], [1, 3, 5]]

        if resblock != "AMP1":
            raise NotImplementedError(f"only AMP1 is supported, got {resblock!r}")

        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.use_tanh_at_final = use_tanh_at_final
        self.apply_final_activation = apply_final_activation
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.upsample_rates = list(upsample_rates)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.parallel_config = parallel_config
        self.ccl_manager = ccl_manager
        self._tpad_mask_cache: dict = {}
        self._prepared_audio_ccl: dict = {}
        self._t_pad = 0  # set per-input by _host_to_device
        # Traced decode: _forward_device is @traced_function, keyed per input shape via
        # tracer_trace_key. prep_run=False (capture never allocs), so lazy device state (snake α/β,
        # CCL buffers, tpad-mask, zeros) must already be live and the allocator free-list stable —
        # the pipeline warms the decode eagerly at warmup, which the vocoder frees back to a
        # deterministic state, so capture and replay share one free-list.

        self._conv_pre_unsharded = channel_factor(parallel_config) == 1
        self.conv_pre = _AlignedOutConv1d(
            in_channels=in_channels,
            out_channels=upsample_initial_channel,
            kernel_size=7,
            stride=1,
            padding_mode="zeros",
            bias=True,
            mesh_device=mesh_device,
            dtype=dtype,
            parallel_config=None if self._conv_pre_unsharded else parallel_config,
            ccl_manager=None if self._conv_pre_unsharded else ccl_manager,
            split_mode=split_mode,
        )

        self.ups = ModuleList(
            [
                ConvTranspose1dViaConv3d(
                    in_channels=upsample_initial_channel // (2**i),
                    out_channels=upsample_initial_channel // (2 ** (i + 1)),
                    kernel_size=upsample_kernel_sizes[i],
                    stride=upsample_rates[i],
                    bias=True,
                    mesh_device=mesh_device,
                    dtype=dtype,
                    parallel_config=parallel_config,
                    ccl_manager=ccl_manager,
                    split_mode=split_mode,
                    polyphase=polyphase_ups,
                )
                for i in range(self.num_upsamples)
            ]
        )

        # num_kernels x num_upsamples AMP blocks, row-major over (stage, branch).
        self.resblocks = ModuleList()
        for i in range(self.num_upsamples):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for ks, ds in zip(resblock_kernel_sizes, resblock_dilation_sizes, strict=True):
                self.resblocks.append(
                    AMPBlock1(
                        channels=ch,
                        kernel_size=ks,
                        dilation=ds,
                        activation=activation,
                        mesh_device=mesh_device,
                        dtype=dtype,
                        parallel_config=parallel_config,
                        ccl_manager=ccl_manager,
                        split_mode=split_mode,
                        pack=self.pack_bands.get(i),
                        act_mode=act_mode,
                    )
                )

        final_channels = upsample_initial_channel // (2**self.num_upsamples)

        if act_mode == "fused":
            self.act_post = FusedActivation1d(
                channels=final_channels,
                mesh_device=mesh_device,
                dtype=dtype,
                parallel_config=parallel_config,
                ccl_manager=ccl_manager,
            )
        else:
            self.act_post = Activation1d(
                channels=final_channels,
                activation=SnakeBeta(
                    final_channels,
                    alpha_logscale=True,
                    mesh_device=mesh_device,
                    dtype=dtype,
                    parallel_config=parallel_config,
                ),
                mesh_device=mesh_device,
                dtype=dtype,
                parallel_config=parallel_config,
                ccl_manager=ccl_manager,
            )

        self.conv_post = _AlignedOutConv1d(
            in_channels=final_channels,
            out_channels=out_channels,
            kernel_size=7,
            stride=1,
            padding_mode="zeros",
            bias=use_bias_at_final,
            mesh_device=mesh_device,
            dtype=dtype,
            parallel_config=parallel_config,
            ccl_manager=ccl_manager,
            # out_channels=2 is too small to channel-shard; keep output full (no trailing gather).
            channel_shard_output=False,
            split_mode=split_mode,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        pass

    def deallocate_weights(self) -> None:
        super().deallocate_weights()
        # Eviction must take the lazily cached device constants with the weights (see `release_device_cache`).
        release_device_cache(self._tpad_mask_cache)
        self._prepared_audio_ccl.clear()

    def forward(self, mel_spec: torch.Tensor) -> torch.Tensor:
        """``mel_spec``: ``(B, 2, T_frames, mel_bins)`` stereo or
        ``(B, T_frames, mel_bins)`` mono → ``(B, out_channels, T_frames * prod(rates))``.
        """
        x_dev = self._host_to_device(mel_spec)
        y_dev = self._forward_device(x_dev)
        return self._device_to_host(y_dev)

    def forward_BCT(self, x_BCT: torch.Tensor) -> torch.Tensor:
        """``(B, C, T)`` in, ``(B, out_channels, T * prod(rates))`` out.

        The same device graph as :meth:`forward`, minus the mel-specific input reshape.
        Used by MiniMax-H3's audio decoder, whose input is already channels-over-time.
        """
        self._tpad_mask_cache = {}
        return self._device_to_host(self._forward_device(self._upload_BCT(x_BCT)))

    def forward_BCT_traced(self, x_BCT: torch.Tensor) -> torch.Tensor:
        """:meth:`forward_BCT` with the device graph captured and replayed.

        The channels-over-time counterpart of :meth:`forward_traced`, for MiniMax-H3's audio
        decoder. Same argument for it: this vocoder is ~70 % host-bound, so removing per-op
        dispatch is the dominant lever, and ``_forward_device`` is already a fixed-shape
        device-in/device-out region for exactly this reason.
        """
        y_dev = self._forward_device(self._upload_BCT(x_BCT), traced=True, tracer_trace_key=tuple(x_BCT.shape))
        return self._device_to_host(y_dev)

    def forward_traced(self, mel_spec: torch.Tensor) -> torch.Tensor:
        """Like ``forward`` but captures and replays the device graph to remove per-op host
        dispatch (the vocoder is ~70% host-bound). The first call at a shape captures on warm state
        (the pipeline warms the decode eagerly at warmup); later calls copy the new mel into the
        persistent buffer and replay. Requires a ``trace_region_size`` large enough for the traces.
        """
        y_dev = self._forward_device(
            self._host_to_device(mel_spec), traced=True, tracer_trace_key=tuple(mel_spec.shape)
        )
        return self._device_to_host(y_dev)

    def release_trace(self) -> None:
        """Free all captured decode traces (call on shutdown or before re-warming)."""
        for tracer in type(self)._forward_device._tracers_keyed.get(self, {}).values():
            tracer.release_trace()
        # Per-shape tpad-mask device tensors also persist; a dispatch-skipped (capture-only) warm
        # leaves them as garbage the next decode would reuse. Drop them so re-warming recomputes
        # them (ltx-rt re-warm correctness delta, re-homed onto the @traced_function structure).
        self._tpad_mask_cache.clear()
        self._prepared_audio_ccl.clear()

    def _host_to_device(self, mel_spec: torch.Tensor) -> ttnn.Tensor:
        """Host preprocessing + upload to a ROW_MAJOR full-T device tensor. Split out from
        ``forward`` so the device graph is trace-capturable; sets ``self._t_pad``."""
        x_t = mel_spec.transpose(2, 3) if mel_spec.dim() == 4 else mel_spec.transpose(1, 2).unsqueeze(1)
        if x_t.dim() == 4:
            assert x_t.shape[1] == 2, f"stereo input must have 2 channels, got {x_t.shape[1]}"
            B, S, F, T = x_t.shape
            x_t = x_t.reshape(B, S * F, T)
        return self._upload_BCT(x_t)

    def t_pad_for(self, t_rows: int) -> int:
        """T pad for tile shards."""
        if self.parallel_config is None or self.parallel_config.factor <= 1:
            return 0
        factor = self.parallel_config.factor
        per_shard = max(-(-t_rows // factor), TILE_HEIGHT)
        return per_shard * factor - t_rows

    def forward_device_BTC(
        self, x_dev: ttnn.Tensor, *, t_pad: int, traced: bool = False, trace_key=None
    ) -> torch.Tensor:
        """``(B, T+t_pad, C_in)`` on device -> ``(B, C_out, T_out)`` torch."""
        if not self.prepare_audio_ccl:
            self._t_pad = t_pad
            y_dev = self._forward_device(x_dev, traced=traced, tracer_trace_key=trace_key)
            return self._device_to_host(y_dev)
        key = (trace_key, tuple(x_dev.shape), x_dev.get_dtype(), t_pad, id(self.mesh_device))
        manager = self.ccl_manager
        tracers = type(self)._forward_device._tracers_keyed.get(self, {})
        trace_live = any(t.trace_captured for t in tracers.values())
        # Under the capture hold (H3) the DRAM a trace's capture freed stays reserved, so an eager warm
        # cannot land on a live trace's intermediates: the other lengths' traces stay through it.
        held = getattr(self, "hold_capture_frees", False)
        if traced:
            own = tracers.pop(trace_key, None)
            if own is not None:
                tracers[trace_key] = own  # most recently used last: the order the cap releases in
            prepared = self._prepared_audio_ccl.get(key)
            current = getattr(manager, "audio_buffers_current", None)
            if prepared is not None and prepared[0] is manager and current is not None and not current(prepared[1]):
                # Stale record: a buffer it names was freed or replaced after it was made, e.g. an untraced
                # decode inside the pipeline's transient CCL scope (ltx-server's warm gens) freed the pool it
                # recorded. The eager warm below records the current buffers.
                prepared = None
            unprepared = prepared is None or prepared[0] is not manager
            if held:
                # Keep the other lengths' traces, so a change of clip length replays instead of capturing
                # again. This length's own trace goes when its record does (it replays the old buffers), and
                # a capture past the cap releases the least recently used. The tail masks stay: the kept
                # traces read them.
                if unprepared and own is not None:
                    own.release_trace()
                live = [t for t in tracers.values() if t.trace_captured]
                if (own is None or not own.trace_captured) and len(live) >= _AUDIO_TRACES_KEPT:
                    live[0].release_trace()
            elif unprepared and trace_live:
                # Without the hold an eager warm is unsafe under a live trace, so this decoder's traces
                # are released first: another length then warms and captures again at its next decode.
                self.release_trace()
            if unprepared:
                # Not prepared (first decode after `release_trace`, a warm that skipped the decode warm, or a
                # clip length the warm did not cover): run the eager warm a capture needs here, on a copy
                # because the forward may free its input. Its output is dropped; the capture below computes
                # the result as before.
                warm = ttnn.allocate_tensor_on_device(x_dev.spec, x_dev.device())
                ttnn.copy(x_dev, warm)
                self.forward_device_BTC(warm, t_pad=t_pad, traced=False, trace_key=trace_key)
                ttnn.deallocate(warm)
                prepared = self._prepared_audio_ccl.get(key)
            if prepared is None or prepared[0] is not manager:
                raise RuntimeError("audio CCL is not prepared for this decoder/shape; warm before capture")
            buffers = prepared[1]
        else:
            if trace_live and not held:
                raise RuntimeError("release audio traces before eager warmup")
            own = tracers.get(trace_key)
            if own is not None and own.trace_captured:
                own.release_trace()  # it replays the record this decode replaces
            self._prepared_audio_ccl.pop(key, None)
            buffers = None
            # A replay copies its fresh input into the trace's input slot (Tracer._update_input: `ttnn.copy`),
            # a program no eager op builds. Compile it here, in the eager warm a capture needs anyway, so neither
            # the capture nor the first replay compiles a program under a live trace (served warms such as
            # ltx-server's never run the pipeline's own capture warm). The forward may free x_dev, so copy first.
            slot = ttnn.allocate_tensor_on_device(x_dev.spec, x_dev.device())
            ttnn.copy(x_dev, slot)
            ttnn.deallocate(slot)
        self._t_pad = t_pad
        scope = manager.audio_buffer_scope(buffers) if manager is not None else nullcontext({})
        with scope as used:
            y_dev = self._forward_device(x_dev, traced=traced, tracer_trace_key=trace_key)
            result = self._device_to_host(y_dev)
        if not traced:
            self._prepared_audio_ccl[key] = (manager, used)
        return result

    def _upload_BCT(self, x_BCT: torch.Tensor) -> ttnn.Tensor:
        """Upload a plain ``(B, C, T)`` tensor, T-padded for tile-aligned per-chip shards.

        Split out of ``_host_to_device`` so a caller whose input is already ``(B, C, T)`` --
        MiniMax-H3's audio decoder, whose ``dec_in_proj`` emits ``(B, 2048, T)`` rather than
        a mel spectrogram -- can reuse the padding and upload without going through the
        mel-specific reshape above. Sets ``self._t_pad``.
        """
        B, C, T = x_BCT.shape
        assert C == self.in_channels, f"expected {self.in_channels} input channels, got {C}"

        x_BTC_torch = x_BCT.transpose(1, 2).float().contiguous()

        # Pad T so each shard holds >= one tile: a short clip (T=207 at factor 8 -> 26 rows/shard,
        # under a tile) starves the HEIGHT_SHARDED depthwise conv1d's DRAM slicer. Long clips are
        # unchanged (already >> a tile/shard). Pad rows are masked and cropped from the waveform later.
        t_pad = self.t_pad_for(x_BTC_torch.shape[1])
        if t_pad:
            x_BTC_torch = torch.nn.functional.pad(x_BTC_torch, (0, 0, 0, t_pad))
        self._t_pad = t_pad

        return ttnn.from_torch(x_BTC_torch, device=self.mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=self.dtype)

    # hold_capture_frees: per instance (task #6623). H3 opts in so a later job's buffers cannot land
    # on this trace's intermediates (task #6000); LTX keeps it off, since the hold reserves the
    # capture's intermediates without reuse and its cold warm-up then runs out of DRAM on cs04.
    @traced_function(
        device=lambda self: self.mesh_device,
        prep_run=False,
        clone_prep_inputs=False,
        hold_capture_frees=lambda self: getattr(self, "hold_capture_frees", False),
    )
    def _forward_device(self, x_dev: ttnn.Tensor) -> ttnn.Tensor:
        """Pure-device graph: conv_pre → partition → ups/AMP stack → act_post → conv_post →
        T-gather. Fixed-shape device in/out, so this region is trace-capturable."""
        sharded = self.parallel_config is not None and self.parallel_config.factor > 1
        t_pad = self._t_pad
        pre_unsharded = self._conv_pre_unsharded

        if sharded and not pre_unsharded:
            # Channel-TP path: original ordering, conv_pre consumes a T-shard and gathers C itself.
            x_dev = _partition_t(x_dev, self.parallel_config)  # ROW_MAJOR: no tile-aligned offset needed

        # Channel-TP: split C up front so conv_pre's gather reconstructs full C_in (gathering a
        # channel-replicated tensor would duplicate it). conv_post stays full, so no trailing gather.
        # A no-op when there is no channel-TP, which is why moving it above the T partition is safe.
        x_dev = partition_channel(x_dev, self.parallel_config, dim=2)

        def _set_tail(xd, cumrate, mode, pack=1):
            # Materialize the tile-align pad image (t_pad*cumrate tail rows) to the op's boundary so
            # it matches unsharded: zeros for gather/zeros-pad convs, the real last row for
            if t_pad == 0:
                return xd
            assert (t_pad * cumrate) % pack == 0, f"pad image {t_pad * cumrate} rows not a multiple of pack {pack}"
            return _set_tpad_tail(
                xd,
                t_pad * cumrate // pack,
                mode=mode,
                mesh_device=self.mesh_device,
                parallel_config=self.parallel_config,
                cache=self._tpad_mask_cache,
                ccl_manager=self.ccl_manager,
            )

        cumrate = 1
        # Runs on the full replicated sequence -- see the constructor for why this one conv is not
        # sharded. T is partitioned immediately afterwards, so everything downstream is sharded as
        # before.
        x_dev = self.conv_pre(x_dev)

        if sharded and pre_unsharded:
            x_dev = _partition_t(x_dev, self.parallel_config)  # ROW_MAJOR: no tile-aligned offset needed

        for i in range(self.num_upsamples):
            x_dev = _set_tail(x_dev, cumrate, "zeros")  # ups gathers T to full and zero-pads internally
            x_dev = self.ups[i](x_dev)
            cumrate *= self.upsample_rates[i]
            pack = self.pack_bands.get(i, 1)
            if pack > 1:
                B_, T_, C_ = x_dev.shape
                assert T_ % pack == 0, f"band {i}: local T {T_} not a multiple of pack {pack}"
                x_dev = _reshape_rows(x_dev, (B_, T_ // pack, pack * C_))
            stage_set_tail = (lambda c, p: (lambda xd, mode: _set_tail(xd, c, mode, p)))(cumrate, pack)
            start = i * self.num_kernels
            # Mean over the num_kernels parallel AMP branches.
            block_outputs = []
            # All blocks share the same replicate-tailed stage input; tail-set it once, read-only.
            x_rep = stage_set_tail(x_dev, "replicate")
            for idx in range(start, start + self.num_kernels):
                block_outputs.append(self.resblocks[idx](x_dev, set_tail=stage_set_tail, x_rep=x_rep))
            if x_rep is not x_dev:
                ttnn.deallocate(x_rep)
            ttnn.deallocate(x_dev)
            acc = block_outputs[0]
            for k in range(1, self.num_kernels):
                new_acc = ttnn.add(acc, block_outputs[k])
                ttnn.deallocate(acc)
                ttnn.deallocate(block_outputs[k])
                acc = new_acc
            x_dev = ttnn.multiply(acc, 1.0 / self.num_kernels)
            ttnn.deallocate(acc)
            if pack > 1:
                B_, Tp, Cp = x_dev.shape
                x_dev = _reshape_rows(x_dev, (B_, Tp * pack, Cp // pack))

        x_dev = _set_tail(x_dev, cumrate, "replicate")  # act_post is a replicate-pad activation
        x_dev = self.act_post(x_dev)
        x_dev = _set_tail(x_dev, cumrate, "zeros")  # conv_post is zeros-pad
        x_dev = self.conv_post(x_dev)

        B_, T_, C_ = x_dev.shape
        if C_ == 1 and T_ % TILE_HEIGHT == 0:
            x_dev = _reshape_rows(x_dev, (B_, T_ // TILE_HEIGHT, TILE_HEIGHT))

        if self.apply_final_activation:
            if self.use_tanh_at_final:
                x_dev = ttnn.tanh(x_dev)
            else:
                x_dev = ttnn.clamp(x_dev, -1.0, 1.0)

        if sharded:
            x_dev = ttnn.to_layout(x_dev, ttnn.TILE_LAYOUT)
            x_dev = _all_gather_t(self.ccl_manager, x_dev, self.parallel_config)
            x_dev = ttnn.to_layout(x_dev, ttnn.ROW_MAJOR_LAYOUT)

        return x_dev

    def _device_to_host(self, x_dev: ttnn.Tensor) -> torch.Tensor:
        """Readback + host crop. Trims padded out-channels and the upsampled image of the
        input T-padding (``self._t_pad``), then returns ``(B, out_channels, T_out)``."""
        if self.batch_shard is not None:
            x_host = _batch_sharded_to_torch(x_dev, *self.batch_shard)
        else:
            x_host = local_device_to_torch(x_dev)
        if self.out_channels == 1 and x_host.shape[-1] == TILE_HEIGHT:
            x_host = x_host.reshape(x_host.shape[0], -1, 1)
        x_host = x_host[..., : self.out_channels]  # trim any padded out channels
        # Crop the upsampled image of the input T-padding.
        if self._t_pad > 0:
            prod_rates = 1
            for r in self.upsample_rates:
                prod_rates *= r
            x_host = x_host[:, : x_host.shape[1] - self._t_pad * prod_rates, :]
        x_host = x_host.transpose(-1, -2).contiguous()
        return x_host
