# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LayerNorm wrapper for Mol-1 supporting arbitrary (including non-32-aligned) widths."""

from __future__ import annotations

from typing import Optional

import torch

import ttnn

from .common import get_layernorm_compute_config


def _create_recip_tensor(device, width: int) -> ttnn.Tensor:
    """Create a reciprocal lookup table for streaming (large-width) Welford LayerNorm."""
    grid = device.compute_with_storage_grid_size()
    core_range_set = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
    )
    return ttnn.create_layer_norm_reciprocals(device, core_range_set, width)


class MolLayerNorm:
    """TILE-layout LayerNorm wrapper supporting arbitrary normalized width ``W``.

    Unlike ``models.tt_dit.layers.normalization.LayerNorm``, this wrapper does not
    assert ``W % 32 == 0``, enabling Mol-1 widths such as ``W=16`` (AtomTransformer)
    and ``W=833`` (DiffusionConditioning.layernorm_s) in addition to standard
    tile-aligned widths (64, 128, 192, 256, 320, 384, 448, 768, 896).

    Weight and bias parameters are stored in ``TILE_LAYOUT`` with logical shape
    ``[1, W]`` (padded shape ``[32, round_up(W, 32)]``), matching the requirements of
    ``ttnn.layer_norm`` on interleaved TILE inputs.

    For ``ttnn.float32``, ``use_welford`` defaults to ``True`` so Blackhole selects
    the full-FP32 SFPU two-pass + compact FP32 finalizer path (avoiding TF32
    truncation in the tile reducer and clearing the FP32 PCC>=0.99999 / RMSE<=0.5%
    accuracy bar).
    """

    # Above this width, interleaved Welford may select the streaming large-tensor
    # kernel which requires an explicit reciprocal LUT tensor. All Mol-1 widths are
    # <= 896 and use the compact kernel with compile-time reciprocals (zero L1 pin).
    _STREAMING_WELFORD_WIDTH_THRESHOLD = 1024

    def __init__(
        self,
        c_in: int,
        device,
        *,
        dtype: ttnn.DataType = ttnn.bfloat16,
        create_scale: bool = True,
        create_offset: bool = True,
        eps: float = 1e-5,
        use_welford: Optional[bool] = None,
        weight: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        if c_in <= 0:
            raise ValueError(f"c_in must be positive, got {c_in}")
        self.c_in = int(c_in)
        self.device = device
        self.dtype = dtype
        self.create_scale = bool(create_scale)
        self.create_offset = bool(create_offset)
        self.eps = float(eps)
        self.use_welford = (dtype == ttnn.float32) if use_welford is None else bool(use_welford)

        self.compute_kernel_config = get_layernorm_compute_config(device)
        self.program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=self.use_welford)

        self.weight: Optional[ttnn.Tensor] = None
        self.bias: Optional[ttnn.Tensor] = None

        torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
        if self.create_scale:
            w_init = torch.ones((1, self.c_in), dtype=torch_dtype) if weight is None else weight
            self.weight = self._to_param_tensor(w_init, "weight")
        elif weight is not None:
            raise ValueError("weight was provided but create_scale=False")

        if self.create_offset:
            b_init = torch.zeros((1, self.c_in), dtype=torch_dtype) if bias is None else bias
            self.bias = self._to_param_tensor(b_init, "bias")
        elif bias is not None:
            raise ValueError("bias was provided but create_offset=False")

    def _to_param_tensor(self, param: torch.Tensor, name: str) -> ttnn.Tensor:
        t = param.detach().to(device="cpu")
        if t.numel() != self.c_in:
            raise ValueError(f"{name} expected {self.c_in} elements, got shape {tuple(t.shape)}")
        t = t.reshape(1, self.c_in).contiguous()
        return ttnn.from_torch(t, dtype=self.dtype, layout=ttnn.TILE_LAYOUT, device=self.device)

    def set_weights(
        self,
        weight: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        """Replace weight and/or bias parameters on device."""
        if weight is not None:
            if not self.create_scale:
                raise ValueError("Cannot set weight when create_scale=False")
            if self.weight is not None:
                ttnn.deallocate(self.weight)
            self.weight = self._to_param_tensor(weight, "weight")
        if bias is not None:
            if not self.create_offset:
                raise ValueError("Cannot set bias when create_offset=False")
            if self.bias is not None:
                ttnn.deallocate(self.bias)
            self.bias = self._to_param_tensor(bias, "bias")

    @classmethod
    def from_torch_module(
        cls,
        torch_ln: torch.nn.Module,
        device,
        dtype: ttnn.DataType = ttnn.bfloat16,
        *,
        use_welford: Optional[bool] = None,
    ) -> "MolLayerNorm":
        """Construct a ``MolLayerNorm`` from upstream ``OpenFoldLayerNorm`` or ``torch.nn.LayerNorm``."""
        if hasattr(torch_ln, "c_in"):
            raw_c_in = torch_ln.c_in
            c_in = int(raw_c_in[0]) if isinstance(raw_c_in, (tuple, list)) else int(raw_c_in)
        elif hasattr(torch_ln, "normalized_shape"):
            ns = torch_ln.normalized_shape
            if len(ns) != 1:
                raise ValueError(f"MolLayerNorm only supports 1D normalized_shape, got {ns}")
            c_in = int(ns[0])
        else:
            raise TypeError(f"Unsupported LayerNorm module type: {type(torch_ln)}")

        eps = float(getattr(torch_ln, "eps", 1e-5))
        weight = getattr(torch_ln, "weight", None)
        bias = getattr(torch_ln, "bias", None)
        return cls(
            c_in=c_in,
            device=device,
            dtype=dtype,
            create_scale=weight is not None,
            create_offset=bias is not None,
            eps=eps,
            use_welford=use_welford,
            weight=weight,
            bias=bias,
        )

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        residual_input_tensor: Optional[ttnn.Tensor] = None,
        memory_config: Optional[ttnn.MemoryConfig] = None,
        dtype: Optional[ttnn.DataType] = None,
    ) -> ttnn.Tensor:
        """Apply LayerNorm over the last dimension of ``x``."""
        recip_tensor = None
        needs_recip = self.use_welford and (
            self.c_in > self._STREAMING_WELFORD_WIDTH_THRESHOLD or residual_input_tensor is not None
        )
        if needs_recip:
            recip_tensor = _create_recip_tensor(self.device, self.c_in)
        try:
            return ttnn.layer_norm(
                x,
                epsilon=self.eps,
                weight=self.weight,
                bias=self.bias,
                residual_input_tensor=residual_input_tensor,
                memory_config=memory_config,
                program_config=self.program_config,
                compute_kernel_config=self.compute_kernel_config,
                recip_tensor=recip_tensor,
                dtype=dtype,
            )
        finally:
            if recip_tensor is not None:
                ttnn.deallocate(recip_tensor)

    def __call__(
        self,
        x: ttnn.Tensor,
        *,
        residual_input_tensor: Optional[ttnn.Tensor] = None,
        memory_config: Optional[ttnn.MemoryConfig] = None,
        dtype: Optional[ttnn.DataType] = None,
    ) -> ttnn.Tensor:
        return self.forward(
            x,
            residual_input_tensor=residual_input_tensor,
            memory_config=memory_config,
            dtype=dtype,
        )
