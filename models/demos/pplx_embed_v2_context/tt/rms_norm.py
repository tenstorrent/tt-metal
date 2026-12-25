# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm (Qwen3.5 zero-centered form and the plain form used by the GDN gated norm).

Contract
  input : ttnn.Tensor [..., dim], TILE, bfloat16 or float32, DRAM interleaved.
  output: same shape, TILE, `out_dtype` (default: input dtype).
  math  : y = x * rsqrt(mean(x^2, -1) + eps) * gamma, computed with fp32 accumulation.
          zero-centered (Qwen3_5RMSNorm): gamma = 1 + weight, folded at setup time in fp32.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig
from models.demos.pplx_embed_v2_context.tt.weights import norm_weight


def _fused_dtypes(a, b) -> bool:
    """The fused add+norm takes b in a's dtype, or (decoder_layer.GDN_OUT_BF8) a bfp8 b on a bf16 a: the reader
    and the add read b with its own tile size and CB format."""
    return a.dtype == b.dtype or (a.dtype == ttnn.bfloat16 and b.dtype == ttnn.bfloat8_b)


@dataclass
class RMSNormConfig:
    weight: LazyWeight
    dim: int
    eps: float
    precision: PrecisionConfig
    gamma_src: torch.Tensor | None = None  # fp32 [dim] gamma (zero-centering folded) for the fused add+norm


# Fused residual add + RMSNorm generic_op (tt/fused_norm.py) for add_forward. Traced, M=16384 bf16:
# ttnn.add + ttnn.rms_norm 0.442 ms -> 0.367 ms.
FUSED_ADD_NORM = os.environ.get("PPLX_FUSED_ADD_NORM", "1") == "1"  # 0: ttnn.add + ttnn.rms_norm (A/B)


class RMSNorm(LightweightModule):
    def __init__(self, config: RMSNormConfig):
        super().__init__()
        self.config = config
        self.weight = None
        self.gamma_fused = None

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        *,
        eps: float,
        zero_centered: bool,
        device,
        precision: PrecisionConfig,
        cache_dir=None,
        name: str = "",
    ) -> "RMSNorm":
        lazy = norm_weight(
            weight,
            device,
            precision.norm_weight_dtype,
            zero_centered=zero_centered,
            cache_dir=cache_dir,
            name=name,
        )
        g = weight.float() + 1.0 if zero_centered else weight.float()
        return cls(RMSNormConfig(weight=lazy, dim=weight.shape[-1], eps=eps, precision=precision, gamma_src=g))

    def load_device_weights(self) -> None:
        if self.weight is None:
            self.weight = self.config.weight.get_device_weight()

    def forward(self, x: ttnn.Tensor, out_dtype: ttnn.DataType | None = None, memory_config=None) -> ttnn.Tensor:
        #: memory_config (default DRAM) lets the decoder place the normed activations in L1.
        self.load_device_weights()
        y = ttnn.rms_norm(
            x,
            weight=self.weight,
            epsilon=self.config.eps,
            compute_kernel_config=self.config.precision.norm_ckc,
            memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        )
        if out_dtype is not None and y.dtype != out_dtype:
            y32 = y
            y = ttnn.typecast(y32, out_dtype)
            ttnn.deallocate(y32)
        return y

    def _gamma_rows(self):
        """per-core row-major gamma replicas for the fused add+norm reader (fused_norm.GAMMA_ROWS), cached."""
        from models.demos.pplx_embed_v2_context.tt import fused_norm

        if not fused_norm.GAMMA_ROWS or self.config.gamma_src is None:
            return None
        if getattr(self, "_grows", None) is None:
            self._grows = fused_norm.make_gamma_rows(self.config.gamma_src, self.gamma_fused.device())
        return self._grows

    def gamma_rows_for_prologue(self):
        """bf16 row-major per-core replicas [cores, dim] of the host-rounded prologue gamma (mm_row GROW0 8)."""
        self.load_device_weights()
        if getattr(self, "_grows_pro", None) is None:
            from models.demos.pplx_embed_v2_context.tt import fused_norm

            self._grows_pro = fused_norm.make_gamma_rows16(self.config.gamma_src, self.weight.device())
        return self._grows_pro

    def gamma_for_prologue(self, dtype=ttnn.float32):
        """gamma [1, 1, 32, dim] (fp32 or bf16) for row_matmul's add+norm prologue (cached)."""
        self.load_device_weights()
        cache = self.__dict__.setdefault("_gamma_pro", {})
        if dtype not in cache:
            from models.demos.pplx_embed_v2_context.tt import fused_norm

            if dtype == ttnn.bfloat16:
                # host round-to-nearest (a device typecast of the fp32 gamma biased the prologue's rows by ~+0.3 %)
                src = self.config.gamma_src.float()
                g = ttnn.from_torch(
                    src.reshape(1, 1, 1, -1).expand(1, 1, 32, src.shape[-1]).contiguous().bfloat16(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.weight.device(),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            else:
                g = fused_norm.make_gamma(self.config.gamma_src, self.weight.device(), zero_centered=False)
                if dtype != ttnn.float32:
                    g32 = g
                    g = ttnn.typecast(g32, dtype)
                    ttnn.deallocate(g32)
            cache[dtype] = g
        return cache[dtype]

    def add_forward(
        self,
        a: ttnn.Tensor,
        b: ttnn.Tensor,
        out_dtype: ttnn.DataType | None = None,
        y_inplace: bool = False,
        y_memory_config=None,
        n_memory_config=None,  # where n goes (default DRAM)
        a_local: bool = False,
        y_local: bool = False,  # core-local residual (tt/fused_norm.py local_tensor)
    ):
        """(y, n) = (a + b, rms_norm(a + b)); y in a's dtype (into a's buffer when y_inplace, else in
        y_memory_config, default a's), n in out_dtype in DRAM. Fused generic_op when possible."""
        self.load_device_weights()
        if FUSED_ADD_NORM and self.gamma_fused is None and self.config.gamma_src is not None:
            from models.demos.pplx_embed_v2_context.tt import fused_norm

            self.gamma_fused = fused_norm.make_gamma(self.config.gamma_src, self.weight.device(), zero_centered=False)
        if a_local or y_local:
            from models.demos.pplx_embed_v2_context.tt import fused_norm

            if self.gamma_fused is None or not _fused_dtypes(a, b):
                raise RuntimeError("core-local residual needs the fused add+norm")
            return fused_norm.add_rms_norm(
                a,
                b,
                self.gamma_fused,
                eps=self.config.eps,
                norm_dtype=out_dtype or a.dtype,
                memory_config=n_memory_config or ttnn.DRAM_MEMORY_CONFIG,
                y_inplace=y_inplace,
                a_local=a_local,
                y_local=y_local,
                gamma_rows=self._gamma_rows(),
                gamma_rows16=self.gamma_rows_for_prologue(),
            )
        if (
            self.gamma_fused is not None
            and _fused_dtypes(a, b)
            and a.layout == ttnn.TILE_LAYOUT
            and b.layout == ttnn.TILE_LAYOUT
            and tuple(a.padded_shape) == tuple(b.padded_shape)
            and a.shape[-1] % 32 == 0
        ):
            from models.demos.pplx_embed_v2_context.tt import fused_norm

            return fused_norm.add_rms_norm(
                a,
                b,
                self.gamma_fused,
                eps=self.config.eps,
                norm_dtype=out_dtype or a.dtype,
                memory_config=n_memory_config or ttnn.DRAM_MEMORY_CONFIG,
                y_inplace=y_inplace,
                y_memory_config=y_memory_config,
                gamma_rows=self._gamma_rows(),
            )
        if y_inplace:
            ttnn.add_(a, b)
            y = a
        else:
            y = ttnn.add(a, b, memory_config=y_memory_config or a.memory_config(), dtype=a.dtype)
        return y, self.forward(y, out_dtype=out_dtype)
