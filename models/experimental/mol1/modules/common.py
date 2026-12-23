# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared tt_dit Module-based primitive wrappers for Mol-1 with strict state-dict loading.

Every class here subclasses ``models.tt_dit.layers.module.Module`` so parent modules inherit:
- strict PyTorch state-dict verification (``load_torch_state_dict(..., strict=True)``)
- disk weight caching (``save`` / ``load``) and ``deallocate_weights()``
- seamless support for both 1x1 single-chip and 2x2 Blackhole QuietBox ``MeshDevice``.
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import torch

import ttnn
from models.experimental.mol1.ops.atom_ops import (
    build_k_trunk_indices,
    build_local_mask_bias,
    local_windowed_attention_ttnn,
)
from models.experimental.mol1.ops.attention import (
    AttentionPairBiasOp,
    _pad_head_in_weight,
    _pad_head_out_bias,
    _pad_head_out_weight,
)
from models.experimental.mol1.ops.common import (
    TILE_SIZE,
    Mol1OpPrecision,
    _split_fp32_to_bf16_pair,
    default_bf16_high_precision,
    get_compute_kernel_config,
    get_layernorm_compute_config,
    get_minimal_matmul_config,
    layernorm_to_dtype,
    minimal_matmul_linear,
    multiply_sigmoid_gate,
    round_up_tile,
)
from models.experimental.mol1.ops.msa import MSAPairWeightedAveragingOp, OuterProductMeanOp
from models.experimental.mol1.ops.normalization import MolLayerNorm
from models.experimental.mol1.ops.triangle import TriangleAttentionOp, TriangleMultiplicationOp
from models.tt_dit.layers.module import Module, Parameter, release_device_cache
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu


def ensure_mesh_device(device) -> ttnn.MeshDevice:
    """Validate that ``device`` exposes ``shape`` (MeshDevice, 1x1 or 2x2)."""
    if not hasattr(device, "shape"):
        raise TypeError(
            "Mol-1 Modules require a ttnn.MeshDevice (e.g. ttnn.open_mesh_device(ttnn.MeshShape(1, 1)) "
            f"or MeshShape(2, 2)); got {type(device)}"
        )
    return device


class MolLinear(Module):
    """Linear layer matching upstream ``mol.model.modules.primitives.Linear`` / ``LinearNoBias``.

    Uses ``minimal_matmul_linear`` (with 2-term BF16 split in FP32 to avoid Blackhole TF32
    truncation bias) and ``models.tt_dit.layers.module.Parameter`` for strict state-dict loading.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        fused_activation=None,
        high_precision: Optional[bool] = None,
        use_fp32_split: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.has_bias = bool(bias)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.fused_activation = fused_activation
        self.use_fp32_split = use_fp32_split
        self.op_precision = op_precision
        mm_fid = op_precision.math_fidelity if op_precision is not None else None
        mm_fp32d = op_precision.mm_fp32_dest_acc if op_precision is not None else True
        self.compute_config = get_compute_kernel_config(
            mesh_device, dtype, high_precision=high_precision, math_fidelity=mm_fid, fp32_dest_acc_en=mm_fp32d
        )
        weight_dtype = (
            op_precision.effective_weight_dtype(dtype, in_features=self.in_features, out_features=self.out_features)
            if op_precision is not None
            else dtype
        )

        self.weight = Parameter(
            total_shape=[self.in_features, self.out_features],
            device=mesh_device,
            dtype=weight_dtype,
        )
        self.bias = (
            Parameter(
                total_shape=[1, self.out_features],
                device=mesh_device,
                dtype=dtype,
            )
            if self.has_bias
            else None
        )
        self._w_split_cache: dict[int, tuple[ttnn.Tensor, ttnn.Tensor]] = {}
        self.register_eviction_hook(self._clear_split_cache)

    def _clear_split_cache(self) -> None:
        release_device_cache(self._w_split_cache)

    def _get_weight_split(self, w: ttnn.Tensor) -> Optional[tuple[ttnn.Tensor, ttnn.Tensor]]:
        if (
            self.dtype != ttnn.float32
            or not self.use_fp32_split
            or os.environ.get("MOL1_FP32_SPLIT", "0").strip() != "1"
            or os.environ.get("MOL1_FP32_FAST_SPLIT", "1").strip() == "0"
        ):
            return None
        key = id(w)
        cached = self._w_split_cache.get(key)
        if cached is not None:
            return cached
        if self._w_split_cache:
            self._clear_split_cache()
        pair = _split_fp32_to_bf16_pair(w)
        self._w_split_cache[key] = pair
        return pair

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state:
            state["weight"] = state["weight"].detach().transpose(0, 1).contiguous()
        if "bias" in state and state["bias"] is not None:
            state["bias"] = state["bias"].detach().reshape(1, -1).contiguous()
        self._clear_split_cache()

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        fused_activation=None,
    ) -> ttnn.Tensor:
        act = self.fused_activation if fused_activation is None else fused_activation
        w = self.weight.data
        return minimal_matmul_linear(
            x,
            w,
            bias=self.bias.data if self.bias is not None else None,
            device=self.mesh_device,
            compute_kernel_config=self.compute_config,
            fused_activation=act,
            use_fp32_split=self.use_fp32_split,
            weight_split=self._get_weight_split(w),
        )


class MolLayerNormModule(Module):
    """``tt_dit`` Module-compatible LayerNorm supporting arbitrary widths (including W=16, 833).

    Matches upstream ``OpenFoldLayerNorm`` / ``mol.model.triangular.layers.LayerNorm`` state keys:
    ``weight`` (when ``create_scale=True``) and ``bias`` (when ``create_offset=True``).
    """

    def __init__(
        self,
        c_in: int,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        create_scale: bool = True,
        create_offset: bool = True,
        eps: float = 1e-5,
        use_welford: Optional[bool] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_in = int(c_in)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.create_scale = bool(create_scale)
        self.create_offset = bool(create_offset)
        self.eps = float(eps)
        self.use_welford = (dtype == ttnn.float32) if use_welford is None else bool(use_welford)

        self.compute_kernel_config = get_layernorm_compute_config(mesh_device)
        self.program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=self.use_welford)

        self.weight = (
            Parameter(total_shape=[1, self.c_in], device=mesh_device, dtype=dtype)
            if self.create_scale
            else None
        )
        self.bias = (
            Parameter(total_shape=[1, self.c_in], device=mesh_device, dtype=dtype)
            if self.create_offset
            else None
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "weight" in state and state["weight"] is not None:
            state["weight"] = state["weight"].detach().reshape(1, self.c_in).contiguous()
        if "bias" in state and state["bias"] is not None:
            state["bias"] = state["bias"].detach().reshape(1, self.c_in).contiguous()

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        residual_input_tensor: Optional[ttnn.Tensor] = None,
        memory_config: Optional[ttnn.MemoryConfig] = None,
        dtype: Optional[ttnn.DataType] = None,
    ) -> ttnn.Tensor:
        target_dtype = self.dtype if dtype is None else dtype
        if residual_input_tensor is None and memory_config is None and x.dtype != target_dtype:
            return layernorm_to_dtype(
                x,
                weight=self.weight.data if self.weight is not None else None,
                bias=self.bias.data if self.bias is not None else None,
                epsilon=self.eps,
                target_dtype=target_dtype,
                compute_kernel_config=self.compute_kernel_config,
                program_config=self.program_config,
            )
        return ttnn.layer_norm(
            x,
            epsilon=self.eps,
            weight=self.weight.data if self.weight is not None else None,
            bias=self.bias.data if self.bias is not None else None,
            residual_input_tensor=residual_input_tensor,
            memory_config=memory_config,
            program_config=self.program_config,
            compute_kernel_config=self.compute_kernel_config,
            dtype=dtype,
        )


class MolAdaptiveLayerNorm(Module):
    """Implements upstream ``mol.model.modules.primitives.AdaptiveLayerNorm`` (AF3 Algorithm 26).

    Keys: ``layernorm_a`` (no params), ``layernorm_s.weight``, ``linear_s.weight/bias``,
    ``linear_nobias_s.weight``.
    """

    def __init__(
        self,
        c_a: int = 768,
        c_s: int = 384,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_a = int(c_a)
        self.c_s = int(c_s)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.layernorm_a = MolLayerNormModule(
            self.c_a,
            mesh_device=mesh_device,
            dtype=dtype,
            create_scale=False,
            create_offset=False,
        )
        self.layernorm_s = MolLayerNormModule(
            self.c_s,
            mesh_device=mesh_device,
            dtype=dtype,
            create_scale=True,
            create_offset=False,
        )
        self.linear_s = MolLinear(
            self.c_s,
            self.c_a,
            bias=True,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.linear_nobias_s = MolLinear(
            self.c_s,
            self.c_a,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def prepare_cond(self, s: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Precompute constant ``(gate, shift)`` for a request-constant conditioning tensor ``s``."""
        s_norm = self.layernorm_s(s)
        gate_raw = self.linear_s(s_norm)
        gate = ttnn.sigmoid(gate_raw)
        ttnn.deallocate(gate_raw)
        shift = self.linear_nobias_s(s_norm)
        ttnn.deallocate(s_norm)
        return gate, shift

    def forward(
        self,
        a: ttnn.Tensor,
        s: Optional[ttnn.Tensor] = None,
        *,
        precomputed_cond: Optional[tuple[ttnn.Tensor, ttnn.Tensor]] = None,
    ) -> ttnn.Tensor:
        a_norm = self.layernorm_a(a)
        if precomputed_cond is not None:
            gate, shift = precomputed_cond
            scaled = ttnn.multiply(gate, a_norm)
            ttnn.deallocate(a_norm)
            out = ttnn.add(scaled, shift)
            ttnn.deallocate(scaled)
            return out

        assert s is not None
        s_norm = self.layernorm_s(s)
        gate_raw = self.linear_s(s_norm)
        shift = self.linear_nobias_s(s_norm)
        ttnn.deallocate(s_norm)

        scaled = multiply_sigmoid_gate(a_norm, gate_raw, dtype=self.dtype)
        ttnn.deallocate(gate_raw)
        ttnn.deallocate(a_norm)

        out = ttnn.add(scaled, shift)
        ttnn.deallocate(scaled)
        ttnn.deallocate(shift)
        return out


class MolTransition(Module):
    """SwiGLU Transition block matching upstream ``mol.model.modules.primitives.Transition``.

    Computes ``linear_no_bias(silu(linear_no_bias_a(ln(x))) * linear_no_bias_b(ln(x)))``.
    - In BF16: fuses ``linear_no_bias_a`` + ``linear_no_bias_b`` + ``silu`` + ``mul`` into a
      single ``ttnn.experimental.minimal_matmul(..., fuse_swiglu=True)`` whenever ``n * c_in``
      is a multiple of 64 (true for every Mol-1 Transition width: 128..1792).
    - In FP32: runs two ``fp32_matmul_accurate`` projections + ``ttnn.silu`` + ``ttnn.multiply``
      to maintain FP32 PCC >= 0.99999 / RMSE <= 0.5%.
    """

    def __init__(
        self,
        c_in: int,
        n: int = 4,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        use_fused_swiglu: Optional[bool] = None,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_in = int(c_in)
        self.n = int(n)
        self.hidden_dim = self.c_in * self.n
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.op_precision = op_precision
        mm_fid = op_precision.math_fidelity if op_precision is not None else None
        mm_fp32d = op_precision.mm_fp32_dest_acc if op_precision is not None else True
        self.compute_config = get_compute_kernel_config(
            mesh_device, dtype, high_precision=high_precision, math_fidelity=mm_fid, fp32_dest_acc_en=mm_fp32d
        )
        weight_dtype = (
            op_precision.effective_weight_dtype(dtype, in_features=self.c_in, out_features=2 * self.hidden_dim)
            if op_precision is not None
            else dtype
        )

        # Fused SwiGLU requires BF16 and N_tiles even (hidden_dim % 64 == 0).
        can_fuse = (dtype != ttnn.float32) and (self.hidden_dim % (2 * TILE_SIZE) == 0)
        self.use_fused_swiglu = can_fuse if use_fused_swiglu is None else bool(use_fused_swiglu and can_fuse)

        self.layernorm1 = MolLayerNormModule(
            self.c_in,
            mesh_device=mesh_device,
            dtype=dtype,
            create_scale=True,
            create_offset=True,
        )
        if self.use_fused_swiglu:
            self.w_ab_swiglu = Parameter(
                total_shape=[self.c_in, 2 * self.hidden_dim],
                device=mesh_device,
                dtype=weight_dtype,
            )
            self.linear_no_bias_a = None
            self.linear_no_bias_b = None
        else:
            self.w_ab_swiglu = None
            self.linear_no_bias_a = MolLinear(
                self.c_in,
                self.hidden_dim,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )
            self.linear_no_bias_b = MolLinear(
                self.c_in,
                self.hidden_dim,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )

        self.linear_no_bias = MolLinear(
            self.hidden_dim,
            self.c_in,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if self.use_fused_swiglu:
            key_a = "linear_no_bias_a.weight"
            key_b = "linear_no_bias_b.weight"
            if key_a in state and key_b in state:
                w_a = state.pop(key_a).detach().transpose(0, 1).contiguous()
                w_b = state.pop(key_b).detach().transpose(0, 1).contiguous()
                # Mol-1 Transition applies silu(a) * b -> gate_is_first=True
                packed = torch.cat([w_a, w_b], dim=-1)
                state["w_ab_swiglu"] = prepare_for_fused_swiglu(packed, ndev=1, gate_is_first=True)

    def _forward_chunk(self, x: ttnn.Tensor) -> ttnn.Tensor:
        y = self.layernorm1(x)
        if self.use_fused_swiglu:
            m_rows = 1
            for d in tuple(y.shape)[:-1]:
                m_rows *= int(d)
            mm_cfg = get_minimal_matmul_config(
                self.mesh_device,
                m_rows,
                self.c_in,
                2 * self.hidden_dim,
                fuse_swiglu=True,
            )
            h = ttnn.experimental.minimal_matmul(
                y,
                self.w_ab_swiglu.data,
                config=mm_cfg,
                compute_kernel_config=self.compute_config,
                fuse_swiglu=True,
                dtype=self.dtype,
            )
            ttnn.deallocate(y)
        else:
            a = self.linear_no_bias_a(y)
            a_silu = ttnn.silu(a)
            ttnn.deallocate(a)
            b = self.linear_no_bias_b(y)
            ttnn.deallocate(y)
            h = ttnn.multiply(a_silu, b)
            ttnn.deallocate(a_silu)
            ttnn.deallocate(b)
        out = self.linear_no_bias(h)
        ttnn.deallocate(h)
        return out

    def forward(self, x: ttnn.Tensor, *, chunk_size: Optional[int] = None) -> ttnn.Tensor:
        if chunk_size is None or len(x.shape) < 2 or int(x.shape[-2]) <= chunk_size:
            return self._forward_chunk(x)

        shape = tuple(int(s) for s in x.shape)
        n_rows = shape[-2]
        chunks: list[ttnn.Tensor] = []
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            starts = [0] * len(shape)
            ends = list(shape)
            starts[-2] = start
            ends[-2] = end
            x_c = ttnn.slice(x, starts, ends)
            y_c = self._forward_chunk(x_c)
            ttnn.deallocate(x_c)
            chunks.append(y_c)
        if len(chunks) == 1:
            return chunks[0]
        out = ttnn.concat(chunks, dim=-2)
        for c in chunks:
            ttnn.deallocate(c)
        return out


class MolConditionedTransitionBlock(Module):
    """Implements upstream ``mol.model.modules.transformer.ConditionedTransitionBlock`` (AF3 Alg. 25)."""

    def __init__(
        self,
        c_a: int,
        c_s: int,
        n: int = 2,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        use_fused_swiglu: Optional[bool] = None,
        high_precision: bool = True,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_a = int(c_a)
        self.c_s = int(c_s)
        self.n = int(n)
        self.hidden_dim = self.n * self.c_a
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.op_precision = op_precision
        mm_fid = op_precision.math_fidelity if op_precision is not None else None
        mm_fp32d = op_precision.mm_fp32_dest_acc if op_precision is not None else True
        self.compute_config = get_compute_kernel_config(
            mesh_device, dtype, high_precision=high_precision, math_fidelity=mm_fid, fp32_dest_acc_en=mm_fp32d
        )
        weight_dtype = (
            op_precision.effective_weight_dtype(dtype, in_features=self.c_a, out_features=2 * self.hidden_dim)
            if op_precision is not None
            else dtype
        )

        can_fuse = (dtype != ttnn.float32) and (self.hidden_dim % (2 * TILE_SIZE) == 0)
        self.use_fused_swiglu = can_fuse if use_fused_swiglu is None else bool(use_fused_swiglu and can_fuse)

        self.adaln = MolAdaptiveLayerNorm(
            c_a=self.c_a,
            c_s=self.c_s,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        if self.use_fused_swiglu:
            self.w_a12_swiglu = Parameter(
                total_shape=[self.c_a, 2 * self.hidden_dim],
                device=mesh_device,
                dtype=weight_dtype,
            )
            self.linear_nobias_a1 = None
            self.linear_nobias_a2 = None
        else:
            self.w_a12_swiglu = None
            self.linear_nobias_a1 = MolLinear(
                self.c_a,
                self.hidden_dim,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )
            self.linear_nobias_a2 = MolLinear(
                self.c_a,
                self.hidden_dim,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )

        self.linear_nobias_b = MolLinear(
            self.hidden_dim,
            self.c_a,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self.linear_s = MolLinear(
            self.c_s,
            self.c_a,
            bias=True,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if self.use_fused_swiglu:
            key1 = "linear_nobias_a1.weight"
            key2 = "linear_nobias_a2.weight"
            if key1 in state and key2 in state:
                w1 = state.pop(key1).detach().transpose(0, 1).contiguous()
                w2 = state.pop(key2).detach().transpose(0, 1).contiguous()
                packed = torch.cat([w1, w2], dim=-1)
                state["w_a12_swiglu"] = prepare_for_fused_swiglu(packed, ndev=1, gate_is_first=True)

    def prepare_cond(self, s: ttnn.Tensor) -> tuple[tuple[ttnn.Tensor, ttnn.Tensor], ttnn.Tensor]:
        """Precompute constant ``((adaln_gate, adaln_shift), out_gate)`` for constant ``s``."""
        adaln_cond = self.adaln.prepare_cond(s)
        out_gate_raw = self.linear_s(s)
        out_gate = ttnn.sigmoid(out_gate_raw)
        ttnn.deallocate(out_gate_raw)
        return adaln_cond, out_gate

    def forward(
        self,
        a: ttnn.Tensor,
        s: Optional[ttnn.Tensor] = None,
        *,
        precomputed_cond: Optional[tuple[tuple[ttnn.Tensor, ttnn.Tensor], ttnn.Tensor]] = None,
    ) -> ttnn.Tensor:
        adaln_cond = None if precomputed_cond is None else precomputed_cond[0]
        a_norm = self.adaln(a, s, precomputed_cond=adaln_cond)
        if self.use_fused_swiglu:
            b = ttnn.experimental.minimal_matmul(
                a_norm,
                self.w_a12_swiglu.data,
                compute_kernel_config=self.compute_config,
                fuse_swiglu=True,
                dtype=self.dtype,
            )
            ttnn.deallocate(a_norm)
        else:
            a1 = self.linear_nobias_a1(a_norm)
            a1_silu = ttnn.silu(a1)
            ttnn.deallocate(a1)
            a2 = self.linear_nobias_a2(a_norm)
            ttnn.deallocate(a_norm)
            b = ttnn.multiply(a1_silu, a2)
            ttnn.deallocate(a1_silu)
            ttnn.deallocate(a2)

        proj = self.linear_nobias_b(b)
        ttnn.deallocate(b)

        if precomputed_cond is not None:
            gate = precomputed_cond[1]
            out = ttnn.multiply(gate, proj)
            ttnn.deallocate(proj)
            return out

        assert s is not None
        gate_raw = self.linear_s(s)
        out = multiply_sigmoid_gate(proj, gate_raw, dtype=self.dtype)
        ttnn.deallocate(gate_raw)
        ttnn.deallocate(proj)
        return out


class MolTriangleMultiplication(Module):
    """``tt_dit`` Module wrapper around Stage 2b's ``TriangleMultiplicationOp``."""

    def __init__(
        self,
        c_z: int,
        c_hidden: int,
        *,
        outgoing: bool,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        eps: float = 1e-5,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_z = int(c_z)
        self.c_hidden = int(c_hidden)
        self.outgoing = bool(outgoing)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.eps = float(eps)
        self.high_precision = default_bf16_high_precision() if high_precision is None else bool(high_precision)
        self.op_precision = op_precision
        self.use_split4 = (dtype != ttnn.float32) and (self.c_hidden % TILE_SIZE == 0)
        w_ab_dtype = (
            op_precision.effective_weight_dtype(dtype, in_features=self.c_z, out_features=self.c_hidden)
            if op_precision is not None
            else dtype
        )
        w_z_dtype = (
            op_precision.effective_weight_dtype(dtype, in_features=self.c_hidden, out_features=self.c_z)
            if op_precision is not None
            else dtype
        )
        w_g_dtype = (
            op_precision.effective_weight_dtype(dtype, in_features=self.c_z, out_features=self.c_z)
            if op_precision is not None
            else dtype
        )

        self.layer_norm_in = MolLayerNormModule(self.c_z, mesh_device=mesh_device, dtype=dtype, eps=eps)
        if self.use_split4:
            self.w_ab_all = Parameter(total_shape=[self.c_z, 4 * self.c_hidden], device=mesh_device, dtype=w_ab_dtype)
            self.w_ab_proj = None
            self.w_ab_gate = None
        else:
            self.w_ab_all = None
            self.w_ab_proj = Parameter(total_shape=[self.c_z, 2 * self.c_hidden], device=mesh_device, dtype=w_ab_dtype)
            self.w_ab_gate = Parameter(total_shape=[self.c_z, 2 * self.c_hidden], device=mesh_device, dtype=w_ab_dtype)
        self.layer_norm_out = MolLayerNormModule(self.c_hidden, mesh_device=mesh_device, dtype=dtype, eps=eps)
        self.w_z = Parameter(total_shape=[self.c_hidden, self.c_z], device=mesh_device, dtype=w_z_dtype)
        self.w_g = Parameter(total_shape=[self.c_z, self.c_z], device=mesh_device, dtype=w_g_dtype)

        self._op: Optional[TriangleMultiplicationOp] = None
        self.register_eviction_hook(self._clear_op_cache)

    def _clear_op_cache(self) -> None:
        if self._op is not None:
            release_device_cache(self._op._mask_cache)
            self._op = None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if self.use_split4:
            req = ("linear_a_p.weight", "linear_b_p.weight", "linear_a_g.weight", "linear_b_g.weight")
            if all(k in state for k in req):
                w_all = torch.cat([state.pop(k).detach() for k in req], dim=0)
                state["w_ab_all"] = w_all.transpose(0, 1).contiguous()
        else:
            if "linear_a_p.weight" in state and "linear_b_p.weight" in state:
                w_ab = torch.cat([state.pop("linear_a_p.weight").detach(), state.pop("linear_b_p.weight").detach()], dim=0)
                state["w_ab_proj"] = w_ab.transpose(0, 1).contiguous()
            if "linear_a_g.weight" in state and "linear_b_g.weight" in state:
                w_g = torch.cat([state.pop("linear_a_g.weight").detach(), state.pop("linear_b_g.weight").detach()], dim=0)
                state["w_ab_gate"] = w_g.transpose(0, 1).contiguous()
        if "linear_z.weight" in state:
            state["w_z"] = state.pop("linear_z.weight").detach().transpose(0, 1).contiguous()
        if "linear_g.weight" in state:
            state["w_g"] = state.pop("linear_g.weight").detach().transpose(0, 1).contiguous()
        self._clear_op_cache()

    def _get_op(self) -> TriangleMultiplicationOp:
        if self._op is None:
            self._op = TriangleMultiplicationOp(
                c_z=self.c_z,
                c_hidden=self.c_hidden,
                outgoing=self.outgoing,
                device=self.mesh_device,
                dtype=self.dtype,
                eps=self.eps,
                ln_in_weight=self.layer_norm_in.weight.data,
                ln_in_bias=self.layer_norm_in.bias.data,
                w_ab_all=self.w_ab_all.data if self.w_ab_all is not None else None,
                w_ab_proj=self.w_ab_proj.data if self.w_ab_proj is not None else None,
                w_ab_gate=self.w_ab_gate.data if self.w_ab_gate is not None else None,
                ln_out_weight=self.layer_norm_out.weight.data,
                ln_out_bias=self.layer_norm_out.bias.data,
                w_z=self.w_z.data,
                w_g=self.w_g.data,
                high_precision=self.high_precision,
                op_precision=self.op_precision,
            )
        return self._op

    def forward(
        self,
        z: ttnn.Tensor,
        *,
        n_valid: Optional[int] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        zero_padded_output: bool = False,
        ccl=None,
    ) -> ttnn.Tensor:
        return self._get_op()(
            z,
            n_valid=n_valid,
            pair_mask=pair_mask,
            zero_padded_output=zero_padded_output,
            ccl=ccl,
        )


class MolTriangleAttention(Module):
    """``tt_dit`` Module wrapper around Stage 2b's ``TriangleAttentionOp``."""

    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        no_heads: int,
        *,
        starting: bool = True,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        eps: float = 1e-5,
        inf: float = 1e9,
        default_fp32_chunk_size: int = 32,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_in = int(c_in)
        self.c_hidden = int(c_hidden)
        self.no_heads = int(no_heads)
        self.starting = bool(starting)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.eps = float(eps)
        self.inf = float(inf)
        self.default_fp32_chunk_size = int(default_fp32_chunk_size)
        self.high_precision = default_bf16_high_precision() if high_precision is None else bool(high_precision)
        self.op_precision = op_precision

        hd = self.no_heads * self.c_hidden
        w_bias_dt = (
            op_precision.effective_weight_dtype(dtype, in_features=self.c_in, out_features=self.no_heads)
            if op_precision is not None
            else dtype
        )
        w_qkv_dt = (
            op_precision.effective_weight_dtype(dtype, in_features=self.c_in, out_features=3 * hd)
            if op_precision is not None
            else dtype
        )
        w_g_dt = (
            op_precision.effective_weight_dtype(dtype, in_features=self.c_in, out_features=hd)
            if op_precision is not None
            else dtype
        )
        w_o_dt = (
            op_precision.effective_weight_dtype(dtype, in_features=hd, out_features=self.c_in)
            if op_precision is not None
            else dtype
        )
        self.layer_norm = MolLayerNormModule(self.c_in, mesh_device=mesh_device, dtype=dtype, eps=eps)
        self.w_bias = Parameter(total_shape=[self.c_in, self.no_heads], device=mesh_device, dtype=w_bias_dt)
        self.w_qkv = Parameter(total_shape=[self.c_in, 3 * hd], device=mesh_device, dtype=w_qkv_dt)
        self.w_g = Parameter(total_shape=[self.c_in, hd], device=mesh_device, dtype=w_g_dt)
        self.w_o = Parameter(total_shape=[hd, self.c_in], device=mesh_device, dtype=w_o_dt)

        self._op: Optional[TriangleAttentionOp] = None
        self.register_eviction_hook(self._clear_op_cache)

    def _clear_op_cache(self) -> None:
        if self._op is not None:
            release_device_cache(self._op._key_mask_cache)
            self._op = None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "linear.weight" in state:
            state["w_bias"] = state.pop("linear.weight").detach().transpose(0, 1).contiguous()
        if all(k in state for k in ("mha.linear_q.weight", "mha.linear_k.weight", "mha.linear_v.weight")):
            w_q = state.pop("mha.linear_q.weight").detach()
            if self.dtype != ttnn.float32:
                w_q = w_q * (1.0 / math.sqrt(self.c_hidden))
            w_qkv = torch.cat(
                [
                    w_q,
                    state.pop("mha.linear_k.weight").detach(),
                    state.pop("mha.linear_v.weight").detach(),
                ],
                dim=0,
            )
            state["w_qkv"] = w_qkv.transpose(0, 1).contiguous()
        if "mha.linear_g.weight" in state:
            state["w_g"] = state.pop("mha.linear_g.weight").detach().transpose(0, 1).contiguous()
        if "mha.linear_o.weight" in state:
            state["w_o"] = state.pop("mha.linear_o.weight").detach().transpose(0, 1).contiguous()
        self._clear_op_cache()

    def _get_op(self) -> TriangleAttentionOp:
        if self._op is None:
            self._op = TriangleAttentionOp(
                c_in=self.c_in,
                c_hidden=self.c_hidden,
                no_heads=self.no_heads,
                starting=self.starting,
                device=self.mesh_device,
                dtype=self.dtype,
                eps=self.eps,
                inf=self.inf,
                ln_weight=self.layer_norm.weight.data,
                ln_bias=self.layer_norm.bias.data,
                w_bias=self.w_bias.data,
                w_qkv=self.w_qkv.data,
                w_g=self.w_g.data,
                w_o=self.w_o.data,
                default_fp32_chunk_size=self.default_fp32_chunk_size,
                high_precision=self.high_precision,
                scale_folded_in_wq=(self.dtype != ttnn.float32),
                op_precision=self.op_precision,
            )
        return self._op

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        n_valid: Optional[int] = None,
        pair_mask: Optional[ttnn.Tensor] = None,
        chunk_size: Optional[int] = None,
        neg_inf: float = float("-inf"),
        ccl=None,
    ) -> ttnn.Tensor:
        return self._get_op()(
            x,
            n_valid=n_valid,
            pair_mask=pair_mask,
            chunk_size=chunk_size,
            neg_inf=neg_inf,
            ccl=ccl,
        )


class MolAttentionPairBias(Module):
    """``tt_dit`` Module implementing upstream ``mol.model.modules.transformer.AttentionPairBias``.

    Supports BOTH:
      1. Global self-attention (``cross_attention_mode=False``: Trunk, ConfidenceHead,
         DiffusionTransformer) via Stage 2b's ``AttentionPairBiasOp`` (with static head-dim
         zero-padding ``24->32`` in BF16 and exact FP32 composite in FP32).
      2. Local windowed cross-attention (``cross_attention_mode=True``: AtomTransformer
         32x128 windows in BF16 and FP32) via Stage 2b's ``local_windowed_attention_ttnn``,
         matching upstream's exact ``a = layernorm_a(a, s); kv = layernorm_kv(a, s)`` order.
    """

    def __init__(
        self,
        *,
        has_s: bool = True,
        create_offset_ln_z: bool = False,
        n_heads: int = 16,
        c_a: int = 768,
        c_s: int = 384,
        c_z: int = 448,
        cross_attention_mode: bool = False,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        assert c_a % n_heads == 0
        self.has_s = bool(has_s)
        self.create_offset_ln_z = bool(create_offset_ln_z)
        self.n_heads = int(n_heads)
        self.c_a = int(c_a)
        self.c_s = int(c_s) if has_s else 0
        self.c_z = int(c_z)
        self.head_dim = self.c_a // self.n_heads
        self.cross_attention_mode = bool(cross_attention_mode)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.high_precision = default_bf16_high_precision() if high_precision is None else bool(high_precision)
        self.op_precision = op_precision
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Input norm(s)
        if self.has_s:
            self.layernorm_a = MolAdaptiveLayerNorm(
                c_a=self.c_a,
                c_s=self.c_s,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )
            if self.cross_attention_mode:
                self.layernorm_kv = MolAdaptiveLayerNorm(
                    c_a=self.c_a,
                    c_s=self.c_s,
                    mesh_device=mesh_device,
                    dtype=dtype,
                    high_precision=high_precision,
                    op_precision=op_precision,
                )
            else:
                self.layernorm_kv = None
        else:
            self.layernorm_a = MolLayerNormModule(
                self.c_a,
                mesh_device=mesh_device,
                dtype=dtype,
                create_scale=True,
                create_offset=True,
            )
            if self.cross_attention_mode:
                self.layernorm_kv = MolLayerNormModule(
                    self.c_a,
                    mesh_device=mesh_device,
                    dtype=dtype,
                    create_scale=True,
                    create_offset=True,
                )
            else:
                self.layernorm_kv = None

        # Pair bias projection
        self.layernorm_z = MolLayerNormModule(
            self.c_z,
            mesh_device=mesh_device,
            dtype=dtype,
            create_scale=True,
            create_offset=self.create_offset_ln_z,
        )
        self.linear_nobias_z = MolLinear(
            self.c_z,
            self.n_heads,
            bias=False,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )

        # Attention projections
        if not self.cross_attention_mode:
            # Global attention: static per-head zero-padding (24->32, 48->64) in BOTH BF16 and FP32
            # so nlp_create_qkv_heads and nlp_concat_heads stay 100% in TILE_LAYOUT.
            self.head_dim_eff = round_up_tile(self.head_dim, TILE_SIZE)
            self._q_scale_folded = self.dtype == ttnn.float32
            hd_eff = self.n_heads * self.head_dim_eff
            w_qkv_dt = (
                op_precision.effective_weight_dtype(dtype, in_features=self.c_a, out_features=3 * hd_eff)
                if op_precision is not None
                else dtype
            )
            w_g_dt = (
                op_precision.effective_weight_dtype(dtype, in_features=self.c_a, out_features=hd_eff)
                if op_precision is not None
                else dtype
            )
            w_o_dt = (
                op_precision.effective_weight_dtype(dtype, in_features=hd_eff, out_features=self.c_a)
                if op_precision is not None
                else dtype
            )
            self.w_qkv = Parameter(total_shape=[self.c_a, 3 * hd_eff], device=mesh_device, dtype=w_qkv_dt)
            self.b_qkv = Parameter(total_shape=[1, 3 * hd_eff], device=mesh_device, dtype=dtype)
            self.w_g = Parameter(total_shape=[self.c_a, hd_eff], device=mesh_device, dtype=w_g_dt)
            self.w_o = Parameter(total_shape=[hd_eff, self.c_a], device=mesh_device, dtype=w_o_dt)
            self.linear_q = None
            self.linear_k = None
            self.linear_v = None
            self.linear_g = None
            self.linear_o = None
        else:
            # Local cross-attention: Q uses a, K/V use kv; head_dim=32 is already tile-aligned
            self.head_dim_eff = self.head_dim
            hd = self.n_heads * self.head_dim
            self.w_qkv = None
            self.b_qkv = None
            self.w_g = None
            self.w_o = None
            self.linear_q = MolLinear(
                self.c_a, hd, bias=True, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
            )
            self.linear_k = MolLinear(
                self.c_a, hd, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
            )
            self.linear_v = MolLinear(
                self.c_a, hd, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
            )
            self.linear_g = MolLinear(
                self.c_a,
                hd,
                bias=False,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )
            self.linear_o = MolLinear(
                hd, self.c_a, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
            )

        # Output AdaLN-Zero gate
        if self.has_s:
            self.linear_a_last = MolLinear(
                self.c_s,
                self.c_a,
                bias=True,
                mesh_device=mesh_device,
                dtype=dtype,
                high_precision=high_precision,
                op_precision=op_precision,
            )
        else:
            self.linear_a_last = None

        self._op: Optional[AttentionPairBiasOp] = None
        self._local_cache: dict[tuple[int, int, int], tuple[ttnn.Tensor, ttnn.Tensor]] = {}
        self.register_eviction_hook(self._clear_caches)

    def _clear_caches(self) -> None:
        if self._op is not None:
            release_device_cache(self._op._key_mask_cache)
            self._op = None
        release_device_cache(self._local_cache)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if not self.cross_attention_mode:
            req = (
                "attention.linear_q.weight",
                "attention.linear_k.weight",
                "attention.linear_v.weight",
            )
            if all(k in state for k in req):
                wq = _pad_head_out_weight(state.pop("attention.linear_q.weight"), self.n_heads, self.head_dim, self.head_dim_eff)
                if self._q_scale_folded:
                    wq = wq.to(torch.float32) * self.scale
                wk = _pad_head_out_weight(state.pop("attention.linear_k.weight"), self.n_heads, self.head_dim, self.head_dim_eff)
                wv = _pad_head_out_weight(state.pop("attention.linear_v.weight"), self.n_heads, self.head_dim, self.head_dim_eff)
                state["w_qkv"] = torch.cat([wq, wk, wv], dim=0).transpose(0, 1).contiguous()
            if "attention.linear_q.bias" in state:
                bq = _pad_head_out_bias(state.pop("attention.linear_q.bias"), self.n_heads, self.head_dim, self.head_dim_eff)
                if self._q_scale_folded:
                    bq = bq.to(torch.float32) * self.scale
                bk = _pad_head_out_bias(state.pop("attention.linear_k.bias", None), self.n_heads, self.head_dim, self.head_dim_eff)
                bv = _pad_head_out_bias(state.pop("attention.linear_v.bias", None), self.n_heads, self.head_dim, self.head_dim_eff)
                state["b_qkv"] = torch.cat([bq, bk, bv], dim=0).reshape(1, -1).contiguous()
            if "attention.linear_g.weight" in state:
                wg = _pad_head_out_weight(state.pop("attention.linear_g.weight"), self.n_heads, self.head_dim, self.head_dim_eff)
                state["w_g"] = wg.transpose(0, 1).contiguous()
            if "attention.linear_o.weight" in state:
                wo = _pad_head_in_weight(state.pop("attention.linear_o.weight"), self.n_heads, self.head_dim, self.head_dim_eff)
                state["w_o"] = wo.transpose(0, 1).contiguous()
        else:
            # Remap upstream attention.linear_* -> child linear_*
            for src, dst in (
                ("attention.linear_q.weight", "linear_q.weight"),
                ("attention.linear_q.bias", "linear_q.bias"),
                ("attention.linear_k.weight", "linear_k.weight"),
                ("attention.linear_v.weight", "linear_v.weight"),
                ("attention.linear_g.weight", "linear_g.weight"),
                ("attention.linear_o.weight", "linear_o.weight"),
            ):
                if src in state:
                    state[dst] = state.pop(src)
        self._clear_caches()

    def _get_global_op(self) -> AttentionPairBiasOp:
        if self._op is None:
            if self.has_s:
                ln_a_w = None
                ln_a_b = None
                adaln_s_w = self.layernorm_a.layernorm_s.weight.data
                adaln_s_b = None
                adaln_w_s = self.layernorm_a.linear_s.weight.data
                adaln_b_s = self.layernorm_a.linear_s.bias.data
                adaln_w_nobias_s = self.layernorm_a.linear_nobias_s.weight.data
                w_a_last = self.linear_a_last.weight.data
                b_a_last = self.linear_a_last.bias.data
            else:
                ln_a_w = self.layernorm_a.weight.data
                ln_a_b = self.layernorm_a.bias.data
                adaln_s_w = None
                adaln_s_b = None
                adaln_w_s = None
                adaln_b_s = None
                adaln_w_nobias_s = None
                w_a_last = None
                b_a_last = None

            self._op = AttentionPairBiasOp(
                has_s=self.has_s,
                c_a=self.c_a,
                c_s=self.c_s,
                c_z=self.c_z,
                n_heads=self.n_heads,
                head_dim=self.head_dim,
                head_dim_eff=self.head_dim_eff,
                device=self.mesh_device,
                dtype=self.dtype,
                ln_a_weight=ln_a_w,
                ln_a_bias=ln_a_b,
                adaln_s_weight=adaln_s_w,
                adaln_s_bias=adaln_s_b,
                adaln_w_s=adaln_w_s,
                adaln_b_s=adaln_b_s,
                adaln_w_nobias_s=adaln_w_nobias_s,
                ln_z_weight=self.layernorm_z.weight.data,
                ln_z_bias=self.layernorm_z.bias.data if self.layernorm_z.bias is not None else None,
                w_z=self.linear_nobias_z.weight.data,
                w_qkv=self.w_qkv.data,
                b_qkv=self.b_qkv.data,
                w_g=self.w_g.data,
                w_o=self.w_o.data,
                w_a_last=w_a_last,
                b_a_last=b_a_last,
                high_precision=self.high_precision,
                q_already_scaled=self._q_scale_folded,
                op_precision=self.op_precision,
            )
        return self._op

    def project_pair_bias(
        self,
        z: ttnn.Tensor,
        *,
        pad_and_mask: bool = False,
        n_valid: Optional[int] = None,
        neg_inf: float = float("-inf"),
    ) -> ttnn.Tensor:
        """Project raw pair tensor ``[..., N, N, c_z]`` to ``[..., H, N, N]`` (or padded/masked)."""
        if not self.cross_attention_mode:
            return self._get_global_op().project_pair_bias(
                z,
                pad_and_mask=pad_and_mask,
                n_valid=n_valid,
                neg_inf=neg_inf,
            )
        z_norm = self.layernorm_z(z)
        bias = self.linear_nobias_z(z_norm)
        ttnn.deallocate(z_norm)
        rank = len(bias.shape)
        perm = list(range(rank - 3)) + [rank - 1, rank - 3, rank - 2]
        out = ttnn.permute(bias, tuple(perm), pad_value=0.0)
        ttnn.deallocate(bias)
        return out

    def project_pair_bias_sharded(self, z_shard: ttnn.Tensor, ccl, n_tok: int) -> ttnn.Tensor:
        """Project row-sharded pair tensor ``[N_pad/P, N_pad, c_z]`` to replicated ``[1, H, n_tok, n_tok]``."""
        n_pad = int(z_shard.shape[1])
        z_norm = self.layernorm_z(z_shard)
        bias_local = self.linear_nobias_z(z_norm)
        ttnn.deallocate(z_norm)
        bias_full, owns_bias = ccl.all_gather_dim0(bias_local, col_major=False)
        ttnn.deallocate(bias_local)
        bias_hnn = ttnn.permute(bias_full, (2, 0, 1), pad_value=0.0)
        if owns_bias:
            ttnn.deallocate(bias_full)
        if n_tok < n_pad:
            bias_valid = ttnn.slice(bias_hnn, [0, 0, 0], [self.n_heads, n_tok, n_tok], pad_value=0.0)
            ttnn.deallocate(bias_hnn)
            bias_hnn = bias_valid
        return ttnn.unsqueeze(bias_hnn, 0)

    def _get_local_index_and_mask(
        self,
        n_atom: int,
        n_queries: int,
        n_keys: int,
        local_cache: Optional[dict[str, Any]] = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        if local_cache is not None:
            k_idx = local_cache.get("k_trunk_idx_ttnn")
            l_mask = local_cache.get("local_mask_bias_ttnn")
            if k_idx is not None and l_mask is not None:
                return k_idx, l_mask
        key = (n_atom, n_queries, n_keys)
        cached = self._local_cache.get(key)
        if cached is not None:
            return cached
        k_idx_cpu, _, _ = build_k_trunk_indices(n_atom, n_queries=n_queries, n_keys=n_keys)
        k_idx_tt = ttnn.from_torch(
            k_idx_cpu,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
        )
        l_mask_tt = build_local_mask_bias(
            n_atom,
            n_queries=n_queries,
            n_keys=n_keys,
            device=self.mesh_device,
            dtype=self.dtype,
            neg_inf=-1e9,
        )
        self._local_cache[key] = (k_idx_tt, l_mask_tt)
        return k_idx_tt, l_mask_tt

    def _split_heads_atom(self, x: ttnn.Tensor, lead_dims: tuple[int, ...], n_atom: int) -> ttnn.Tensor:
        """Convert ``[*lead_dims, N_atom, H * D]`` -> ``[*lead_dims, H, N_atom, D]`` safely for arbitrary N_atom."""
        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        x_4d = ttnn.reshape(x_rm, (*lead_dims, n_atom, self.n_heads, self.head_dim))
        n_lead = len(lead_dims)
        perm = tuple(range(n_lead)) + (n_lead + 1, n_lead, n_lead + 2)
        out = ttnn.permute(x_4d, perm)
        ttnn.deallocate(x_rm)
        return out

    def _merge_heads_atom(self, x: ttnn.Tensor, lead_dims: tuple[int, ...], n_atom: int) -> ttnn.Tensor:
        """Convert ``[*lead_dims, H, N_atom, D]`` -> ``[*lead_dims, N_atom, H * D]`` TILE tensor."""
        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
        owns_rm = x.layout != ttnn.ROW_MAJOR_LAYOUT
        n_lead = len(lead_dims)
        perm = tuple(range(n_lead)) + (n_lead + 1, n_lead, n_lead + 2)
        x_perm = ttnn.permute(x_rm, perm)
        if owns_rm:
            ttnn.deallocate(x_rm)
        x_flat = ttnn.reshape(x_perm, (*lead_dims, n_atom, self.n_heads * self.head_dim))
        out = ttnn.to_layout(x_flat, ttnn.TILE_LAYOUT)
        ttnn.deallocate(x_perm)
        return out

    def project_local_pair_bias(
        self,
        z: ttnn.Tensor,
        local_mask_bias_ttnn: ttnn.Tensor,
    ) -> ttnn.Tensor:
        """Precompute local windowed ``total_bias`` ``[n_trunks, H, n_queries, n_keys]``.

        Combines ``layernorm_z(z) -> linear_nobias_z -> permute -> reshape + local_mask_bias_ttnn``
        once across all 200 diffusion steps.
        """
        z_norm = self.layernorm_z(z)
        bias_last = self.linear_nobias_z(z_norm)
        ttnn.deallocate(z_norm)
        b_rank = len(bias_last.shape)
        b_perm = tuple(range(b_rank - 3)) + (b_rank - 1, b_rank - 3, b_rank - 2)
        bias_tf = ttnn.permute(bias_last, b_perm, pad_value=0.0)
        ttnn.deallocate(bias_last)

        b_shape = tuple(int(d) for d in bias_tf.shape)
        n_queries, n_keys = b_shape[-2], b_shape[-1]
        h_b = b_shape[-3]
        if len(b_shape) > 4:
            bias_4d = ttnn.reshape(bias_tf, (-1, h_b, n_queries, n_keys))
        else:
            bias_4d = bias_tf
        total_bias = ttnn.add(bias_4d, local_mask_bias_ttnn, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if bias_4d is not bias_tf:
            ttnn.deallocate(bias_tf)
        else:
            ttnn.deallocate(bias_4d)
        return total_bias

    def prepare_local_cond(self, s: ttnn.Tensor) -> dict[str, Any]:
        """Precompute constant AdaLN and output gate tensors for local attention with constant ``s``."""
        assert self.has_s, "prepare_local_cond requires has_s=True"
        ln_a_cond = self.layernorm_a.prepare_cond(s)
        ln_kv_cond = self.layernorm_kv.prepare_cond(s) if self.cross_attention_mode else None
        out_gate_raw = self.linear_a_last(s)
        out_gate = ttnn.sigmoid(out_gate_raw)
        ttnn.deallocate(out_gate_raw)
        return {
            "ln_a_cond": ln_a_cond,
            "ln_kv_cond": ln_kv_cond,
            "out_gate": out_gate,
        }

    def _forward_local(
        self,
        a: ttnn.Tensor,
        s: Optional[ttnn.Tensor],
        z: Optional[ttnn.Tensor],
        *,
        n_queries: int,
        n_keys: int,
        local_cache: Optional[dict[str, Any]] = None,
        precomputed_total_bias: Optional[ttnn.Tensor] = None,
        precomputed_cond: Optional[dict[str, Any]] = None,
    ) -> ttnn.Tensor:
        """Local 32x128 cross-attention path used by ``AtomTransformer``."""
        a_shape = tuple(int(d) for d in a.shape)
        lead_dims = a_shape[:-2]
        n_atom = a_shape[-2]

        # Match upstream transformer.py:322-331 EXACTLY:
        #   a = layernorm_a(a, s)
        #   kv = layernorm_kv(a, s)  (receives the ALREADY-normalized a!)
        if self.has_s:
            if precomputed_cond is not None:
                a_norm = self.layernorm_a(a, s, precomputed_cond=precomputed_cond["ln_a_cond"])
                kv_norm = (
                    self.layernorm_kv(a_norm, s, precomputed_cond=precomputed_cond["ln_kv_cond"])
                    if self.cross_attention_mode
                    else a_norm
                )
            else:
                assert s is not None
                a_norm = self.layernorm_a(a, s)
                kv_norm = self.layernorm_kv(a_norm, s) if self.cross_attention_mode else a_norm
        else:
            a_norm = self.layernorm_a(a)
            kv_norm = self.layernorm_kv(a_norm) if self.cross_attention_mode else a_norm

        # Pair bias: either precomputed total_bias [n_trunks, H, 32, 128] or projected on the fly from z
        bias_tf = None
        if precomputed_total_bias is None:
            assert z is not None, "Local attention requires z or precomputed_total_bias."
            z_norm = self.layernorm_z(z)
            bias_last = self.linear_nobias_z(z_norm)
            ttnn.deallocate(z_norm)
            b_rank = len(bias_last.shape)
            # Move H (dim -1) right after n_trunks (dim -4) -> bias_is_trunk_first=True
            b_perm = tuple(range(b_rank - 3)) + (b_rank - 1, b_rank - 3, b_rank - 2)
            bias_tf = ttnn.permute(bias_last, b_perm, pad_value=0.0)
            ttnn.deallocate(bias_last)

        # Q, K, V projections
        q_proj = self.linear_q(a_norm)
        k_proj = self.linear_k(kv_norm)
        v_proj = self.linear_v(kv_norm)
        if kv_norm is not a_norm:
            ttnn.deallocate(kv_norm)

        q_h = self._split_heads_atom(q_proj, lead_dims, n_atom)
        ttnn.deallocate(q_proj)
        k_h = self._split_heads_atom(k_proj, lead_dims, n_atom)
        ttnn.deallocate(k_proj)
        v_h = self._split_heads_atom(v_proj, lead_dims, n_atom)
        ttnn.deallocate(v_proj)

        k_idx_tt, l_mask_tt = self._get_local_index_and_mask(n_atom, n_queries, n_keys, local_cache)
        attn_h = local_windowed_attention_ttnn(
            q_h,
            k_h,
            v_h,
            bias_tf,
            n_atom=n_atom,
            n_queries=n_queries,
            n_keys=n_keys,
            scale=self.scale,
            dtype=self.dtype,
            k_trunk_idx_ttnn=k_idx_tt,
            local_mask_bias_ttnn=l_mask_tt,
            bias_is_trunk_first=True,
            precomputed_total_bias=precomputed_total_bias,
            op_precision=self.op_precision,
        )
        ttnn.deallocate(q_h)
        ttnn.deallocate(k_h)
        ttnn.deallocate(v_h)
        if bias_tf is not None:
            ttnn.deallocate(bias_tf)

        o_flat = self._merge_heads_atom(attn_h, lead_dims, n_atom)
        ttnn.deallocate(attn_h)

        # Gating uses q_x = a_norm
        g_raw = self.linear_g(a_norm)
        ttnn.deallocate(a_norm)
        o_gated = multiply_sigmoid_gate(o_flat, g_raw, dtype=self.dtype)
        ttnn.deallocate(o_flat)
        ttnn.deallocate(g_raw)

        out = self.linear_o(o_gated)
        ttnn.deallocate(o_gated)

        if self.has_s:
            if precomputed_cond is not None:
                out_gate = precomputed_cond["out_gate"]
                out_final = ttnn.multiply(out_gate, out)
                ttnn.deallocate(out)
                out = out_final
            else:
                assert s is not None
                out_gate_raw = self.linear_a_last(s)
                out_final = multiply_sigmoid_gate(out, out_gate_raw, dtype=self.dtype)
                ttnn.deallocate(out_gate_raw)
                ttnn.deallocate(out)
                out = out_final
        return out

    def forward(
        self,
        a: ttnn.Tensor,
        *,
        s: Optional[ttnn.Tensor] = None,
        z: Optional[ttnn.Tensor] = None,
        pair_bias: Optional[ttnn.Tensor] = None,
        n_queries: Optional[int] = None,
        n_keys: Optional[int] = None,
        n_valid: Optional[int] = None,
        local_cache: Optional[dict[str, Any]] = None,
        precomputed_cond: Optional[dict[str, Any]] = None,
        pair_bias_already_masked: bool = False,
    ) -> ttnn.Tensor:
        if n_queries is not None and n_keys is not None:
            assert z is not None or pair_bias is not None, (
                "Local attention requires trunked pair tensor z or precomputed pair_bias."
            )
            return self._forward_local(
                a,
                s,
                z,
                n_queries=n_queries,
                n_keys=n_keys,
                local_cache=local_cache,
                precomputed_total_bias=pair_bias,
                precomputed_cond=precomputed_cond,
            )
        return self._get_global_op()(
            a,
            s=s,
            z=z,
            pair_bias=pair_bias,
            n_valid=n_valid,
            pair_bias_already_masked=pair_bias_already_masked,
        )


class MolOuterProductMean(Module):
    """``tt_dit`` Module wrapper around Stage 2b's ``OuterProductMeanOp``."""

    def __init__(
        self,
        c_m: int = 192,
        c_z: int = 448,
        c_hidden: int = 32,
        *,
        eps: float = 1e-3,
        row_chunk_size: int = 64,
        msa_chunk_size: int = 512,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_m = int(c_m)
        self.c_z = int(c_z)
        self.c_hidden = int(c_hidden)
        self.eps = float(eps)
        self.row_chunk_size = int(row_chunk_size)
        self.msa_chunk_size = int(msa_chunk_size)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.high_precision = default_bf16_high_precision() if high_precision is None else bool(high_precision)
        self.op_precision = op_precision

        self.layer_norm = MolLayerNormModule(self.c_m, mesh_device=mesh_device, dtype=dtype)
        self.linear_1 = MolLinear(
            self.c_m, self.c_hidden, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
        )
        self.linear_2 = MolLinear(
            self.c_m, self.c_hidden, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
        )
        self.linear_out = MolLinear(
            self.c_hidden * self.c_hidden,
            self.c_z,
            bias=True,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
            op_precision=op_precision,
        )
        self._op: Optional[OuterProductMeanOp] = None
        self.register_eviction_hook(self._clear_op)

    def _clear_op(self) -> None:
        self._op = None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        self._clear_op()

    def _get_op(self) -> OuterProductMeanOp:
        if self._op is None:
            ln = MolLayerNorm(
                self.c_m,
                self.mesh_device,
                dtype=self.dtype,
                create_scale=False,
                create_offset=False,
            )
            ln.create_scale = True
            ln.create_offset = True
            ln.weight = self.layer_norm.weight.data
            ln.bias = self.layer_norm.bias.data
            self._op = OuterProductMeanOp(
                c_m=self.c_m,
                c_z=self.c_z,
                c_hidden=self.c_hidden,
                device=self.mesh_device,
                eps=self.eps,
                dtype=self.dtype,
                row_chunk_size=self.row_chunk_size,
                msa_chunk_size=self.msa_chunk_size,
                high_precision=self.high_precision,
                op_precision=self.op_precision,
                layer_norm=ln,
                w1=self.linear_1.weight.data,
                w2=self.linear_2.weight.data,
                w_out=self.linear_out.weight.data,
                b_out=self.linear_out.bias.data,
            )
        return self._op

    def forward(
        self,
        m: ttnn.Tensor,
        mask: Optional[ttnn.Tensor] = None,
        *,
        ccl=None,
        n_pad_override: Optional[int] = None,
        n_msa_valid: Optional[int] = None,
        msa_valid_mask: Optional[ttnn.Tensor] = None,
        m_sharded: bool = False,
    ) -> ttnn.Tensor:
        return self._get_op()(
            m,
            mask=mask,
            ccl=ccl,
            n_pad_override=n_pad_override,
            n_msa_valid=n_msa_valid,
            msa_valid_mask=msa_valid_mask,
            m_sharded=m_sharded,
        )


class MolMSAPairWeightedAveraging(Module):
    """``tt_dit`` Module wrapper around Stage 2b's ``MSAPairWeightedAveragingOp``."""

    def __init__(
        self,
        c_m: int = 192,
        c: int = 8,
        c_z: int = 448,
        n_heads: int = 8,
        *,
        msa_chunk_size: int = 128,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        high_precision: Optional[bool] = None,
        op_precision: Optional[Mol1OpPrecision] = None,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_m = int(c_m)
        self.c = int(c)
        self.c_z = int(c_z)
        self.n_heads = int(n_heads)
        self.msa_chunk_size = int(msa_chunk_size)
        self.mesh_device = mesh_device
        self.dtype = dtype
        self.high_precision = default_bf16_high_precision() if high_precision is None else bool(high_precision)
        self.op_precision = op_precision

        hc = self.c * self.n_heads
        self.layernorm_m = MolLayerNormModule(self.c_m, mesh_device=mesh_device, dtype=dtype)
        self.linear_no_bias_mv = MolLinear(
            self.c_m, hc, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
        )
        self.layernorm_z = MolLayerNormModule(self.c_z, mesh_device=mesh_device, dtype=dtype)
        self.linear_no_bias_z = MolLinear(
            self.c_z, self.n_heads, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
        )
        self.linear_no_bias_mg = MolLinear(
            self.c_m, hc, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
        )
        self.linear_no_bias_out = MolLinear(
            hc, self.c_m, bias=False, mesh_device=mesh_device, dtype=dtype, high_precision=high_precision, op_precision=op_precision
        )
        self._op: Optional[MSAPairWeightedAveragingOp] = None
        self.register_eviction_hook(self._clear_op)

    def _clear_op(self) -> None:
        self._op = None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        self._clear_op()

    def _get_op(self) -> MSAPairWeightedAveragingOp:
        if self._op is None:
            ln_m = MolLayerNorm(self.c_m, self.mesh_device, dtype=self.dtype, create_scale=False, create_offset=False)
            ln_m.create_scale = True
            ln_m.create_offset = True
            ln_m.weight = self.layernorm_m.weight.data
            ln_m.bias = self.layernorm_m.bias.data

            ln_z = MolLayerNorm(self.c_z, self.mesh_device, dtype=self.dtype, create_scale=False, create_offset=False)
            ln_z.create_scale = True
            ln_z.create_offset = True
            ln_z.weight = self.layernorm_z.weight.data
            ln_z.bias = self.layernorm_z.bias.data

            self._op = MSAPairWeightedAveragingOp(
                c_m=self.c_m,
                c=self.c,
                c_z=self.c_z,
                n_heads=self.n_heads,
                device=self.mesh_device,
                dtype=self.dtype,
                msa_chunk_size=self.msa_chunk_size,
                high_precision=self.high_precision,
                op_precision=self.op_precision,
                layernorm_m=ln_m,
                layernorm_z=ln_z,
                w_mv=self.linear_no_bias_mv.weight.data,
                w_mg=self.linear_no_bias_mg.weight.data,
                w_z=self.linear_no_bias_z.weight.data,
                w_out=self.linear_no_bias_out.weight.data,
            )
        return self._op

    def forward(self, m: ttnn.Tensor, z: ttnn.Tensor, *, ccl=None) -> ttnn.Tensor:
        return self._get_op()(m, z, ccl=ccl)
