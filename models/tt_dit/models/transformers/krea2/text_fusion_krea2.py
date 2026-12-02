# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Krea-2 text fusion (krea-2 mmdit.py `TextFusionTransformer`) on a mesh, fully replicated.

The module turns the 12 Qwen3-VL hidden-state taps of each text token into one 2560-wide vector:

    2 layerwise blocks   attention over the 12 taps of each token (6144 rows, one window per token)
    projector            Linear(12 -> 1, no bias) over the taps
    2 refiner blocks     attention over the 512 tokens with a key-padding mask

Every block is `x + attn(prenorm(x))`, `x + swiglu(postnorm(x))`: no modulation, no RoPE; the
attention has per-head QK RMSNorm and a sigmoid output gate. RMSNorm weights are `scale + 1`.

Placement: every chip holds all weights (0.34 B params, ~0.7 GB bf16) and computes the whole
module, so no collectives run and the output is replicated, ready for the replicated `txtmlp`.
It runs once per prompt.

Layouts (all TILE, bf16, replicated):
    taps      [1, 512, 12, 2560] (the reference layout) or, cheaper, the dense token-major
              [1, 1, 6144, 2560] / [1, 6144, 2560] with row = token * 12 + tap.
    mask      host torch bool [512] or [1, 512]: True for real text tokens (any pattern, e.g. the
              encoder's [prompt..., pad..., suffix x5]); None = all valid.
    output    [1, 512, 2560]; rows of padded tokens hold finite values that must not be read.
"""

from __future__ import annotations

import torch

import ttnn

from ....layers.linear import Linear
from ....layers.module import Module, ModuleList, Parameter
from ....layers.normalization import RMSNorm
from ....utils.tensor import from_torch

TOKENS = 512
TAPS = 12
DIM = 2560
HEADS = 20
HEAD_DIM = DIM // HEADS
MULTIPLIER = 4
EPS = 1e-5


def _mlp_dim(features: int, multiplier: int, multiple: int = 128) -> int:
    mlpdim = int(2 * features / 3) * multiplier
    return multiple * ((mlpdim + multiple - 1) // multiple)


def _kernel_config(device: ttnn.MeshDevice, fidelity: ttnn.MathFidelity) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


class _ScaleRMSNorm(RMSNorm):
    """tt_dit RMSNorm without bias, loading the reference's `scale` as weight `scale + 1` (in fp32)."""

    def __init__(self, dim: int, *, mesh_device: ttnn.MeshDevice) -> None:
        super().__init__(dim, norm_eps=EPS, norm_elementwise_affine=True, bias=False, mesh_device=mesh_device)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "scale" in state:
            state["weight"] = (state.pop("scale").float() + 1.0).reshape(1, -1)


class KreaTextFusionAttention(Module):
    """Reference `Attention` without RoPE: fused q/k/v matmul, QK RMSNorm, SDPA, sigmoid gate, wo."""

    def __init__(self, *, mesh_device: ttnn.MeshDevice, mm_config, sdpa_config) -> None:
        super().__init__()
        self.mesh_device = mesh_device
        self.mm_config = mm_config
        self.sdpa_config = sdpa_config
        self.qkv = Linear(DIM, 3 * DIM, bias=False, mesh_device=mesh_device, compute_kernel_config=mm_config)
        self.gate = Linear(DIM, DIM, bias=False, mesh_device=mesh_device, compute_kernel_config=mm_config)
        self.wo = Linear(DIM, DIM, bias=False, mesh_device=mesh_device, compute_kernel_config=mm_config)
        self.q_norm = _ScaleRMSNorm(HEAD_DIM, mesh_device=mesh_device)
        self.k_norm = _ScaleRMSNorm(HEAD_DIM, mesh_device=mesh_device)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        names = ("wq.weight", "wk.weight", "wv.weight")
        if all(n in state for n in names):
            # [Q all heads | K all heads | V all heads], the layout nlp_create_qkv_heads splits.
            state["qkv.weight"] = torch.cat([state.pop(n) for n in names], dim=0)
        for ref, ours in (("qknorm.qnorm.scale", "q_norm.scale"), ("qknorm.knorm.scale", "k_norm.scale")):
            if ref in state:
                state[ours] = state.pop(ref)

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        program_config: ttnn.SDPAProgramConfig,
        attn_mask: ttnn.Tensor | None = None,
        cu_window_seqlens: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """x: [1, 1, S, 2560] (pre-normed). Returns [1, 1, S, 2560]."""
        qkv = self.qkv(x)
        gate = self.gate(x)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=HEADS, num_kv_heads=HEADS, transpose_k_heads=False
        )  # [1, 20, S, 128] each
        ttnn.deallocate(qkv)
        q = self.q_norm(q, compute_kernel_config=self.sdpa_config)
        k = self.k_norm(k, compute_kernel_config=self.sdpa_config)
        o = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=False,
            attn_mask=attn_mask,
            cu_window_seqlens=cu_window_seqlens,
            program_config=program_config,
            compute_kernel_config=self.sdpa_config,
        )
        o = ttnn.transformer.concatenate_heads(o)  # [1, 1, S, 2560]
        o = ttnn.multiply(o, ttnn.sigmoid(gate))
        return self.wo(o)


class KreaTextFusionMLP(Module):
    """Reference `SwiGLU`: down(silu(gate(x)) * up(x)), 2560 -> 6912 -> 2560."""

    def __init__(self, *, mesh_device: ttnn.MeshDevice, mm_config) -> None:
        super().__init__()
        hidden = _mlp_dim(DIM, MULTIPLIER)
        self.gate = Linear(DIM, hidden, bias=False, mesh_device=mesh_device, compute_kernel_config=mm_config)
        self.up = Linear(DIM, hidden, bias=False, mesh_device=mesh_device, compute_kernel_config=mm_config)
        self.down = Linear(hidden, DIM, bias=False, mesh_device=mesh_device, compute_kernel_config=mm_config)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        h = ttnn.multiply(ttnn.silu(self.gate(x)), self.up(x))
        return self.down(h)


class KreaTextFusionBlock(Module):
    """Reference `TextFusionBlock`."""

    def __init__(self, *, mesh_device: ttnn.MeshDevice, mm_config, sdpa_config) -> None:
        super().__init__()
        self.prenorm = _ScaleRMSNorm(DIM, mesh_device=mesh_device)
        self.postnorm = _ScaleRMSNorm(DIM, mesh_device=mesh_device)
        self.attn = KreaTextFusionAttention(mesh_device=mesh_device, mm_config=mm_config, sdpa_config=sdpa_config)
        self.mlp = KreaTextFusionMLP(mesh_device=mesh_device, mm_config=mm_config)
        self.norm_config = sdpa_config

    def forward(self, x: ttnn.Tensor, **attn_kwargs) -> ttnn.Tensor:
        x = ttnn.add(x, self.attn(self.prenorm(x, compute_kernel_config=self.norm_config), **attn_kwargs))
        return ttnn.add(x, self.mlp(self.postnorm(x, compute_kernel_config=self.norm_config)))


class KreaTextFusion(Module):
    """Krea-2 `TextFusionTransformer` (txt_dim 2560, 20 heads, 12 taps, 2 + 2 blocks), replicated.

    State dict: the reference's `txtfusion.*` keys with the prefix stripped, e.g.
    `layerwise_blocks.0.attn.wq.weight`, `projector.weight`, `refiner_blocks.1.mlp.down.weight`.
    """

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        math_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4,
    ) -> None:
        super().__init__()
        self.mesh_device = mesh_device
        self.mm_config = _kernel_config(mesh_device, math_fidelity)
        # SDPA and the norms always at HiFi4 + fp32 accumulation (stage 1b: HiFi2 SDPA sits at 0.9%).
        self.sdpa_config = _kernel_config(mesh_device, ttnn.MathFidelity.HiFi4)

        def block() -> KreaTextFusionBlock:
            return KreaTextFusionBlock(mesh_device=mesh_device, mm_config=self.mm_config, sdpa_config=self.sdpa_config)

        self.layerwise_blocks = ModuleList([block() for _ in range(2)])
        self.refiner_blocks = ModuleList([block() for _ in range(2)])
        # Projector as one matmul: P [512, 6144] with P[t, t * 12 + n] = w[n] over the dense
        # token-major rows. Keeps every tensor in TILE without a [512, 12, 2560] repad.
        self.projector = Parameter(total_shape=[1, 1, TOKENS, TOKENS * TAPS], device=mesh_device)

        grid = mesh_device.compute_with_storage_grid_size()

        def sdpa_program(chunk: int) -> ttnn.SDPAProgramConfig:
            return ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=chunk,
                k_chunk_size=chunk,
                exp_approx_mode=False,
            )

        self.layerwise_program = sdpa_program(64)
        self.refiner_program = sdpa_program(128)
        # One attention window of 12 taps per token over the dense rows.
        self.cu_taps = from_torch(
            torch.arange(0, TOKENS * TAPS + 1, TAPS, dtype=torch.int32),
            device=mesh_device,
            mesh_axes=[None],
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        if "projector.weight" in state:
            w = state.pop("projector.weight").reshape(1, TAPS)
            proj = torch.kron(torch.eye(TOKENS, dtype=w.dtype), w)  # [512, 6144]
            state["projector"] = proj.reshape(1, 1, TOKENS, TOKENS * TAPS)

    def _key_mask(self, mask: torch.Tensor | None) -> ttnn.Tensor | None:
        """Host bool key mask -> additive SDPA bias [1, 1, 512, 512] (0 keep, -inf drop), or None."""
        if mask is None:
            return None
        keep = mask.reshape(-1).bool()
        assert keep.numel() == TOKENS, f"mask must have {TOKENS} entries, got {keep.numel()}"
        assert keep.any(), "mask has no valid token"
        if keep.all():
            return None
        bias = torch.zeros(1, 1, TOKENS, TOKENS)
        bias[..., ~keep] = float("-inf")
        return from_torch(bias, device=self.mesh_device, mesh_axes=[None] * 4, dtype=ttnn.bfloat16)

    def forward(self, taps: ttnn.Tensor, mask: torch.Tensor | None = None) -> ttnn.Tensor:
        """taps: [1, 512, 12, 2560] or dense token-major [1, (1,) 6144, 2560], bf16, replicated.
        mask: host bool [512] / [1, 512], True = real token; None = all valid.
        Returns [1, 512, 2560] bf16, replicated (padded-token rows are not meaningful)."""
        x = ttnn.reshape(taps, (1, 1, TOKENS * TAPS, DIM))
        if x.layout != ttnn.TILE_LAYOUT:
            x = ttnn.to_layout(x, ttnn.TILE_LAYOUT)

        for block in self.layerwise_blocks:
            x = block(x, program_config=self.layerwise_program, cu_window_seqlens=self.cu_taps)

        x = ttnn.matmul(self.projector.data, x, compute_kernel_config=self.mm_config)  # [1, 1, 512, 2560]

        attn_mask = self._key_mask(mask)
        for block in self.refiner_blocks:
            x = block(x, program_config=self.refiner_program, attn_mask=attn_mask)

        return ttnn.reshape(x, (1, TOKENS, DIM))
