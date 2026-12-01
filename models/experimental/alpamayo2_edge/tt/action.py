# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Action input/output projections and the Euler flow-matching loop around the TT expert.

The Fourier features and the Euler update run on host in fp32: a feature's argument is 2π·freq·value with
frequencies up to `max_freq` (100), hundreds of radians for actions a few sigma out, which a bf16 sin/cos cannot
resolve. Each step uploads the [B, N, 60] features; the device runs the in-proj MLP and LayerNorm, the expert and the
out-proj, and the [B, N, 2] velocity comes back to host.
"""

from __future__ import annotations

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.action import euler_sample, fourier_features
from models.experimental.alpamayo2_edge.common.config import ActionConfig, Alpamayo2EdgeConfig, TextConfig
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tt.common import single_device_ctx
from models.experimental.alpamayo2_edge.tt.expert import ExpertFrame, TtExpert
from models.experimental.alpamayo2_edge.tt.model_config import ACTION_WEIGHT_DTYPE, accurate_compute_config
from models.experimental.alpamayo2_edge.tt.text import AlpamayoCache
from models.tt_dit.encoders.transformer import TransformerRmsNorm
from models.tt_dit.layers.linear import Linear
from models.tt_dit.layers.module import Module, ModuleList
from models.tt_dit.layers.normalization import LayerNorm
from models.tt_dit.utils import tensor


def action_features(x: torch.Tensor, t: torch.Tensor, acfg: ActionConfig) -> torch.Tensor:
    """fp32 Fourier features of actions x [B, N, action_dim] at flow time t [B, 1, 1].

    Returns [B, N, (action_dim + 1) * fourier_feats], laid out as the official `PerWaypointActionInProjV2`'s trunk
    input: each action dim's [sin | cos], then the timestep's.
    """
    batch, n, dims = x.shape
    if dims != acfg.action_dim:
        raise ValueError(f"expected {acfg.action_dim} action dims, got x {tuple(x.shape)}")
    if tuple(t.shape) != (batch, 1, 1):
        raise ValueError(f"expected flow time [{batch}, 1, 1], got {tuple(t.shape)}")
    x, t = x.float(), t.float()
    action = [fourier_features(x[:, :, i], acfg.fourier_feats, acfg.max_freq) for i in range(dims)]
    timestep = fourier_features(t[..., -1], acfg.fourier_feats, acfg.max_freq).repeat(1, n, 1)
    return torch.cat([*action, timestep], dim=-1)


class TtActionInProj(Module):
    """Fourier features [B, N, 60] -> expert tokens [B, N, out_dim]: the official `PerWaypointActionInProjV2`
    trunk MLP and LayerNorm.

    Trunk: Linear + SiLU, then `in_proj_layers` blocks of RMSNorm + Linear, each followed by SiLU but the last.
    """

    def __init__(self, acfg: ActionConfig, out_dim: int, *, device: ttnn.Device) -> None:
        super().__init__()
        ctx = single_device_ctx(device)
        hidden = acfg.in_proj_hidden
        layers = acfg.in_proj_layers
        compute = accurate_compute_config(device)
        self.device = device
        self.in_features = acfg.fourier_feats * (acfg.action_dim + 1)
        self.trunk_in = Linear(
            self.in_features,
            hidden,
            activation_fn="silu",
            dtype=ACTION_WEIGHT_DTYPE,
            mesh_device=device,
            compute_kernel_config=compute,
        )
        self.norms = ModuleList(TransformerRmsNorm(hidden, eps=acfg.in_proj_norm_eps, ctx=ctx) for _ in range(layers))
        self.linears = ModuleList(
            Linear(
                hidden,
                out_dim if i == layers - 1 else hidden,
                activation_fn=None if i == layers - 1 else "silu",
                dtype=ACTION_WEIGHT_DTYPE,
                mesh_device=device,
                compute_kernel_config=compute,
            )
            for i in range(layers)
        )
        self.norm = LayerNorm(out_dim, mesh_device=device)

    @staticmethod
    def convert_state(in_proj: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Checkpoint `expert.action_in_proj.*` tensors, prefix stripped -> our keys.

        `encoder.trunk` indices count the SiLUs: Linear 0, SiLU 1, then block i at RMSNorm 2 + 3i, Linear 3 + 3i and
        (but the last) SiLU 4 + 3i.
        """
        out = {}
        for key, value in in_proj.items():
            if not key.startswith("encoder.trunk."):
                out[key] = value
                continue
            index, rest = key.removeprefix("encoder.trunk.").split(".", 1)
            index = int(index)
            if index == 0:
                out[f"trunk_in.{rest}"] = value
            elif index >= 2 and (index - 2) % 3 == 0:
                out[f"norms.{(index - 2) // 3}.{rest}"] = value
            elif index >= 3 and (index - 3) % 3 == 0:
                out[f"linears.{(index - 3) // 3}.{rest}"] = value
            else:
                raise KeyError(f"unhandled action in-proj checkpoint key {key!r}")
        return out

    def forward(self, features: ttnn.Tensor) -> ttnn.Tensor:
        """`features` `[B, N, in_features]` from `action_features` -> `[B, N, out_dim]`."""
        x = self.trunk_in.forward(features)
        for norm, linear in zip(self.norms, self.linears):
            x = linear.forward(norm.forward(x))
        return self.norm.forward(x)


class TtActionOutProj(Linear):
    """Expert output [B, N, hidden] -> flow velocity [B, N, action_dim]; checkpoint `expert.action_out_proj.*`."""

    def __init__(self, hidden: int, action_dim: int, *, device: ttnn.Device) -> None:
        super().__init__(
            hidden,
            action_dim,
            dtype=ACTION_WEIGHT_DTYPE,
            mesh_device=device,
            compute_kernel_config=accurate_compute_config(device),
        )


class TtActionPath(Module):
    """The flow's device side: the action in-proj, the expert and the out-proj, checkpoint `expert.*` (the action
    space and the flow sampler hold no weights)."""

    def __init__(self, acfg: ActionConfig, ecfg: TextConfig, *, device: ttnn.Device) -> None:
        super().__init__()
        self.acfg = acfg
        self.in_proj = TtActionInProj(acfg, ecfg.hidden, device=device)
        self.expert = TtExpert(ecfg, device=device)
        self.out_proj = TtActionOutProj(ecfg.hidden, acfg.action_dim, device=device)

    @staticmethod
    def convert_state(
        expert: dict[str, torch.Tensor], in_proj: dict[str, torch.Tensor], out_proj: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Checkpoint `expert.expert.*`, `expert.action_in_proj.*` and `expert.action_out_proj.*` tensors, prefixes
        stripped -> our keys."""
        return {
            **{f"expert.{k}": v for k, v in TtExpert.convert_state(expert).items()},
            **{f"in_proj.{k}": v for k, v in TtActionInProj.convert_state(in_proj).items()},
            **{f"out_proj.{k}": v for k, v in out_proj.items()},
        }

    @classmethod
    def from_checkpoint(cls, cfg: Alpamayo2EdgeConfig, *, device: ttnn.Device) -> TtActionPath:
        path = cls(cfg.action, cfg.expert, device=device)
        md = cfg.model_dir
        path.load_torch_state_dict(
            cls.convert_state(
                load_weights(md, "expert.expert."),
                load_weights(md, "expert.action_in_proj."),
                load_weights(md, "expert.action_out_proj."),
            )
        )
        return path

    def forward(self, x: torch.Tensor, t: torch.Tensor, *, cache: AlpamayoCache, frame: ExpertFrame) -> torch.Tensor:
        """fp32 flow velocity [B, N, action_dim] at actions x [B, N, action_dim] and time t [B, 1, 1].

        Destructive: the expert overwrites cache rows `[frame.p_pad, frame.p_pad + N)` of every layer; the prefix is
        left as it was.
        """
        features = tensor.from_torch(action_features(x, t, self.acfg), device=self.in_proj.device)
        hidden = self.expert.forward(self.in_proj.forward(features), cache=cache, frame=frame)
        return tensor.to_torch(self.out_proj.forward(hidden)).float()

    def sample(self, noise: torch.Tensor, *, cache: AlpamayoCache, frame: ExpertFrame) -> torch.Tensor:
        """Euler-integrate the flow from `noise` [B, N, action_dim] over `acfg.steps` steps -> fp32 actions.

        The timesteps, dt and update are the official `FlowMatching._euler`'s (`euler_sample`), in fp32 on host.
        """

        def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.forward(x, t, cache=cache, frame=frame)

        return euler_sample(velocity, noise.float(), self.acfg.steps)
