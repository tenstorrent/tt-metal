# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge driving inference on device: vision tower -> LM prefill and CoT decode -> expert flow -> trajectory.

Input preparation, token sampling, the Fourier features and Euler update of the flow, and `action_to_traj` run on
the host.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.action import action_to_traj
from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig, load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.inputs import ModelInputs
from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS
from models.experimental.alpamayo2_edge.tt.action import TtActionPath
from models.experimental.alpamayo2_edge.tt.expert import make_expert_frame
from models.experimental.alpamayo2_edge.tt.generate import CotResult, check_generation_args, generate_cot
from models.experimental.alpamayo2_edge.tt.text import AlpamayoCache, TtLanguageModel
from models.experimental.alpamayo2_edge.tt.vision import TtVisionTower
from models.tt_dit.utils import tensor


@dataclass
class Prediction:
    xyz: torch.Tensor  # [B, n_waypoints, 3]
    rot: torch.Tensor  # [B, n_waypoints, 3, 3]
    cot_tokens: torch.Tensor  # [B, T], `PAST_ANCHOR` (-1) after each row's first anchor
    actions: torch.Tensor  # [B, n_waypoints, 2] normalized (accel, curvature)


@dataclass
class TtRun:
    prediction: Prediction
    cot: CotResult  # logits kept only with `keep_intermediates`; its cache is already released
    vision_embeds: torch.Tensor | None  # [V, hidden] read back from the device with `keep_intermediates`
    timings: dict[str, float]  # wall seconds per stage: vision, cot (prefill + decode), flow, total


class Alpamayo2EdgeTT:
    """The Alpamayo 2 Edge driving model on one device.

    Build it with `from_pretrained(device)` and call `infer` once per prepared sample (one prompt; `common/inputs.py`
    `load_inputs`). Every call allocates its KV cache and frees it before returning.
    """

    def __init__(
        self,
        cfg: Alpamayo2EdgeConfig,
        *,
        vision: TtVisionTower,
        lm: TtLanguageModel,
        action: TtActionPath,
    ) -> None:
        self.cfg = cfg
        self.device = lm.device
        self.vision = vision
        self.lm = lm
        self.action = action

    @classmethod
    def from_pretrained(cls, device: ttnn.Device, cfg: Alpamayo2EdgeConfig | None = None) -> Alpamayo2EdgeTT:
        """Builds every block at the config's depths and loads the checkpoint into it.

        Args:
            cfg: As `load_config` returns it, which checks it with `validate_supported`; defaults to the
                `nvidia/Alpamayo2-Edge` snapshot, with the `ALPAMAYO_NUM_LAYERS` override.
        """
        if cfg is None:
            cfg = load_config(resolve_model_dir())
        return cls(
            cfg,
            vision=TtVisionTower.from_checkpoint(cfg, device=device),
            lm=TtLanguageModel.from_checkpoint(cfg, device=device),
            action=TtActionPath.from_checkpoint(cfg, device=device),
        )

    def encode_images(self, inp: ModelInputs) -> ttnn.Tensor:
        """`[V, hidden]` device embeddings of the prompt's image tokens, in prompt order."""
        return self.vision.forward(tensor.bf16_tensor(inp.patches, device=self.device), inp.image_grid_thw)

    def run(
        self,
        inp: ModelInputs,
        *,
        num_samples: int = 1,
        forced_cot: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        seed: int = 0,
        max_new_tokens: int = MAX_NEW_TOKENS,
        keep_intermediates: bool = False,
    ) -> TtRun:
        """`num_samples` trajectories of one prompt, each with its own sampled CoT, with the CoT result and stage
        timings.

        Args:
            inp: A single unpadded prompt, as the official package prepares it.
            num_samples: Below 8 or a multiple of 8, at most 32 (the decode's limits).
            forced_cot: `[T]` ids for every sample, or `[num_samples, T]`, taken in place of sampling; each row must
                contain the anchor.
            noise: `[num_samples, n_waypoints, action_dim]` flow start; drawn from `seed` when omitted.
            seed: Seeds the CoT sampling and the default noise.
            keep_intermediates: Keeps every step's logits in `TtRun.cot`, which sampling reads back on every step
                anyway, and adds one readback, the vision embeddings, to `TtRun.vision_embeds`.

        Raises:
            ValueError: Arguments that do not fit the prompt (checked before any device work), or a sample has no
                `<traj_future_start>` anchor after `max_new_tokens` tokens.
        """
        acfg = self.cfg.action
        if forced_cot is not None and forced_cot.ndim == 1:
            forced_cot = forced_cot.expand(num_samples, -1)
        # Before any device work; `generate_cot` repeats the check against the vision tower's actual rows.
        check_generation_args(
            inp,
            tokens=self.cfg.tokens,
            vocab=self.lm.config.vocab_size,
            image_rows=int(inp.image_grid_thw.prod(-1).sum()) // self.cfg.vision.merge**2,
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            forced=forced_cot,
        )
        noise_shape = (num_samples, acfg.n_waypoints, acfg.action_dim)
        if noise is None:
            noise = torch.randn(*noise_shape, generator=torch.Generator().manual_seed(seed))
        elif tuple(noise.shape) != noise_shape:
            msg = f"noise must be {list(noise_shape)}, got {list(noise.shape)}"
            raise ValueError(msg)

        timings = {}
        start = time.perf_counter()
        vision_embeds = self.encode_images(inp)
        kept_vision = tensor.to_torch(vision_embeds) if keep_intermediates else None
        ttnn.synchronize_device(self.device)
        timings["vision"] = time.perf_counter() - start

        mark = time.perf_counter()
        size = AlpamayoCache.size_for(
            inp.input_ids.shape[1], max_new_tokens=max_new_tokens, action_rows=acfg.n_waypoints
        )
        cot = generate_cot(
            self.lm,
            inp,
            vision_embeds,
            tokens=self.cfg.tokens,
            cache=AlpamayoCache(device=self.device, size=size, batch_size=1),
            num_samples=num_samples,
            forced=forced_cot,
            seed=seed,
            max_new_tokens=max_new_tokens,
            return_logits=keep_intermediates,
        )
        timings["cot"] = time.perf_counter() - mark

        mark = time.perf_counter()
        try:
            frame = make_expert_frame(
                cot.offsets, inp.rope_deltas, ecfg=self.cfg.expert, n_waypoints=acfg.n_waypoints, device=self.device
            )
            actions = self.action.sample(noise, cache=cot.cache, frame=frame)
        finally:
            cot.cache.deallocate()
            cot.cache = None
        timings["flow"] = time.perf_counter() - mark

        xyz, rot = action_to_traj(
            actions,
            inp.ego_history_xyz.repeat_interleave(num_samples, dim=0),
            inp.ego_history_rot.repeat_interleave(num_samples, dim=0),
            acfg,
        )
        timings["total"] = time.perf_counter() - start
        prediction = Prediction(xyz=xyz, rot=rot, cot_tokens=cot.tokens, actions=actions)
        return TtRun(prediction=prediction, cot=cot, vision_embeds=kept_vision, timings=timings)

    def infer(
        self,
        inp: ModelInputs,
        *,
        num_samples: int = 1,
        forced_cot: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        seed: int = 0,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Prediction:
        """`run(...).prediction`."""
        return self.run(
            inp,
            num_samples=num_samples,
            forced_cot=forced_cot,
            noise=noise,
            seed=seed,
            max_new_tokens=max_new_tokens,
        ).prediction
