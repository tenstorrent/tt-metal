# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge driving inference on device: vision tower and LM prefill -> CoT decode -> expert flow ->
trajectory.

Each stage replays a trace over device inputs the host overwrites before it starts: the prefill
(``TtTracedPrefill``), one decode step (``TtTracedDecode``) and the expert's whole flow (``TtTracedFlow``).
Every token of the chain of thought is drawn on device (``TtTokenSampler``) and stays there as the next
step's input; the host reads it back only to stop at the anchor. A forced chain of thought is written to
that input instead. ``action_to_traj`` runs on the host.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from models.experimental.alpamayo2_edge.common.action import action_to_traj
from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig, load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.inputs import ModelInputs
from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS
from models.experimental.alpamayo2_edge.tt.expert.inputs import expert_cache_start
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.traced_flow import TtTracedFlow
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.text.traced_decode import TtTracedDecode
from models.experimental.alpamayo2_edge.tt.traced_prefill import TtTracedPrefill, prompt_len
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower


@dataclass
class Prediction:
    xyz: torch.Tensor  # [1, n_waypoints, 3]
    rot: torch.Tensor  # [1, n_waypoints, 3, 3]
    cot_tokens: torch.Tensor  # [1, T], ending with the anchor
    actions: torch.Tensor  # [1, n_waypoints, 2] normalized (accel, curvature)


@dataclass
class TtRun:
    prediction: Prediction
    # [1, T, vocab]: the logits each forced CoT token follows, with `read_cot_logits`.
    cot_logits: torch.Tensor | None
    # Wall seconds per stage: cot (vision, prefill and decode), flow, and total.
    timings: dict[str, float]


class Alpamayo2EdgeTT:
    """The Alpamayo 2 Edge driving model on one device, one trajectory per prompt.

    Build it with `from_pretrained(device)` and call `infer` once per prepared sample (`common/inputs.py`
    `load_inputs`). Calls reuse the KV cache and the traces; a prompt of other frame grids or prefill rows
    reallocates the prefill's inputs, and every trace is captured again. Used as a context manager, it frees
    its traces on exit.
    """

    def __init__(self, device, cfg: Alpamayo2EdgeConfig, max_cache_len: int = MAX_CACHE_LEN):
        self.cfg = cfg
        self.max_cache_len = max_cache_len
        self.vision = TtVisionTower.from_checkpoint(device, cfg)
        language_model = TtLanguageModel.from_checkpoint(device, cfg, max_cache_len)
        sampler = TtTokenSampler(device, cfg.tokens, language_model.vocab)
        # A prompt's rope delta is at most zero (an image advances the position by max(h, w), no more than its
        # h * w tokens), so a table of max_cache_len positions covers every cache index.
        rope = TtDecodeRope(device, cfg.text, max_cache_len)
        self.prefill_step = TtTracedPrefill(device, self.vision, language_model, cfg.text, sampler)
        self.decode_step = TtTracedDecode(device, language_model, rope, sampler)
        # The flow allocates its inputs here, before any trace is captured, so no replay overwrites them.
        expert = TtActionExpert.from_checkpoint(device, cfg)
        self.flow = TtTracedFlow(device, expert, cfg.expert, cfg.action, language_model.caches)
        self.max_chain_rows = expert_cache_start(max_cache_len, cfg.action.n_waypoints)

    @classmethod
    def from_pretrained(cls, device, cfg: Alpamayo2EdgeConfig | None = None, **kwargs) -> Alpamayo2EdgeTT:
        """Builds every block at the config's depths and loads the checkpoint into it.

        Args:
            cfg: As `load_config` returns it; defaults to the `nvidia/Alpamayo2-Edge` snapshot, with the
                `ALPAMAYO_NUM_LAYERS` override.
        """
        return cls(device, cfg if cfg is not None else load_config(resolve_model_dir()), **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def run(
        self,
        inp: ModelInputs,
        *,
        forced_cot: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        seed: int = 0,
        max_new_tokens: int = MAX_NEW_TOKENS,
        read_cot_logits: bool = False,
    ) -> TtRun:
        """The trajectory of one prompt, with its CoT and stage timings.

        Args:
            inp: A single unpadded prompt, as the official package prepares it.
            forced_cot: `[T]` ids decoded in place of sampling, the anchor last and only there.
            noise: `[1, n_waypoints, action_dim]` flow start; drawn from `seed` when omitted.
            seed: Seeds the CoT sampling and the default noise.
            max_new_tokens: Caps a sampled CoT: one without the anchor by then is cut there and the anchor
                decoded after it. A forced CoT is not capped.
            read_cot_logits: Reads back the logits each forced token follows into `TtRun.cot_logits`.

        Raises:
            ValueError: Arguments that do not fit the prompt or the cache, checked before any device work.
        """
        n = prompt_len(inp)
        noise = self._check_args(n, forced_cot, noise, seed, max_new_tokens, read_cot_logits)
        rope_delta = int(inp.rope_deltas.reshape(-1)[0])
        seeds = torch.Generator().manual_seed(seed)

        timings = {}
        start = time.perf_counter()
        if self.prefill_step.needs_new_inputs(inp):
            # Their replays would overwrite the prefill's new inputs.
            self.decode_step.release()
            self.flow.release()
        logits, drawn = self.prefill_step(inp, seed=_next_seed(seeds), read_logits=read_cot_logits)
        if forced_cot is not None:
            tokens = forced_cot.tolist()
            cot_logits = self._decode_forced(n, rope_delta, tokens, logits, seeds, read_cot_logits)
        else:
            tokens, cot_logits = self._decode_sampled(n, rope_delta, drawn, seeds, max_new_tokens), None
        timings["cot"] = time.perf_counter() - start

        mark = time.perf_counter()
        actions = self.flow(noise[0], n + len(tokens), rope_delta)[None]
        timings["flow"] = time.perf_counter() - mark

        xyz, rot = action_to_traj(actions, inp.ego_history_xyz, inp.ego_history_rot, self.cfg.action)
        timings["total"] = time.perf_counter() - start
        return TtRun(
            prediction=Prediction(xyz=xyz, rot=rot, cot_tokens=torch.tensor([tokens]), actions=actions),
            cot_logits=cot_logits,
            timings=timings,
        )

    def _check_args(self, n, forced_cot, noise, seed, max_new_tokens, read_cot_logits) -> torch.Tensor:
        """Raises on arguments `run` cannot serve; returns the flow's starting noise."""
        acfg = self.cfg.action
        anchor = self.cfg.tokens.future_start
        if forced_cot is not None:
            if forced_cot.ndim != 1 or (forced_cot == anchor).nonzero().flatten().tolist() != [len(forced_cot) - 1]:
                raise ValueError("a forced CoT is one row of ids with the anchor last and only there")
            cot_rows = len(forced_cot)
        elif read_cot_logits:
            raise ValueError("CoT logits are read for a forced CoT only")
        elif max_new_tokens < 1:
            raise ValueError("a sampled CoT takes at least one token")
        else:
            cot_rows = max_new_tokens + 1
        if n + cot_rows > self.max_chain_rows:
            raise ValueError(
                f"a {n}-token prompt and {cot_rows} CoT tokens may reach the expert's cache rows at "
                f"{self.max_chain_rows}"
            )
        if prefill_rows(n) > self.max_cache_len:
            raise ValueError(f"a {n}-token prompt does not fit the {self.max_cache_len}-row KV cache")
        noise_shape = (1, acfg.n_waypoints, acfg.action_dim)
        if noise is None:
            return torch.randn(*noise_shape, generator=torch.Generator().manual_seed(seed))
        if tuple(noise.shape) != noise_shape:
            raise ValueError(f"noise must be {list(noise_shape)}, got {list(noise.shape)}")
        return noise

    def _decode(
        self, n: int, rope_delta: int, index: int, token: int | None, seeds: torch.Generator, read_logits: bool = False
    ) -> tuple[torch.Tensor | None, int]:
        """Decodes `token`, or else the token the previous step left in the sampler, as the CoT's `index`-th
        token of an `n`-token prompt; returns the logits after it if `read_logits`, and the token it draws."""
        cache_index = n + index
        # A generated token's three M-RoPE positions are equal: its cache index plus the prompt's delta.
        return self.decode_step(
            cache_index, cache_index + rope_delta, seed=_next_seed(seeds), token=token, read_logits=read_logits
        )

    def _decode_forced(
        self, n, rope_delta, tokens: list[int], first_logits, seeds, read_logits: bool
    ) -> torch.Tensor | None:
        """Decodes every forced token; with `read_logits`, returns the `[1, T, vocab]` logits each one follows,
        the prefill's `first_logits` first."""
        logits = [first_logits]
        for i, token in enumerate(tokens[:-1]):
            logits.append(self._decode(n, rope_delta, i, token, seeds, read_logits)[0])
        # The anchor's own row goes to the cache for the expert; nothing reads what follows it.
        self._decode(n, rope_delta, len(tokens) - 1, tokens[-1], seeds)
        return torch.stack(logits)[None] if read_logits else None

    def _decode_sampled(self, n, rope_delta, first: int, seeds, max_new_tokens: int) -> list[int]:
        """Decodes the drawn tokens from `first` until the anchor, which is decoded too, or until
        `max_new_tokens`, after which the anchor is decoded in place of the next draw.

        Each step decodes the token the previous one left in the sampler on device; the host keeps the copy
        each step returns only to find the anchor and to return the CoT.
        """
        anchor = self.cfg.tokens.future_start
        tokens = [first]
        while True:
            _, drawn = self._decode(n, rope_delta, len(tokens) - 1, None, seeds)
            if tokens[-1] == anchor:
                return tokens
            if len(tokens) == max_new_tokens:
                self._decode(n, rope_delta, len(tokens), anchor, seeds)
                return tokens + [anchor]
            tokens.append(drawn)

    def infer(self, inp: ModelInputs, **kwargs) -> Prediction:
        """`run(...).prediction`."""
        return self.run(inp, **kwargs).prediction

    def release(self):
        """Frees every trace and the prefill inputs."""
        self.prefill_step.release()
        self.decode_step.release()
        self.flow.release()


def _next_seed(seeds: torch.Generator) -> int:
    return int(torch.randint(0, 2**31, (1,), generator=seeds))
